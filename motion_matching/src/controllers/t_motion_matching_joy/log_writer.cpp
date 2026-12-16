#include "controllers/t_motion_matching_joy/log_writer.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <thread>

#include <pthread.h>

#include "controllers/t_motion_matching_joy/log_format.hpp"
#include "cyber/common/log.h"

namespace tars::wbc::t_motion_matching_joy
{
namespace
{
namespace fs = std::filesystem;

// Incremental SHA-256 through mm-core (mmr_sha256_*): session file digests and the capture=hash window row.
class Sha256
{
  public:
    Sha256()
    {
        ctx_.struct_size = sizeof(mmr_sha256_ctx);
        mmr_sha256_init(&ctx_);
    }
    void update(const void *data, std::size_t n) { mmr_sha256_update(&ctx_, data, n); }
    void final(std::uint8_t out[MMR_SHA256_DIGEST_SIZE]) { mmr_sha256_final(&ctx_, out); }
    std::string hex()
    {
        std::uint8_t d[MMR_SHA256_DIGEST_SIZE];
        char h[MMR_SHA256_HEX_SIZE];
        if (mmr_sha256_final(&ctx_, d) != MMR_OK || mmr_sha256_hex(d, h) != MMR_OK)
            return {};
        return std::string(h);
    }

  private:
    mmr_sha256_ctx ctx_{};
};

constexpr std::uint32_t kKindTick = 1, kKindEvent = 2, kKindBegin = 3, kKindEnd = 4;
constexpr std::size_t kTextCap = 2048;
// The GPU runtime's static TLS reservation leaves little usable space on an 8 MiB
// pthread stack. Directory traversal and glog hit the guard page during full capture.
constexpr std::size_t kWriterMinStackBytes = 16 * 1024 * 1024;

std::int64_t mono_ns()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// A session file: buffered writes, running sha256, row count, error state shared by the session.
struct OutFile
{
    std::FILE *f = nullptr;
    std::string path;
    Sha256 sha;
    std::uint64_t rows = 0;
    bool open(const std::string &p)
    {
        path = p;
        f = std::fopen(p.c_str(), "wb");
        return f != nullptr;
    }
    bool write(const void *data, std::size_t n)
    {
        if (!f || std::fwrite(data, 1, n, f) != n)
            return false;
        sha.update(data, n);
        ++rows;
        return true;
    }
    bool sync()
    {
        if (!f)
            return true;
        return std::fflush(f) == 0 && ::fsync(fileno(f)) == 0;
    }
    bool close()
    {
        if (!f)
            return true;
        const bool ok = sync();
        const bool c = std::fclose(f) == 0;
        f = nullptr;
        return ok && c;
    }
};

std::uint64_t dir_bytes(const fs::path &root)
{
    std::uint64_t n = 0;
    std::error_code ec;
    for (fs::recursive_directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec))
        if (it->is_regular_file(ec))
            n += it->file_size(ec);
    return n;
}

// Removes the oldest complete sessions (footer.json status complete) until root is below capacity.
void rotate(const fs::path &root, std::uint64_t capacity, const fs::path &keep)
{
    std::uint64_t used = dir_bytes(root);
    if (used <= capacity)
        return;
    std::vector<std::pair<fs::file_time_type, fs::path>> complete;
    std::error_code ec;
    for (const auto &day : fs::directory_iterator(root, ec))
    {
        if (!day.is_directory(ec))
            continue;
        for (const auto &s : fs::directory_iterator(day.path(), ec))
        {
            const fs::path footer = s.path() / "footer.json";
            if (s.path() == keep || !fs::exists(footer, ec))
                continue;
            std::FILE *f = std::fopen(footer.c_str(), "rb");
            if (!f)
                continue;
            char buf[512] = {};
            const std::size_t n = std::fread(buf, 1, sizeof buf - 1, f);
            std::fclose(f);
            if (std::string(buf, n).find("\"status\":\"complete\"") == std::string::npos)
                continue;
            complete.emplace_back(fs::last_write_time(footer, ec), s.path());
        }
    }
    std::sort(complete.begin(), complete.end());
    for (const auto &c : complete)
    {
        if (used <= capacity)
            break;
        const std::uint64_t b = dir_bytes(c.second);
        fs::remove_all(c.second, ec);
        if (!ec)
        {
            used -= std::min(used, b);
            AINFO << "event=log_rotated module=wbc controller=t_motion_matching_joy removed=" << c.second.string();
        }
        std::error_code ec2;
        if (fs::is_empty(c.second.parent_path(), ec2))
            fs::remove(c.second.parent_path(), ec2);
    }
    if (used > capacity)
        AWARN << "event=log_over_capacity module=wbc controller=t_motion_matching_joy used_bytes=" << used
              << " capacity_bytes=" << capacity << " reason=no_complete_session_left_to_remove";
}
} // namespace

struct StepLog::Head
{
    std::uint32_t kind;
    std::uint32_t text_len;
    std::uint64_t w;
    std::int64_t mono;
    std::uint64_t aux[6];
    bool has_core;
    char name[32];
};

struct StepLog::Writer
{
    pthread_t thread{};
    bool open = false;
    bool io_failed = false;
    std::uint64_t io_errors = 0, rows_after_io = 0;
    int io_errno = 0;
    std::string dir;
    OutFile wbc, core, cl, win, events;
    std::int64_t last_sync = 0;
    std::uint64_t reported_drops = 0;
    std::vector<std::uint8_t> hash_row;

    void io_error(const char *what)
    {
        if (!io_failed)
        {
            io_errno = errno;
            AERROR << "event=op_failed op=step_log_write module=wbc controller=t_motion_matching_joy what=" << what
                   << " errno=" << io_errno << " (" << std::strerror(io_errno) << ") dir=" << dir
                   << " return=stop_writing_session";
        }
        ++io_errors;
        io_failed = true;
    }
    void event_line(const std::string &line)
    {
        if (io_failed || !open)
            return;
        const std::string l = line + "\n";
        if (!events.write(l.data(), l.size()))
            io_error("events.jsonl");
    }
};

StepLog::StepLog() = default;
StepLog::~StepLog() { stop(); }

bool StepLog::start(const Options &o, std::string &why)
{
    if (started_)
        return true;
    if (o.joints == 0 || o.future_points + 1 > kMaxPoints || o.ring_rows < 2)
    {
        why = "invalid step log dimensions";
        return false;
    }
    opt_ = o;
    wbc_bytes_ = wbc_row_size(o.joints);
    core_bytes_ = core_row_size(o.joints);
    cl_bytes_ = kClosedLoopRowSize;
    window_bytes_ = window_full_row_size(o.joints, o.future_points);
    slot_bytes_ = (sizeof(Head) + wbc_bytes_ + core_bytes_ + cl_bytes_ + window_bytes_ + kTextCap + 63) / 64 * 64;
    try
    {
        ring_.assign(slot_bytes_ * o.ring_rows, 0);
    }
    catch (const std::exception &e)
    {
        why = std::string("step log ring allocation failed: ") + e.what();
        return false;
    }
    writer_.reset(new Writer());
    writer_->hash_row.resize(kWindowHashRowSize);
    stop_.store(false);
    pthread_attr_t attr;
    int error = pthread_attr_init(&attr);
    if (error == 0)
    {
        std::size_t stack_size = 0;
        error = pthread_attr_getstacksize(&attr, &stack_size);
        if (error == 0)
            error = pthread_attr_setstacksize(&attr, std::max(stack_size, kWriterMinStackBytes));
        if (error == 0)
            error = pthread_create(&writer_->thread, &attr, [](void *self) -> void * {
                pthread_setname_np(pthread_self(), "mmv2_log");
                static_cast<StepLog *>(self)->writer_loop();
                return nullptr;
            }, this);
        pthread_attr_destroy(&attr);
    }
    if (error != 0)
    {
        why = std::string("step log thread creation failed: ") + std::strerror(error);
        return false;
    }
    started_ = true;
    return true;
}

void StepLog::stop()
{
    if (!started_)
        return;
    if (session_open_)
        end_session(mono_ns());
    stop_.store(true);
    pthread_join(writer_->thread, nullptr);
    started_ = false;
}

bool StepLog::acquire(Head *&h, std::uint8_t *&body)
{
    const std::uint64_t head = head_.load(std::memory_order_relaxed);
    const std::uint64_t tail = tail_.load(std::memory_order_acquire);
    if (head - tail >= opt_.ring_rows)
        return false;
    std::uint8_t *slot = ring_.data() + (head % opt_.ring_rows) * slot_bytes_;
    h = reinterpret_cast<Head *>(slot);
    body = slot + sizeof(Head);
    h->kind = 0;
    h->text_len = 0;
    h->has_core = false;
    return true;
}

void StepLog::publish() { head_.store(head_.load(std::memory_order_relaxed) + 1, std::memory_order_release); }

bool StepLog::acquire_tick(std::uint64_t w, std::int64_t monotonic_ns, Slot &slot)
{
    Head *h = nullptr;
    std::uint8_t *body = nullptr;
    if (!started_ || !session_open_ || !acquire(h, body))
    {
        if (session_open_)
        {
            ++dropped_rows_;
            if (first_drop_w_ == UINT64_MAX)
                first_drop_w_ = w;
            last_drop_w_ = w;
            last_drop_w_shared_.store(w, std::memory_order_relaxed);
            drops_total_.fetch_add(1, std::memory_order_relaxed);
        }
        return false;
    }
    h->kind = kKindTick;
    h->w = w;
    h->mono = monotonic_ns;
    slot.wbc = body;
    slot.core = body + wbc_bytes_;
    slot.closed_loop = body + wbc_bytes_ + core_bytes_;
    slot.window = body + wbc_bytes_ + core_bytes_ + cl_bytes_;
    slot.has_core = &h->has_core;
    return true;
}

void StepLog::event(std::int64_t monotonic_ns, std::uint64_t w, const char *kind, const std::string &payload_json)
{
    Head *h = nullptr;
    std::uint8_t *body = nullptr;
    if (!started_ || !session_open_)
        return;
    if (!acquire(h, body))
    {
        ++events_dropped_;
        return;
    }
    h->kind = kKindEvent;
    h->w = w;
    h->mono = monotonic_ns;
    std::snprintf(h->name, sizeof h->name, "%s", kind);
    char *text = reinterpret_cast<char *>(body + wbc_bytes_ + core_bytes_ + cl_bytes_ + window_bytes_);
    const std::size_t n = std::min(payload_json.size(), kTextCap - 1);
    std::memcpy(text, payload_json.data(), n);
    text[n] = 0;
    h->text_len = static_cast<std::uint32_t>(n);
    publish();
}

bool StepLog::begin_session(std::unique_ptr<SessionInfo> info)
{
    if (!started_)
        return false;
    if (session_open_)
        end_session(mono_ns());
    Head *h = nullptr;
    std::uint8_t *body = nullptr;
    const std::int64_t deadline = mono_ns() + 200'000'000;
    while (!acquire(h, body))
    {
        if (mono_ns() > deadline)
        {
            AERROR << "event=op_failed op=step_log_begin module=wbc controller=t_motion_matching_joy reason=ring_full";
            return false;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    h->kind = kKindBegin;
    h->aux[0] = reinterpret_cast<std::uintptr_t>(info.release());
    session_open_ = true;
    dropped_rows_ = events_dropped_ = 0;
    first_drop_w_ = UINT64_MAX;
    last_drop_w_ = 0;
    publish();
    return true;
}

bool StepLog::end_session(std::int64_t monotonic_ns)
{
    if (!started_ || !session_open_)
        return false;
    Head *h = nullptr;
    std::uint8_t *body = nullptr;
    const std::int64_t deadline = mono_ns() + 500'000'000;
    while (!acquire(h, body))
    {
        if (mono_ns() > deadline)
        {
            AERROR << "event=op_failed op=step_log_end module=wbc controller=t_motion_matching_joy reason=ring_full"
                   << " return=no_footer";
            session_open_ = false;
            return false;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    h->kind = kKindEnd;
    h->mono = monotonic_ns;
    h->aux[0] = dropped_rows_;
    h->aux[1] = first_drop_w_;
    h->aux[2] = last_drop_w_;
    h->aux[3] = events_dropped_;
    session_open_ = false;
    publish();
    return true;
}

void StepLog::writer_loop()
{
    Writer &W = *writer_;
    const std::uint32_t J = opt_.joints;
    // events.jsonl lines derived from mm-core's record of an official step (closed_loop.bin@2 row): the link state
    // events and the Simulation Bone line / reseed events (mm-runtime-log-2.json payloads_2).
    const auto core_events = [](Writer &w, std::uint64_t tick, std::int64_t mono, const ClosedLoopEvents &e) {
        const auto num = [](double v) {
            if (!std::isfinite(v))
                return std::string("null"); // JSON has no NaN
            char b[32];
            std::snprintf(b, sizeof b, "%.17g", v);
            return std::string(b);
        };
        const std::string pre = "{\"monotonic_ns\":" + std::to_string(mono) + ",\"w\":" + std::to_string(tick) + ",\"kind\":\"";
        const std::string k = "{\"k\":" + std::to_string(e.k);
        if (e.input_loss_event)
            w.event_line(pre + "input_lost\",\"payload\":" + k + ",\"link\":\"" + link_name(e.input_link) + "\",\"age_s\":" +
                         num(e.input_age_s) + "}}");
        if (e.input_recover_event)
            w.event_line(pre + "input_restored\",\"payload\":" + k + ",\"link\":\"" + link_name(e.input_link) +
                         "\",\"age_s\":" + num(e.input_age_s) + "}}");
        if (e.line_event >= 0)
        {
            static const char *const kLine[] = {"latched", "relatched", "ended"};
            w.event_line(pre + "line\",\"payload\":" + k + ",\"event\":\"" + (e.line_event <= 2 ? kLine[e.line_event] : "unknown") +
                         "\",\"reason\":" + std::to_string(e.line_event_reason) + ",\"p\":[" + num(e.line_event_line[0]) + "," +
                         num(e.line_event_line[1]) + "],\"dir\":" + num(e.line_event_line[2]) + "}}");
        }
        if (e.cl_flags & MMR_TRACE_CL_RESEED_EVENT)
            w.event_line(pre + "reseed\",\"payload\":" + k + ",\"offset\":" + num(e.reseed[0]) + ",\"held_s\":" +
                         num(e.reseed[1]) + ",\"before\":[" + num(e.reseed[2]) + "," + num(e.reseed[3]) + "],\"target\":[" +
                         num(e.reseed[4]) + "," + num(e.reseed[5]) + "],\"keep\":" + num(e.reseed[6]) + "}}");
        if (e.cl_flags & MMR_TRACE_CL_RESEED_DONE)
            w.event_line(pre + "reseed_done\",\"payload\":" + k + ",\"offset\":" + num(e.reseed[7]) + "}}");
    };
    auto close_session = [&](const Head *end) {
        if (!W.open)
            return;
        const std::uint64_t dropped = (end ? end->aux[0] : 0) + W.rows_after_io;
        const std::uint64_t events_dropped = end ? end->aux[3] : 0;
        if (!end)
            W.event_line("{\"monotonic_ns\":" + std::to_string(mono_ns()) +
                         ",\"w\":null,\"kind\":\"session_end\",\"payload\":{\"reason\":\"writer_stopped_without_end\"}}");
        OutFile *files[] = {&W.wbc, &W.core, &W.cl, &W.win, &W.events};
        for (OutFile *f : files)
            if (!f->close())
                W.io_error(f->path.c_str());
        const char *status = W.io_errors ? "incomplete_io_error"
                             : (dropped || events_dropped || !end) ? "incomplete_dropped"
                                                                  : "complete";
        char drops[160];
        if (end && end->aux[0])
            std::snprintf(drops, sizeof drops, "\"first_drop_w\":%llu,\"last_drop_w\":%llu",
                          static_cast<unsigned long long>(end->aux[1]), static_cast<unsigned long long>(end->aux[2]));
        else
            std::snprintf(drops, sizeof drops, "\"first_drop_w\":null,\"last_drop_w\":null");
        std::string footer = std::string("{\"format\":\"") + kLogFormat + "\",\"status\":\"" + status + "\",\"rows\":{" +
                             "\"wbc_ticks.bin\":" + std::to_string(W.wbc.rows) + ",\"core_ticks.bin\":" +
                             std::to_string(W.core.rows) + ",\"closed_loop.bin\":" + std::to_string(W.cl.rows) +
                             ",\"windows.bin\":" + std::to_string(W.win.rows) +
                             ",\"events.jsonl\":" + std::to_string(W.events.rows) + "},\"sha256\":{" +
                             "\"wbc_ticks.bin\":\"" + W.wbc.sha.hex() + "\",\"core_ticks.bin\":\"" + W.core.sha.hex() +
                             "\",\"closed_loop.bin\":\"" + W.cl.sha.hex() +
                             "\",\"windows.bin\":\"" + W.win.sha.hex() + "\",\"events.jsonl\":\"" + W.events.sha.hex() +
                             "\"},\"dropped_rows\":" + std::to_string(dropped) +
                             ",\"dropped_rows_ring_full\":" + std::to_string(end ? end->aux[0] : 0) +
                             ",\"dropped_rows_after_io_error\":" + std::to_string(W.rows_after_io) +
                             ",\"events_dropped\":" + std::to_string(events_dropped) + ",\"io_errors\":" +
                             std::to_string(W.io_errors) + ",\"io_errno\":" + std::to_string(W.io_errno) + "," + drops +
                             ",\"ended_monotonic_ns\":" + std::to_string(end ? end->mono : mono_ns()) + "}\n";
        const std::string tmp = W.dir + "/footer.json.tmp", fin = W.dir + "/footer.json";
        std::FILE *f = std::fopen(tmp.c_str(), "wb");
        bool ok = f && std::fwrite(footer.data(), 1, footer.size(), f) == footer.size() && std::fflush(f) == 0 &&
                  ::fsync(fileno(f)) == 0;
        if (f)
            ok = (std::fclose(f) == 0) && ok;
        ok = ok && std::rename(tmp.c_str(), fin.c_str()) == 0;
        if (ok)
        {
            const int d = ::open(W.dir.c_str(), O_RDONLY | O_DIRECTORY);
            if (d >= 0)
            {
                ::fsync(d);
                ::close(d);
            }
        }
        else
        {
            AERROR << "event=op_failed op=step_log_footer module=wbc controller=t_motion_matching_joy dir=" << W.dir
                   << " errno=" << errno << " return=no_footer(incomplete_crash)";
        }
        AINFO << "event=step_log_session_closed module=wbc controller=t_motion_matching_joy dir=" << W.dir
              << " status=" << (ok ? status : "incomplete_crash") << " wbc_rows=" << W.wbc.rows << " core_rows=" << W.core.rows
              << " dropped_rows=" << dropped << " io_errors=" << W.io_errors;
        W.open = false;
    };

    auto open_session = [&](SessionInfo *info) {
        std::unique_ptr<SessionInfo> owned(info);
        if (W.open)
            close_session(nullptr);
        W.wbc = OutFile();
        W.core = OutFile();
        W.cl = OutFile();
        W.win = OutFile();
        W.events = OutFile();
        W.io_failed = false;
        W.io_errors = 0;
        W.io_errno = 0;
        W.rows_after_io = 0;
        W.dir = info->dir;
        W.reported_drops = drops_total_.load(std::memory_order_relaxed);
        std::error_code ec;
        fs::create_directories(W.dir, ec);
        rotate(opt_.root, opt_.capacity_bytes, W.dir);
        W.open = true;
        if (ec)
        {
            errno = ec.value();
            W.io_error("create_directories");
            return;
        }
        {
            OutFile h;
            if (!h.open(W.dir + "/header.json") || !h.write(info->header_json.data(), info->header_json.size()) || !h.close())
            {
                W.io_error("header.json");
                return;
            }
        }
        if (!W.wbc.open(W.dir + "/wbc_ticks.bin") || !W.core.open(W.dir + "/core_ticks.bin") ||
            !W.cl.open(W.dir + "/closed_loop.bin") || !W.win.open(W.dir + "/windows.bin") ||
            !W.events.open(W.dir + "/events.jsonl"))
        {
            W.io_error("open session files");
            return;
        }
        W.last_sync = mono_ns();
    };

    for (;;)
    {
        const std::uint64_t tail = tail_.load(std::memory_order_relaxed);
        const std::uint64_t head = head_.load(std::memory_order_acquire);
        if (tail == head)
        {
            if (stop_.load())
                break;
            if (W.open && !W.io_failed && mono_ns() - W.last_sync >= 1'000'000'000)
            {
                for (OutFile *f : {&W.wbc, &W.core, &W.cl, &W.win, &W.events})
                    if (!f->sync())
                        W.io_error(f->path.c_str());
                W.last_sync = mono_ns();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }
        std::uint8_t *slot = ring_.data() + (tail % opt_.ring_rows) * slot_bytes_;
        const Head *h = reinterpret_cast<const Head *>(slot);
        std::uint8_t *body = slot + sizeof(Head);
        // ring_full events: the producer's drop counter moved since the last report.
        const std::uint64_t drops = drops_total_.load(std::memory_order_relaxed);
        if (W.open && drops != W.reported_drops)
        {
            W.event_line("{\"monotonic_ns\":" + std::to_string(mono_ns()) + ",\"w\":" +
                         std::to_string(last_drop_w_shared_.load(std::memory_order_relaxed)) +
                         ",\"kind\":\"ring_full\",\"payload\":{\"dropped_since_last_report\":" +
                         std::to_string(drops - W.reported_drops) + "}}");
            W.reported_drops = drops;
        }
        switch (h->kind)
        {
        case kKindBegin:
            open_session(reinterpret_cast<SessionInfo *>(static_cast<std::uintptr_t>(h->aux[0])));
            break;
        case kKindEnd:
            close_session(h);
            break;
        case kKindEvent:
            W.event_line(std::string("{\"monotonic_ns\":") + std::to_string(h->mono) + ",\"w\":" +
                         (h->w == UINT64_MAX ? std::string("null") : std::to_string(h->w)) + ",\"kind\":\"" + h->name +
                         "\",\"payload\":" +
                         std::string(reinterpret_cast<const char *>(body + wbc_bytes_ + core_bytes_ + cl_bytes_ +
                                                                     window_bytes_),
                                     h->text_len) +
                         "}");
            break;
        case kKindTick:
            if (!W.open)
                break;
            if (W.io_failed)
            {
                ++W.rows_after_io;
                break;
            }
            {
                std::uint8_t *const cl_row = body + wbc_bytes_ + core_bytes_;
                std::uint8_t *const win_row = cl_row + cl_bytes_;
                std::uint8_t digest[32];
                Sha256 wh;
                wh.update(win_row + 8, window_bytes_ - 8);
                wh.final(digest);
                std::memcpy(body + wbc_hash_offset(J), digest, 16);
                bool ok = W.wbc.write(body, wbc_bytes_);
                if (ok && h->has_core)
                    ok = W.core.write(body + wbc_bytes_, core_bytes_) && W.cl.write(cl_row, cl_bytes_);
                if (ok && opt_.capture_full)
                    ok = W.win.write(win_row, window_bytes_);
                else if (ok)
                {
                    std::memcpy(W.hash_row.data(), win_row, 8);
                    std::memcpy(W.hash_row.data() + 8, digest, 32);
                    ok = W.win.write(W.hash_row.data(), kWindowHashRowSize);
                }
                if (!ok)
                    W.io_error("row write");
                else if (h->has_core)
                    core_events(W, h->w, h->mono, unpack_closed_loop_events(cl_row));
            }
            break;
        default:
            break;
        }
        tail_.store(tail + 1, std::memory_order_release);
    }
    if (W.open)
        close_session(nullptr);
}

} // namespace tars::wbc::t_motion_matching_joy
