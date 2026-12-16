#pragma once
// Step log writer of t_motion_matching_joy (contract C-70..C-75, plan §9.3).
//
// The control thread only copies fixed-size records into a preallocated single-producer / single-consumer ring (no file
// I/O, no locks, no allocation per tick). A background thread drains the ring, writes the session files, hashes them,
// fsyncs once a second and writes footer.json at the end of the session:
//   ring full            the new record is dropped and counted (dropped_rows, first/last dropped w), the writer adds a
//                        ring_full event; footer status incomplete_dropped
//   write / fsync error  io_errors and errno recorded, the writer stops writing this session and counts every later
//                        row as dropped; footer status incomplete_io_error (written if the directory still accepts it)
//   no footer.json       the session did not end (crash, kill): readers treat it as incomplete_crash
// One session = warm_up() .. reset() (C-70): <log.dir>/<YYYYMMDD>/<session_id>/{header.json, wbc_ticks.bin,
// core_ticks.bin, closed_loop.bin, windows.bin, events.jsonl, footer.json} (mm-runtime-log/2). The writer thread also
// derives the events.jsonl kinds input_lost / input_restored / line / reseed / reseed_done from the closed_loop.bin
// row it writes (mm-core's record of the step), so the control thread formats no text for them. log.capacity_mb bounds the log root: when a session starts,
// the oldest complete sessions are removed until the root is below the limit.

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tars::wbc::t_motion_matching_joy
{

struct SessionInfo
{
    std::string dir;                      // <log.dir>/<YYYYMMDD>/<session_id>
    std::string header_json;              // complete header.json
};

class StepLog
{
  public:
    struct Options
    {
        std::string root;
        std::uint64_t capacity_bytes = 0;
        std::uint32_t ring_rows = 0;
        bool capture_full = true;
        std::uint32_t joints = 0;        // J
        std::uint32_t future_points = 0; // F
    };

    struct Slot
    {
        std::uint8_t *wbc = nullptr;    // wbc_row_size(J) bytes
        std::uint8_t *core = nullptr;   // core_row_size(J) bytes
        std::uint8_t *closed_loop = nullptr; // kClosedLoopRowSize bytes (written with core)
        std::uint8_t *window = nullptr; // window_full_row_size(J, F) bytes
        bool *has_core = nullptr;
    };

    StepLog();
    ~StepLog();
    StepLog(const StepLog &) = delete;
    StepLog &operator=(const StepLog &) = delete;

    // Allocates the ring and starts the writer thread (init).
    bool start(const Options &o, std::string &why);
    void stop();

    // ---- control thread (the single producer) ----
    // Starts a session (warm_up); waits up to 200 ms for a free slot (never on the per-tick path).
    bool begin_session(std::unique_ptr<SessionInfo> info);
    // Ends the session (reset); the footer carries this thread's drop counters.
    bool end_session(std::int64_t monotonic_ns);
    // Per tick: a slot for control tick w, or false when the ring is full (the tick is counted as dropped).
    bool acquire_tick(std::uint64_t w, std::int64_t monotonic_ns, Slot &slot);
    void publish();
    // An events.jsonl line {"monotonic_ns","w","kind","payload"}; payload is a JSON object text. Dropped (and counted)
    // when the ring is full.
    void event(std::int64_t monotonic_ns, std::uint64_t w, const char *kind, const std::string &payload_json);

  private:
    struct Head;
    bool acquire(Head *&h, std::uint8_t *&body);
    void writer_loop();

    Options opt_;
    std::size_t wbc_bytes_ = 0, core_bytes_ = 0, cl_bytes_ = 0, window_bytes_ = 0, slot_bytes_ = 0;
    std::vector<std::uint8_t> ring_;
    std::atomic<std::uint64_t> head_{0}; // producer
    std::atomic<std::uint64_t> tail_{0}; // consumer
    std::atomic<bool> stop_{false};
    bool started_ = false;

    // Producer-side session counters (copied into the end slot).
    bool session_open_ = false;
    std::uint64_t dropped_rows_ = 0, events_dropped_ = 0;
    std::uint64_t first_drop_w_ = UINT64_MAX, last_drop_w_ = 0;
    std::atomic<std::uint64_t> drops_total_{0}; // read by the writer for ring_full events
    std::atomic<std::uint64_t> last_drop_w_shared_{0};

    struct Writer;
    std::unique_ptr<Writer> writer_;
};

} // namespace tars::wbc::t_motion_matching_joy
