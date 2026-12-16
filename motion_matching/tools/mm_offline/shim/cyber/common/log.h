#pragma once
// x86 离线测试用的 cyber/common/log.h 替身（tools/mm_offline，不进 ts_wbc 构建）：AINFO / AWARN / AERROR / AFATAL / ADEBUG
// 及 *_EVERY(n) 写到 stderr（MM_OFFLINE_LOG=<文件> 时写文件），并在进程内保留（captured()）。X_EVERY(n) 与 glog LOG_EVERY_N 相同：第 1、n+1、2n+1… 次输出。
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>

namespace mm_offline_log
{
inline std::FILE *sink()
{
    static std::FILE *f = [] {
        const char *p = std::getenv("MM_OFFLINE_LOG");
        std::FILE *o = p ? std::fopen(p, "a") : nullptr;
        return o ? o : stderr;
    }();
    return f;
}

// Every line of this process, for tests that read the controller's own events (nav_intent_test.cc).
inline std::vector<std::string> &captured()
{
    static std::vector<std::string> lines;
    return lines;
}

class Line
{
  public:
    Line(char level, const char *file, int line) : level_(level), file_(file), line_(line) {}
    ~Line()
    {
        const char *base = std::strrchr(file_, '/');
        std::fprintf(sink(), "%c %s:%d] %s\n", level_, base ? base + 1 : file_, line_, os_.str().c_str());
        captured().push_back(os_.str());
        std::fflush(sink());
        if (level_ == 'F')
            std::abort();
    }
    std::ostream &stream() { return os_; }

  private:
    char level_;
    const char *file_;
    int line_;
    std::ostringstream os_;
};

inline bool every_n(int &counter, int n)
{
    const bool hit = n <= 1 || counter % n == 0;
    ++counter;
    return hit;
}
} // namespace mm_offline_log

#define MM_OFFLINE_LOG_(c) ::mm_offline_log::Line(c, __FILE__, __LINE__).stream()
#define MM_OFFLINE_LOG_EVERY_(c, n)                                                                                    \
    for (bool mm_offline_hit_ = ::mm_offline_log::every_n([]() -> int & { static int k = 0; return k; }(), (n));     \
         mm_offline_hit_; mm_offline_hit_ = false)                                                                     \
    MM_OFFLINE_LOG_(c)

#define ADEBUG MM_OFFLINE_LOG_('D')
#define AINFO MM_OFFLINE_LOG_('I')
#define AWARN MM_OFFLINE_LOG_('W')
#define AERROR MM_OFFLINE_LOG_('E')
#define AFATAL MM_OFFLINE_LOG_('F')
#define ADEBUG_EVERY(n) MM_OFFLINE_LOG_EVERY_('D', n)
#define AINFO_EVERY(n) MM_OFFLINE_LOG_EVERY_('I', n)
#define AWARN_EVERY(n) MM_OFFLINE_LOG_EVERY_('W', n)
#define AERROR_EVERY(n) MM_OFFLINE_LOG_EVERY_('E', n)
