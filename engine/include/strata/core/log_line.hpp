// include/strata/core/log_line.hpp - the engine log's line head: when each line was written, and for which request.
//
// The engine's stderr is its log (the server points it at a file).  Its lines say what happened, but most did not say
// when, nor for which request: with several batch slots running at once, a line about the conversation cache or the
// tool-call grammar could only be placed by the lines around it.  On Linux (glibc) install_log_line_head() makes the
// engine's `stderr` a stream that writes every line as before, behind
//
//     2026-12-20 08:15:03.123 [9f2c4e1a0b7d] strata serve: ...
//
// - the time the line began, and the request the writing thread works for (the key `rid=` of GEN/GENI: the server's
// request id; no brackets outside a request).  The main thread names its request while it reads one in or runs it alone
// (LogRequestScope), and a batch slot's request while it says something about that slot (log_slot_request); the
// background threads (the SSD writer) write the time alone.
//
// Still unbuffered: every fprintf is written when it is made, so the lines before a crash are in the log.  A line is
// written with its head in one writev, so lines of two threads do not mix more than they did.  STRATA_LOG_PREFIX=0
// keeps the plain lines.  Other platforms keep the plain lines (fopencookie is glibc's).
//
// The server's and the launcher's readers of the log drop the head before they look at how a line starts
// (terminal/strata_control/engine_log.py).
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>
#if defined(__GLIBC__)
#include <cerrno>
#include <sys/time.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

namespace strata::core {

inline constexpr size_t kLogRidMax = 40;   ///< the longest request id the head names (a longer one is cut)

/// The request this thread writes for ("" = none).
inline thread_local char g_log_rid[kLogRidMax + 1] = {};

/// A request id as the log names it: letters, digits and `._:-` only, at most kLogRidMax of them ("" when none is left).
inline void log_rid_copy(char* dst, const char* rid) {
    size_t n = 0;
    for (const char* p = rid; p != nullptr && *p != '\0' && n < kLogRidMax; ++p) {
        const char c = *p;
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '_' || c == ':' ||
            c == '-')
            dst[n++] = c;
    }
    dst[n] = '\0';
}

/// The request this thread's next lines are for (null or "" = none).
inline void log_set_request(const char* rid) { log_rid_copy(g_log_rid, rid); }
inline const char* log_request() { return g_log_rid; }

/// Names a request for the lines written in a scope, and gives the thread its previous one back after it.
struct LogRequestScope {
    char prev[kLogRidMax + 1];
    explicit LogRequestScope(const char* rid) {
        std::memcpy(prev, g_log_rid, sizeof prev);
        log_set_request(rid);
    }
    explicit LogRequestScope(const std::string& rid) : LogRequestScope(rid.c_str()) {}
    ~LogRequestScope() { std::memcpy(g_log_rid, prev, sizeof prev); }
    LogRequestScope(const LogRequestScope&) = delete;
    LogRequestScope& operator=(const LogRequestScope&) = delete;
};

/// The request each batch slot runs: the main thread sets it when a request takes a slot, and a line about a slot
/// (the verifier's tool-call grammar, a slot's end) is written in a LogRequestScope of it.  Main thread only.
inline std::vector<std::string>& log_slot_requests() {
    static std::vector<std::string> v;
    return v;
}
inline void log_set_slot_request(int slot, const char* rid) {
    if (slot < 0) return;
    auto& v = log_slot_requests();
    if ((size_t) slot >= v.size()) v.resize((size_t) slot + 1);
    char buf[kLogRidMax + 1];
    log_rid_copy(buf, rid);
    v[(size_t) slot] = buf;
}
inline const char* log_slot_request(int slot) {
    const auto& v = log_slot_requests();
    return slot >= 0 && (size_t) slot < v.size() ? v[(size_t) slot].c_str() : "";
}

#if defined(__GLIBC__)
namespace log_detail {
struct HeadState {
    int fd = 2;
    bool at_start = true;   ///< the next byte begins a line (the stream's lock keeps this consistent)
};

/// `2026-12-20 08:15:03.123 [rid] ` into buf; its length.
inline size_t head(char* buf, size_t cap) {
    struct timeval tv {};
    gettimeofday(&tv, nullptr);
    std::tm tm{};
    const std::time_t t = tv.tv_sec;
    localtime_r(&t, &tm);
    int n = std::snprintf(buf, cap, "%04d-%02d-%02d %02d:%02d:%02d.%03d ", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
                          tm.tm_hour, tm.tm_min, tm.tm_sec, (int) (tv.tv_usec / 1000));
    if (n < 0) return 0;
    if (g_log_rid[0] != '\0' && (size_t) n < cap) {
        const int m = std::snprintf(buf + n, cap - (size_t) n, "[%s] ", g_log_rid);
        if (m > 0) n += m;
    }
    return (size_t) n < cap ? (size_t) n : cap - 1;
}

/// All of `v` to fd (a short write goes on from where it stopped); false on an error.
inline bool write_all(int fd, struct iovec* v, int cnt) {
    while (cnt > 0) {
        const ssize_t w = ::writev(fd, v, cnt);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        size_t left = (size_t) w;
        while (cnt > 0 && left >= v->iov_len) {
            left -= v->iov_len;
            ++v;
            --cnt;
        }
        if (cnt > 0) {
            v->iov_base = (char*) v->iov_base + left;
            v->iov_len -= left;
        }
    }
    return true;
}

inline ssize_t write_fn(void* cookie, const char* buf, size_t size) {
    auto* st = (HeadState*) cookie;
    size_t i = 0;
    while (i < size) {
        char h[96];
        const size_t hn = st->at_start ? head(h, sizeof h) : 0;
        const char* nl = (const char*) std::memchr(buf + i, '\n', size - i);
        const size_t seg = nl != nullptr ? (size_t) (nl - (buf + i)) + 1 : size - i;
        struct iovec v[2];
        int cnt = 0;
        if (hn > 0) v[cnt++] = {h, hn};
        v[cnt++] = {(void*) (buf + i), seg};
        if (!write_all(st->fd, v, cnt)) return i > 0 ? (ssize_t) i : -1;
        st->at_start = nl != nullptr;
        i += seg;
    }
    return (ssize_t) size;
}
}  // namespace log_detail
#endif

/// Makes the engine's stderr write the line head (above).  Call once, first thing in main(); a no-op where it cannot.
inline void install_log_line_head() {
#if defined(__GLIBC__)
    const char* e = std::getenv("STRATA_LOG_PREFIX");
    if (e != nullptr && e[0] == '0') return;
    static log_detail::HeadState st;
    cookie_io_functions_t io{};
    io.write = log_detail::write_fn;
    FILE* f = fopencookie(&st, "w", io);
    if (f == nullptr) return;
    std::setvbuf(f, nullptr, _IONBF, 0);   // unbuffered, as stderr is: each fprintf is written when it is made
    stderr = f;
#endif
}

}  // namespace strata::core
