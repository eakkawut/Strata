// include/strata/core/conversation_lost.hpp - the conversations the cache let go of, remembered briefly (for the log).
//
// A prompt read again in large part says why (generate.cpp, "why N tokens are read"): new text past what is held, a held
// conversation it parts from, a held one whose state could be taken up only earlier, or nothing held that starts like
// it.  The last cannot tell a conversation the cache never held from one it held and let go of: not parked (RAM short,
// the byte budget, a failed copy), evicted from RAM without an SSD copy, an SSD write that failed, dropped from the SSD
// tier to make room.  This keeps the last kKept of those - when, why, how long, and a fingerprint of its tokens at every
// kStride (a hash of tokens [0, k*kStride)) - so the prompt can be matched against them to within a stride and the line
// can say which conversation it continues, and why that one was gone.  Host memory: 4 KiB per million tokens kept.
// Any thread may add (the SSD writer does); the serve loop asks.
#pragma once
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace strata::core {

inline constexpr int64_t kLostStride = 2048;

/// The fingerprint of ids[0..n): marks[k-1] = FNV-1a 64 over the bytes of ids[0 .. k*kLostStride), for every whole stride.
/// Each id is hashed as its low 32 bits, so a prompt's int64 ids and a held conversation's int32 ids give the same marks.
template <class Id>
inline std::vector<uint64_t> conversation_marks(const Id* ids, int64_t n) {
    std::vector<uint64_t> m;
    if (ids == nullptr || n < kLostStride) return m;
    m.reserve((size_t) (n / kLostStride));
    uint64_t h = 1469598103934665603ULL;
    for (int64_t i = 0; i < n; ++i) {
        uint32_t v = (uint32_t) ids[i];
        for (int k = 0; k < 4; ++k, v >>= 8) {
            h ^= v & 0xffu;
            h *= 1099511628211ULL;
        }
        if ((i + 1) % kLostStride == 0) m.push_back(h);
    }
    return m;
}

class LostConversations {
public:
    static constexpr size_t kKept = 64;
    struct Lost {
        std::string when;              ///< the wall time it was let go
        int64_t tokens = 0;
        std::string why;
        std::vector<uint64_t> marks;   ///< conversation_marks of its tokens
    };

    void add(std::string when, int64_t tokens, std::string why, std::vector<uint64_t> marks) {
        if (marks.empty()) return;   // shorter than a stride: nothing a prompt could be matched with
        std::lock_guard<std::mutex> lk(mu_);
        q_.push_back(Lost{std::move(when), tokens, std::move(why), std::move(marks)});
        while (q_.size() > kKept) q_.pop_front();
    }
    void add(std::string when, const int32_t* ids, int64_t n, std::string why) {
        add(std::move(when), n, std::move(why), conversation_marks(ids, n));
    }

    /// The one sharing the longest start with the prompt whose marks are `pm` (the latest among equals), when that start
    /// is longer than `beyond` tokens: true, with it in `out` and the start (a multiple of kLostStride) in `common`.
    bool longest(const std::vector<uint64_t>& pm, int64_t beyond, Lost& out, int64_t& common) const {
        std::lock_guard<std::mutex> lk(mu_);
        const Lost* best = nullptr;
        int64_t best_n = 0;
        for (auto it = q_.rbegin(); it != q_.rend(); ++it) {
            size_t k = 0;
            while (k < pm.size() && k < it->marks.size() && pm[k] == it->marks[k]) ++k;
            const int64_t c = (int64_t) k * kLostStride;
            if (c > best_n) {
                best_n = c;
                best = &*it;
            }
        }
        if (best == nullptr || best_n <= beyond) return false;
        out = *best;
        common = best_n;
        return true;
    }

private:
    mutable std::mutex mu_;
    std::deque<Lost> q_;
};

}  // namespace strata::core
