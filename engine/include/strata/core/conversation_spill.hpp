#pragma once
// include/strata/core/conversation_spill.hpp - the SSD tier of the conversation cache (phase P2 of the admission design,
// RESULTS-ENG-1116.md): where a parked conversation is written when RAM refuses it, and how much may go there.
//
// Ownership: every engine process writes into a folder of its own, `<root>/<pid>-<16 hex nonce>`, and holds a lock on
// `<that folder>/.lock` for its whole life (POSIX flock on an open file; Windows: the file opened with no sharing).  At start a
// process removes the folders under `<root>` whose lock nobody holds - and nothing else: only folders named exactly that way,
// never a link, never a file of the root, never another process's live folder.  Two engines on one data folder therefore
// never delete or overwrite each other's files (#6034 wiped every .conv file of a shared folder at start), and a crashed
// engine's files go at the next start.  The files themselves are session files (conversation_file.hpp: a temporary name,
// then a rename; bounded reads), so an entry exists only once it is complete.
//
// Budget: min(32 GiB, 25% of the free space), never below the free-space floor; a write reserves its estimate first and
// the reservation counts until the write ends (temporary files included).

#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/conversation_lost.hpp"

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstring>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <system_error>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <process.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/resource.h>
#include <sys/syscall.h>
#endif
#endif

namespace strata::core {

/// The SSD tier's size: min(32 GiB, 25% of `free_bytes`), and never more than what keeps `floor_bytes` free.
inline uint64_t spill_default_budget(uint64_t free_bytes, uint64_t floor_bytes) {
    if (free_bytes <= floor_bytes) return 0;
    uint64_t b = free_bytes / 4;
    if (b > (uint64_t(32) << 30)) b = uint64_t(32) << 30;
    if (b > free_bytes - floor_bytes) b = free_bytes - floor_bytes;
    return b;
}

/// What the tier holds and has promised: `used` (written entries) + `reserved` (writes in flight) never pass `cap`.
struct SpillBudget {
    uint64_t cap = 0, used = 0, reserved = 0;
    bool reserve(uint64_t n) {
        if (n > cap || used + reserved > cap - n) return false;
        reserved += n;
        return true;
    }
    /// A write ended: its reservation goes; `written` bytes stay (0 when it failed).  A file larger than its reservation is
    /// the caller's to remove when used would pass the cap (fits_after).
    void finish(uint64_t reserved_n, uint64_t written) {
        reserved -= reserved_n < reserved ? reserved_n : reserved;
        used += written;
    }
    bool over() const { return used + reserved > cap; }
    void drop(uint64_t n) { used -= n < used ? n : used; }
};

namespace spill_detail {
inline bool is_namespace_name(const std::string& n) {
    const size_t dash = n.find('-');
    if (dash == std::string::npos || dash == 0 || n.size() != dash + 17) return false;
    for (size_t i = 0; i < dash; ++i) if (n[i] < '0' || n[i] > '9') return false;
    for (size_t i = dash + 1; i < n.size(); ++i)
        if (!((n[i] >= '0' && n[i] <= '9') || (n[i] >= 'a' && n[i] <= 'f'))) return false;
    return true;
}
/// `fp-<16 hex>`: the stable folder of one model fingerprint (--conversation-spill-persist)
inline std::string persist_name(uint64_t fingerprint) {
    char b[32];
    std::snprintf(b, sizeof b, "fp-%016llx", (unsigned long long) fingerprint);
    return b;
}
inline bool is_persist_name(const std::string& n) {
    if (n.size() != 19 || n.compare(0, 3, "fp-") != 0) return false;
    for (size_t i = 3; i < n.size(); ++i)
        if (!((n[i] >= '0' && n[i] <= '9') || (n[i] >= 'a' && n[i] <= 'f'))) return false;
    return true;
}
#if defined(_WIN32)
using LockHandle = HANDLE;
inline LockHandle no_lock() { return INVALID_HANDLE_VALUE; }
inline LockHandle try_lock(const std::filesystem::path& p) {
    return CreateFileW(p.wstring().c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
}
inline void unlock(LockHandle h) { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }
inline unsigned long own_pid() { return (unsigned long) _getpid(); }
#else
using LockHandle = int;
inline LockHandle no_lock() { return -1; }
inline LockHandle try_lock(const std::filesystem::path& p) {
    const int fd = ::open(p.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return -1;
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) { ::close(fd); return -1; }
    return fd;
}
inline void unlock(LockHandle fd) { if (fd >= 0) ::close(fd); }
inline unsigned long own_pid() { return (unsigned long) ::getpid(); }
#endif
/// The calling thread gives way (the SSD tier's background writer, P2 step 2c): on Linux nice +10 and the lowest best-effort I/O
/// level (not the idle class, which a steady stream of expert reads could starve - and a starved writer would hold the serve loop
/// at its next push); on Windows a below-normal thread priority; elsewhere nothing.  Best effort: a refusal changes nothing.
inline void lower_thread_priority() {
#if defined(_WIN32)
    (void) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#elif defined(__linux__)
    const long tid = ::syscall(SYS_gettid);
    (void) ::setpriority(PRIO_PROCESS, (id_t) tid, 10);
    constexpr int kWhoProcess = 1, kClassBestEffort = 2, kLowest = 7, kClassShift = 13;
    (void) ::syscall(SYS_ioprio_set, kWhoProcess, (int) tid, (kClassBestEffort << kClassShift) | kLowest);
#endif
}
}  // namespace spill_detail

/// Whether a conversation is worth writing to the SSD tier: reading it back (and writing it first) must cost less than reading its
/// prompt again.  A parked image has a fixed-size running state (about 236 MB on Qwen3.8-Flash-Next) whatever its length, so a short
/// conversation is cheaper to re-read than to round-trip through the disk, and a long one is not (l620, RTX PRO 5000: a 51-token
/// conversation re-read in about 220 ms against 120 ms written + 220 ms read back; an 8K one 1.6 s against about 0.5 s).  The speeds
/// are this engine's own, measured as it runs (moving averages; defaults until the first measurement: 2 tokens per ms - a mid-range
/// card's prompt speed - and 1 GB/s each way).  The prompt speed is learned only from passes of at least kMinTokens fresh tokens, so
/// a request's fixed costs do not make re-reading look slow.
struct SpillCost {
    static constexpr int64_t kMinTokens = 512;
    static constexpr double kAlpha = 0.3, kMargin = 1.25;
    double reread_tokens_per_ms = 2.0;
    double write_bytes_per_ms = 1.0e6, read_bytes_per_ms = 1.0e6;
    static void blend(double& avg, double sample) {
        if (sample > 0.0 && sample < 1e300) avg = avg * (1.0 - kAlpha) + sample * kAlpha;
    }
    void saw_prompt(int64_t tokens, double ms) { if (tokens >= kMinTokens && ms > 0.0) blend(reread_tokens_per_ms, (double) tokens / ms); }
    void saw_write(uint64_t bytes, double ms) { if (bytes > 0 && ms > 0.0) blend(write_bytes_per_ms, (double) bytes / ms); }
    void saw_read(uint64_t bytes, double ms) { if (bytes > 0 && ms > 0.0) blend(read_bytes_per_ms, (double) bytes / ms); }
    double reread_ms(int64_t tokens) const { return tokens > 0 ? (double) tokens / reread_tokens_per_ms : 0.0; }
    double round_trip_ms(uint64_t bytes) const { return (double) bytes / write_bytes_per_ms + (double) bytes / read_bytes_per_ms; }
    bool worth(int64_t tokens, uint64_t bytes) const { return reread_ms(tokens) > kMargin * round_trip_ms(bytes); }
};

/// This process's spill folder.  open() makes `<root>`, cleans the dead folders and takes its own; the destructor gives the
/// lock back and removes its own folder (an orderly end; after a crash the next start's clean_dead does it).
class SpillNamespace {
public:
    SpillNamespace() = default;
    SpillNamespace(const SpillNamespace&) = delete;
    SpillNamespace& operator=(const SpillNamespace&) = delete;
    ~SpillNamespace() { close(); }

    /// `persist_fp`: the model fingerprint whose stable folder `<root>/fp-<hex>` is taken instead of a per-process one (it and its
    /// files outlive the process).  The folders of other fingerprints nobody holds are removed; when the stable folder is held by a
    /// live engine, this one falls back to its own per-process folder (persistent() false).
    bool open(const std::filesystem::path& root, std::string& error, size_t* cleaned = nullptr,
              const uint64_t* persist_fp = nullptr) {
        close();
        std::error_code ec;
        std::filesystem::create_directories(root, ec);
        if (ec || !std::filesystem::is_directory(root, ec) || std::filesystem::is_symlink(root, ec)) {
            error = "spill folder " + root.string() + " cannot be used" + (ec ? ": " + ec.message() : std::string());
            return false;
        }
        const std::string keep = persist_fp ? spill_detail::persist_name(*persist_fp) : std::string();
        const size_t n = clean_dead(root, persist_fp != nullptr, keep);
        if (cleaned) *cleaned = n;
        if (persist_fp) {
            const std::filesystem::path pdir = root / keep;
            std::error_code e3;
            if (!std::filesystem::is_symlink(pdir, e3) && (std::filesystem::is_directory(pdir, e3) || std::filesystem::create_directory(pdir, e3))) {
                const spill_detail::LockHandle h = spill_detail::try_lock(pdir / ".lock");
                if (h != spill_detail::no_lock()) {
                    lock_ = h;
                    root_ = root;
                    dir_ = pdir;
                    persistent_ = true;
                    return true;
                }
            }
        }
        std::random_device rd;
        char name[64];
        std::snprintf(name, sizeof name, "%lu-%08x%08x", spill_detail::own_pid(), (unsigned) rd(), (unsigned) rd());
        const std::filesystem::path dir = root / name;
        if (!std::filesystem::create_directory(dir, ec) || ec) {
            error = "spill folder " + dir.string() + " cannot be made" + (ec ? ": " + ec.message() : std::string());
            return false;
        }
        lock_ = spill_detail::try_lock(dir / ".lock");
        if (lock_ == spill_detail::no_lock()) {
            std::filesystem::remove_all(dir, ec);
            error = "spill folder " + dir.string() + ": its lock cannot be taken";
            return false;
        }
        root_ = root;
        dir_ = dir;
        return true;
    }
    void close() {
        if (dir_.empty()) return;
        spill_detail::unlock(lock_);
        lock_ = spill_detail::no_lock();
        if (!persistent_) {
            std::error_code ec;
            std::filesystem::remove_all(dir_, ec);
        }
        persistent_ = false;
        dir_.clear();
    }
    bool persistent() const { return persistent_; }
    bool is_open() const { return !dir_.empty(); }
    const std::filesystem::path& dir() const { return dir_; }
    /// the file of parked conversation `serial` (a session file; written to a temporary name first by session_file_write)
    std::filesystem::path file_for(uint64_t serial) const {
        return dir_ / ("conv-" + std::to_string(serial) + ".session");
    }

    /// Removes the folders under `root` that are named like a namespace, are real folders (not links) and whose lock can be
    /// taken - no process holds them.  Returns how many went.  Everything else under `root` is left alone.
    /// With `persist`, the unheld `fp-<hex>` folders other than `keep` go too (another model's spilled conversations).
    static size_t clean_dead(const std::filesystem::path& root, bool persist = false, const std::string& keep = {}) {
        size_t n = 0;
        std::error_code ec;
        for (std::filesystem::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
            const std::filesystem::path p = it->path();
            std::error_code e2;
            if (it->is_symlink(e2) || !it->is_directory(e2) || !(spill_detail::is_namespace_name(p.filename().string()) ||
                (persist && spill_detail::is_persist_name(p.filename().string()) && p.filename().string() != keep))) continue;
            const spill_detail::LockHandle h = spill_detail::try_lock(p / ".lock");
            if (h == spill_detail::no_lock()) continue;   // a live engine holds it (or it cannot be checked): kept
            spill_detail::unlock(h);
            std::filesystem::remove_all(p, e2);
            if (!e2) ++n;
        }
        return n;
    }

private:
    std::filesystem::path root_, dir_;
    spill_detail::LockHandle lock_ = spill_detail::no_lock();
    bool persistent_ = false;
};

/// The K/V layers a write to the SSD tier takes its bytes from: a parked image's buffers (spill_kv_view(image)), or a session's K/V
/// read where it lives (spill_kv_view(sources): a conversation too big for the RAM tier goes straight to the disk).
struct SpillKvLayer {
    int format = 0;
    int64_t cells = 0, heads = 0, head_dim = 0, page_size = 0, pooled_rows = 0, idx_dim = 0;
    std::array<uint64_t, 5> sizes{};   ///< k, v, k_scale, v_scale, pooled
};
using SpillVisitFn = std::function<bool(const uint8_t* p, size_t n)>;
struct SpillKvView {
    std::vector<SpillKvLayer> layers;
    /// f(p, n) over bytes [offset, offset + n) of (layer, part), in order; false on a read failure or when f refuses
    std::function<bool(size_t layer, size_t part, uint64_t offset, uint64_t n, const SpillVisitFn& f)> visit;
    /// copies bytes [offset, offset + n) of (layer, part) into dst
    KvSegmentRead read;
};
namespace spill_detail {
inline ConversationBuffer& kv_part(ConversationKv& k, size_t p) {
    return p == 0 ? k.k : p == 1 ? k.v : p == 2 ? k.k_scale : p == 3 ? k.v_scale : k.pooled;
}
inline const ConversationBuffer& kv_part(const ConversationKv& k, size_t p) {
    return p == 0 ? k.k : p == 1 ? k.v : p == 2 ? k.k_scale : p == 3 ? k.v_scale : k.pooled;
}
}  // namespace spill_detail
/// The view of a parked image's K/V (the image must outlive the view)
inline SpillKvView spill_kv_view(const SavedConversation& image) {
    SpillKvView v;
    for (const auto& k : image.kv)
        v.layers.push_back({k.format, k.cells, k.heads, k.head_dim, k.page_size, k.pooled_rows, k.idx_dim,
                            {k.k.size(), k.v.size(), k.k_scale.size(), k.v_scale.size(), k.pooled.size()}});
    const SavedConversation* s = &image;
    v.visit = [s](size_t l, size_t p, uint64_t offset, uint64_t n, const SpillVisitFn& f) {
        return spill_detail::kv_part(s->kv[l], p).visit((size_t) offset, (size_t) n,
                                                       [&f](const uint8_t* q, size_t c, size_t) { return f(q, c); });
    };
    v.read = [s](size_t l, size_t p, uint64_t offset, void* dst, size_t n) {
        return spill_detail::kv_part(s->kv[l], p).read(dst, (size_t) offset, n);
    };
    return v;
}
/// The view of a session's K/V read where it lives (the sources must outlive the view).  Each 16 MiB read beats the progress
/// watchdog: a straight-to-disk park runs on the serve loop.
inline SpillKvView spill_kv_view(const std::vector<SessionKvSource>& sources) {
    SpillKvView v;
    for (const auto& k : sources)
        v.layers.push_back({k.format, k.cells, k.heads, k.head_dim, k.page_size, k.pooled_rows, k.idx_dim,
                            {k.sizes[0], k.sizes[1], k.sizes[2], k.sizes[3], k.sizes[4]}});
    const std::vector<SessionKvSource>* src = &sources;
    auto bounce = std::make_shared<std::vector<uint8_t>>();
    v.visit = [src, bounce](size_t l, size_t p, uint64_t offset, uint64_t n, const SpillVisitFn& f) {
        const SessionKvSource& k = (*src)[l];
        if (!k.read) return false;
        if (bounce->empty()) bounce->resize(size_t(16) << 20);
        for (uint64_t at = 0; at < n;) {
            const size_t c = (size_t) std::min<uint64_t>(bounce->size(), n - at);
            if (!k.read(p, (size_t) (offset + at), bounce->data(), c) || !f(bounce->data(), c)) return false;
            progress_beat();
            at += c;
        }
        return true;
    };
    v.read = [src](size_t l, size_t p, uint64_t offset, void* dst, size_t n) {
        const SessionKvSource& k = (*src)[l];
        const bool ok = k.read && k.read(p, (size_t) offset, dst, n);
        progress_beat();
        return ok;
    };
    return v;
}

/// How the SSD tier cuts a conversation's K/V into blocks: every K/V layer's parts are cell-major (the first N cells' bytes are
/// the first N x bytes-per-cell bytes; the indexer's rows likewise, one per idx_block cells), so block i of a part is its bytes
/// [i x unit, (i + 1) x unit), unit = the bytes of block_cells cells.  A block is whole pages and whole indexer rows.  The
/// signature names the layout: blocks of two conversations compare only under the same one.
struct SpillKvShape {
    uint64_t block_cells = 0, blocks = 0, signature = 0;
    std::vector<std::array<uint64_t, 5>> sizes, units;   ///< per layer and part: its bytes, the bytes of one block of it
    /// bytes of (layer, part) in block i
    uint64_t len(size_t l, size_t p, uint64_t i) const {
        const uint64_t u = units[l][p], s = sizes[l][p];
        if (u == 0 || i >= (s + u - 1) / u) return 0;
        return std::min(u, s - i * u);
    }
    /// the K/V bytes from block `b` on
    uint64_t bytes_from(uint64_t b) const {
        uint64_t n = 0;
        for (size_t l = 0; l < sizes.size(); ++l)
            for (size_t p = 0; p < 5; ++p) {
                const uint64_t s = sizes[l][p], u = units[l][p];
                const uint64_t from = u == 0 ? s : (b >= (s + u - 1) / u ? s : b * u);
                n += s - from;
            }
        return n;
    }
    uint64_t kv_bytes() const { return bytes_from(0); }
};
/// The fewest cells a block holds (Qwen4 35B-A3B: about 27 MB of K/V at 13.2 KB a token): a copy that goes on rewrites at most
/// the block it ends in.
constexpr uint64_t kSpillBlockCells = 2048;
/// false (with `why`) when the layers cannot be cut into blocks: a part that is not a whole number of cells or indexer rows,
/// no page size, an unknown indexer block.  No layers: blocks 0 (a conversation without K/V).
inline bool spill_kv_shape(const std::vector<SpillKvLayer>& layers, int64_t idx_block, SpillKvShape& s, std::string& why) {
    s = {};
    auto gcd = [](uint64_t a, uint64_t b) { while (b) { const uint64_t t = a % b; a = b; b = t; } return a; };
    constexpr uint64_t kMaxGrain = uint64_t(1) << 20;
    uint64_t grain = 1;
    auto take = [&](uint64_t v) {
        grain = grain / gcd(grain, v) * v;
        return grain <= kMaxGrain;
    };
    bool pooled = false;
    for (const auto& k : layers) {
        if (k.page_size <= 0 || (uint64_t) k.page_size > kMaxGrain || !take((uint64_t) k.page_size)) { why = "no usable page size"; return false; }
        pooled = pooled || k.sizes[4] != 0;
    }
    if (pooled && (idx_block <= 0 || (uint64_t) idx_block > kMaxGrain || !take((uint64_t) idx_block))) {
        why = "the indexer's block is not known";
        return false;
    }
    const uint64_t B = layers.empty() ? 0 : (kSpillBlockCells + grain - 1) / grain * grain;
    s.block_cells = B;
    SessionHasher sig(0x6b76626c6f636b31ull);   // "kvblock1"
    auto mix = [&sig](uint64_t v) { sig.update(&v, 8); };
    mix(B); mix(pooled ? (uint64_t) idx_block : 0); mix(layers.size());
    for (const auto& k : layers) {
        std::array<uint64_t, 5> unit{};
        for (size_t p = 0; p < 4; ++p) {
            const uint64_t size = k.sizes[p];
            if (!size) continue;
            if (k.cells <= 0 || size % (uint64_t) k.cells) { why = "a K/V part is not a whole number of cells"; return false; }
            const uint64_t per = size / (uint64_t) k.cells;
            if (per > (UINT64_MAX >> 1) / B) { why = "a K/V part is too large"; return false; }
            unit[p] = per * B;
        }
        if (k.sizes[4]) {
            const uint64_t row = (uint64_t) std::max<int64_t>(k.idx_dim, 0) * sizeof(float);
            if (row == 0 || k.pooled_rows <= 0 || k.sizes[4] / row != (uint64_t) k.pooled_rows || k.sizes[4] % row) {
                why = "the indexer part is not a whole number of rows";
                return false;
            }
            unit[4] = B / (uint64_t) idx_block * row;
        }
        for (size_t p = 0; p < 5; ++p)
            if (unit[p]) s.blocks = std::max(s.blocks, (k.sizes[p] + unit[p] - 1) / unit[p]);
        mix((uint64_t) (int64_t) k.format); mix((uint64_t) k.heads); mix((uint64_t) k.head_dim); mix((uint64_t) k.page_size);
        mix((uint64_t) k.idx_dim);
        for (uint64_t u : unit) mix(u);
        s.sizes.push_back(k.sizes);
        s.units.push_back(unit);
    }
    if (s.blocks > (uint64_t(1) << 24)) { why = "too many blocks"; return false; }
    s.signature = sig.digest();
    return true;
}
constexpr uint64_t kSpillBlockSeed = 0x6b76626c6b687368ull;   // "kvblkhsh"
/// Hashes one part's bytes, fed in order from a block boundary: each block's hash goes to out[block] as the block completes.
class SpillPartHasher {
public:
    SpillPartHasher(uint64_t unit, uint64_t size, uint64_t first_block, uint64_t* out)
        : unit_(unit), size_(size), at_(first_block * unit), h_(kSpillBlockSeed), out_(out) {}
    /// false: bytes past the part's end
    bool feed(const uint8_t* p, size_t n) {
        while (n) {
            if (unit_ == 0 || at_ >= size_) return false;
            const uint64_t end = std::min(size_, (at_ / unit_ + 1) * unit_);
            const size_t c = (size_t) std::min<uint64_t>(n, end - at_);
            h_.update(p, c);
            at_ += c; p += c; n -= c;
            if (at_ == end) { out_[(at_ - 1) / unit_] = h_.digest(); h_ = SessionHasher(kSpillBlockSeed); }
        }
        return true;
    }
    uint64_t at() const { return at_; }
private:
    uint64_t unit_, size_, at_;
    SessionHasher h_;
    uint64_t* out_;
};
/// Block i's hash: over every layer and part, the length of its bytes in the block and their hash.  `part[l * 5 + p][i]`.
inline std::vector<uint64_t> spill_block_hashes(const SpillKvShape& s, const std::vector<std::vector<uint64_t>>& part) {
    std::vector<uint64_t> out((size_t) s.blocks), b;
    for (uint64_t i = 0; i < s.blocks; ++i) {
        b.assign(1, i);
        for (size_t l = 0; l < s.sizes.size(); ++l)
            for (size_t p = 0; p < 5; ++p) {
                const uint64_t n = s.len(l, p, i);
                b.push_back(n);
                b.push_back(n ? part[l * 5 + p][(size_t) i] : 0);
            }
        out[(size_t) i] = session_hash64(b.data(), b.size() * 8, kSpillBlockSeed ^ 1);
    }
    return out;
}
/// Every block's hash of `v` (read once, in order)
inline bool spill_hash_view(const SpillKvView& v, const SpillKvShape& s, std::vector<uint64_t>& out, std::string& why) {
    std::vector<std::vector<uint64_t>> part(s.sizes.size() * 5, std::vector<uint64_t>((size_t) s.blocks, 0));
    for (size_t l = 0; l < s.sizes.size(); ++l)
        for (size_t p = 0; p < 5; ++p) {
            const uint64_t size = s.sizes[l][p];
            if (!size) continue;
            SpillPartHasher h(s.units[l][p], size, 0, part[l * 5 + p].data());
            if (!v.visit(l, p, 0, size, [&h](const uint8_t* q, size_t n) { return h.feed(q, n); }) || h.at() != size) {
                why = "the K/V could not be read to hash it";
                return false;
            }
        }
    out = spill_block_hashes(s, part);
    return true;
}

/// A checkpoint's identity in the SSD tier: two 64-bit hashes (different seeds) of its tokens, pictures and running state - the
/// bytes its file holds, but its least-recently-used stamp.  Two checkpoints with the same key are the same bytes; an entry that
/// holds one names the file of the first.
using SpillCheckpointKey = std::pair<uint64_t, uint64_t>;
inline SpillCheckpointKey spill_checkpoint_key(const ConversationCheckpoint& c) {
    SessionHasher a(0x636b70746b657931ull), b(0x636b70746b657932ull);   // "ckptkey1", "ckptkey2"
    auto put = [&](const void* p, size_t n) {
        const uint64_t len = n;
        a.update(&len, 8); b.update(&len, 8);
        a.update(p, n); b.update(p, n);
    };
    put(c.ids.data(), c.ids.size() * sizeof(int32_t));
    for (const auto& k : c.imgs) { put(&k.start, 8); put(&k.hash, 8); }
    const uint64_t n_imgs = c.imgs.size();
    put(&n_imgs, 8);
    put(c.gdn.data(), c.gdn.size()); put(c.ple.data(), c.ple.size()); put(c.tails.data(), c.tails.size());
    put(c.dead.data(), c.dead.size()); put(c.block_pos.data(), c.block_pos.size());
    return {a.digest(), b.digest()};
}

/// The SSD tier's entries: parked conversations written into this process's namespace (or the stable folder of the model), oldest
/// first.  An entry is a head file - a session file with the running state, the checkpoints and every K/V layer's header, its K/V
/// parts empty - and its K/V in blocks (SpillKvShape) held by K/V segment files (conversation_file.hpp), each segment the blocks one
/// write added.  A conversation that goes on and leaves RAM again writes only the blocks that changed: its K/V starts with the
/// blocks of an earlier copy, found by their hashes (byte-identical blocks, whatever produced them), and the new entry names that
/// copy's segments for them.  Its checkpoints likewise: each is a checkpoint file of its own (session_checkpoint_write), found by its
/// key (spill_checkpoint_key), and a new entry names the files of the ones the tier holds (a conversation keeps its earlier
/// checkpoints as it goes on: measured 2026-12-20, 6 checkpoints of 63 MiB in a 443 MiB head, 5 of them in the copy before).
/// A segment or a checkpoint file lives while an entry names it (counted references): an entry dropped, what it shares stays for
/// the copies that share it.  Before 2026-12-20 every write was the whole conversation: since 12-16 the engine had written 13.4
/// times the tokens it had read or generated, about 1.3 TB a day at heavy use.  An image whose K/V cannot be cut into blocks, and
/// the entries a previous engine left (whole session files, `legacy`), are written and read whole.
/// What stays in RAM per entry is only what matching and reading need: the token ids and picture keys of its live state and of
/// each checkpoint, its blocks' hashes and where they are.  put() drops entries when the budget needs the room and never leaves a
/// partial file behind; take() reads an entry back under the caller's read limits, every block checked against its hash.
/// Thread-safe (P2 step 2c: a background writer puts while the serve loop matches and takes): the entries, the segments and the
/// budget are under one lock, files are written and read outside it (the segments a write or a read uses are referenced for its
/// length), and an entry is reached by its serial.  An entry is listed only once its files are complete.
class ConversationSpill {
public:
    /// blocks [first, first + count) of an entry's K/V, read from segment `seg`
    struct KvPiece { uint64_t seg = 0, first = 0, count = 0; };
    /// one of an entry's checkpoints: the checkpoint file `file` (ck-<file>.state), its key, and its own last-use stamp
    struct CkptRef { uint64_t file = 0; SpillCheckpointKey key{}; uint64_t used = 0; };
    struct Entry {
        uint64_t serial = 0;
        std::filesystem::path file;                      // its head file (legacy: the whole conversation's session file)
        uint64_t bytes = 0;                              // what writing it took: its head and the K/V blocks it added
        uint64_t read_bytes = 0;                         // what reading it back reads: its head and all its K/V
        uint64_t head_bytes = 0;                         // its head file (legacy: the whole file)
        bool legacy = false;                             // one session file holds everything
        bool cvec = false;
#ifdef STRATA_WITH_LOOP
        uint64_t loop_key = 0;
#endif
        uint64_t used = 0;                               // last use (written, matched-and-read): the least recently used goes first
        ConversationCheckpoint live;                     // ids and images only
        std::vector<ConversationCheckpoint> checkpoints;   // ids and images only
        SpillKvShape kv;                                 // (not legacy) its K/V's layout and size,
        std::vector<uint64_t> block_hash;                // every block's hash,
        std::vector<KvPiece> pieces;                     // and where the blocks are, in order from block 0
        std::vector<CkptRef> ckpts;                      // (not legacy, SPM4) its checkpoints' files, in order; empty: in the head
    };
    /// What a put wrote (for the log): bytes, the K/V blocks it has, how many an earlier copy already held (and whose)
    struct PutInfo {
        uint64_t written = 0, blocks = 0, reused = 0, block_cells = 0, base = 0;
        uint64_t checkpoints = 0, checkpoints_held = 0;   ///< its checkpoints, and how many of them the tier already held
        bool whole = false;   ///< written as one session file (a K/V that cannot be cut into blocks)
    };

    /// `persist`: the tier lives in the stable folder of persist->model and keeps its entries across restarts: those whose identity
    /// is `*persist` (model and config) and whose files are whole are adopted (`*adopted` counts them, oldest use first), any other
    /// file of that folder is deleted.  The folders of other fingerprints go.  Reads leave the entries in place; a per-process
    /// folder (persist null, or the stable one held by another engine) behaves as before.
    bool open(const std::filesystem::path& root, uint64_t cap, std::string& error, size_t* cleaned = nullptr,
              const SessionFileIdentity* persist = nullptr, size_t* adopted = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        entries_.clear();
        segs_.clear();
        ckpts_.clear();
        ckpt_by_key_.clear();
        budget_ = SpillBudget{cap, 0, 0};
        tick_ = 0;
        next_serial_ = 1;
        next_seg_ = 1;
        next_ckpt_ = 1;
        if (adopted) *adopted = 0;
        const bool ok = ns_.open(root, error, cleaned, persist ? &persist->model : nullptr);
        if (ok && ns_.persistent()) {
            const size_t n = adopt_locked(*persist);
            if (adopted) *adopted = n;
        }
        return ok;
    }
    /// --turn-token (the token every turn of a prompt starts with), for the order entries go in when room is needed (victim_locked).
    /// Not set (< 0): only the least recently used order.  Set it before open(), which may already drop entries.
    void set_turn_token(int64_t t) { std::lock_guard<std::mutex> lk(mu_); turn_token_ = t; }
    /// The indexer's block (cells per pooled row), for cutting the K/V into blocks.  Not set: a K/V with indexer rows is written whole.
    void set_idx_block(int64_t b) { std::lock_guard<std::mutex> lk(mu_); idx_block_ = b; }
    bool persistent() const { std::lock_guard<std::mutex> lk(mu_); return ns_.persistent(); }
    bool enabled() const { std::lock_guard<std::mutex> lk(mu_); return enabled_locked(); }
    size_t size() const { std::lock_guard<std::mutex> lk(mu_); return entries_.size(); }
    uint64_t bytes() const { std::lock_guard<std::mutex> lk(mu_); return budget_.used; }
    size_t segments() const { std::lock_guard<std::mutex> lk(mu_); return segs_.size(); }
    size_t checkpoint_files() const { std::lock_guard<std::mutex> lk(mu_); return ckpts_.size(); }
    SpillBudget budget() const { std::lock_guard<std::mutex> lk(mu_); return budget_; }
    Entry entry(size_t i) const { std::lock_guard<std::mutex> lk(mu_); return entries_.at(i); }
    /// the entry `serial` (a copy), if it is still listed
    std::optional<Entry> find(uint64_t serial) const {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t i = index_locked(serial);
        return i == SIZE_MAX ? std::nullopt : std::optional<Entry>(entries_[i]);
    }
    std::filesystem::path dir() const { std::lock_guard<std::mutex> lk(mu_); return ns_.dir(); }

    /// Writes `image` as an entry (its serial in `*serial_out`, what was written in `*info`).  False (with `error`) when the tier is
    /// off, the image is larger than the whole tier, or a write failed; nothing of this call is then left on the disk.  The files
    /// are written outside the lock, under a budget reserved for them.
    bool put(const SavedConversation& image, const SessionFileIdentity& id, std::string& error, uint64_t* serial_out = nullptr,
             PutInfo* info = nullptr) {
        return put_impl(image, spill_kv_view(image), nullptr, id, error, serial_out, info);
    }
    /// The same for a conversation whose K/V is read where it lives (`meta`: everything but the K/V, meta.kv empty; `sources`: the
    /// K/V layers, conversation_snapshot_sources) - one too big for the RAM tier.  The session must not run until this returns.
    bool put_sources(const SavedConversation& meta, const std::vector<SessionKvSource>& sources, const SessionFileIdentity& id,
                     std::string& error, uint64_t* serial_out = nullptr, PutInfo* info = nullptr) {
        if (!meta.kv.empty()) { error = "the K/V is given both in the image and as sources"; return false; }
        return put_impl(meta, spill_kv_view(sources), &sources, id, error, serial_out, info);
    }

    /// The entry and the prefix it gives `prompt`, by the RAM cache's rule (ConversationCache::best): its live state or a
    /// checkpoint, same pictures, same steering; ties prefer the newest.  Reach it by `serial` (find / take_serial).
    template <class Token>
#ifdef STRATA_WITH_LOOP
    ConversationCache::Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images,
                                  bool cvec, uint64_t loop_key = 0) const {
#else
    ConversationCache::Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec) const {
#endif
        std::lock_guard<std::mutex> lk(mu_);
        ConversationCache::Match m;
        for (size_t i = entries_.size(); i-- > 0;) {
            const Entry& e = entries_[i];
#ifdef STRATA_WITH_LOOP
            if (e.cvec != cvec || e.loop_key != loop_key) continue;
#else
            if (e.cvec != cvec) continue;
#endif
            auto consider = [&](const ConversationCheckpoint& c, bool live) {
                const int64_t n = conversation_prefix(c, prompt, images);
                if (n > m.tokens) m = {i, n, live, e.serial};
            };
            consider(e.live, true);
            for (const auto& c : e.checkpoints) consider(c, false);
        }
        return m;
    }

    /// For the log: the entry nearest to `prompt` (see ConversationNearest); ties keep the first found.
    template <class Token>
    ConversationNearest nearest(const std::vector<Token>& prompt) const {
        std::lock_guard<std::mutex> lk(mu_);
        ConversationNearest m;
        for (const Entry& e : entries_) {
            const auto& h = e.live.ids;
            const int64_t k = conversation_common_start(h, prompt);
            if (k > m.common) m = {k, h.size(), e.serial, (size_t) k < h.size() ? (int64_t) h[(size_t) k] : -1};
        }
        return m;
    }

    /// For the log: an entry `put` removed - to make room (an older copy of a conversation that went on, else the least
    /// recently used) or because the image just written serves it in full (superseded).  take_dropped() hands the ones since
    /// the last call over; at most kDroppedKept are kept for a caller that never asks.  `bytes`: what dropping it freed (the
    /// blocks it shares with other entries stay).
    struct Dropped {
        enum class Why { older_copy, least_recently_used, superseded };
        Why why = Why::least_recently_used;
        uint64_t serial = 0;
        size_t tokens = 0;
        uint64_t bytes = 0;
        std::vector<uint64_t> marks;   ///< least_recently_used: the fingerprint of its tokens (conversation_lost.hpp), for the log
    };
    static constexpr size_t kDroppedKept = 64;
    std::vector<Dropped> take_dropped() {
        std::lock_guard<std::mutex> lk(mu_);
        return std::exchange(dropped_, {});
    }
    static const char* dropped_why(Dropped::Why w) {
        return w == Dropped::Why::older_copy ? "an older copy of a conversation that went on"
             : w == Dropped::Why::superseded ? "the conversation just written holds all of it" : "the least recently used";
    }

    /// Reads entry `serial` back into `out` (bounded by `limits`, the identity checked, every K/V block against its hash).  A
    /// persistent tier keeps the entry; otherwise it leaves the tier either way.  False: `out` is unchanged; an entry that does
    /// not read back is dropped (not tried again), one the RAM preflight refused stays.  The files are read outside the lock.
    bool take_serial(uint64_t serial, const SessionFileIdentity& id, const SessionReadLimits& limits, SavedConversation& out,
                     std::string& error) {
        Entry e;
        bool keep = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i == SIZE_MAX) { error = "no such SSD entry"; return false; }
            e = entries_[i];
            for (const KvPiece& p : e.pieces) ++segs_.at(p.seg).refs;   // (held while it is read)
            for (const CkptRef& c : e.ckpts) ++ckpts_.at(c.file).refs;
            keep = ns_.persistent();
            if (keep) {   // kept: a restart finds it again; the next spill that extends it names its blocks
                entries_[i].used = ++tick_;
                std::error_code ec;
                std::filesystem::last_write_time(meta_path(e.file), std::filesystem::file_time_type::clock::now(), ec);
            } else {
                std::error_code ec;
                std::filesystem::remove(meta_path(e.file), ec);
                budget_.drop(e.head_bytes);
                for (const KvPiece& p : e.pieces) unref_locked(p.seg);   // (the reference above keeps them for the read)
                for (const CkptRef& c : e.ckpts) unref_ckpt_locked(c.file);
                entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            }
        }
        SavedConversation image;
        bool ok = false;
        try {
            ok = e.legacy ? read_whole(e, id, limits, image, error) : read_blocks(e, id, limits, image, error);
        } catch (const std::bad_alloc&) {
            error = "not enough RAM to read it";
            limits.admit_refused = true;   // (RAM, not the files: kept)
            ok = false;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const KvPiece& p : e.pieces) unref_locked(p.seg);
            for (const CkptRef& c : e.ckpts) unref_ckpt_locked(c.file);
        }
        if (!keep) {
            std::error_code ec;
            std::filesystem::remove(e.file, ec);
        } else if (!ok && !limits.admit_refused) {
            drop_serial(serial);   // (an entry that does not read back is not tried again; one refused for RAM stays)
        }
        if (ok) out = std::move(image);
        return ok;
    }
    bool take(size_t i, const SessionFileIdentity& id, const SessionReadLimits& limits, SavedConversation& out, std::string& error) {
        uint64_t serial = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (i >= entries_.size()) { error = "no such SSD entry"; return false; }
            serial = entries_[i].serial;
        }
        return take_serial(serial, id, limits, out, error);
    }

    void drop(size_t i) { std::lock_guard<std::mutex> lk(mu_); drop_locked(i); }
    /// Drops entry `serial` and its files (the blocks other entries share stay); false when it was not listed.
    bool drop_serial(uint64_t serial) {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t i = index_locked(serial);
        if (i == SIZE_MAX) return false;
        drop_locked(i);
        return true;
    }
    /// Deletes the entries whose live tokens are a prefix of `ids` (same steering and pictures) - a longer snapshot of the same
    /// conversation serves every resume they could.  Returns the token counts of the deleted entries.  (The engine no longer calls
    /// it when it parks in RAM: the entry stays until the longer snapshot is on the SSD, whose write names its blocks.)
#ifdef STRATA_WITH_LOOP
    std::vector<size_t> drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs,
                                        bool cvec, uint64_t loop_key = 0) {
#else
    std::vector<size_t> drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, bool cvec) {
#endif
        SavedConversation image_live;   // (tokens and pictures only)
        image_live.live.ids = ids;
        image_live.live.imgs = imgs;
        image_live.cvec = cvec;
#ifdef STRATA_WITH_LOOP
        image_live.loop_key = loop_key;
#endif
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<size_t> out;
        for (size_t i = entries_.size(); i-- > 0;)
            if (superseded_by(entries_[i], image_live)) { out.push_back(entries_[i].live.ids.size()); drop_locked(i); }
        return out;
    }
    /// Drops every entry and keeps the tier open (#879: after non-finite logits no parked conversation is kept).  Returns how many.
    size_t clear() {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t n = entries_.size();
        while (!entries_.empty()) drop_locked(entries_.size() - 1);
        return n;
    }
    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!ns_.persistent()) while (!entries_.empty()) drop_locked(entries_.size() - 1);   // (a stable folder keeps its entries)
        entries_.clear();
        segs_.clear();
        ckpts_.clear();
        ckpt_by_key_.clear();
        ns_.close();
    }

private:
    struct Seg {
        std::filesystem::path file;
        uint64_t bytes = 0;
        uint64_t refs = 0;   ///< the entries that name it, and the reads and writes in flight that use it
    };
    struct Ckpt {
        std::filesystem::path file;
        uint64_t bytes = 0, refs = 0;   ///< (refs as a segment's)
        SpillCheckpointKey key{};
    };
    bool enabled_locked() const { return ns_.is_open() && budget_.cap > 0; }
    size_t index_locked(uint64_t serial) const {
        for (size_t i = 0; i < entries_.size(); ++i)
            if (entries_[i].serial == serial) return i;
        return SIZE_MAX;
    }
    bool persistent_now() const { std::lock_guard<std::mutex> lk(mu_); return ns_.persistent(); }
    static std::filesystem::path meta_path(std::filesystem::path f) { return f.replace_extension(".meta"); }
    std::filesystem::path seg_path(uint64_t id) const { return ns_.dir() / ("seg-" + std::to_string(id) + ".kv"); }
    static std::filesystem::path ckpt_file_in(const std::filesystem::path& dir, uint64_t id) {
        return dir / ("ck-" + std::to_string(id) + ".state");
    }
    /// one reference less on checkpoint file `id`; at none the file goes.  The bytes freed.
    uint64_t unref_ckpt_locked(uint64_t id) {
        const auto it = ckpts_.find(id);
        if (it == ckpts_.end()) return 0;
        if (it->second.refs > 1) { --it->second.refs; return 0; }
        std::error_code ec;
        std::filesystem::remove(it->second.file, ec);
        const uint64_t b = it->second.bytes;
        budget_.drop(b);
        const auto k = ckpt_by_key_.find(it->second.key);
        if (k != ckpt_by_key_.end() && k->second == id) ckpt_by_key_.erase(k);
        ckpts_.erase(it);
        return b;
    }
    /// one reference less on segment `id`; at none its file goes.  The bytes freed.
    uint64_t unref_locked(uint64_t id) {
        const auto it = segs_.find(id);
        if (it == segs_.end()) return 0;
        if (it->second.refs > 1) { --it->second.refs; return 0; }
        std::error_code ec;
        std::filesystem::remove(it->second.file, ec);
        const uint64_t b = it->second.bytes;
        budget_.drop(b);
        segs_.erase(it);
        return b;
    }
    /// the first `blocks` blocks of a chain of pieces
    static std::vector<KvPiece> head_pieces(const std::vector<KvPiece>& chain, uint64_t blocks) {
        std::vector<KvPiece> out;
        for (const KvPiece& p : chain) {
            if (p.first >= blocks) break;
            out.push_back({p.seg, p.first, std::min(p.count, blocks - p.first)});
        }
        return out;
    }
    /// the pieces name blocks [0, blocks) in order, each once
    static bool chain_whole(const std::vector<KvPiece>& chain, uint64_t blocks) {
        uint64_t at = 0;
        for (const KvPiece& p : chain) {
            if (p.first != at || p.count == 0 || p.count > blocks - at) return false;
            at += p.count;
        }
        return at == blocks;
    }

    bool put_impl(const SavedConversation& meta, const SpillKvView& view, const std::vector<SessionKvSource>* sources,
                  const SessionFileIdentity& id, std::string& error, uint64_t* serial_out, PutInfo* info) {
        int64_t idx_block = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_locked()) { error = "the SSD tier is off"; return false; }
            idx_block = idx_block_;
        }
        SpillKvShape shape;
        std::string why;
        if (!spill_kv_shape(view.layers, idx_block, shape, why)) {
            if (sources) { error = "its K/V cannot be cut into blocks (" + why + ")"; return false; }
            return put_whole(meta, id, error, serial_out, info);   // (written whole, as before the blocks)
        }
        std::vector<uint64_t> hashes;
        if (!spill_hash_view(view, shape, hashes, error)) return false;
        std::vector<SpillCheckpointKey> keys;   // (its checkpoints' identities: the ones the tier holds are not written again)
        uint64_t ckpt_all = 0;
        for (const auto& c : meta.checkpoints) {
            if (!c.stage_parts.empty()) { error = "a checkpoint holds layer-split state"; return false; }
            keys.push_back(spill_checkpoint_key(c));
            ckpt_all += (uint64_t) c.bytes();
        }
        uint64_t head_est = (uint64_t) meta.bytes();
        if (!sources)
            for (const auto& k : meta.kv) head_est -= std::min<uint64_t>(head_est, (uint64_t) k.bytes());
        head_est -= std::min<uint64_t>(head_est, ckpt_all);
        head_est += uint64_t(1) << 20;   // (the file's own tables)

        uint64_t serial = 0, seg = 0, base = 0, base_used = 0, reused = 0, need = 0, ckpt_held = 0;
        std::vector<KvPiece> pieces;
        std::vector<CkptRef> refs(meta.checkpoints.size());
        // each checkpoint: held by the tier (named; this put holds one reference on it), new (this put writes its file), or a
        // second copy of a new one in this image (dup_of: that one's index; it gets its reference when the file is registered)
        enum class CkState { held, fresh, dup };
        std::vector<CkState> ck_state(meta.checkpoints.size(), CkState::fresh);
        std::vector<size_t> dup_of(meta.checkpoints.size(), SIZE_MAX);
        std::vector<size_t> to_write;   // the checkpoints whose files this put writes (indexes into meta.checkpoints)
        std::filesystem::path head, segf, dir;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_locked()) { error = "the SSD tier is off"; return false; }
            dir = ns_.dir();
            // the earlier copy whose K/V starts with the most of these blocks, byte for byte (by their hashes); ties: the newest
            for (const Entry& e : entries_) {
                if (e.legacy || e.kv.signature != shape.signature || e.kv.block_cells != shape.block_cells) continue;
                uint64_t k = 0;
                const uint64_t m = std::min<uint64_t>(e.block_hash.size(), hashes.size());
                while (k < m && e.block_hash[(size_t) k] == hashes[(size_t) k]) ++k;
                if (k > 0 && (k > reused || (k == reused && e.used > base_used))) {
                    reused = k; base = e.serial; base_used = e.used; pieces = head_pieces(e.pieces, k);
                }
            }
            for (const KvPiece& p : pieces) ++segs_.at(p.seg).refs;   // (this write's: they become the new entry's)
            uint64_t ckpt_est = 0;
            for (size_t i = 0; i < keys.size(); ++i) {
                refs[i].key = keys[i];
                refs[i].used = meta.checkpoints[i].used;
                const auto held = ckpt_by_key_.find(keys[i]);
                if (held != ckpt_by_key_.end()) {   // the tier holds these bytes: named, not written
                    refs[i].file = held->second;
                    ++ckpts_.at(held->second).refs;
                    ck_state[i] = CkState::held;
                    ++ckpt_held;
                    continue;
                }
                size_t same = SIZE_MAX;   // (the same checkpoint twice in one image: one file)
                for (size_t j : to_write) if (keys[j] == keys[i]) { same = j; break; }
                if (same != SIZE_MAX) { refs[i].file = refs[same].file; ck_state[i] = CkState::dup; dup_of[i] = same; continue; }
                refs[i].file = next_ckpt_++;
                to_write.push_back(i);
                ckpt_est += (uint64_t) meta.checkpoints[i].bytes() + (uint64_t(1) << 16);
            }
            const uint64_t fresh = shape.bytes_from(reused);
            const uint64_t seg_est = reused < shape.blocks ? fresh + ((uint64_t) view.layers.size() * 5 + 64) * 4096 + (uint64_t(1) << 20) : 0;
            need = head_est + seg_est + ckpt_est;
            auto unpin = [&] {
                for (const KvPiece& p : pieces) unref_locked(p.seg);
                for (size_t i = 0; i < refs.size(); ++i) if (ck_state[i] == CkState::held) unref_ckpt_locked(refs[i].file);
            };
            if (need > budget_.cap) { unpin(); error = "larger than the whole SSD tier"; return false; }
            while (!budget_.reserve(need)) {
                if (entries_.empty()) { unpin(); error = "no room in the SSD tier"; return false; }
                drop_for_room_locked(&meta);   // a copy this one or a newer entry continued, then the least recently used
            }
            serial = next_serial_++;
            head = ns_.file_for(serial);
            if (reused < shape.blocks) { seg = next_seg_++; segf = seg_path(seg); }
        }
        size_t seg_bytes = 0, head_bytes = 0;
        uint64_t ckpt_bytes = 0;
        std::vector<uint64_t> written_size(meta.checkpoints.size(), 0);
        bool ok = true;
        for (size_t i : to_write) {   // its checkpoints the tier does not hold, each in a file of its own
            size_t b = 0;
            ok = session_checkpoint_write(ckpt_file_in(dir, refs[i].file).string(), meta.checkpoints[i], id, b, error);
            if (!ok) break;
            written_size[i] = b;
            ckpt_bytes += b;
        }
        if (ok && seg) {
            KvSegmentTable t;
            t.block_cells = shape.block_cells; t.first_block = reused; t.block_count = shape.blocks - reused; t.signature = shape.signature;
            for (size_t l = 0; l < shape.sizes.size(); ++l)
                for (size_t p = 0; p < 5; ++p) {
                    const uint64_t size = shape.sizes[l][p], u = shape.units[l][p];
                    const uint64_t from = u == 0 ? size : std::min(size, reused * u);
                    if (size > from) t.ranges.push_back({(uint32_t) l, (uint32_t) p, from, size - from, 0});
                }
            ok = kv_segment_write(segf.string(), t, view.read, id, seg_bytes, error);
        }
        if (ok) {
            SessionWriteOptions o;
            o.kv_headers_only = true;
            o.omit_checkpoints = true;
            ok = sources ? session_file_write(head.string(), meta, *sources, id, head_bytes, error, o)
                         : session_file_write(head.string(), meta, id, head_bytes, error, o);
        }
        if (!ok) {
            std::error_code ec;
            for (size_t i : to_write) std::filesystem::remove(ckpt_file_in(dir, refs[i].file), ec);
            if (seg) std::filesystem::remove(segf, ec);
            std::filesystem::remove(head, ec);
        }
        std::lock_guard<std::mutex> lk(mu_);
        budget_.finish(need, ok ? (uint64_t) head_bytes + seg_bytes + ckpt_bytes : 0);
        if (!ok) {
            for (const KvPiece& p : pieces) unref_locked(p.seg);
            for (size_t i = 0; i < refs.size(); ++i) if (ck_state[i] == CkState::held) unref_ckpt_locked(refs[i].file);
            return false;
        }
        if (seg) {
            segs_[seg] = Seg{segf, (uint64_t) seg_bytes, 1};
            pieces.push_back({seg, reused, shape.blocks - reused});
        }
        // register the checkpoint files written (one reference each, for this entry); when another put registered the same
        // bytes meanwhile, its file is named instead and this one's goes
        for (size_t i : to_write) {
            const auto held = ckpt_by_key_.find(refs[i].key);
            if (held != ckpt_by_key_.end()) {
                std::error_code ec;
                std::filesystem::remove(ckpt_file_in(dir, refs[i].file), ec);
                budget_.drop(written_size[i]);
                ckpt_bytes -= std::min<uint64_t>(ckpt_bytes, written_size[i]);
                refs[i].file = held->second;
                ++ckpts_.at(held->second).refs;
                continue;
            }
            ckpts_[refs[i].file] = Ckpt{ckpt_file_in(dir, refs[i].file), written_size[i], 1, refs[i].key};
            ckpt_by_key_[refs[i].key] = refs[i].file;
        }
        for (size_t i = 0; i < refs.size(); ++i)   // a second copy in this image: the file its first copy ended with, a reference more
            if (ck_state[i] == CkState::dup) {
                refs[i].file = refs[dup_of[i]].file;
                ++ckpts_.at(refs[i].file).refs;
            }
        uint64_t ckpt_read = 0;
        for (const CkptRef& r : refs) ckpt_read += ckpts_.at(r.file).bytes;
        Entry e;
        e.serial = serial; e.file = head; e.head_bytes = head_bytes; e.bytes = (uint64_t) head_bytes + seg_bytes + ckpt_bytes;
        e.read_bytes = (uint64_t) head_bytes + shape.kv_bytes() + ckpt_read; e.cvec = meta.cvec;
#ifdef STRATA_WITH_LOOP
        e.loop_key = meta.loop_key;
#endif
        e.live = stub(meta.live);
        for (const auto& c : meta.checkpoints) e.checkpoints.push_back(stub(c));
        e.kv = std::move(shape);
        e.block_hash = std::move(hashes);
        e.pieces = std::move(pieces);
        e.ckpts = std::move(refs);
        if (ns_.persistent() && !meta_write(e, id)) {
            std::error_code ec;
            std::filesystem::remove(head, ec);
            budget_.drop(head_bytes);
            for (const KvPiece& p : e.pieces) unref_locked(p.seg);
            for (const CkptRef& c : e.ckpts) unref_ckpt_locked(c.file);
            error = "the entry's index file could not be written";
            return false;
        }
        e.used = ++tick_;
        if (info) {
            *info = PutInfo{};
            info->written = e.bytes; info->blocks = e.kv.blocks; info->reused = reused; info->block_cells = e.kv.block_cells;
            info->base = base; info->checkpoints = e.ckpts.size(); info->checkpoints_held = ckpt_held;
        }
        // the same conversation grown: an entry whose tokens are a prefix of this one's is served by this one in full (its
        // blocks and checkpoints that this one names stay)
        for (size_t i = entries_.size(); i-- > 0;)
            if (superseded_by(entries_[i], meta)) drop_noted_locked(i, Dropped::Why::superseded);
        entries_.push_back(std::move(e));
        while (budget_.over() && entries_.size() > 1) drop_for_room_locked(nullptr);   // (a file larger than its estimate)
        if (serial_out) *serial_out = serial;
        return true;
    }
    /// An image whose K/V cannot be cut into blocks: one session file, as before the blocks
    bool put_whole(const SavedConversation& image, const SessionFileIdentity& id, std::string& error, uint64_t* serial_out,
                   PutInfo* info) {
        const uint64_t need = (uint64_t) image.bytes() + (uint64_t(1) << 20);   // the payload and the file's own tables
        uint64_t serial = 0;
        std::filesystem::path f;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_locked()) { error = "the SSD tier is off"; return false; }
            if (need > budget_.cap) { error = "larger than the whole SSD tier"; return false; }
            while (!budget_.reserve(need)) {
                if (entries_.empty()) { error = "no room in the SSD tier"; return false; }
                drop_for_room_locked(&image);
            }
            serial = next_serial_++;
            f = ns_.file_for(serial);
        }
        size_t written = 0;
        const bool ok = session_file_write(f.string(), image, id, written, error);
        if (!ok) {
            std::error_code ec;
            std::filesystem::remove(f, ec);
        }
        std::lock_guard<std::mutex> lk(mu_);
        budget_.finish(need, ok ? written : 0);
        if (!ok) return false;
        Entry e;
        e.serial = serial; e.file = f; e.bytes = e.read_bytes = e.head_bytes = written; e.legacy = true; e.cvec = image.cvec;
#ifdef STRATA_WITH_LOOP
        e.loop_key = image.loop_key;
#endif
        e.live = stub(image.live);
        for (const auto& c : image.checkpoints) e.checkpoints.push_back(stub(c));
        if (ns_.persistent() && !meta_write(e, id)) {
            std::error_code ec;
            std::filesystem::remove(f, ec);
            budget_.drop(written);
            error = "the entry's index file could not be written";
            return false;
        }
        e.used = ++tick_;
        if (info) {
            *info = PutInfo{};
            info->written = e.bytes;
            info->checkpoints = e.checkpoints.size();
            info->whole = true;
        }
        for (size_t i = entries_.size(); i-- > 0;)
            if (superseded_by(entries_[i], image)) drop_noted_locked(i, Dropped::Why::superseded);
        entries_.push_back(std::move(e));
        while (budget_.over() && entries_.size() > 1) drop_for_room_locked(nullptr);
        if (serial_out) *serial_out = serial;
        return true;
    }
    static bool read_whole(const Entry& e, const SessionFileIdentity& id, const SessionReadLimits& limits, SavedConversation& image,
                           std::string& error) {
        size_t read = 0;
        return session_file_read(e.file.string(), id, image, read, error, limits);
    }
    /// The head, then every block from the segments that hold it, each checked against its hash.  The RAM preflight is asked once,
    /// for all of it, before anything is allocated.
    bool read_blocks(const Entry& e, const SessionFileIdentity& id, const SessionReadLimits& limits, SavedConversation& image,
                     std::string& error) const {
        const SpillKvShape& s = e.kv;
        if (limits.admit) {   // (read_bytes: its head, all its K/V and its checkpoint files)
            std::string why;
            if (!limits.admit(session_read_peak_bytes(e.read_bytes), why)) {
                limits.admit_refused = true;
                error = why;
                return false;
            }
        }
        SessionReadLimits head_limits = limits;
        head_limits.admit = nullptr;
        SavedConversation img;
        size_t got = 0;
        if (!session_file_read(e.file.string(), id, img, got, error, head_limits)) return false;
        if (img.kv.size() != s.sizes.size()) { error = "its head and its K/V blocks name different layers"; return false; }
        if (!e.ckpts.empty()) {   // its checkpoints, each from its file and checked against the tokens the entry names for it
            if (!img.checkpoints.empty() || e.ckpts.size() != e.checkpoints.size()) {
                error = "its head and its index disagree on its checkpoints";
                return false;
            }
            img.checkpoints.reserve(e.ckpts.size());
            for (size_t i = 0; i < e.ckpts.size(); ++i) {
                ConversationCheckpoint c;
                size_t b = 0;
                if (!session_checkpoint_read(ckpt_file_in(e.file.parent_path(), e.ckpts[i].file).string(), id, c, b, error,
                                             head_limits)) return false;
                if (c.ids != e.checkpoints[i].ids || c.imgs != e.checkpoints[i].imgs) {
                    error = "a checkpoint file does not hold the checkpoint its entry names";
                    return false;
                }
                c.used = e.ckpts[i].used;
                img.checkpoints.push_back(std::move(c));
            }
        }
        for (size_t l = 0; l < s.sizes.size(); ++l)
            for (size_t p = 0; p < 5; ++p) {
                ConversationBuffer& b = spill_detail::kv_part(img.kv[l], p);
                if (!b.empty()) { error = "its head holds K/V bytes"; return false; }
                const uint64_t limit = l < limits.max_kv_bytes.size() ? limits.max_kv_bytes[l][p] : UINT64_MAX;
                if (s.sizes[l][p] > limit) { error = "a K/V part exceeds this engine's limit"; return false; }
                b.resize_for_overwrite((size_t) s.sizes[l][p]);
            }
        std::vector<std::vector<uint64_t>> part(s.sizes.size() * 5, std::vector<uint64_t>((size_t) s.blocks, 0));
        for (const KvPiece& pc : e.pieces) {
            KvSegmentFile f;
            if (!f.open(seg_path_any(e, pc.seg).string(), id, error)) return false;
            const KvSegmentTable& t = f.table();
            if (t.block_cells != s.block_cells || t.signature != s.signature || pc.first < t.first_block ||
                pc.first + pc.count > t.first_block + t.block_count) {
                error = "a K/V segment does not hold the blocks its entry names";
                return false;
            }
            for (size_t l = 0; l < s.sizes.size(); ++l)
                for (size_t p = 0; p < 5; ++p) {
                    const uint64_t size = s.sizes[l][p], u = s.units[l][p];
                    if (u == 0) continue;
                    const uint64_t lo = std::min(size, pc.first * u), hi = std::min(size, (pc.first + pc.count) * u);
                    if (lo >= hi) continue;
                    ConversationBuffer& b = spill_detail::kv_part(img.kv[l], p);
                    SpillPartHasher h(u, size, pc.first, part[l * 5 + p].data());
                    if (!f.read(l, p, lo, hi, [&](const uint8_t* q, size_t n, uint64_t at) {
                            if (!h.feed(q, n)) return false;
                            size_t done = 0;
                            return b.visit((size_t) at, n, [&](uint8_t* d, size_t c, size_t) {
                                std::memcpy(d, q + done, c);
                                done += c;
                                return true;
                            });
                        }, error)) return false;
                }
        }
        if (spill_block_hashes(s, part) != e.block_hash) { error = "its K/V read back does not match its block hashes"; return false; }
        image = std::move(img);
        return true;
    }
    /// (a read runs outside the lock: the folder does not change while the tier is open)
    std::filesystem::path seg_path_any(const Entry& e, uint64_t id) const {
        return e.file.parent_path() / ("seg-" + std::to_string(id) + ".kv");
    }

    /// `e` is an older copy of a conversation that went on as `ids`: the tokens `ids` follow `e`'s live tokens through its whole
    /// prompt and into its last turn (the reply the engine wrote), or to their end.  A client that sends a reply back changed -
    /// without its reasoning, as Claude Code and Hermes do - never sends `e`'s last turn again as the engine holds it, so the
    /// exact-prefix rule (superseded_by) never sees these copies, and with --conversation-spill-persist, where a read leaves the
    /// entry in place, each time a long conversation left RAM one more copy of it stayed on the SSD: on 2026-12-09 a 40 GB tier
    /// held 80 minutes of use, 13.5 GB of it such copies, and a conversation idle for three hours had gone (it read 107K tokens
    /// again).  What `e` still holds that the newer copy may not is its checkpoints further back, so such a copy is not deleted
    /// at once (a rewind or a branch can still resume from one): it only goes before any other entry when room is needed.
    /// Same steering and pictures; without a turn token only the exact prefix counts.
#ifdef STRATA_WITH_LOOP
    static bool continued_by(const Entry& e, const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs,
                             bool cvec, uint64_t loop_key, int64_t turn_token) {
        if (e.loop_key != loop_key) return false;
#else
    static bool continued_by(const Entry& e, const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs,
                             bool cvec, int64_t turn_token) {
#endif
        const size_t n = e.live.ids.size();
        if (n == 0 || e.cvec != cvec) return false;
        const size_t m = std::min(n, ids.size());
        const size_t c = (size_t) (std::mismatch(e.live.ids.begin(), e.live.ids.begin() + (std::ptrdiff_t) m, ids.begin()).first -
                                   e.live.ids.begin());   // the tokens the two share from the start
        if (c < n) {   // not `e` whole: then into its last turn, no turn of `e` starts where they differ or after
            if (turn_token < 0 || c == 0) return false;
            for (size_t i = c; i < n; ++i)
                if (e.live.ids[i] == turn_token) return false;
            bool turn = false;   // (and `e` has turns at all: a turn starts in what they share)
            for (size_t i = c; i-- > 0 && !turn;) turn = e.live.ids[i] == turn_token;
            if (!turn) return false;
        }
        for (const auto& k : e.live.imgs) {   // its pictures are the first ones of the newer copy's
            bool found = false;
            for (const auto& q : imgs) if (q == k) { found = true; break; }
            if (!found) return false;
        }
        size_t within = 0;
        for (const auto& q : imgs) if (q.start < (int64_t) c) ++within;
        return within == e.live.imgs.size();
    }
    /// The entry that goes when room is needed: the oldest one that `incoming` (the image being written) or an entry used after
    /// it continued (continued_by), else the least recently used.
    size_t victim_locked(const SavedConversation* incoming, bool* older_copy = nullptr) const {
        if (older_copy) *older_copy = true;
        for (size_t i = 0; i < entries_.size(); ++i) {
            const Entry& e = entries_[i];
#ifdef STRATA_WITH_LOOP
            if (incoming && continued_by(e, incoming->live.ids, incoming->live.imgs, incoming->cvec, incoming->loop_key, turn_token_))
                return i;
            for (size_t j = 0; j < entries_.size(); ++j)
                if (j != i && entries_[j].used > e.used &&
                    continued_by(e, entries_[j].live.ids, entries_[j].live.imgs, entries_[j].cvec, entries_[j].loop_key, turn_token_))
                    return i;
#else
            if (incoming && continued_by(e, incoming->live.ids, incoming->live.imgs, incoming->cvec, turn_token_)) return i;
            for (size_t j = 0; j < entries_.size(); ++j)
                if (j != i && entries_[j].used > e.used &&
                    continued_by(e, entries_[j].live.ids, entries_[j].live.imgs, entries_[j].cvec, turn_token_))
                    return i;
#endif
        }
        if (older_copy) *older_copy = false;
        return lru_locked();
    }
    size_t lru_locked() const {
        size_t b = 0;
        for (size_t i = 1; i < entries_.size(); ++i)
            if (entries_[i].used < entries_[b].used) b = i;
        return b;
    }
    /// drops entry i and says so (take_dropped): what it freed
    void drop_noted_locked(size_t i, Dropped::Why why) {
        if (dropped_.size() >= kDroppedKept) dropped_.erase(dropped_.begin());
        const auto& ids = entries_.at(i).live.ids;
        Dropped d{why, entries_[i].serial, ids.size(), 0,
                  why == Dropped::Why::least_recently_used ? conversation_marks(ids.data(), (int64_t) ids.size())
                                                           : std::vector<uint64_t>{}};
        d.bytes = drop_locked(i);
        dropped_.push_back(std::move(d));
    }
    void drop_for_room_locked(const SavedConversation* incoming) {
        bool older = false;
        const size_t i = victim_locked(incoming, &older);
        drop_noted_locked(i, older ? Dropped::Why::older_copy : Dropped::Why::least_recently_used);
    }
    /// `e` is a prefix (equal or shorter) of `image`'s live tokens, same steering and pictures: `image` serves every resume `e` could
    static bool superseded_by(const Entry& e, const SavedConversation& image) {
        const size_t n = e.live.ids.size();
#ifdef STRATA_WITH_LOOP
        if (n == 0 || e.cvec != image.cvec || e.loop_key != image.loop_key || n > image.live.ids.size() ||
#else
        if (n == 0 || e.cvec != image.cvec || n > image.live.ids.size() ||
#endif
            !std::equal(e.live.ids.begin(), e.live.ids.end(), image.live.ids.begin())) return false;
        for (const auto& k : e.live.imgs) {   // its pictures are the first ones of the image's
            bool found = false;
            for (const auto& m : image.live.imgs) if (m == k) { found = true; break; }
            if (!found) return false;
        }
        size_t within = 0;
        for (const auto& m : image.live.imgs) if (m.start < (int64_t) n) ++within;
        return within == e.live.imgs.size();
    }
    // The index file beside a persistent entry (`conv-N.meta`): what matching and reading need, so a restart adopts the entry
    // without reading its files.  Written after the entry's files are complete, by a temporary name and a rename.  SPM3 (from
    // 2026-12-20): kind (whole file or blocks), the head's size, what writing it took, the tokens, and for blocks the K/V's layout,
    // every block's hash and the pieces.  SPM4 (later that day) adds the checkpoint files a block entry names (its head then holds
    // none); SPM3 is still read (checkpoints in the head).  SPM1/SPM2 (before): a whole session file; read, never written.
    template <class T> static void put_pod(std::string& b, const T& v) { b.append((const char*) &v, sizeof v); }
    static void put_ckpt(std::string& b, const ConversationCheckpoint& c) {
        put_pod(b, (uint64_t) c.ids.size());
        if (!c.ids.empty()) b.append((const char*) c.ids.data(), c.ids.size() * sizeof(int32_t));
        put_pod(b, (uint64_t) c.imgs.size());
        for (const auto& k : c.imgs) { put_pod(b, k.start); put_pod(b, k.hash); }
    }
    static bool meta_write(const Entry& e, const SessionFileIdentity& id) {
        std::string b = "SPM4";
        put_pod(b, id.model); put_pod(b, id.config);
        put_pod(b, (uint8_t) e.cvec);
#ifdef STRATA_WITH_LOOP
        put_pod(b, e.loop_key);
#else
        put_pod(b, (uint64_t) 0);
#endif
        put_pod(b, (uint8_t) (e.legacy ? 0 : 1));
        put_pod(b, e.head_bytes); put_pod(b, e.bytes);
        put_ckpt(b, e.live);
        put_pod(b, (uint64_t) e.checkpoints.size());
        for (const auto& c : e.checkpoints) put_ckpt(b, c);
        if (!e.legacy) {
            put_pod(b, e.kv.block_cells); put_pod(b, e.kv.blocks); put_pod(b, e.kv.signature);
            put_pod(b, (uint64_t) e.kv.sizes.size());
            for (size_t l = 0; l < e.kv.sizes.size(); ++l)
                for (size_t p = 0; p < 5; ++p) { put_pod(b, e.kv.sizes[l][p]); put_pod(b, e.kv.units[l][p]); }
            put_pod(b, (uint64_t) e.block_hash.size());
            if (!e.block_hash.empty()) b.append((const char*) e.block_hash.data(), e.block_hash.size() * 8);
            put_pod(b, (uint64_t) e.pieces.size());
            for (const KvPiece& p : e.pieces) { put_pod(b, p.seg); put_pod(b, p.first); put_pod(b, p.count); }
            put_pod(b, (uint64_t) e.ckpts.size());   // (SPM4)
            for (const CkptRef& c : e.ckpts) { put_pod(b, c.file); put_pod(b, c.key.first); put_pod(b, c.key.second); put_pod(b, c.used); }
        }
        put_pod(b, session_hash64(b.data(), b.size(), 0x73706d3368617368ull));   // "spm3hash"
        const std::filesystem::path m = meta_path(e.file);
        std::filesystem::path t = m;
        t += ".tmp";
        {
            std::FILE* fp = std::fopen(t.string().c_str(), "wb");
            if (!fp) return false;
            const bool ok = std::fwrite(b.data(), 1, b.size(), fp) == b.size();
            if (std::fclose(fp) != 0 || !ok) { std::error_code ec; std::filesystem::remove(t, ec); return false; }
        }
        std::error_code ec;
        std::filesystem::rename(t, m, ec);
        if (ec) { std::filesystem::remove(t, ec); return false; }
        return true;
    }
    struct Rd {
        const std::string& b; size_t at = 0; bool bad = false;
        template <class T> T pod() { T v{}; if (bad || at + sizeof v > b.size()) { bad = true; return v; } std::memcpy(&v, b.data() + at, sizeof v); at += sizeof v; return v; }
    };
    static bool get_ckpt(Rd& r, ConversationCheckpoint& c, uint64_t file_bytes) {
        const uint64_t n = r.pod<uint64_t>();
        if (r.bad || n > file_bytes || r.at + n * sizeof(int32_t) > r.b.size()) return false;
        c.ids.resize((size_t) n);
        if (n) std::memcpy(c.ids.data(), r.b.data() + r.at, (size_t) n * sizeof(int32_t));
        r.at += (size_t) n * sizeof(int32_t);
        const uint64_t m = r.pod<uint64_t>();
        if (r.bad || m > r.b.size()) return false;
        for (uint64_t i = 0; i < m; ++i) { ConversationImageKey k; k.start = r.pod<int64_t>(); k.hash = r.pod<uint64_t>(); c.imgs.push_back(k); }
        return !r.bad;
    }
    /// An SPM3 index file: false when it does not read back whole
    static bool get_spm3(const std::string& b, const SessionFileIdentity& id, Entry& e) {
        if (b.size() < 12) return false;
        const bool v4 = b.compare(0, 4, "SPM4") == 0;
        uint64_t h = 0;
        std::memcpy(&h, b.data() + b.size() - 8, 8);
        if (h != session_hash64(b.data(), b.size() - 8, 0x73706d3368617368ull)) return false;
        Rd r{b};
        r.at = 4;
        const uint64_t model = r.pod<uint64_t>(), config = r.pod<uint64_t>();
        if (r.bad || model != id.model || config != id.config) return false;
        e.cvec = r.pod<uint8_t>() != 0;
#ifdef STRATA_WITH_LOOP
        e.loop_key = r.pod<uint64_t>();
#else
        if (r.pod<uint64_t>() != 0) return false;   // (a loop adapter's entry: not this build's)
#endif
        const uint8_t kind = r.pod<uint8_t>();
        e.legacy = kind == 0;
        if (kind > 1) return false;
        e.head_bytes = r.pod<uint64_t>();
        e.bytes = r.pod<uint64_t>();
        const uint64_t bound = e.head_bytes + (uint64_t(1) << 40);
        if (r.bad || !get_ckpt(r, e.live, bound)) return false;
        const uint64_t nc = r.pod<uint64_t>();
        if (r.bad || nc > (uint64_t(1) << 20)) return false;
        for (uint64_t i = 0; i < nc; ++i) { ConversationCheckpoint c; if (!get_ckpt(r, c, bound)) return false; e.checkpoints.push_back(std::move(c)); }
        e.read_bytes = e.head_bytes;
        if (!e.legacy) {
            SpillKvShape& s = e.kv;
            s.block_cells = r.pod<uint64_t>(); s.blocks = r.pod<uint64_t>(); s.signature = r.pod<uint64_t>();
            const uint64_t layers = r.pod<uint64_t>();
            if (r.bad || layers > 4096 || s.blocks > (uint64_t(1) << 24)) return false;
            s.sizes.resize((size_t) layers); s.units.resize((size_t) layers);
            for (size_t l = 0; l < layers; ++l)
                for (size_t p = 0; p < 5; ++p) { s.sizes[l][p] = r.pod<uint64_t>(); s.units[l][p] = r.pod<uint64_t>(); }
            const uint64_t nh = r.pod<uint64_t>();
            if (r.bad || nh != s.blocks || r.at + nh * 8 > b.size()) return false;
            e.block_hash.resize((size_t) nh);
            if (nh) std::memcpy(e.block_hash.data(), b.data() + r.at, (size_t) nh * 8);
            r.at += (size_t) nh * 8;
            const uint64_t np = r.pod<uint64_t>();
            if (r.bad || np > s.blocks) return false;
            for (uint64_t i = 0; i < np; ++i) { KvPiece p; p.seg = r.pod<uint64_t>(); p.first = r.pod<uint64_t>(); p.count = r.pod<uint64_t>(); e.pieces.push_back(p); }
            if (r.bad || !chain_whole(e.pieces, s.blocks)) return false;
            if (v4) {
                const uint64_t nk = r.pod<uint64_t>();
                if (r.bad || (nk != 0 && nk != e.checkpoints.size())) return false;
                for (uint64_t i = 0; i < nk; ++i) {
                    CkptRef c;
                    c.file = r.pod<uint64_t>(); c.key.first = r.pod<uint64_t>(); c.key.second = r.pod<uint64_t>(); c.used = r.pod<uint64_t>();
                    e.ckpts.push_back(c);
                }
                if (r.bad) return false;
            }
            uint64_t blocks = 0;   // the layout is self-consistent: its sizes and units give its block count
            for (size_t l = 0; l < layers; ++l)
                for (size_t p = 0; p < 5; ++p) {
                    const uint64_t u = s.units[l][p], z = s.sizes[l][p];
                    if ((u == 0) != (z == 0)) return false;
                    if (u) blocks = std::max(blocks, (z + u - 1) / u);
                }
            if (blocks != s.blocks) return false;
            e.read_bytes = e.head_bytes + s.kv_bytes();
        }
        return !r.bad && r.at + 8 == b.size();
    }
    /// Lists the entries a previous run left in the stable folder (mu_ held): an entry whose index file reads back, whose identity is
    /// `id` and whose files are there (its head or whole file of the size written, every segment it names, checked) is adopted,
    /// oldest use (the index file's time) first; everything else in the folder - another identity, a half-written or orphaned
    /// file, a segment or a checkpoint file no entry names - is deleted.
    size_t adopt_locked(const SessionFileIdentity& id) {
        namespace fs = std::filesystem;
        struct Found { Entry e; fs::file_time_type t; };
        std::vector<Found> found;
        std::error_code ec;
        std::vector<fs::path> all;
        for (fs::directory_iterator it(ns_.dir(), ec), end; !ec && it != end; it.increment(ec)) all.push_back(it->path());
        auto number_of = [](const fs::path& p, const char* prefix, uint64_t& out) {
            const std::string n = p.stem().string();
            const size_t k = std::strlen(prefix);
            if (n.size() <= k || n.compare(0, k, prefix) != 0 || n.size() - k > 19) return false;
            out = 0;
            for (size_t i = k; i < n.size(); ++i) { if (n[i] < '0' || n[i] > '9') return false; out = out * 10 + (uint64_t)(n[i] - '0'); }
            return true;
        };
        // the segments on the disk, each checked once when an entry names it
        struct SegFound { fs::path file; uint64_t bytes = 0; int checked = 0; KvSegmentTable table; };   // checked: 0 not yet, 1 good, -1 bad
        std::map<uint64_t, SegFound> on_disk;
        for (const auto& p : all) {
            uint64_t n = 0;
            std::error_code e2;
            if (p.extension() == ".kv" && number_of(p, "seg-", n) && fs::is_regular_file(p, e2) && !fs::is_symlink(p, e2))
                on_disk[n] = {p, (uint64_t) fs::file_size(p, e2), 0, {}};
        }
        auto seg_good = [&](uint64_t n) -> const SegFound* {
            const auto it = on_disk.find(n);
            if (it == on_disk.end()) return nullptr;
            SegFound& s = it->second;
            if (s.checked == 0) {
                KvSegmentFile f;
                std::string why;
                s.checked = f.open(s.file.string(), id, why) ? 1 : -1;
                if (s.checked == 1) s.table = f.table();
            }
            return s.checked == 1 ? &s : nullptr;
        };
        // the checkpoint files on the disk (their contents are checked when an entry is read: a bad one fails that read)
        std::map<uint64_t, std::pair<fs::path, uint64_t>> ck_on_disk;
        for (const auto& p : all) {
            uint64_t n = 0;
            std::error_code e2;
            if (p.extension() == ".state" && number_of(p, "ck-", n) && fs::is_regular_file(p, e2) && !fs::is_symlink(p, e2))
                ck_on_disk[n] = {p, (uint64_t) fs::file_size(p, e2)};
        }
        std::map<uint64_t, SpillCheckpointKey> ck_key;   // (each file one key, whichever entries name it)
        std::vector<uint64_t> seen;
        for (const auto& p : all) {
            if (p.extension() != ".meta") continue;
            uint64_t serial = 0;
            std::error_code e2;
            const fs::path sess = fs::path(p).replace_extension(".session");
            bool good = number_of(p, "conv-", serial) && fs::is_regular_file(sess, e2) && fs::is_regular_file(p, e2);
            Found f;
            if (good) {
                std::string b;
                if (std::FILE* fp = std::fopen(p.string().c_str(), "rb")) {
                    char buf[65536];
                    size_t n;
                    while ((n = std::fread(buf, 1, sizeof buf, fp)) > 0) { b.append(buf, n); if (b.size() > (size_t(1) << 28)) break; }
                    std::fclose(fp);
                } else good = false;
                if (good && b.size() >= 4 && (b.compare(0, 4, "SPM3") == 0 || b.compare(0, 4, "SPM4") == 0)) {
                    good = get_spm3(b, id, f.e) && fs::file_size(sess, e2) == f.e.head_bytes && !e2;
                    for (const KvPiece& pc : f.e.pieces) {
                        if (!good) break;
                        const SegFound* s = seg_good(pc.seg);
                        good = s && s->table.block_cells == f.e.kv.block_cells && s->table.signature == f.e.kv.signature &&
                               pc.first >= s->table.first_block && pc.first + pc.count <= s->table.first_block + s->table.block_count;
                    }
                    for (const CkptRef& c : f.e.ckpts) {
                        if (!good) break;
                        const auto d = ck_on_disk.find(c.file);
                        const auto k = ck_key.find(c.file);
                        good = d != ck_on_disk.end() && d->second.second > 0 && (k == ck_key.end() || k->second == c.key);
                        if (good) f.e.read_bytes += d->second.second;
                    }
                    if (good) for (const CkptRef& c : f.e.ckpts) ck_key[c.file] = c.key;
                } else if (good) {   // SPM1 / SPM2: a whole session file written before the blocks
                    Rd r{b};
#ifdef STRATA_WITH_LOOP
                    const bool is_v2 = b.size() >= 4 && b.compare(0, 4, "SPM2") == 0;
                    good = is_v2 || (b.size() >= 4 && b.compare(0, 4, "SPM1") == 0);
#else
                    good = b.size() >= 4 && b.compare(0, 4, "SPM1") == 0;
#endif
                    if (good) {
                        r.at = 4;
                        const uint64_t model = r.pod<uint64_t>(), config = r.pod<uint64_t>();
                        f.e.cvec = r.pod<uint8_t>() != 0;
#ifdef STRATA_WITH_LOOP
                        f.e.loop_key = is_v2 ? r.pod<uint64_t>() : 0;
#endif
                        f.e.bytes = r.pod<uint64_t>();
                        f.e.head_bytes = f.e.read_bytes = f.e.bytes;
                        f.e.legacy = true;
                        good = !r.bad && model == id.model && config == id.config && fs::file_size(sess, e2) == f.e.bytes && !e2 &&
                               get_ckpt(r, f.e.live, f.e.bytes);
                        const uint64_t nc = good ? r.pod<uint64_t>() : 0;
                        for (uint64_t i = 0; good && i < nc; ++i) { ConversationCheckpoint c; good = get_ckpt(r, c, f.e.bytes); if (good) f.e.checkpoints.push_back(std::move(c)); }
                        good = good && !r.bad;
                    }
                }
                if (good) { f.e.serial = serial; f.e.file = sess; f.t = fs::last_write_time(p, e2); good = !e2; }
            }
            if (good) { seen.push_back(serial); found.push_back(std::move(f)); }
            else { fs::remove(p, e2); fs::remove(sess, e2); }
        }
        std::map<uint64_t, uint64_t> refs, ck_refs;
        for (const auto& f : found) for (const KvPiece& pc : f.e.pieces) ++refs[pc.seg];
        for (const auto& f : found) for (const CkptRef& c : f.e.ckpts) ++ck_refs[c.file];
        for (const auto& p : all) {   // whatever is not an adopted entry's file or a segment one names (a leftover temporary, ...)
            if (p.filename() == ".lock") continue;
            uint64_t n = 0;
            const bool listed = ((p.extension() == ".meta" || p.extension() == ".session") && number_of(p, "conv-", n) &&
                                 std::find(seen.begin(), seen.end(), n) != seen.end()) ||
                                (p.extension() == ".kv" && number_of(p, "seg-", n) && refs.count(n)) ||
                                (p.extension() == ".state" && number_of(p, "ck-", n) && ck_refs.count(n));
            if (!listed) { std::error_code e2; fs::remove_all(p, e2); }
        }
        for (const auto& r : refs) {
            const SegFound& s = on_disk.at(r.first);
            segs_[r.first] = Seg{s.file, s.bytes, r.second};
            budget_.used += s.bytes;
            if (r.first >= next_seg_) next_seg_ = r.first + 1;
        }
        for (const auto& r : ck_refs) {
            const auto& d = ck_on_disk.at(r.first);
            const SpillCheckpointKey key = ck_key.at(r.first);
            ckpts_[r.first] = Ckpt{d.first, d.second, r.second, key};
            if (!ckpt_by_key_.count(key)) ckpt_by_key_[key] = r.first;
            budget_.used += d.second;
            if (r.first >= next_ckpt_) next_ckpt_ = r.first + 1;
        }
        std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.t != b.t ? a.t < b.t : a.e.serial < b.e.serial; });
        for (auto& f : found) {
            f.e.used = ++tick_;
            if (f.e.serial >= next_serial_) next_serial_ = f.e.serial + 1;
            budget_.used += f.e.head_bytes;
            entries_.push_back(std::move(f.e));
        }
        while (budget_.over() && entries_.size() > 1) drop_for_room_locked(nullptr);   // (the cap is now smaller than what was kept)
        return entries_.size();
    }
    /// drops entry i with its head and index files; the segments it named lose a reference.  The bytes freed.
    uint64_t drop_locked(size_t i) {
        std::error_code ec;
        const Entry& e = entries_.at(i);
        std::filesystem::remove(meta_path(e.file), ec);
        std::filesystem::remove(e.file, ec);
        budget_.drop(e.head_bytes);
        uint64_t freed = e.head_bytes;
        for (const KvPiece& p : e.pieces) freed += unref_locked(p.seg);
        for (const CkptRef& c : e.ckpts) freed += unref_ckpt_locked(c.file);
        entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
        return freed;
    }
    static ConversationCheckpoint stub(const ConversationCheckpoint& c) {
        ConversationCheckpoint s;
        s.ids = c.ids;
        s.imgs = c.imgs;
        return s;
    }
    mutable std::mutex mu_;
    SpillNamespace ns_;
    SpillBudget budget_;
    std::vector<Entry> entries_;
    std::map<uint64_t, Seg> segs_;
    std::map<uint64_t, Ckpt> ckpts_;
    std::map<SpillCheckpointKey, uint64_t> ckpt_by_key_;
    std::vector<Dropped> dropped_;
    uint64_t next_serial_ = 1, next_seg_ = 1, next_ckpt_ = 1, tick_ = 0;
    int64_t turn_token_ = -1, idx_block_ = 0;
};

/// The best prefix a parked image gives `prompt`, by the RAM cache's rule (its live state or a checkpoint, same pictures, same
/// steering): for the images the background writer still holds in RAM.  {tokens, live}; tokens 0 = none.
template <class Token>
std::pair<int64_t, bool> conversation_image_prefix(const SavedConversation& s, const std::vector<Token>& prompt,
#ifdef STRATA_WITH_LOOP
                                                   const std::vector<ConversationImageKey>& images, bool cvec,
                                                   uint64_t loop_key = 0) {
#else
                                                   const std::vector<ConversationImageKey>& images, bool cvec) {
#endif
    std::pair<int64_t, bool> m{0, false};
#ifdef STRATA_WITH_LOOP
    if (s.cvec != cvec || s.loop_key != loop_key) return m;
#else
    if (s.cvec != cvec) return m;
#endif
    const int64_t l = conversation_prefix(s.live, prompt, images);
    if (l > m.first) m = {l, true};
    for (const auto& c : s.checkpoints) {
        const int64_t n = conversation_prefix(c, prompt, images);
        if (n > m.first) m = {n, false};
    }
    return m;
}

/// P2 step 2c: writes parked conversations to the SSD tier on its own thread, so a request's park does not wait for the disk.
/// At most one image is written at a time and one waits behind it (push() blocks past that): what the writer holds in RAM is at
/// most two images over the RAM tier's budget, and the physical-RAM gate sees it (it is still allocated).  A written image is not
/// freed on the writer thread: it is handed back (take_done) to be freed - or reused, it is still in RAM - on the caller's
/// thread, the one that owns the cache's allocators.  `write` runs on the writer thread and returns the SSD serial (0: failed).
template <class Item>
class BackgroundWriter {
public:
    struct Done {
        Item item;
        uint64_t serial = 0;   // its SSD entry; 0: the write failed (the image is all there is)
    };
    /// `on_start`: runs first on the writer thread (the serve loop lowers its priority there: spill_detail::lower_thread_priority)
    explicit BackgroundWriter(std::function<uint64_t(const Item&)> write, std::function<void()> on_start = {})
        : write_(std::move(write)), on_start_(std::move(on_start)), th_([this] { if (on_start_) on_start_(); run(); }) {}
    BackgroundWriter(const BackgroundWriter&) = delete;
    BackgroundWriter& operator=(const BackgroundWriter&) = delete;
    /// what is queued is not written (the namespace goes with the process); a write in flight finishes first
    ~BackgroundWriter() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            queue_.clear();
        }
        cv_.notify_all();
        th_.join();
    }
    void push(Item&& it) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return queue_.empty() || stop_; });
        if (stop_) return;
        queue_.push_back(std::move(it));
        cv_.notify_all();
    }
    void wait_idle() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return (queue_.empty() && !busy_) || stop_; });
    }
    bool idle() const { std::lock_guard<std::mutex> lk(mu_); return queue_.empty() && !busy_; }
    /// the written ones, to free or reuse on this thread
    std::vector<Done> take_done() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<Done> out;
        out.swap(done_);
        return out;
    }
    /// the queued ones (not the one in flight) back, unwritten - #879 clears them with the cache
    std::vector<Item> take_queued() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<Item> out;
        for (auto& q : queue_) out.push_back(std::move(q));
        queue_.clear();
        cv_.notify_all();
        return out;
    }
    /// f(const Item&) over every image not yet handed back - queued, in flight, written - under the lock (the writer only
    /// reads an image in flight, so reading it here as well is safe)
    template <class F>
    void for_each_held(F f) const {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& q : queue_) f(q);
        if (inflight_) f(*inflight_);
        for (const auto& d : done_) f(d.item);
    }

private:
    void run() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_) return;
            inflight_.emplace(std::move(queue_.front()));
            queue_.pop_front();
            busy_ = true;
            cv_.notify_all();   // (a push waiting for room)
            lk.unlock();
            uint64_t serial = 0;
            try { serial = write_(*inflight_); } catch (...) { serial = 0; }
            lk.lock();
            done_.push_back(Done{std::move(*inflight_), serial});
            inflight_.reset();
            busy_ = false;
            cv_.notify_all();
        }
    }
    std::function<uint64_t(const Item&)> write_;
    std::function<void()> on_start_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Item> queue_;
    std::optional<Item> inflight_;
    std::vector<Done> done_;
    bool busy_ = false, stop_ = false;
    std::thread th_;   // (last: it starts once the rest exists)
};

}  // namespace strata::core
