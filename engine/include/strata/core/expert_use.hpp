// include/strata/core/expert_use.hpp - which experts are ever called (--expert-use-log PATH).
//
// With fewer cache slots than experts, the ones nobody calls cost nothing but disk; this says which they are.  Every
// routed (layer, expert) of a request is counted: in the verify windows (answers, and the short prompt reads made
// there; a drafted row counts too - its experts had to be there) by the dispatch, and in the prompt path's chunks by a
// small kernel after the router.  The counts go to one text file, written between requests and at the stop, and
// the next start goes on from it (the same pack only), so "never" means never since the file was begun.
//
// Kept for years: the counts only grow (64 bits), and at the first save of a new month the file as the last month left it
// stays beside it as `<name>-YYYY-MM<ext>`; what a month called is its file less the one before.
//
// The file: `#` lines first (the summary, and the never-called experts of each layer), then one line per expert,
// `layer expert answers prompts in_cache`.  Written beside and renamed over, so a reader never sees half of it.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

class ExpertUse {
public:
    /// Begins the counts, with those of the file at `path` when it is of the same pack and shape.  `now`: the wall time.
    /// The number of experts the file had counted before; -1: a file that is not ours or of another pack (it is kept
    /// aside as `<path>.old`).
    int64_t open(const std::string& path, const std::string& pack, int64_t n_layers, int64_t n_expert, const std::string& now) {
        const int64_t was = read(path, pack, n_layers, n_expert);
        path_ = path;
        if (since_.empty()) since_ = now;
        if (was < 0) std::rename(path.c_str(), (path + ".old").c_str());
        return was;
    }
    /// The file's counts, the file left as it is: the number of experts called before, 0 without a file, -1 when it is not ours.
    int64_t read(const std::string& path, const std::string& pack, int64_t n_layers, int64_t n_expert) {
        pack_ = pack; nl_ = n_layers; ne_ = n_expert; since_.clear();
        const size_t n = (size_t) (nl_ * ne_);
        answers_.assign(n, 0);
        prompts_.assign(n, 0);
        std::ifstream f(path);
        if (!f) return 0;
        std::string line, pack_was, since, month;
        long long l = -1, e = -1;
        std::vector<uint64_t> a(n, 0), p(n, 0);
        int64_t rows = 0;
        bool ok = std::getline(f, line) && line == kMagic;
        while (ok && std::getline(f, line)) {
            if (line.rfind("# pack ", 0) == 0) pack_was = line.substr(7);
            else if (line.rfind("# since ", 0) == 0) since = line.substr(8);
            else if (line.rfind("# written ", 0) == 0) month = line.substr(10, 7);
            else if (!line.empty() && line[0] != '#') {
                std::istringstream s(line);
                unsigned long long av = 0, pv = 0;
                ok = (bool) (s >> l >> e >> av >> pv) && l >= 0 && l < nl_ && e >= 0 && e < ne_;
                if (ok) { a[(size_t) (l * ne_ + e)] = av; p[(size_t) (l * ne_ + e)] = pv; ++rows; }
            }
        }
        f.close();
        if (!ok || pack_was != pack_ || rows != nl_ * ne_) return -1;
        answers_ = std::move(a);
        prompts_ = std::move(p);
        since_ = since;
        month_ = month;
        return nl_ * ne_ - never();
    }
    /// The ranking a cache is filled by, by use: the experts called most in answers first, then those only prompts
    /// called, the never-called ones last; equal ones keep their place in `ranked`.
    void order(std::vector<std::pair<int32_t, int32_t>>& ranked) const {
        auto at = [&](const std::pair<int32_t, int32_t>& p) { return (size_t) (p.first * ne_ + p.second); };
        std::stable_sort(ranked.begin(), ranked.end(), [&](const auto& x, const auto& y) {
            const size_t a = at(x), b = at(y);
            return answers_[a] != answers_[b] ? answers_[a] > answers_[b] : prompts_[a] > prompts_[b];
        });
    }
    bool on() const { return !path_.empty(); }
    const std::string& path() const { return path_; }

    /// Adds counts made since the last call and zeroes them (both nl x ne; an empty one is skipped).
    void add(std::vector<uint64_t>& answers, std::vector<uint64_t>& prompts) {
        auto take = [](std::vector<uint64_t>& from, std::vector<uint64_t>& to) {
            if (from.size() != to.size()) return;
            for (size_t i = 0; i < to.size(); ++i) { to[i] += from[i]; from[i] = 0; }
        };
        take(answers, answers_);
        take(prompts, prompts_);
    }

    int64_t never() const {
        int64_t n = 0;
        for (size_t i = 0; i < answers_.size(); ++i) n += answers_[i] + prompts_[i] == 0;
        return n;
    }
    /// One line: how many were never called, how many only while prompts were read, and how few carry most of the calls.
    std::string summary(const std::vector<uint8_t>& in_cache) const {
        const int64_t all = nl_ * ne_, none = never();
        int64_t no_answer = 0, never_cached = 0;
        std::vector<uint64_t> v(answers_);
        uint64_t total = 0, cached_calls = 0;
        for (size_t i = 0; i < v.size(); ++i) {
            no_answer += answers_[i] == 0;
            total += v[i];
            if (i < in_cache.size() && in_cache[i]) { cached_calls += v[i]; never_cached += answers_[i] + prompts_[i] == 0; }
        }
        std::sort(v.begin(), v.end(), [](uint64_t x, uint64_t y) { return x > y; });
        auto carry = [&](double share) {
            uint64_t s = 0;
            size_t n = 0;
            while (n < v.size() && (double) s < share * (double) total) s += v[n++];
            return (long long) n;
        };
        char b[640];
        std::snprintf(b, sizeof b, "%lld of %lld experts were never called since %s (%.1f%%; %lld of them in the cache), %lld never in an "
                                   "answer; %llu calls in answers: 50%% go to %lld experts, 90%% to %lld, 99%% to %lld; the experts in the "
                                   "cache now took %.1f%% of them",
                      (long long) none, (long long) all, since_.c_str(), all > 0 ? 100.0 * (double) none / (double) all : 0.0,
                      (long long) never_cached, (long long) no_answer, (unsigned long long) total, carry(0.5), carry(0.9), carry(0.99),
                      total > 0 ? 100.0 * (double) cached_calls / (double) total : 0.0);
        return b;
    }

    bool save(const std::vector<uint8_t>& in_cache, const std::string& now, std::string& err) {
        if (const std::string m = now.substr(0, 7); m != month_) {   // a new month: the last one's file stays under its name
            if (month_.size() == 7) {
                const std::filesystem::path p(path_);
                std::error_code ec;
                std::filesystem::copy_file(p, p.parent_path() / (p.stem().string() + "-" + month_ + p.extension().string()),
                                           std::filesystem::copy_options::skip_existing, ec);
            }
            month_ = m;
        }
        const std::string tmp = path_ + ".tmp";
        std::FILE* f = std::fopen(tmp.c_str(), "w");
        if (f == nullptr) { err = "cannot write " + tmp; return false; }
        std::fprintf(f, "%s\n# pack %s\n# since %s\n# written %s\n# %s\n", kMagic, pack_.c_str(), since_.c_str(), now.c_str(),
                     summary(in_cache).c_str());
        for (int64_t l = 0; l < nl_; ++l) {
            std::string ids;
            int64_t n = 0;
            for (int64_t e = 0; e < ne_; ++e)
                if (const size_t i = (size_t) (l * ne_ + e); answers_[i] + prompts_[i] == 0) { ids += " " + std::to_string(e); ++n; }
            std::fprintf(f, "# never called, layer %lld: %lld of %lld:%s\n", (long long) l, (long long) n, (long long) ne_, ids.c_str());
        }
        std::fprintf(f, "# layer expert answers prompts in_cache\n");
        for (int64_t l = 0; l < nl_; ++l)
            for (int64_t e = 0; e < ne_; ++e) {
                const size_t i = (size_t) (l * ne_ + e);
                std::fprintf(f, "%lld %lld %llu %llu %d\n", (long long) l, (long long) e, (unsigned long long) answers_[i],
                             (unsigned long long) prompts_[i], i < in_cache.size() && in_cache[i] ? 1 : 0);
            }
        const bool wrote = std::ferror(f) == 0;
        if (std::fclose(f) != 0 || !wrote) { std::remove(tmp.c_str()); err = "cannot write " + tmp; return false; }
        if (std::rename(tmp.c_str(), path_.c_str()) != 0) { std::remove(tmp.c_str()); err = "cannot replace " + path_; return false; }
        return true;
    }

private:
    static constexpr const char* kMagic = "# strata expert use 1";
    std::string path_, pack_, since_, month_;   // month_: of the file on the disk (YYYY-MM)
    int64_t nl_ = 0, ne_ = 0;
    std::vector<uint64_t> answers_, prompts_;
};

}  // namespace strata::core
