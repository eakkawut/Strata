// The gate of the standing bias (core/bias_gate.hpp): a verify window's rows must get exactly the gate plain decode
// gives the same picks, whatever the window boundaries are and whichever slots share a batch window.
#include "strata/core/bias_gate.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>

namespace {
int failed = 0, checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { ++failed; std::fprintf(stderr, "bias_gate_test: FAILED: %s\n", what); }
}
using namespace strata::core;

// the definition, written the slow way: the pick after reply[0..n) is open when one of its last `window` tokens is listed
bool open_by_definition(const std::vector<int32_t>& reply, size_t n, const std::vector<uint8_t>& listed, int window) {
    for (size_t back = 1; back <= n && back <= (size_t) window; ++back) {
        const int32_t t = reply[n - back];
        if (t >= 0 && t < (int32_t) listed.size() && listed[(size_t) t]) return true;
    }
    return false;
}
}  // namespace

int main() {
    const int V = 50;
    const int32_t kListed[4] = {3, 7, 11, 40};
    std::vector<uint8_t> listed(V, 0);
    for (int32_t v : kListed) listed[(size_t) v] = 1;

    // reach of a tail
    {
        const int32_t tail[] = {1, 2, 3, 4, 5};
        check(bias_gate_reach(tail, 5, listed.data(), V, 8) == 3, "the listed token two before the last has reach 3");
        check(bias_gate_reach(tail, 5, listed.data(), V, 2) == kBiasGateFar, "outside the window it is far");
        check(bias_gate_reach(tail, 0, listed.data(), V, 8) == kBiasGateFar, "an empty reply is far");
        check(bias_gate_reach(nullptr, 0, listed.data(), V, 8) == kBiasGateFar, "no tail is far");
        check(bias_gate_reach(tail, 5, listed.data(), V, 0) == kBiasGateFar, "a zero window never opens");
        const int32_t odd[] = {-1, 99999, 7};
        check(bias_gate_reach(odd, 3, listed.data(), V, 8) == 1, "ids outside the vocabulary are skipped");
        check(bias_gate_reach(odd, 2, listed.data(), V, 8) == kBiasGateFar, "and never count as listed");
    }
    // steps
    {
        check(bias_gate_step(kBiasGateFar, 5, listed.data(), V) == kBiasGateFar, "far stays far");
        check(bias_gate_step(kBiasGateFar, 7, listed.data(), V) == 1, "a listed token brings reach 1");
        check(bias_gate_step(4, 5, listed.data(), V) == 5, "another token moves it one away");
        check(bias_gate_open(3, 3) && !bias_gate_open(4, 3) && !bias_gate_open(kBiasGateFar, 4096), "open means reach <= window");
        int64_t r = kBiasGateFar;
        for (int i = 0; i < 100000; ++i) r = bias_gate_step(r, 5, listed.data(), V);
        check(r == kBiasGateFar, "far does not creep");
    }
    // a worked case: window 2, reply  a  H  b  c  d  with H listed
    {
        const int32_t win[] = {1, 3, 2, 4, 5};   // fed head 1, then drafts
        const uint64_t open = bias_gate_rows(kBiasGateFar, win, 5, listed.data(), V, 2);
        check(open == 0b00110, "the two picks after the listed token are open, the entry and the rest are not");
    }
    // windows of any size, against the definition: every pick of a random reply, cut into random windows
    std::mt19937 rng(7);
    for (int round = 0; round < 400; ++round) {
        const int window = 1 + (int) (rng() % 40);
        const size_t N = 1 + rng() % 300;
        std::vector<int32_t> reply(N);
        for (auto& t : reply) t = (rng() % 6 == 0) ? kListed[rng() % 4] : (int32_t) (rng() % V);
        if (round % 3 == 0) for (auto& t : reply) if (listed[(size_t) t] && rng() % 4) t = 1;   // sparse listed tokens
        // decode: the state has consumed reply[0..c); the window feeds reply[c..c+T) and row t picks the token after reply[c+t]
        size_t c = 0;
        bool same = true;
        while (c < N) {
            const int T = 1 + (int) (rng() % 16);
            const int Tw = (int) std::min<size_t>((size_t) T, N - c);
            const int64_t reach0 = bias_gate_reach(reply.data(), (int64_t) c, listed.data(), V, window);
            const uint64_t open = bias_gate_rows(reach0, reply.data() + c, Tw, listed.data(), V, window);
            for (int t = 0; t < Tw; ++t)
                same = same && (((open >> t) & 1) != 0) == open_by_definition(reply, c + (size_t) t + 1, listed, window);
            c += 1 + rng() % (size_t) Tw;   // some drafts are accepted, the rest are fed again
        }
        check(same, "a window's rows equal plain decode's gate");
    }
    // a batch window: two slots' rows interleaved give each slot what its own window gives it
    for (int round = 0; round < 200; ++round) {
        const int window = 1 + (int) (rng() % 12);
        int rows[16]; int32_t tok[16];
        std::vector<int32_t> own[2];
        const int64_t r0[2] = {rng() % 2 ? kBiasGateFar : (int64_t) (1 + rng() % 14), rng() % 2 ? kBiasGateFar : (int64_t) (1 + rng() % 14)};
        const int S = 1 + (int) (rng() % 16);
        for (int t = 0; t < S; ++t) {
            rows[t] = (int) (rng() % 2);
            tok[t] = (rng() % 4 == 0) ? 7 : (int32_t) (rng() % V);
            own[rows[t]].push_back(tok[t]);
        }
        bool same = true;
        int seen[2] = {0, 0};
        for (int t = 0; t < S; ++t) {
            const int b = rows[t];
            const uint64_t solo = bias_gate_rows(r0[b], own[b].data(), (int) own[b].size(), listed.data(), V, window);
            same = same && bias_gate_slot_row_open(r0[b], rows, tok, t, listed.data(), V, window) == (((solo >> seen[b]) & 1) != 0);
            ++seen[b];
        }
        check(same, "a batch window's rows equal each slot's own window");
    }
    // the list file
    {
        std::vector<float> bias; std::vector<uint8_t> l; std::string err;
        check(parse_bias_list("# Han\n3\n 7 \r\n\n11 # three\n40", V, -4.0f, bias, l, err), "a list with comments and blank lines parses");
        check(bias.size() == (size_t) V && l.size() == (size_t) V && bias[3] == -4.0f && bias[7] == -4.0f && bias[11] == -4.0f && bias[40] == -4.0f &&
              bias[4] == 0.0f && l[3] == 1 && l[4] == 0, "listed tokens get the value, the others 0");
        check(parse_bias_list("3\n", V, -100.0f, bias, l, err) && std::isinf(bias[3]) && bias[3] < 0, "-100 is a ban");
        for (const char* bad : {"", "# only a comment\n", "3\n3\n", "50\n", "-1\n", "3:-4\n", "x\n", "1234567890\n"})
            check(!parse_bias_list(bad, V, -4.0f, bias, l, err) && bias.empty() && l.empty() && !err.empty(), "a bad list is refused");
        for (float bad : {0.0f, 1.0f, -100.5f, std::numeric_limits<float>::quiet_NaN()})
            check(!parse_bias_list("3\n", V, bad, bias, l, err), "a value that does not push down is refused");
        std::string all;
        for (int i = 0; i < V; ++i) all += std::to_string(i) + "\n";
        check(!parse_bias_list(all, V, -4.0f, bias, l, err), "the entire vocabulary is refused");
    }
    std::printf("bias_gate_test: %d checks, %d failed\n", checks, failed);
    return failed ? 1 : 0;
}
