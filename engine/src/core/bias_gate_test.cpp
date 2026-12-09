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
    // the reasoning is never biased: every pick between the markers is open, and the answer starts closed
    {
        const BiasGateMarks mk{48, 49};
        const int32_t win[] = {48, 3, 5, 49, 5, 7, 5, 5, 5};   // <think> H x </think> x H x x x
        const uint64_t open = bias_gate_rows(kBiasGateFar, win, 9, listed.data(), V, 2, mk);
        check(open == 0b001100111, "open inside the reasoning, closed after it until a listed token of the answer");
        check(bias_gate_rows(kBiasGateFar, win, 9, listed.data(), V, 2) == 0b001100110, "without markers the same tokens are an ordinary reply");
        check(bias_gate_step(kBiasGateThinking, 3, listed.data(), V, mk) == kBiasGateThinking, "a listed token inside the reasoning does not start a reach");
        check(bias_gate_step(kBiasGateThinking, 49, listed.data(), V, mk) == kBiasGateFar, "the end marker closes the gate");
        check(bias_gate_step(5, 48, listed.data(), V, mk) == kBiasGateThinking, "the open marker opens it, wherever it is fed");
        check(bias_gate_open(kBiasGateThinking, 0), "reach 0 is open even with no window");
    }
    // the serve loop's track against the definition: a random reply with reasoning, consumed window by window
    for (int round = 0; round < 300; ++round) {
        const BiasGateMarks mk{48, 49};
        const int window = (int) (rng() % 24);   // 0 too: the reasoning is still unbiased
        const size_t P = 20 + rng() % 30;        // the prompt, then the reply
        std::vector<int32_t> ids(P);
        for (auto& t : ids) t = (int32_t) (rng() % 40);
        const int kind = (int) (rng() % 3);      // the template ends with <think>, with <think> x </think>, or with neither
        if (kind == 0) ids[P - 1] = 48;
        if (kind == 1) { ids[P - 3] = 48; ids[P - 1] = 49; }
        const int64_t reply0 = (int64_t) P - (rng() % 2);   // the last prompt token may be the fed-back head
        const size_t N = P + 1 + rng() % 200;
        bool ended = kind != 0;
        while (ids.size() < N) {
            int32_t t = (rng() % 7 == 0) ? kListed[rng() % 4] : (int32_t) (rng() % 40);
            if (!ended && rng() % 25 == 0) { t = 49; ended = true; }
            ids.push_back(t);
        }
        // the definition: walk every token from the look-back on
        std::vector<uint8_t> want(N + 1, 0);
        {
            bool thinking = false;
            int64_t c0 = reply0;
            for (int64_t i = std::max<int64_t>(0, reply0 - kBiasGateLookBack); i <= (int64_t) N; ++i) {
                if (i >= reply0) {   // the pick after ids[0..i)
                    bool open = thinking;
                    for (int64_t back = 1; !open && back <= window && i - back >= c0; ++back) open = listed[(size_t) ids[(size_t) (i - back)]] != 0;
                    want[(size_t) i] = open;
                }
                if (i == (int64_t) N) break;
                if (ids[(size_t) i] == 48) thinking = true;
                else if (thinking && ids[(size_t) i] == 49) { thinking = false; c0 = std::max(c0, i + 1); }
            }
        }
        BiasGateTrack g;
        bool same = true;
        size_t c = (size_t) reply0;
        while (c < N) {
            const int Tw = (int) std::min<size_t>(1 + rng() % 16, N - c);
            const int64_t reach0 = bias_gate_track_reach(g, ids.data(), (int64_t) c, reply0, listed.data(), V, window, mk);
            const uint64_t open = bias_gate_rows(reach0, ids.data() + c, Tw, listed.data(), V, window, mk);
            for (int t = 0; t < Tw; ++t) same = same && (((open >> t) & 1) != 0) == (want[c + (size_t) t + 1] != 0);
            c += 1 + rng() % (size_t) Tw;
        }
        check(same, "the track and the window rows equal the definition with reasoning markers");
        BiasGateTrack early;
        check(bias_gate_track_reach(early, ids.data(), reply0 - 1, reply0, listed.data(), V, window, mk) == kBiasGateFar && !early.started,
              "a state that has not reached its reply is closed and not tracked");
    }
    // the list file
    {
        std::vector<float> bias; std::vector<uint8_t> l; std::string err; BiasGateMarks mk;
        check(parse_bias_list("# Han\nthink 48 49\n3\n", V, -4.0f, bias, l, mk, err) && mk.on() && mk.think_open == 48 && mk.think_end == 49,
              "the think line names the reasoning markers");
        for (const char* bad : {"think 48\n3\n", "think 48 48\n3\n", "think 48 50\n3\n", "think 3 49\n3\n", "think 48 49\nthink 48 49\n3\n", "think a b\n3\n", "think 48 49 1\n3\n"})
            check(!parse_bias_list(bad, V, -4.0f, bias, l, mk, err) && !mk.on(), "a bad think line is refused");
        check(parse_bias_list("# Han\n3\n 7 \r\n\n11 # three\n40", V, -4.0f, bias, l, mk, err) && !mk.on(), "a list with comments and blank lines parses");
        check(bias.size() == (size_t) V && l.size() == (size_t) V && bias[3] == -4.0f && bias[7] == -4.0f && bias[11] == -4.0f && bias[40] == -4.0f &&
              bias[4] == 0.0f && l[3] == 1 && l[4] == 0, "listed tokens get the value, the others 0");
        check(parse_bias_list("3\n", V, -100.0f, bias, l, mk, err) && std::isinf(bias[3]) && bias[3] < 0, "-100 is a ban");
        for (const char* bad : {"", "# only a comment\n", "3\n3\n", "50\n", "-1\n", "3:-4\n", "x\n", "1234567890\n"})
            check(!parse_bias_list(bad, V, -4.0f, bias, l, mk, err) && bias.empty() && l.empty() && !err.empty(), "a bad list is refused");
        for (float bad : {0.0f, 1.0f, -100.5f, std::numeric_limits<float>::quiet_NaN()})
            check(!parse_bias_list("3\n", V, bad, bias, l, mk, err), "a value that does not push down is refused");
        std::string all;
        for (int i = 0; i < V; ++i) all += std::to_string(i) + "\n";
        check(!parse_bias_list(all, V, -4.0f, bias, l, mk, err), "the entire vocabulary is refused");
    }
    std::printf("bias_gate_test: %d checks, %d failed\n", checks, failed);
    return failed ? 1 : 0;
}
