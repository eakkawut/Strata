// include/strata/core/bias_gate.hpp - the gate of the server's standing logit bias (--bias-file).
//
// A standing bias pushes a list of tokens down in every reply: the tokens of a script the model slips into when it
// should not (Han characters in a Thai answer).  Applied to every pick it would also damage the replies that are
// meant to be in that script: inside Chinese text nearly every token is on the list, so the penalty would move
// probability to the few tokens that are not (punctuation, the end of the reply) at every step.
//
// The gate keeps the penalty to the ENTRY into the script.  A pick is "open" - drawn without the bias - when one of
// the `window` reply tokens before it is on the list: the reply is already writing the script, so the model's own
// distribution stands.  Every other pick is drawn with the bias.  A slip has to get past the penalty; a reply that is
// meant to be in the script pays it at its first token (where the model is sure) and is free from there on.
//
// "Reach" is the distance from a pick back to the reply's last listed token: 1 when the token just before the pick is
// listed, 2 for the one before it, and so on.  A pick is open when reach <= window.  Only the reply counts: the prompt
// (a tool result in Chinese, an earlier turn) does not open the gate.
//
// THE REASONING IS NOT BIASED.  Between the template's reasoning markers (`think_open` .. `think_end`, when the list
// names them) every pick is open: reach 0.  The bias is about the text a reader gets; the model's reasoning is drawn
// from its own distribution, token for token what it is without the option.  The answer starts closed: listed tokens
// inside the reasoning do not open the gate for it.
//
// Everything here is host arithmetic on token ids, so a verify window's rows get exactly the gate plain decode would
// give them (row t follows the window's tokens 0..t, like `penalty_rows`).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace strata::core {

/// "No listed token within the window": any value above every window works, and it must survive `kVerifyMaxT` steps.
inline constexpr int64_t kBiasGateFar = INT64_C(1) << 40;
/// The widest gate: the tail a caller has to hand to `bias_gate_reach` is at most this long.
inline constexpr int kBiasGateMaxWindow = 4096;

/// The reach of every pick inside the reasoning: open, whatever the window.
inline constexpr int64_t kBiasGateThinking = 0;

/// The template's reasoning markers as token ids; -1 = the list names none and the reasoning is biased like the answer.
struct BiasGateMarks {
    int32_t think_open = -1;
    int32_t think_end = -1;
    bool on() const { return think_open >= 0 && think_end >= 0; }
};

inline bool bias_gate_listed(int32_t token, const uint8_t* listed, int64_t n_vocab) {
    return token >= 0 && (int64_t) token < n_vocab && listed[token] != 0;
}

/// The reach of a pick that follows `tail[0..n)` (the reply so far, most recent token LAST).
inline int64_t bias_gate_reach(const int32_t* tail, int64_t n, const uint8_t* listed, int64_t n_vocab, int window) {
    if (tail == nullptr || listed == nullptr || window <= 0) return kBiasGateFar;
    for (int64_t back = 1; back <= n && back <= (int64_t) window; ++back)
        if (bias_gate_listed(tail[n - back], listed, n_vocab)) return back;
    return kBiasGateFar;
}

/// The reach after one more token: `reach` belonged to the pick BEFORE `token`, the result to the pick after it.
inline int64_t bias_gate_step(int64_t reach, int32_t token, const uint8_t* listed, int64_t n_vocab,
                              BiasGateMarks marks = {}) {
    if (marks.on()) {
        if (token == marks.think_open) return kBiasGateThinking;                      // the reasoning begins
        if (reach == kBiasGateThinking) return token == marks.think_end ? kBiasGateFar : kBiasGateThinking;   // the answer starts closed
    }
    if (bias_gate_listed(token, listed, n_vocab)) return 1;
    return reach >= kBiasGateFar ? kBiasGateFar : reach + 1;
}

inline bool bias_gate_open(int64_t reach, int window) { return reach <= (int64_t) window; }

/// The open rows of one verify window, bit t for row t (T <= 64).  `reach0` is the reach of a pick right after the
/// reply the state has consumed (`bias_gate_reach` of that tail); `tokens[0]` is the fed-back head and
/// `tokens[1..T)` the drafts, so row t - the pick after `tokens[t]` - steps through tokens 0..t.
inline uint64_t bias_gate_rows(int64_t reach0, const int32_t* tokens, int T, const uint8_t* listed, int64_t n_vocab,
                               int window, BiasGateMarks marks = {}) {
    uint64_t open = 0;
    int64_t reach = reach0;
    for (int t = 0; t < T && t < 64; ++t) {
        reach = bias_gate_step(reach, tokens[t], listed, n_vocab, marks);
        if (bias_gate_open(reach, window)) open |= UINT64_C(1) << t;
    }
    return open;
}

/// The same for row `t` of a batch window: rows of several slots share it (`rows[u]` is the slot of row u), and row
/// t steps through its own slot's tokens in rows 0..t.  `reach0` belongs to the slot of row t.
inline bool bias_gate_slot_row_open(int64_t reach0, const int* rows, const int32_t* tokens, int t,
                                    const uint8_t* listed, int64_t n_vocab, int window, BiasGateMarks marks = {}) {
    int64_t reach = reach0;
    for (int u = 0; u <= t; ++u)
        if (rows[u] == rows[t]) reach = bias_gate_step(reach, tokens[u], listed, n_vocab, marks);
    return bias_gate_open(reach, window);
}

/// What a request's reply has done so far, kept by the serve loop from window to window: whether it is inside its
/// reasoning, and where its answer began.  `ids[0..n)` is what the state has consumed (the fed-back head is not in it).
struct BiasGateTrack {
    bool started = false;
    bool thinking = false;
    int64_t content0 = 0;   ///< the answer's first token: only ids[content0..) can open the gate
    int64_t scanned = 0;
};
/// How far before the reply's start the template's reasoning marker can stand (`<think>` and a line break, or an
/// empty reasoning block when reasoning is off).
inline constexpr int64_t kBiasGateLookBack = 16;

/// The reach of the pick after ids[0..n), with the track brought up to n.  `reply0` is where the reply starts in
/// `ids`; before the state reaches it (a slot still reading its prompt) the pick is closed and nothing is tracked.
inline int64_t bias_gate_track_reach(BiasGateTrack& g, const int32_t* ids, int64_t n, int64_t reply0, const uint8_t* listed,
                                     int64_t n_vocab, int window, BiasGateMarks marks) {
    if (n < reply0) return kBiasGateFar;
    if (!g.started || n < g.scanned) {   // the first window of this reply (or the state was cut back): the markers just before it
        g = BiasGateTrack{};
        g.started = true;
        g.content0 = reply0 < 0 ? 0 : reply0;
        g.scanned = reply0 > kBiasGateLookBack ? reply0 - kBiasGateLookBack : 0;
    }
    if (marks.on())
        for (int64_t i = g.scanned; i < n; ++i) {
            if (ids[i] == marks.think_open) g.thinking = true;
            else if (g.thinking && ids[i] == marks.think_end) {
                g.thinking = false;
                g.content0 = i + 1 > g.content0 ? i + 1 : g.content0;
            }
        }
    g.scanned = n;
    if (g.thinking) return kBiasGateThinking;
    const int64_t from = n - (int64_t) window > g.content0 ? n - (int64_t) window : g.content0;
    return from >= n ? kBiasGateFar : bias_gate_reach(ids + from, n - from, listed, n_vocab, window);
}

/// The standing bias from its list (the text of --bias-file): one token id per line, `#` starts a comment, blank
/// lines are skipped.  Every listed token gets `value` (--bias-value: below 0, down to -100; -100 is a ban, as in a
/// request's logit_bias).  `bias` is the n_vocab array the sampler adds, `listed` the gate's membership bytes.
/// A line `think <open id> <end id>` names the template's reasoning markers: the reasoning is then left unbiased.
inline bool parse_bias_list(const std::string& text, int vocab, float value, std::vector<float>& bias,
                            std::vector<uint8_t>& listed, BiasGateMarks& marks, std::string& error) {
    bias.clear();
    listed.clear();
    marks = BiasGateMarks{};
    BiasGateMarks m;
    if (vocab <= 0) { error = "the bias list needs the model's vocabulary size"; return false; }
    if (!std::isfinite(value) || value >= 0.0f || value < -100.0f) {
        error = "the bias value must be below 0 and not below -100 (-100 bans the listed tokens)"; return false;
    }
    std::vector<float> b((size_t) vocab, 0.0f);
    std::vector<uint8_t> l((size_t) vocab, 0);
    const float v = value == -100.0f ? -std::numeric_limits<float>::infinity() : value;
    size_t n = 0, line_no = 0, at = 0;
    while (at < text.size()) {
        size_t end = text.find('\n', at);
        if (end == std::string::npos) end = text.size();
        std::string line = text.substr(at, end - at);
        at = end + 1;
        ++line_no;
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line.erase(hash);
        const size_t first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos) continue;
        const size_t last = line.find_last_not_of(" \t\r");
        line = line.substr(first, last - first + 1);
        if (line.compare(0, 6, "think ") == 0) {
            char* end = nullptr;
            const char* p = line.c_str() + 6;
            const long a = std::strtol(p, &end, 10);
            const bool one = end != p && *end == ' ';
            p = end;
            const long b = one ? std::strtol(p, &end, 10) : -1;
            if (!one || end == p || *end != '\0' || a < 0 || b < 0 || a >= (long) vocab || b >= (long) vocab || a == b || m.on()) {
                error = "the bias list's line " + std::to_string(line_no) + " is not `think <open id> <end id>` (two tokens of the vocabulary, once)";
                return false;
            }
            m.think_open = (int32_t) a;
            m.think_end = (int32_t) b;
            continue;
        }
        if (line.find_first_not_of("0123456789") != std::string::npos || line.size() > 9) {
            error = "the bias list's line " + std::to_string(line_no) + " is not a token id"; return false;
        }
        const long id = std::strtol(line.c_str(), nullptr, 10);
        if (id >= (long) vocab) {
            error = "the bias list's line " + std::to_string(line_no) + " names a token outside the vocabulary"; return false;
        }
        if (l[(size_t) id]) {
            error = "the bias list names token " + std::to_string(id) + " twice"; return false;
        }
        l[(size_t) id] = 1;
        b[(size_t) id] = v;
        ++n;
    }
    if (n == 0) { error = "the bias list is empty"; return false; }
    if (n == (size_t) vocab) { error = "the bias list holds the entire vocabulary"; return false; }
    if (m.on() && (l[(size_t) m.think_open] || l[(size_t) m.think_end])) { error = "the bias list holds a reasoning marker"; return false; }
    bias = std::move(b);
    listed = std::move(l);
    marks = m;
    return true;
}

} // namespace strata::core
