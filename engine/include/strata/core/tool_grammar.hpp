// include/strata/core/tool_grammar.hpp - the tool-call grammar: a call the model writes is a call the request can run.
//
// Qwen's XML tool calls are text the model writes token by token:
//
//     <tool_call>
//     <function=NAME>
//     <parameter=PARAM>
//     VALUE
//     </parameter>
//     </function>
//     </tool_call>
//
// Nothing in plain sampling stops the model from naming a tool the request does not have, a parameter the tool does
// not take ("Commande" for "CommandLine"), from closing the call before a required parameter is written, or from
// ending the reply in the middle of a call.  The server could only read such a call as text (or not at all) and ask
// the model once more.  This grammar makes those picks impossible where they are made: inside a call, a pick whose
// bytes do not continue the call's form is drawn again from the tokens that do (core/verify.cpp, tg_fix_*).
//
// What it constrains, and only inside a call (it starts at the `<tool_call>` token):
//   - the opening `<function=` (whitespace before it allowed);
//   - the tool's name: one of the request's tools, then `>`;
//   - between parameters: `<parameter=` (while the tool has a parameter not yet written) or `</function>` (only once
//     every required parameter is written), whitespace before either;
//   - the parameter's name: one of the tool's parameters not yet written in this call, then `>` (any name without
//     `<`, `>` or a line break when the tool's schema names no parameters);
//   - after `</function>`: whitespace, then `</tool_call>` (its token, or the same text: the model writes either).
// Whitespace between the parts is allowed up to kWsMax bytes: a model whose own choice is refused cannot loop on it.
// A VALUE is free text up to `</parameter>`, but it cannot hold a special token (the end of the turn, another
// `<tool_call>`): the reply cannot end inside a call.  Outside a call nothing is constrained.
//
// The engine knows token ids, not text: --tool-grammar names a file with the bytes of every text token and the ids of
// the markers (tools/make_tool_grammar_vocab.py writes it from the tokenizer).  A request brings its tools as the key
// `tg=<hex>` (the server's spec, below).  Everything here is host arithmetic on token ids and bytes.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::core {

/// The vocabulary as the grammar reads it: the bytes of every text token, and the markers' ids.
struct ToolGrammarVocab {
    std::vector<std::string> bytes;   ///< by id: what a text token writes
    std::vector<uint8_t> text;        ///< by id: 1 = a text token, 0 = a special token (or an id the file does not name)
    int32_t call_open = -1;           ///< `<tool_call>`
    int32_t call_close = -1;          ///< `</tool_call>` (-1: the vocabulary writes it as text)
    int32_t turn_start = -1;          ///< `<|im_start|>`: where a turn begins (the tracker scans a prompt's last turn from it)
    bool on() const { return call_open >= 0 && !bytes.empty(); }
};

/// One request's tools: names, the parameters each takes, which are required.
struct ToolGrammarSpec {
    std::vector<std::string> names;   ///< the tools' names, in order (what a call's name is chosen from)
    struct Tool {
        std::string name;
        bool free = false;                ///< the schema names no parameters (or more than 64): any parameter name
        std::vector<std::string> params;
        uint64_t required = 0;            ///< bit j: params[j] is required
    };
    std::vector<Tool> tools;
};

enum class ToolGrammarMode : uint8_t { Out, Open, Name, Between, PName, Value, Close };

/// Where a reply is in the grammar: plain data (copied per row and per candidate token).
struct ToolGrammarState {
    ToolGrammarMode mode = ToolGrammarMode::Out;
    int32_t tool = -1;      ///< the call's tool (Between, PName, Value, Close)
    int32_t cand = -1;      ///< Name / Between / PName: a candidate the text so far is a prefix of (-1 = none yet)
    uint32_t len = 0;       ///< the characters of the literal / candidate written so far
    uint32_t vmatch = 0;    ///< Value: the characters of `</parameter>` written so far
    uint64_t used = 0;      ///< bit j: the call's tool's params[j] is written
    uint32_t ws = 0;        ///< whitespace bytes written where the form allows them (Open, Between, Close): at most kWsMax
    bool out() const { return mode == ToolGrammarMode::Out; }
};

namespace tg_detail {
inline constexpr const char kOpen[] = "<function=";
inline constexpr const char kParam[] = "<parameter=";
inline constexpr const char kFuncEnd[] = "</function>";
inline constexpr const char kParamEnd[] = "</parameter>";
inline constexpr const char kCallEnd[] = "</tool_call>";
inline constexpr uint32_t kOpenN = sizeof(kOpen) - 1, kParamN = sizeof(kParam) - 1, kFuncEndN = sizeof(kFuncEnd) - 1,
                          kParamEndN = sizeof(kParamEnd) - 1, kCallEndN = sizeof(kCallEnd) - 1;

inline bool ws(uint8_t c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }
/// The whitespace a call's form allows between its parts is a line break or two: a model that keeps writing it is looping
/// (its own choice refused), so past this many bytes it has to write the part itself.
inline constexpr uint32_t kWsMax = 16;
inline bool ws_ok(ToolGrammarState& s) { return ++s.ws <= kWsMax; }

inline uint64_t all_params(const ToolGrammarSpec::Tool& t) {
    const size_t n = t.params.size();
    return n >= 64 ? ~UINT64_C(0) : (UINT64_C(1) << n) - 1;
}

/// Character k of candidate j: a string followed by `>` (a name), or a plain literal.
struct Cands {
    const std::vector<std::string>* names = nullptr;   ///< names (each followed by `>`)
    const ToolGrammarSpec::Tool* tool = nullptr;      ///< PName: the tool (its params are the names)
    uint64_t skip = 0;                                ///< PName: the params already written
    int size(int j) const { return (int) (*names)[(size_t) j].size() + 1; }
    char at(int j, uint32_t k) const {
        const std::string& s = (*names)[(size_t) j];
        return k < s.size() ? s[k] : '>';
    }
    int count() const { return (int) names->size(); }
    bool ok(int j) const { return tool == nullptr || j >= 64 || ((skip >> j) & 1) == 0; }
};

/// One byte of a name: the candidate after it, or -1.  `cand`/`len` are the state's (cand -1 when len is 0).
inline int name_step(const Cands& c, int cand, uint32_t len, uint8_t b) {
    if (cand >= 0 && (int) len < c.size(cand) && (uint8_t) c.at(cand, len) == b) return cand;
    for (int j = 0; j < c.count(); ++j) {
        if (!c.ok(j) || (int) len >= c.size(j) || (uint8_t) c.at(j, len) != b) continue;
        bool same = true;
        for (uint32_t k = 0; k < len && same; ++k) same = c.at(j, k) == c.at(cand, k);
        if (same) return j;
    }
    return -1;
}

inline void enter_between(ToolGrammarState& s) {
    s.mode = ToolGrammarMode::Between;
    s.cand = -1;
    s.len = 0;
    s.ws = 0;
}
}  // namespace tg_detail

/// One byte of a reply inside a call; false = the call's form does not allow it here.
inline bool tool_grammar_byte(ToolGrammarState& s, uint8_t b, const ToolGrammarSpec& sp) {
    using namespace tg_detail;
    using M = ToolGrammarMode;
    switch (s.mode) {
    case M::Out:
        return true;
    case M::Open:
        if (s.len == 0 && ws(b)) return ws_ok(s);
        if ((uint8_t) kOpen[s.len] != b) return false;
        if (++s.len == kOpenN) { s.mode = M::Name; s.cand = -1; s.len = 0; }
        return true;
    case M::Name: {
        Cands c;
        c.names = &sp.names;
        const int j = name_step(c, s.cand, s.len, b);
        if (j < 0) return false;
        s.cand = j;
        if ((int) ++s.len == c.size(j)) {
            s.tool = j;
            s.used = 0;
            enter_between(s);
        }
        return true;
    }
    case M::Between: {
        if (s.tool < 0 || s.tool >= (int) sp.tools.size()) return false;
        const auto& t = sp.tools[(size_t) s.tool];
        if (s.len == 0 && ws(b)) return ws_ok(s);
        const bool can_param = t.free || (all_params(t) & ~s.used) != 0;
        const bool can_end = (t.required & ~s.used) == 0;
        // the two literals share their first byte `<`
        if (s.len == 0) {
            if (b != '<' || (!can_param && !can_end)) return false;
            s.len = 1;
            s.cand = -1;
            return true;
        }
        if (s.cand < 0) {   // the second byte picks the literal
            if (b == (uint8_t) kParam[1] && can_param) s.cand = 0;
            else if (b == (uint8_t) kFuncEnd[1] && can_end) s.cand = 1;
            else return false;
            s.len = 2;
            return true;
        }
        const char* lit = s.cand == 0 ? kParam : kFuncEnd;
        const uint32_t n = s.cand == 0 ? kParamN : kFuncEndN;
        if ((uint8_t) lit[s.len] != b) return false;
        if (++s.len == n) {
            if (s.cand == 0) { s.mode = M::PName; s.cand = -1; s.len = 0; }
            else { s.mode = M::Close; s.cand = -1; s.len = 0; s.ws = 0; }
        }
        return true;
    }
    case M::PName: {
        if (s.tool < 0 || s.tool >= (int) sp.tools.size()) return false;
        const auto& t = sp.tools[(size_t) s.tool];
        if (t.free) {
            if (b == '>') {
                if (s.len == 0) return false;
                s.mode = M::Value;
                s.vmatch = 0;
                return true;
            }
            if (b == '<' || b == '\n' || b == '\r') return false;
            ++s.len;
            return true;
        }
        Cands c;
        c.names = &t.params;
        c.tool = &t;
        c.skip = s.used;
        const int j = name_step(c, s.cand, s.len, b);
        if (j < 0) return false;
        s.cand = j;
        if ((int) ++s.len == c.size(j)) {
            if (j < 64) s.used |= UINT64_C(1) << j;
            s.mode = M::Value;
            s.vmatch = 0;
        }
        return true;
    }
    case M::Value:
        if ((uint8_t) kParamEnd[s.vmatch] == b) {
            if (++s.vmatch == kParamEndN) enter_between(s);
        } else {
            s.vmatch = b == '<' ? 1 : 0;   // (`<` appears in `</parameter>` only at its start)
        }
        return true;
    case M::Close:   // `</tool_call>`: its token (tool_grammar_step) or the same text, which the server reads alike
        if (s.len == 0 && ws(b)) return ws_ok(s);
        if ((uint8_t) kCallEnd[s.len] != b) return false;
        if (++s.len == kCallEndN) s = ToolGrammarState{};
        return true;
    }
    return false;
}

/// One token of a reply; false = the grammar does not allow it here (the state is then undefined).
inline bool tool_grammar_step(ToolGrammarState& s, int32_t tok, const ToolGrammarVocab& v, const ToolGrammarSpec& sp) {
    using M = ToolGrammarMode;
    if (s.mode == M::Out) {
        if (tok == v.call_open) {
            s = ToolGrammarState{};
            s.mode = M::Open;
        }
        return true;
    }
    if (tok < 0 || (size_t) tok >= v.text.size() || v.text[(size_t) tok] == 0) {   // a special token
        if (s.mode == M::Close && s.len == 0 && tok == v.call_close) {
            s = ToolGrammarState{};
            return true;
        }
        return false;
    }
    const std::string& bytes = v.bytes[(size_t) tok];
    for (unsigned char b : bytes) {
        if (!tool_grammar_byte(s, b, sp)) return false;
        if (s.mode == M::Out) return true;   // (the text closer ended the call: the rest of the token is free)
    }
    return true;
}

inline bool tool_grammar_allows(const ToolGrammarState& s, int32_t tok, const ToolGrammarVocab& v, const ToolGrammarSpec& sp) {
    ToolGrammarState c = s;
    return tool_grammar_step(c, tok, v, sp);
}

/// The bias that leaves only the allowed tokens: 0 for them, -inf for the rest (n_vocab floats).  Returns how many are
/// allowed (never 0 inside a call: every state has a one-byte way on).
inline int64_t tool_grammar_mask(const ToolGrammarState& s, const ToolGrammarVocab& v, const ToolGrammarSpec& sp,
                                 float* bias, int64_t n_vocab) {
    int64_t n = 0;
    for (int64_t i = 0; i < n_vocab; ++i) {
        const bool ok = tool_grammar_allows(s, (int32_t) i, v, sp);
        bias[i] = ok ? 0.0f : -INFINITY;
        n += ok;
    }
    return n;
}

/// For the log: a token as text, quoted and escaped (at most 40 bytes of it); a marker by its name.
inline std::string tool_grammar_token_text(int32_t tok, const ToolGrammarVocab& v) {
    if (tok >= 0 && tok == v.call_open) return "<tool_call>";
    if (tok >= 0 && tok == v.call_close) return "</tool_call>";
    if (tok < 0 || (size_t) tok >= v.bytes.size() || (size_t) tok >= v.text.size() || v.text[(size_t) tok] == 0)
        return "a special token";
    const std::string& b = v.bytes[(size_t) tok];
    std::string out = "\"";
    const size_t n = b.size() < 40 ? b.size() : 40;
    for (size_t i = 0; i < n; ++i) {
        const unsigned char c = (unsigned char) b[i];
        if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c == '"' || c == '\\') { out += '\\'; out += (char) c; }
        else if (c < 0x20 || c == 0x7f) {
            char h[8];
            std::snprintf(h, sizeof h, "\\x%02x", c);
            out += h;
        } else out += (char) c;   // (UTF-8 as it is)
    }
    out += n < b.size() ? "\"..." : "\"";
    return out;
}

/// For the log: where a state is in a call - the part being written, the tool, the parameter, the parameters written
/// so far and the required ones still missing.
inline std::string tool_grammar_where(const ToolGrammarState& s, const ToolGrammarSpec& sp) {
    using M = ToolGrammarMode;
    static const char* const kMode[] = {"out", "open", "name", "between", "parameter name", "value", "close"};
    std::string w = (unsigned) s.mode < 7 ? kMode[(unsigned) s.mode] : "?";
    w += " of a call";
    auto cut = [](const std::string& x, uint32_t len) { return x.substr(0, len < x.size() ? len : x.size()); };
    if (s.mode == M::Name && s.cand >= 0 && (size_t) s.cand < sp.names.size())
        w += ": the tool's name so far \"" + cut(sp.names[(size_t) s.cand], s.len) + "\"";
    if (s.tool < 0 || (size_t) s.tool >= sp.tools.size()) return w;
    const ToolGrammarSpec::Tool& t = sp.tools[(size_t) s.tool];
    w += ": tool " + t.name;
    const bool named = !t.free && s.cand >= 0 && (size_t) s.cand < t.params.size();
    if (s.mode == M::PName && named) w += ", the parameter's name so far \"" + cut(t.params[(size_t) s.cand], s.len) + "\"";
    if (s.mode == M::Value && named) w += ", parameter " + t.params[(size_t) s.cand];
    std::string written, missing;
    for (size_t j = 0; j < t.params.size() && j < 64; ++j) {
        const bool used = (s.used >> j) & 1, req = (t.required >> j) & 1;
        std::string& to = used ? written : missing;
        if (!used && !req) continue;
        if (to.size() > 160) continue;
        if (!to.empty()) to += ",";
        to += t.params[j];
    }
    w += "; written " + (written.empty() ? std::string("none") : written);
    if (!missing.empty()) w += "; required still " + missing;
    return w;
}

/// What a reply has written, kept from window to window by the serve loop.
struct ToolGrammarTrack {
    bool started = false;
    int64_t scanned = 0;
    ToolGrammarState st;
};
/// How far back the tracker looks for the turn's start (a forced call opened in the prompt, the earlier legs of the
/// same reply): the state the reply starts in.
inline constexpr int64_t kToolGrammarLookBack = INT64_C(1) << 20;

/// The state after ids[0..n), with the track brought up to n.  The scan starts at the last turn start
/// (`<|im_start|>`) before n: a call the prompt opens (a forced call, an earlier leg of this reply) goes on in the
/// reply.  A token the grammar does not allow (text it never constrained) puts the state back to Out.
inline ToolGrammarState tool_grammar_track(ToolGrammarTrack& g, const int32_t* ids, int64_t n, const ToolGrammarVocab& v,
                                           const ToolGrammarSpec& sp) {
    if (ids == nullptr || n <= 0) return ToolGrammarState{};
    if (!g.started || n < g.scanned) {
        g = ToolGrammarTrack{};
        g.started = true;
        const int64_t lo = n > kToolGrammarLookBack ? n - kToolGrammarLookBack : 0;
        g.scanned = n;
        if (v.turn_start >= 0)
            for (int64_t k = n; k > lo; --k)
                if (ids[k - 1] == v.turn_start) { g.scanned = k; break; }
    }
    for (int64_t i = g.scanned; i < n; ++i)
        if (!tool_grammar_step(g.st, ids[i], v, sp)) g.st = ToolGrammarState{};
    g.scanned = n;
    return g.st;
}

// ---- the files

inline int tg_hex(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

inline bool tg_unhex(const std::string& h, std::string& out) {
    if (h.size() % 2) return false;
    out.clear();
    out.reserve(h.size() / 2);
    for (size_t i = 0; i < h.size(); i += 2) {
        const int a = tg_hex(h[i]), b = tg_hex(h[i + 1]);
        if (a < 0 || b < 0) return false;
        out.push_back((char) (a * 16 + b));
    }
    return true;
}

/// --tool-grammar FILE: `open <id>`, `close <id>`, `turn <id>` and one `<id> <hex bytes>` line per text token; `#`
/// starts a comment.  An id the file does not name is a special token.
inline bool load_tool_grammar_vocab(const std::string& path, int64_t n_vocab, ToolGrammarVocab& v, std::string& err) {
    v = ToolGrammarVocab{};
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) { err = "cannot open " + path; return false; }
    v.bytes.assign((size_t) n_vocab, std::string());
    v.text.assign((size_t) n_vocab, 0);
    std::string line;
    int64_t n_text = 0, lineno = 0;
    bool ok = true;
    for (int ch;;) {
        line.clear();
        while ((ch = std::fgetc(f)) != EOF && ch != '\n') line.push_back((char) ch);
        if (ch == EOF && line.empty()) break;
        ++lineno;
        if (line.empty() || line[0] == '#') continue;
        const size_t sp = line.find(' ');
        if (sp == std::string::npos) { err = path + ":" + std::to_string(lineno) + ": expected two fields"; ok = false; break; }
        const std::string a = line.substr(0, sp), b = line.substr(sp + 1);
        if (a == "open" || a == "close" || a == "turn") {
            const long long id = std::atoll(b.c_str());
            if (id < 0 || id >= n_vocab) { err = path + ": " + a + " id out of the vocabulary"; ok = false; break; }
            (a == "open" ? v.call_open : a == "close" ? v.call_close : v.turn_start) = (int32_t) id;
            continue;
        }
        char* e = nullptr;
        const long long id = std::strtoll(a.c_str(), &e, 10);
        if (e == a.c_str() || *e != '\0' || id < 0 || id >= n_vocab) {
            err = path + ":" + std::to_string(lineno) + ": bad token id"; ok = false; break;
        }
        std::string bytes;
        if (!tg_unhex(b, bytes)) { err = path + ":" + std::to_string(lineno) + ": bad hex"; ok = false; break; }
        v.bytes[(size_t) id] = std::move(bytes);
        v.text[(size_t) id] = 1;
        ++n_text;
    }
    std::fclose(f);
    if (!ok) return false;
    if (v.call_open < 0 || n_text == 0) { err = path + ": no `open` line or no text tokens"; return false; }
    if (v.call_open >= 0) v.text[(size_t) v.call_open] = 0;
    if (v.call_close >= 0) v.text[(size_t) v.call_close] = 0;
    if (v.turn_start >= 0) v.text[(size_t) v.turn_start] = 0;
    return true;
}

/// A request's `tg=<hex>`: the hex of lines, one per tool, of tab-separated fields: the name, then `*` (any parameter
/// name) or one field per parameter, `1` or `0` (required or not) before its name.
inline bool parse_tool_grammar_spec(const std::string& hex, ToolGrammarSpec& sp, std::string& err) {
    sp = ToolGrammarSpec{};
    std::string text;
    if (!tg_unhex(hex, text)) { err = "tg: not hex"; return false; }
    size_t p = 0;
    while (p < text.size()) {
        size_t e = text.find('\n', p);
        if (e == std::string::npos) e = text.size();
        const std::string line = text.substr(p, e - p);
        p = e + 1;
        if (line.empty()) continue;
        ToolGrammarSpec::Tool t;
        size_t q = 0, f = 0;
        while (q <= line.size()) {
            size_t te = line.find('\t', q);
            if (te == std::string::npos) te = line.size();
            const std::string field = line.substr(q, te - q);
            q = te + 1;
            if (f++ == 0) { t.name = field; continue; }
            if (field == "*") { t.free = true; continue; }
            if (field.size() < 2 || (field[0] != '0' && field[0] != '1')) { err = "tg: bad parameter field"; return false; }
            if (field[0] == '1' && t.params.size() < 64) t.required |= UINT64_C(1) << t.params.size();
            t.params.push_back(field.substr(1));
        }
        if (t.name.empty() || t.name.find('>') != std::string::npos) { err = "tg: bad tool name"; return false; }
        if (t.params.empty() || t.params.size() > 64) { t.free = true; t.required = 0; }
        for (const auto& pn : t.params)
            if (pn.empty() || pn.find('>') != std::string::npos) { t.free = true; t.required = 0; }
        sp.names.push_back(t.name);
        sp.tools.push_back(std::move(t));
    }
    if (sp.tools.empty()) { err = "tg: no tools"; return false; }
    return true;
}

}  // namespace strata::core
