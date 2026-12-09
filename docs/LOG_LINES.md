# The lines that place a request in the logs

Two logs: the engine's (the config's `"log"`, the engine's stderr) and the server's own output (`[strata] ...`, the
terminal or the service's journal). The engine's lines carry no time of their own, so the lines below say it; every line
between two of them is placed in time. None of them holds a prompt's or a reply's text: counts, ids and settings only.

## The server's output

| Line | When | What it is for |
|---|---|---|
| `[strata] request <id> (<response id>): prompt N tokens, thinking on/off, effort E, T tools, up to M new tokens` | a request arrives | `<response id>` is the `id` of the response the client gets (`chatcmpl-...`, `msg_...`): a client's or a proxy's log finds the request here |
| `[strata] request <id> (<response id>) ended: <finish>; prompt N tokens = R reused + D read in S s; G tokens out; first token after F s; T s since it arrived` | it ends | the whole account of one request on one line; `T` includes the wait for a slot |
| `[strata] the log was over its size limit ...` | the server starts | the engine log was over `"log_max_mb"` (64 by default; 0: never) and is now `<log>.1` |

## The engine's log

| Line | When | What it is for |
|---|---|---|
| `strata serve: request at <time> for slot B: prompt N tokens; the start it has in the session A, a slot B, the RAM tier C, the SSD tier D; it starts from <place>, K tokens` | the engine has chosen where the request starts | what each place that holds conversations offered this prompt, and which was taken |
| `strata serve: conversation cache: X of this prompt's N tokens are read. The nearest held conversation (<where>, T tokens) has the same first K tokens; at token K it has id P and the prompt has id Q. The start that could be reused is S tokens` | 4096 tokens or more are read | why a long read happened. `K` small: the prompt was rendered with another header (a template's reasoning effort, a changed system prompt). `K` large and `S` small: the conversation is held, but no saved state is near where the two part |
| `strata serve: request ended at <time>: host RAM available A MiB, CUDA0 free V MiB; RAM tier n conversations, x MiB; SSD tier m conversations, y MiB` | after the request's summary line | the memory a request leaves, request by request |
| `strata batch: slot B ended at <time>: G tokens in S ms (R tok/s), <finish>; drafts accepted a of o; it holds H tokens` | a slot's reply ends | a batch slot's reply (the request's summary line is written at its admission, before the reply) |
| `strata serve: conversation cache: the SSD tier dropped conv-N (T tokens, M MiB): <why>` | a write to the SSD tier removed an entry | which conversation left the tier: an older copy of a conversation that went on, the least recently used, or one the image just written holds in full |
| `strata serve: stop asked at <time>` | the server asks the engine to stop | where the stop's writes (the RAM tier going to the SSD tier) begin |
| `strata serve: standing bias: N of V tokens at X, off for G tokens after a listed token of the answer; the reasoning is not biased; from <file>; ...` | the engine starts with `--bias-file` | the standing bias is loaded ([STANDING_BIAS.md](STANDING_BIAS.md)); no such line = the server runs without it |
| `strata serve: this request runs without the standing bias (<why>)` | a request with its own `logit_bias`, or with `"standing_bias": false` | the exception; every other request runs under it |
