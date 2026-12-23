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
| `strata serve: conversation cache: spilled N tokens to the SSD tier (<why>) in T ms; on SSD n, x MiB; wrote W MiB: K/V blocks a to b of C cells each (the first a are conv-M's, unchanged); k of its c checkpoints written, h already on the SSD` | a conversation left RAM for the SSD tier | what the write took: `W` is what went to the disk; `a` blocks were already there in an earlier copy (`all b K/V blocks (no earlier copy holds its start)` when none) |
| `strata serve: conversation cache: parked N tokens straight to the SSD tier (its S MiB snapshot is more than the RAM tier holds) in T ms, the session waiting; ...` | a conversation too big for the RAM tier leaves the session | it was kept on the SSD instead of lost; `T` is how long the next request waited for it |
| `strata serve: conversation cache: read N tokens back from the SSD tier in T ms (this prompt starts with K of them; M MiB from F files, every K/V block checked); ...` | a prompt resumes from the SSD tier | the read: its size, how many files held it |
| `strata serve: conversation cache: the SSD tier dropped conv-N (T tokens, M MiB): <why>` | a write to the SSD tier removed an entry | which conversation left the tier: an older copy of a conversation that went on, the least recently used, or one the image just written holds in full |
| `strata serve: expert use (<why>): N of M experts were never called since <time> (P%; C of them in the cache), A never in an answer; T calls in answers: 50% go to a experts, 90% to b, 99% to c; the experts in the cache now took S% of them; every expert is listed in <file>` | the engine runs with `--expert-use-log <file>`: every 10 minutes between requests, and at the stop | which experts the cache could do without, and how large it has to be: the file lists the never-called ones by layer, then every expert's calls in answers and in prompts (kept across restarts) |
| `strata serve: stop asked at <time>` | the server asks the engine to stop | where the stop's writes (the RAM tier going to the SSD tier) begin |
| `strata: crash report on (STRATA_CRASH_BT): a fatal signal writes the call stack to <where>` | the engine starts with `STRATA_CRASH_BT=1` (or `=PATH`) | the crash report below is armed |
| `strata: fatal signal N (<name>), address A (an abort: no address), thread T; call stack (addr2line -f -C -i -e <binary> <offset>):`, then one `<binary>(+0xOFFSET) [0xADDR]` line per frame | the engine dies by a segfault, a bus error or an abort (an uncaught exception such as `std::bad_alloc` aborts after the runtime's `terminate called after throwing ...` line) | where it died: `addr2line -f -C -i -e <the engine binary> 0xOFFSET` names each frame's function and line; the address says what a segfault touched (near 0: a null pointer) |
| `strata serve: standing bias: N of V tokens at X, off for G tokens after a listed token of the answer; the reasoning is not biased; from <file>; ...` | the engine starts with `--bias-file` | the standing bias is loaded ([STANDING_BIAS.md](STANDING_BIAS.md)); no such line = the server runs without it |
| `strata serve: this request runs without the standing bias (<why>)` | a request with its own `logit_bias`, or with `"standing_bias": false` | the exception; every other request runs under it |
