# The standing bias

A server-wide logit bias with a gate, for a model that slips into a script it should not be writing: Han characters
in the middle of a Thai or English answer. It is an engine option; nothing is on by default.

```
--bias-file han.bias     the listed tokens: one id per line (# comments, blank lines)
--bias-value -4          the logit bias each listed token gets (below 0; -100 bans it)
--bias-gate 32           a listed token in the reply keeps the bias off for the next 32 tokens (default 32; 0 = no gate)
```

Put them in the server config's `"args"`. Make the list from the model's own tokenizer:

```
python terminal/tools/make_bias_list.py --tokenizer <the config's "tokenizer" folder> --script han --out han.bias
```

## What it does

Every reply that brings no `logit_bias` of its own is sampled with the list's tokens pushed down by `--bias-value`.
A request's own `logit_bias` replaces it for that request, and `"standing_bias": false` in a request body runs that
request without it (the engine log says so for such a request).

**The gate.** A plain bias would also damage the replies that are *meant* to use the listed tokens. Inside Chinese text
nearly every token is on the list, so at every step the penalty would move probability to the few tokens that are not:
punctuation, a switch of language, the end of the reply. The gate keeps the penalty to the *entry*: a pick is drawn
without the bias when one of the `--bias-gate` reply tokens before it is a listed token. A slip has to get past the
penalty at its first character. A translation into Chinese pays it once, where the model is sure, and is then drawn
from the model's own distribution.

**The reasoning is not biased.** When the list names the template's reasoning markers (`make_bias_list.py` writes
`think <open id> <end id>` when `<think>` and `</think>` are single tokens), every pick between them is drawn without
the bias: the model reasons exactly as it does without the option, and the bias governs only the text a reader gets.
The answer starts closed: listed tokens inside the reasoning do not open the gate for it.

Only the answer opens the gate. The prompt does not: a tool result in Chinese or an earlier turn leaves the next
answer's first Han token under the bias.

## What it does not change

- **Tokens that are not on the list.** A pick whose chosen token is not listed sees the other tokens with the same
  logits as before; only the listed ones are lower. A greedy reply (temperature 0) that never would have picked a
  listed token is the same reply, token for token.
- **The prompt cache.** The bias is applied at the sampler; the prompt, its tokens and the cached state are the same.
- **The reasoning** (see above), token for token.
- **Speed.** The request line is unchanged (the list lives in the engine), a request uploads the same array it
  would for a `logit_bias` of its own, and the gate is a few host comparisons per window. Drafts are verified as
  before; a draft that proposes a listed token outside the gate is usually rejected, which is the point. A greedy
  request (temperature 0, no penalties) stays on the path of a request without a bias: its picks are the window's own
  argmax tokens, and a row goes through the sampler only when its argmax is a listed token where the gate is closed.

## Exactness

The gate is host arithmetic on token ids (`engine/include/strata/core/bias_gate.hpp`): row *t* of a verify window
gets the gate plain decode would give the pick after the window's tokens 0..*t*, so drafting and batching cannot
change which picks are biased. A window whose rows are partly open is drawn with the bias and its open rows are drawn
again without it; a row's draw depends only on its own logits, history row and position, so the second draw is what a
window of those rows alone would draw. `bias_gate_test` checks the rows against the definition for random replies cut
into random windows, and a batch window's rows against each slot's own window.

Covered: the CUDA single-request path (`Verifier::run`) and the batch slots (`sample_rows`, `slot_row_draw`). Not
covered: the Metal single-request window and the second verifier of a two-card pipeline (`--pipeline-windows`), where
the bias applies to every pick as a plain `logit_bias` does. The greedy shortcut is CUDA only.

## Choosing the numbers

`--bias-value` is a logit offset before the temperature: with temperature *T* a listed token's odds against the rest
drop by e^(value/T). Too small and slips still pass; too large and a reply that should start in the script is pushed
to another opening. Measure both on the model in use: the share of answers with a listed character on prompts that
should have none, and whether prompts that ask for the script (translate into Chinese, quote this Chinese title)
still give it. `--bias-gate` only has to cover the gaps inside text of the script (a romanisation in brackets, a
number, a short gloss between two Chinese phrases).
