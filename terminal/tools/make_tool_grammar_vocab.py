"""Write the vocabulary file of the engine's tool-call grammar (--tool-grammar, engine/include/strata/core/tool_grammar.hpp).

    python tools/make_tool_grammar_vocab.py --tokenizer <the config's "tokenizer" folder> --out tool-grammar.vocab

The engine knows token ids; the grammar reads the text a call is written in.  The file gives the bytes of every text
token (`<id> <hex>`) and the ids of the markers: `open` (<tool_call>), `close` (</tool_call>) and `turn` (<|im_start|>).
Control and user-defined tokens are not listed: inside a call the grammar refuses them (but for `close` where it ends the
call), so a reply cannot end, or open another call, in the middle of one.
"""
import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_bias_list import load_tokens, token_bytes   # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tokenizer", type=Path, required=True, help='the folder the server config names as "tokenizer"')
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    tokens, types = load_tokens(a.tokenizer)
    index = {t: i for i, t in enumerate(tokens)}
    marks = {"open": "<tool_call>", "close": "</tool_call>", "turn": "<|im_start|>"}
    if marks["open"] not in index:
        print("the vocabulary has no <tool_call> token: no tool-call grammar for this model", file=sys.stderr)
        return 1
    special = {index[m] for m in marks.values() if m in index}
    lines, n = [], 0
    for i, token in enumerate(tokens):
        if i in special or (types and i < len(types) and types[i] in (3, 4)):
            continue
        b = token_bytes(token)
        if b is None or not b:
            continue
        lines.append(f"{i} {b.hex()}\n")
        n += 1
    digest = hashlib.sha256((a.tokenizer / "vocab.json").read_bytes()).hexdigest()[:16]
    head = (f"# strata tool-call grammar vocabulary: {n} text tokens of {len(tokens)}\n"
            f"# vocab.json sha256 {digest}; made by tools/make_tool_grammar_vocab.py\n"
            + "".join(f"{k} {index[m]}\n" for k, m in marks.items() if m in index))
    tmp = a.out.with_name(a.out.name + ".tmp")
    tmp.write_text(head + "".join(lines), encoding="ascii")
    tmp.replace(a.out)
    print(f"{a.out}: {n} text tokens; " + ", ".join(f"{k} {index[m]}" for k, m in marks.items() if m in index))
    return 0


if __name__ == "__main__":
    sys.exit(main())
