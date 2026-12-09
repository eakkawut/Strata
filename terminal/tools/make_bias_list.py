"""Write the token list of the engine's standing bias (--bias-file, docs/STANDING_BIAS.md).

    python tools/make_bias_list.py --tokenizer <the config's "tokenizer" folder> --script han --out han.bias

The list is every token of the model's vocabulary that writes the script: one id per line.  The engine gives each of
them --bias-value in every reply that brings no logit_bias of its own, gated by --bias-gate.

han: a token is listed when its bytes hold a Han character, or end inside one.  A token is bytes, not characters: a
rare character is spelled with several tokens, and the first of them ends in the middle of the character.  The lead
bytes E4..E9 only begin U+4000..U+9FFF, which is Han but for the 64 hexagram symbols at U+4DC0, so a token that ends
with such a lead byte is the entry into a Han character.  Kana, hangul, CJK punctuation and fullwidth forms are not
listed: only the ideographs.

The list also names the template's reasoning markers when the vocabulary has them as single tokens (--think, default
<think> </think>): a line `think <open id> <end id>`.  The engine then leaves the reasoning unbiased and applies the
bias to the answer only.  --think "" "" writes no such line.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strata_tokenizer as ST   # noqa: E402


def is_han(cp: int) -> bool:
    return (0x3400 <= cp <= 0x4DBF or 0x4E00 <= cp <= 0x9FFF or 0xF900 <= cp <= 0xFAFF or 0x20000 <= cp <= 0x2FA1F)


def _need(lead: int) -> int:
    """The length of the UTF-8 sequence a lead byte begins; 0 for a byte that begins none."""
    if lead < 0x80:
        return 1
    if 0xC2 <= lead <= 0xDF:
        return 2
    if 0xE0 <= lead <= 0xEF:
        return 3
    if 0xF0 <= lead <= 0xF4:
        return 4
    return 0


def writes_han(b: bytes) -> bool:
    """True when the token's bytes hold a Han character or end inside one (see the module text)."""
    i, n = 0, len(b)
    while i < n:
        need = _need(b[i])
        if need == 0:                      # a continuation byte: the end of a character an earlier token began
            i += 1
            continue
        if i + need <= n:
            try:
                ch = b[i:i + need].decode("utf-8")
            except UnicodeDecodeError:
                i += 1
                continue
            if is_han(ord(ch)):
                return True
            i += need
            continue
        part = b[i:]                       # the token ends inside this character
        if len(part) != 1 + sum(1 for x in part[1:] if 0x80 <= x <= 0xBF):
            return False                   # not a well-formed start
        lead = part[0]
        if 0xE4 <= lead <= 0xE9:
            return not (len(part) == 2 and lead == 0xE4 and part[1] == 0xB7)      # E4 B7 xx: the hexagrams U+4DC0..U+4DFF
        if lead == 0xE3:
            return len(part) == 2 and 0x90 <= part[1] <= 0xBF                     # U+3400..U+3FFF: Extension A
        if lead == 0xEF:
            return len(part) == 2 and part[1] in (0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xAB)   # U+F900..U+FAFF
        if lead == 0xF0:
            return len(part) >= 2 and 0xA0 <= part[1] <= 0xAF                     # U+20000..U+2FFFF
        return False
    return False


SCRIPTS = {"han": writes_han}


def load_tokens(folder: Path):
    """The vocabulary's token strings by id, and their types (None when the folder has no token_type.json)."""
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for token, index in vocab.items():
        tokens[index] = token
    if any(t is None for t in tokens):
        raise ValueError("vocab.json does not number its tokens 0..n-1")
    types_path = folder / "token_type.json"
    types = json.loads(types_path.read_text(encoding="utf-8")) if types_path.exists() else None
    return tokens, types


def token_bytes(token: str):
    """The bytes a vocabulary string stands for (the tokenizer's byte alphabet); None for a string outside it."""
    raw = bytearray()
    for ch in token:
        v = ST.UNICODE_TO_BYTE.get(ch)
        if v is None:
            return None
        raw.append(v)
    return bytes(raw)


def listed_ids(tokens, types, script: str) -> list[int]:
    writes = SCRIPTS[script]
    out = []
    for i, token in enumerate(tokens):
        if types and i < len(types) and types[i] in (3, 4):
            continue                       # control and user-defined tokens are never text of a script
        b = token_bytes(token)
        if b is not None and writes(b):
            out.append(i)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tokenizer", type=Path, required=True, help='the folder the server config names as "tokenizer"')
    ap.add_argument("--script", choices=sorted(SCRIPTS), default="han")
    ap.add_argument("--think", nargs=2, default=["<think>", "</think>"], metavar=("OPEN", "END"),
                    help="the template's reasoning markers; the reasoning is left unbiased when both are single tokens")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    tokens, types = load_tokens(a.tokenizer)
    ids = listed_ids(tokens, types, a.script)
    if not ids:
        print("no token of this vocabulary writes the script", file=sys.stderr)
        return 1
    digest = hashlib.sha256((a.tokenizer / "vocab.json").read_bytes()).hexdigest()[:16]
    marks = [tokens.index(m) if m and m in tokens else None for m in a.think]
    think = f"think {marks[0]} {marks[1]}\n" if None not in marks and marks[0] != marks[1] and not set(marks) & set(ids) else ""
    text = (f"# strata standing bias list: script {a.script}, {len(ids)} of {len(tokens)} tokens\n"
            f"# vocab.json sha256 {digest}; made by tools/make_bias_list.py\n"
            + (f"# the reasoning between {a.think[0]} and {a.think[1]} is not biased\n" + think if think else
               "# no reasoning markers: the reasoning is biased like the answer\n")
            + "".join(f"{i}\n" for i in ids))
    tmp = a.out.with_name(a.out.name + ".tmp")
    tmp.write_text(text, encoding="ascii")
    tmp.replace(a.out)
    print(f"{a.out}: {len(ids)} of {len(tokens)} tokens write {a.script}; " +
          (f"reasoning markers {marks[0]} and {marks[1]}" if think else "no reasoning markers"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
