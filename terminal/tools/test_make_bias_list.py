"""tools/make_bias_list.py: which tokens the standing bias lists.  python -m unittest tools.test_make_bias_list"""
import json
import tempfile
import unittest
from pathlib import Path

from tools import make_bias_list as M
from tools import strata_tokenizer as ST


def alphabet(b: bytes) -> str:
    """A token's vocab.json string for these bytes (the tokenizer's byte alphabet)."""
    return "".join(ST.BYTE_TO_UNICODE[x] for x in b)


class WritesHan(unittest.TestCase):
    def test_whole_characters(self):
        for text in ("拉", "数据", "abc中", " 的", "ไทย字", "㐀", "豈", "𠀀"):
            self.assertTrue(M.writes_han(text.encode()), text)
        for text in ("", "abc", "ไทย", "ひらがな", "カタカナ", "한국어", "，。「」", "ＡＢＣ", "䷀", "é", "🙂", "\n"):
            self.assertFalse(M.writes_han(text.encode()), text)

    def test_a_token_that_ends_inside_a_character(self):
        self.assertTrue(M.writes_han("拉".encode()[:1]))            # E6: only Han follows
        self.assertTrue(M.writes_han("拉".encode()[:2]))
        self.assertTrue(M.writes_han(b"abc" + "中".encode()[:2]))
        self.assertTrue(M.writes_han("㐀".encode()[:2]))            # E3 90: Extension A
        self.assertTrue(M.writes_han("𠀀".encode()[:2]))            # F0 A0
        self.assertFalse(M.writes_han("あ".encode()[:1]))           # E3 alone: kana and punctuation start with it too
        self.assertFalse(M.writes_han("あ".encode()[:2]))
        self.assertFalse(M.writes_han("䷀".encode()[:2]))            # E4 B7: the hexagrams
        self.assertFalse(M.writes_han("ไ".encode()[:2]))             # Thai
        self.assertFalse(M.writes_han("🙂".encode()[:2]))

    def test_continuation_bytes_alone_are_not_an_entry(self):
        self.assertFalse(M.writes_han("拉".encode()[1:]))
        self.assertFalse(M.writes_han("拉".encode()[2:]))
        self.assertTrue(M.writes_han("拉".encode()[1:] + "中".encode()))    # ... but a whole character after them is


class ListFile(unittest.TestCase):
    def test_the_list_of_a_small_vocabulary(self):
        tokens = [b"a", " the".encode(), "拉".encode(), "ไทย".encode(), "中文".encode(), b"\xe6", b"\xe3", "，".encode(),
                  b"<|im_start|>", "字".encode()]
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            vocab = {alphabet(b) if i != 8 else "<|im_start|>": i for i, b in enumerate(tokens)}
            (folder / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
            types = [1] * len(tokens)
            types[8] = 3
            (folder / "token_type.json").write_text(json.dumps(types), encoding="utf-8")
            out = folder / "han.bias"
            self.assertEqual(M.main(["--tokenizer", str(folder), "--script", "han", "--out", str(out)]), 0)
            lines = out.read_text(encoding="ascii").splitlines()
            self.assertTrue(lines[0].startswith("# strata standing bias list: script han, 4 of 10 tokens"))
            self.assertEqual([int(x) for x in lines if x[:1].isdigit()], [2, 4, 5, 9])
            self.assertFalse([x for x in lines if x.startswith("think ")])          # this vocabulary has no reasoning markers
            self.assertIn("# no reasoning markers: the reasoning is biased like the answer", lines)
            # the template's markers as single tokens: the list names them
            self.assertEqual(M.main(["--tokenizer", str(folder), "--out", str(out), "--think", "<|im_start|>", alphabet(b"a")]), 0)
            lines = out.read_text(encoding="ascii").splitlines()
            self.assertIn("think 8 0", lines)
            self.assertEqual([int(x) for x in lines if x[:1].isdigit()], [2, 4, 5, 9])
            # a marker that is not one token, the same token twice, a listed token, or none asked for: no line
            for think in (["<think>", "</think>"], ["a", "a"], ["a", alphabet("拉".encode())], ["", ""]):
                self.assertEqual(M.main(["--tokenizer", str(folder), "--out", str(out), "--think", *think]), 0)
                self.assertFalse([x for x in out.read_text(encoding="ascii").splitlines() if x.startswith("think ")], think)
            self.assertEqual(sorted(p.name for p in folder.iterdir()), ["han.bias", "token_type.json", "vocab.json"])

    def test_a_vocabulary_without_the_script_writes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "vocab.json").write_text(json.dumps({"a": 0, "b": 1}), encoding="utf-8")
            self.assertEqual(M.main(["--tokenizer", str(folder), "--out", str(folder / "x.bias")]), 1)
            self.assertFalse((folder / "x.bias").exists())


if __name__ == "__main__":
    unittest.main()
