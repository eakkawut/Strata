"""The server's two lines for a request (it arrived, it ended) name the id of the response the client gets, and hold
counts and settings only.  CPU only: python -m unittest serve.test_request_lines."""
import contextlib
import io
import re
import threading
import unittest

from serve.server import ByteTokenizer, MockEngine, Service, anthropic_events, openai_chunks


class Tokenizer(ByteTokenizer):
    def token_bytes(self, token):
        return self.SPECIALS[token - 256].encode() if token >= 256 else bytes([token])


SECRET = "the owner's private question 4711"
REPLY = "A private answer 9922."


class RequestLines(unittest.TestCase):
    def setUp(self):
        self.tok = Tokenizer()
        self.ids = self.tok.encode('<|im_start|>user\n' + SECRET + '<|im_end|>\n<|im_start|>assistant\n', parse_special=True)
        self.svc = Service(MockEngine(self.tok, [REPLY], max_context=100000), self.tok, None)

    def said(self, events):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            got = list(events)
        return got, out.getvalue(), [line for line in out.getvalue().splitlines() if line.startswith("[strata] request ")]

    def test_a_request_run_directly(self):
        _, text, lines = self.said(self.svc.run(self.ids, False, [], 64, {"reasoning_effort": "high"}, threading.Event()))
        self.assertEqual(len(lines), 2, text)
        first = re.fullmatch(r"\[strata\] request ([0-9a-f]{12}): prompt (\d+) tokens, thinking off, effort high, 0 tools, "
                             r"up to 64 new tokens", lines[0])
        self.assertIsNotNone(first, lines[0])
        self.assertEqual(int(first[2]), len(self.ids))
        last = re.fullmatch(r"\[strata\] request ([0-9a-f]{12}) ended: (\w+); prompt (\d+) tokens = \S+ reused \+ \S+ read in "
                            r"[\d.]+ s; (\d+) tokens out; first token after (none|[\d.]+ s); [\d.]+ s since it arrived", lines[1])
        self.assertIsNotNone(last, lines[1])
        self.assertEqual(last[1], first[1])
        self.assertEqual(last[2], "stop")
        self.assertGreater(int(last[4]), 0)

    def test_the_openai_response_id_is_named(self):
        cancel = threading.Event()
        chunks, text, lines = self.said(openai_chunks(self.svc, {"model": "m"}, self.ids, True, [], 64, cancel))
        cid = next(c["id"] for c in chunks if isinstance(c, dict) and str(c.get("id", "")).startswith("chatcmpl-"))
        self.assertEqual(len(lines), 2, text)
        for line in lines:
            self.assertIn(f"({cid})", line)
        self.assertIn("thinking on", lines[0])

    def test_the_anthropic_message_id_is_named(self):
        cancel = threading.Event()
        events, text, lines = self.said(anthropic_events(self.svc, {"model": "m"}, self.ids, False, [], 64, cancel))
        mid = next(x["message"]["id"] for kind, x in events if kind == "message_start")
        self.assertEqual(len(lines), 2, text)
        for line in lines:
            self.assertIn(f"({mid})", line)

    def test_no_prompt_or_reply_text_in_them(self):
        _, _, lines = self.said(self.svc.run(self.ids, False, [], 64, {}, threading.Event()))
        for line in lines:
            self.assertNotIn("4711", line)
            self.assertNotIn("9922", line)
            self.assertNotIn("effort", line)          # (no effort named by the request: none is said)


if __name__ == "__main__":
    unittest.main()
