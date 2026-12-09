"""The request switch of the engine's standing bias (--bias-file).  python -m unittest serve.test_standing_bias_key"""
import unittest

from serve.server import StrataEngine


class StandingBiasKey(unittest.TestCase):
    def test_false_asks_the_engine_to_leave_it_out(self):
        self.assertIn(" standing_bias=0", StrataEngine.sampling_keys({"standing_bias": False}))
        self.assertTrue(StrataEngine.sampling_keys({"temperature": 0.7, "standing_bias": False}).endswith(" standing_bias=0"))

    def test_anything_else_sends_nothing(self):
        plain = StrataEngine.sampling_keys({"temperature": 0.7})
        for value in (True, None, 0, 1, "false", "0", [], {}):
            self.assertEqual(StrataEngine.sampling_keys({"temperature": 0.7, "standing_bias": value}), plain, repr(value))
        self.assertNotIn("standing_bias", StrataEngine.sampling_keys({}))

    def test_a_request_bias_still_goes_last(self):
        keys = StrataEngine.sampling_keys({"standing_bias": False, "logit_bias": {"5": -3}})
        self.assertTrue(keys.endswith(" standing_bias=0 logit_bias=5:-3"), keys)


if __name__ == "__main__":
    unittest.main()
