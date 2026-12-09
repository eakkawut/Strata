"""serve/appendlog.rotate_if_large: the engine log is bounded when the server starts.  python -m unittest serve.test_log_rotate"""
import os
import tempfile
import unittest
from pathlib import Path

from serve import appendlog


class RotateIfLarge(unittest.TestCase):
    def test_a_small_log_stays(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "strata.log"
            log.write_bytes(b"x" * 1024)
            self.assertFalse(appendlog.rotate_if_large(log, 1))
            self.assertEqual(log.stat().st_size, 1024)
            self.assertFalse((Path(d) / "strata.log.1").exists())

    def test_a_large_log_becomes_dot_one_and_replaces_the_one_before(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "strata.log"
            (Path(d) / "strata.log.1").write_bytes(b"old")
            log.write_bytes(b"y" * (1024 * 1024 + 7))
            self.assertTrue(appendlog.rotate_if_large(str(log), 1))
            self.assertFalse(log.exists())
            self.assertEqual((Path(d) / "strata.log.1").stat().st_size, 1024 * 1024 + 7)
            self.assertEqual(sorted(os.listdir(d)), ["strata.log.1"])

    def test_zero_turns_it_off_and_bad_values_do_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "strata.log"
            log.write_bytes(b"z" * (2 * 1024 * 1024))
            for off in (0, -1, None, "many"):
                self.assertFalse(appendlog.rotate_if_large(log, off))
            self.assertTrue(log.exists())
            self.assertTrue(appendlog.rotate_if_large(log, "1"))          # (a config may hold the number as text)

    def test_a_missing_log_and_a_symlink_are_left(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(appendlog.rotate_if_large(Path(d) / "none.log", 1))
            real = Path(d) / "real.log"
            real.write_bytes(b"w" * (2 * 1024 * 1024))
            link = Path(d) / "strata.log"
            link.symlink_to(real)
            self.assertFalse(appendlog.rotate_if_large(link, 1))
            self.assertTrue(link.is_symlink() and real.exists())


if __name__ == "__main__":
    unittest.main()
