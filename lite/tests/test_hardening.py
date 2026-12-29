import os, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loop_ledger_lite.cli import main
from common_checks import run


class TestLoopLedgerHardening(unittest.TestCase):
    def _file(self, d, data):
        p = os.path.join(d, "t.json")
        with open(p, "wb") as fh:
            fh.write(data)
        return p

    def test_unreadable_input_fails_instead_of_passing(self):
        with tempfile.TemporaryDirectory() as d:
            for data in (b"", b"{oops", b"\xff\xfe{}", b"just some prose, not a trace\n"):
                p = self._file(d, data)
                code, out, err = run(main, ["analyze", p])
                self.assertEqual(code, 3, data)
                self.assertIn("could not read any trace steps", err)
                code, out, err = run(main, ["budget", p, "--max-waste-pct", "20"])
                self.assertEqual(code, 3, data)

    def test_deeply_nested_is_clean_error(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._file(d, b"[" * 100000 + b"]" * 100000)
            code, out, err = run(main, ["analyze", p])
            self.assertEqual(code, 3)
            self.assertIn("nested too deeply", err)
            self.assertNotIn("Traceback", err)
