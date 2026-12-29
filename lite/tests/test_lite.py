import json, os, shutil, sys, tempfile, unittest
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json
from loop_ledger_lite.cli import main
from loop_ledger_lite.demo import demo_trace
from common_checks import LiteChecks, PaidSymbolChecks, run


class TestLoopLedgerLite(PaidSymbolChecks, LiteChecks, unittest.TestCase):
    main = staticmethod(main)
    gum = "https://meitzcraft7.gumroad.com/l/kjlksu"
    paid = [["mcp"], ["ci-check"], ["history"]]
    package = "loop_ledger_lite"
    allowed_modules = {"__init__.py", "__main__.py", "cli.py", "engine.py", "demo.py", "trace_parsers.py"}

    def test_demo(self):
        code, out, err = run(main, ["demo"])
        self.assertEqual(code, 0, out + err)
        self.assertIn("ping_pong_handoff", out)
        self.assertNotIn("SARIF", out)

    def test_analyze_and_budget(self):
        with tempfile.TemporaryDirectory() as d:
            trace = os.path.join(d, "trace.json")
            with open(trace, "w") as fh:
                json.dump(demo_trace(), fh)
            out_json = os.path.join(d, "out", "ledger.json")
            code, out, err = run(main, ["analyze", trace, "--json", "--out", out_json])
            self.assertEqual(code, 0, out + err)
            self.assertIn("wasted_steps", json.loads(out))
            self.assertTrue(os.path.isfile(out_json))
            code, out, err = run(main, ["analyze", trace])
            self.assertEqual(code, 0)
            self.assertIn("wasted steps", out)
            code, out, err = run(main, ["budget", trace, "--max-waste-pct", "20"])
            self.assertEqual(code, 2, out + err)
            code, out, err = run(main, ["budget", trace, "--max-waste-pct", "99"])
            self.assertEqual(code, 0, out + err)
            code, out, err = run(main, ["analyze", os.path.join(d, "missing.json")])
            self.assertNotEqual(code, 0)
