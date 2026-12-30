"""Regression tests for the 2026-12-30 LoopLedger review (Lite edition)."""
import json, os, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from loop_ledger_lite import engine as LL  # noqa: E402
from loop_ledger_lite.trace_parsers import parse_trace_text  # noqa: E402


def chat(calls):
    msgs = [{"role": "user", "content": "do the task"}]
    for i, (name, a) in enumerate(calls):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": "c%d" % i, "type": "function", "function": {"name": name, "arguments": json.dumps(a)}}]})
        msgs.append({"role": "tool", "tool_call_id": "c%d" % i, "content": "same result"})
    return {"messages": msgs}


def cli(*args, cwd=None):
    root = os.path.dirname(HERE)
    env = dict(os.environ, PYTHONPATH=root)
    return subprocess.run([sys.executable, "-m", "loop_ledger_lite"] + list(args), capture_output=True, cwd=cwd or root, env=env)


def patterns(trace):
    p = parse_trace_text(json.dumps(trace))
    return [f["pattern"] for f in LL.analyze_steps(p.steps)["findings"]]


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()

    def path(self, name, data):
        p = os.path.join(self.d, name)
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(data if isinstance(data, str) else json.dumps(data))
        return p

    def test_repeated_call_and_cycle_detected(self):
        self.assertIn("repeated_call", patterns(chat([("read_file", {"path": "a"})] * 4)))
        ws = chat([("grep", {"q": "a  b"}), ("grep", {"q": "a b"}), ("grep", {"q": "a\tb"})])
        self.assertIn("repeated_call", patterns(ws))
        self.assertIn("call_cycle", patterns(chat([("read_file", {"path": "a"}), ("grep", {"q": "x"})] * 3)))

    def test_loops_legit_not_flagged(self):
        self.assertNotIn("repeated_call", patterns(chat([("list_items", {"page": k}) for k in (1, 2, 3, 4)])))

    def test_fail_on_loops_alias(self):
        p = self.path("r.json", chat([("read_file", {"path": "a"})] * 3 + [("grep", {"q": str(i)}) for i in range(30)]))
        self.assertEqual(cli("budget", p, "--max-waste-pct", "99").returncode, 0)
        self.assertEqual(cli("budget", p, "--max-waste-pct", "99", "--fail-on-pattern", "loops").returncode, 2)

    def test_deep_json_clean_error(self):
        p = self.path("deep.json", "[" * 200000 + "]" * 200000)
        r = cli("analyze", p)
        self.assertEqual(r.returncode, 3)
        self.assertNotIn(b"Traceback", r.stderr)

    def test_huge_token_count_no_crash(self):
        tr = chat([("read_file", {"path": "a"})] * 3)
        for m in tr["messages"]:
            if m["role"] == "assistant":
                m["usage"] = {"input_tokens": 10 ** 400, "output_tokens": 1}
        r = cli("analyze", self.path("big.json", tr), "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn(b"Traceback", r.stderr)

    def test_negative_tokens_clamped(self):
        tr = chat([("read_file", {"path": "a"})] * 3)
        for m in tr["messages"]:
            if m["role"] == "assistant":
                m["usage"] = {"input_tokens": -500, "output_tokens": -20}
        res = LL.analyze_parsed(parse_trace_text(json.dumps(tr)))
        self.assertGreaterEqual(res["total_tokens"], 0)
        self.assertGreaterEqual(res["wasted_tokens"], 0)

    def test_nonfinite_or_negative_threshold_rejected(self):
        p = self.path("r.json", chat([("read_file", {"path": "a"})] * 5))
        for v in ("nan", "inf", "-1"):
            r = cli("budget", p, "--max-waste-pct=" + v)
            self.assertEqual(r.returncode, 3, v)
            self.assertNotIn(b"Traceback", r.stderr)

    def test_unreadable_trace_is_error(self):
        p = self.path("g.json", "garbage not json\n")
        for c in ("analyze", "budget"):
            self.assertEqual(cli(c, p).returncode, 3, c)

    def test_output_path_guard(self):
        os.makedirs(os.path.join(self.d, "sub"))
        os.symlink(tempfile.gettempdir(), os.path.join(self.d, "sub", "link"))
        src = self.path("r.json", chat([("read_file", {"path": "a"})]))
        target = os.path.join(tempfile.gettempdir(), "ll_guard_%d.json" % os.getpid())
        r = cli("analyze", src, "--out", "sub/link/" + os.path.basename(target), cwd=self.d)
        self.assertNotEqual(r.returncode, 0)
        self.assertFalse(os.path.exists(target))
        r = cli("analyze", src, "--out", "../ll_guard_dd_%d.json" % os.getpid(), cwd=self.d)
        self.assertNotEqual(r.returncode, 0)
        self.assertFalse(os.path.exists(os.path.join(os.path.dirname(self.d), "ll_guard_dd_%d.json" % os.getpid())))



if __name__ == "__main__":
    unittest.main()


class DirectorySummaryTests(unittest.TestCase):
    def test_huge_tokens_in_directory_summary(self):
        d = tempfile.mkdtemp()
        tr = chat([("read_file", {"path": "a"})] * 3)
        for m in tr["messages"]:
            if m["role"] == "assistant":
                m["usage"] = {"input_tokens": 10 ** 400, "output_tokens": 1}
        with open(os.path.join(d, "big.json"), "w") as fh:
            json.dump(tr, fh)
        r = cli("analyze", d)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn(b"Traceback", r.stderr)
