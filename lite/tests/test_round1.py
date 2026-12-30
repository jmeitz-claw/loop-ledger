"""Round 1 tests: baseline comparison, MCP params, packaging."""
import json, os, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PAID = os.path.exists(os.path.join(HERE, "cli.py"))
ROOT = HERE if PAID else os.path.dirname(HERE)


def chat(calls):
    msgs = [{"role": "user", "content": "do the task"}]
    for i, (n, a) in enumerate(calls):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": "c%d" % i, "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}]})
        msgs.append({"role": "tool", "tool_call_id": "c%d" % i, "content": "same"})
    return {"messages": msgs}


def cli(*args, cwd):
    env = dict(os.environ, PYTHONPATH=ROOT)
    cmd = [sys.executable, os.path.join(ROOT, "cli.py")] if PAID else [sys.executable, "-m", "loop_ledger_lite"]
    return subprocess.run(cmd + list(args), capture_output=True, cwd=cwd, env=env)


LOOP = chat([("read_file", {"path": "a.py"})] * 4 + [("grep", {"q": "z"})])
WORSE = chat([("read_file", {"path": "a.py"})] * 8 + [("grep", {"q": "z"})])
BETTER = chat([("read_file", {"path": "a.py"}), ("grep", {"q": "z"}), ("bash", {"command": "ls"})])


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        for name, tr in (("loop", LOOP), ("worse", WORSE), ("better", BETTER)):
            with open(os.path.join(self.d, name + ".json"), "w") as fh:
                json.dump(tr, fh)
        r = cli("analyze", "loop.json", "--out", "base.json", cwd=self.d)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_same_as_baseline_passes_even_with_waste(self):
        r = cli("budget", "loop.json", "--baseline", "base.json", cwd=self.d)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_growth_fails(self):
        r = cli("budget", "worse.json", "--baseline", "base.json", cwd=self.d)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn(b"grew", r.stdout)

    def test_improvement_passes(self):
        r = cli("budget", "better.json", "--baseline", "base.json", cwd=self.d)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_missing_and_corrupt_baseline_exit_3(self):
        r = cli("budget", "loop.json", "--baseline", "nope.json", cwd=self.d)
        self.assertEqual(r.returncode, 3)
        self.assertIn(b"baseline file not found", r.stderr)
        with open(os.path.join(self.d, "bad.json"), "w") as fh:
            fh.write("{")
        r = cli("budget", "loop.json", "--baseline", "bad.json", cwd=self.d)
        self.assertEqual(r.returncode, 3)
        self.assertIn(b"not valid JSON", r.stderr)
        with open(os.path.join(self.d, "wrong.json"), "w") as fh:
            fh.write("[1, 2]")
        r = cli("budget", "loop.json", "--baseline", "wrong.json", cwd=self.d)
        self.assertEqual(r.returncode, 3)
        self.assertIn(b"not a LoopLedger ledger", r.stderr)
        self.assertNotIn(b"Traceback", r.stderr)

    def test_baseline_path_guard(self):
        r = cli("budget", "loop.json", "--baseline", "../base.json", cwd=self.d)
        self.assertEqual(r.returncode, 3)
        self.assertIn(b"outside the current directory", r.stderr)

    @unittest.skipUnless(PAID, "ci-check is paid")
    def test_ci_check_baseline(self):
        self.assertEqual(cli("ci-check", "worse.json", "--baseline", "base.json", cwd=self.d).returncode, 2)
        self.assertEqual(cli("ci-check", "loop.json", "--baseline", "base.json", cwd=self.d).returncode, 0)


def mcp(msgs):
    payload = b"".join(json.dumps(m).encode() + b"\n" for m in msgs)
    p = subprocess.run([sys.executable, os.path.join(ROOT, "cli.py"), "mcp"], input=payload, capture_output=True, cwd=ROOT)
    return p, [json.loads(l) for l in p.stdout.decode().splitlines() if l.strip()]


@unittest.skipUnless(PAID, "MCP is paid")
class McpParamsTests(unittest.TestCase):
    def test_non_object_params_are_invalid_params(self):
        p, out = mcp([
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": [1]},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": "x"},
            {"jsonrpc": "2.0", "id": 3, "method": "initialize", "params": [1]},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": ["a"]}},
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "loopledger_analyze_trace", "arguments": [1]}},
            {"jsonrpc": "2.0", "id": 6, "method": "tools/list"},
        ])
        self.assertNotIn(b"Traceback", p.stderr)
        by_id = {m.get("id"): m for m in out}
        for i in (1, 2, 3, 4, 5):
            self.assertEqual(by_id[i].get("error", {}).get("code"), -32602, by_id[i])
        self.assertIn("tools", by_id[6]["result"])


if __name__ == "__main__":
    unittest.main()
