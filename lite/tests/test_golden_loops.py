"""Golden tests for the repeated-call / cycle preview in text output and the PR comment."""
import json, os, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PAID = os.path.exists(os.path.join(HERE, "cli.py"))
ROOT = HERE if PAID else os.path.dirname(HERE)
GOLD = os.path.join(HERE if PAID else HERE, "golden_loops")


def chat(calls):
    msgs = [{"role": "user", "content": "do the task"}]
    for i, (n, a) in enumerate(calls):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": "c%d" % i, "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}]})
        msgs.append({"role": "tool", "tool_call_id": "c%d" % i, "content": "same"})
    return {"messages": msgs}


TRACE = chat([("read_file", {"path": "\u001b[31m<a>|*b*|\u202e@team\u001b[0m.py"})] * 4
             + [("grep", {"q": "z"}), ("bash", {"command": "ls"})] * 3)


def run(args, cwd):
    env = dict(os.environ, PYTHONPATH=ROOT)
    cmd = [sys.executable, os.path.join(ROOT, "cli.py")] if PAID else [sys.executable, "-m", "loop_ledger_lite"]
    return subprocess.run(cmd + args, capture_output=True, cwd=cwd, env=env)


def normalize(text):
    return text.replace("\r\n", "\n")


class GoldenLoopPreview(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        with open(os.path.join(self.d, "trace.json"), "w", encoding="utf-8") as fh:
            json.dump(TRACE, fh, ensure_ascii=False)

    def check(self, name, text):
        path = os.path.join(GOLD, name)
        if os.environ.get("UPDATE_GOLDEN"):
            os.makedirs(GOLD, exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        with open(path, encoding="utf-8") as fh:
            self.assertEqual(normalize(text), fh.read())

    def test_text_output_golden(self):
        p = run(["analyze", "trace.json"], self.d)
        self.assertEqual(p.returncode, 0, p.stderr)
        out = p.stdout.decode("utf-8")
        lines = [l for l in out.splitlines() if l.startswith("  [") or l.startswith("      ")]
        self.check("text_%s.txt" % ("paid" if PAID else "lite"), "\n".join(lines) + "\n")
        self.assertNotIn("\x1b", out)
        self.assertNotIn("\u202e", out)

    @unittest.skipUnless(PAID, "PR comments are a paid feature")
    def test_pr_comment_golden(self):
        p = run(["ci-check", "trace.json"], self.d)
        out = p.stdout.decode("utf-8")
        i = out.index("### Repeated calls and cycles")
        j = out.index("### Budget")
        self.check("pr_comment_paid.md", out[i:j])
        self.assertNotIn("<a>", out[i:j])
        self.assertIn("&lt;a&gt;", out[i:j])
        self.assertNotIn("@team", out[i:j])


if __name__ == "__main__":
    unittest.main()
