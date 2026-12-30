"""Golden tests for the per-agent waste breakdown (text, JSON, PR comment)."""
import json, os, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PAID = os.path.exists(os.path.join(HERE, "cli.py"))
ROOT = HERE if PAID else os.path.dirname(HERE)
GOLD = os.path.join(HERE, "golden_loops")


def multi():
    msgs = [{"role": "user", "content": "go"}]
    i = 0
    for agent, path, n in [("planner", "a.py", 1), ("coder|<b>\u202e", "x.py", 4), ("tester", "t.py", 2),
                           ("planner", "b.py", 1)]:
        for _ in range(n):
            i += 1
            msgs.append({"role": "assistant", "agent": agent, "content": "", "tool_calls": [
                {"id": "c%d" % i, "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": path})}}]})
            msgs.append({"role": "tool", "tool_call_id": "c%d" % i, "content": "same"})
    return {"messages": msgs}


def run(args, cwd):
    env = dict(os.environ, PYTHONPATH=ROOT)
    cmd = [sys.executable, os.path.join(ROOT, "cli.py")] if PAID else [sys.executable, "-m", "loop_ledger_lite"]
    return subprocess.run(cmd + args, capture_output=True, cwd=cwd, env=env)


class GoldenAgents(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        with open(os.path.join(self.d, "multi.json"), "w", encoding="utf-8") as fh:
            json.dump(multi(), fh)

    def check(self, name, text):
        path = os.path.join(GOLD, name)
        if os.environ.get("UPDATE_GOLDEN"):
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        with open(path, encoding="utf-8") as fh:
            self.assertEqual(text.replace("\r\n", "\n"), fh.read())

    def section(self, out, start, stop_blank_after=True):
        lines = out.splitlines()
        i = lines.index(start)
        j = i + 1
        if start.startswith("#"):
            while j < len(lines) and not lines[j].strip():
                j += 1
        while j < len(lines) and lines[j].strip():
            j += 1
        return "\n".join(lines[i:j]) + "\n"

    def test_text_agents_golden(self):
        p = run(["analyze", "multi.json"], self.d)
        out = p.stdout.decode("utf-8")
        self.check("agents_text_%s.txt" % ("paid" if PAID else "lite"), self.section(out, "waste by agent:"))
        self.assertNotIn("\u202e", out)

    def test_json_agents(self):
        p = run(["analyze", "multi.json", "--json"], self.d)
        aw = json.loads(p.stdout.decode("utf-8"))["agents_waste"]
        self.assertEqual(sum(a["wasted_steps"] for a in aw), 3)
        self.assertEqual(aw[0]["agent"], "coder|<b>\u202e")
        self.assertEqual((aw[0]["steps"], aw[0]["wasted_steps"]), (4, 3))
        self.check("agents_json.json", json.dumps(aw, indent=1, sort_keys=True, ensure_ascii=True) + "\n")

    def test_single_agent_has_no_section(self):
        with open(os.path.join(self.d, "one.json"), "w") as fh:
            json.dump({"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "done"}]}, fh)
        out = run(["analyze", "one.json"], self.d).stdout.decode()
        self.assertNotIn("waste by agent", out)

    @unittest.skipUnless(PAID, "PR comments are a paid feature")
    def test_pr_comment_agents_golden(self):
        out = run(["ci-check", "multi.json"], self.d).stdout.decode("utf-8")
        sec = self.section(out, "### Waste by agent")
        self.check("agents_pr_paid.md", sec)
        self.assertNotIn("<b>", sec)
        self.assertIn("&lt;b&gt;", sec)


if __name__ == "__main__":
    unittest.main()
