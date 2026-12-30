"""Round 1 behaviour tests, part 2: formats, tokens, history, MCP schemas and output files."""
import json, os, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PAID = os.path.exists(os.path.join(HERE, "cli.py"))
ROOT = HERE if PAID else os.path.dirname(HERE)
sys.path.insert(0, ROOT)
if PAID:
    from trace_parsers import parse_trace_obj, detect_format  # noqa: E402
    import loop_ledger as LL  # noqa: E402
else:
    from loop_ledger_lite.trace_parsers import parse_trace_obj, detect_format  # noqa: E402
    from loop_ledger_lite import engine as LL  # noqa: E402


def cli(*args, cwd=ROOT):
    cmd = [sys.executable, os.path.join(ROOT, "cli.py")] if PAID else [sys.executable, "-m", "loop_ledger_lite"]
    return subprocess.run(cmd + list(args), capture_output=True, cwd=cwd, env=dict(os.environ, PYTHONPATH=ROOT))


def chat_loop():
    msgs = [{"role": "user", "content": "x"}]
    for i in range(4):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": "c%d" % i, "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"a\"}"}}]})
        msgs.append({"role": "tool", "tool_call_id": "c%d" % i, "content": "same"})
    return {"messages": msgs}


class MoreBehaviour(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.p = os.path.join(self.d, "loop.json")
        with open(self.p, "w") as fh:
            json.dump(chat_loop(), fh)

    def test_out_file_single_trace_is_result_object(self):
        out = os.path.join(self.d, "o.json")
        r = cli("analyze", self.p, "--out", out)
        self.assertEqual(r.returncode, 0, r.stderr)
        j = json.loads(__import__("pathlib").Path(out).read_text())
        self.assertIn("findings", j)
        self.assertNotIn("summary", j)
        self.assertEqual(j["wasted_steps"], 3)

    def test_out_file_multi_trace_has_summary(self):
        out = os.path.join(self.d, "o.json")
        r = cli("analyze", self.p, self.p, "--out", out)
        j = json.loads(__import__("pathlib").Path(out).read_text())
        self.assertIn("summary", j)
        self.assertEqual(len(j["results"]), 2)

    def test_wasted_steps_never_exceed_steps(self):
        r = LL.analyze_file(self.p)
        self.assertLessEqual(r["wasted_steps"], r["total_steps"])
        self.assertEqual(r["waste_step_pct"], round(100.0 * r["wasted_steps"] / r["total_steps"], 2))

    def test_sweagent_message_actions_are_not_tool_calls(self):
        obj = {"trajectory": [{"action": "", "observation": "", "response": "hello there", "thought": "t"}]}
        p = parse_trace_obj(obj)
        self.assertEqual([s for s in p.steps if s.tool_name], [])

    def test_openhands_agent_field(self):
        events = [{"id": 1, "source": "agent", "agent": "coder", "action": "run", "args": {"command": "ls"}},
                  {"id": 2, "source": "agent", "observation": "run", "content": "a.py"}]
        p = parse_trace_obj(events)
        s = [x for x in p.steps if x.tool_name][0]
        self.assertEqual(s.agent_id, "coder")

    def test_spans_key_detected(self):
        obj = {"spans": [{"name": "execute_tool grep", "attributes": {"gen_ai.tool.name": "grep"}}]}
        self.assertEqual(detect_format(obj), "otel_genai")
        self.assertEqual([s.tool_name for s in parse_trace_obj(obj).steps if s.tool_name], ["grep"])

    def test_otel_chat_span_is_not_tool(self):
        obj = {"spans": [{"name": "chat gpt", "attributes": {"gen_ai.operation.name": "chat",
                                                             "gen_ai.usage.input_tokens": 5}}]}
        p = parse_trace_obj(obj)
        self.assertEqual([s for s in p.steps if s.tool_name], [])
        self.assertEqual(sum(s.tokens_in for s in p.steps), 5)

    def test_orphan_tool_result_kept(self):
        p = parse_trace_obj({"messages": [{"role": "tool", "tool_call_id": "zz", "content": "orphan body"}]})
        self.assertTrue(any("orphan body" in (s.tool_result or "") or "orphan body" in (s.text or "") for s in p.steps))

    def test_non_ascii_arguments_compare_equal(self):
        msgs = [{"role": "user", "content": "x"}]
        for i in range(3):
            msgs.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": "c%d" % i, "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "caf\u00e9.py"})}}]})
            msgs.append({"role": "tool", "tool_call_id": "c%d" % i, "content": "same"})
        r = LL.analyze_steps(parse_trace_obj({"messages": msgs}).steps)
        self.assertIn("step_repetition", [f["pattern"] for f in r["findings"]])

    def test_cd_prefix_then_write_is_mutation(self):
        def c(i, cmd, res):
            return [{"role": "assistant", "content": "", "tool_calls": [{"id": "c%d" % i, "type": "function",
                     "function": {"name": "bash", "arguments": json.dumps({"command": cmd})}}]},
                    {"role": "tool", "tool_call_id": "c%d" % i, "content": res}]
        msgs = [{"role": "user", "content": "x"}] + c(0, "cat q", "same") + c(1, "cd /r && echo hi > q", "ok") \
            + c(2, "cat q", "same") + c(3, "cat q", "same")
        r = LL.analyze_steps(parse_trace_obj({"messages": msgs}).steps)
        self.assertNotIn("step_repetition", [f["pattern"] for f in r["findings"]])

    @unittest.skipUnless(PAID, "history is paid")
    def test_history_default_limit_and_label(self):
        h = os.path.join(self.d, "h")
        r = cli("history", "record", h, self.p, "--label", "nightly")
        if r.returncode != 0:
            r = cli("history", "record", h, self.p, "--label", "nightly")
        self.assertEqual(r.returncode, 0, r.stderr)
        notes = []
        for base, _, files in os.walk(h):
            for f in files:
                if f.endswith(".md"):
                    notes.append(__import__("pathlib").Path(base, f).read_text())
        self.assertTrue(any("nightly" in n for n in notes))
        s = cli("history", "search", h)
        if s.returncode != 0:
            s = cli("history", "search", h)
        self.assertEqual(s.returncode, 0, s.stderr)

    @unittest.skipUnless(PAID, "MCP is paid")
    def test_mcp_tool_schemas(self):
        payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).encode() + b"\n"
        p = subprocess.run([sys.executable, os.path.join(ROOT, "cli.py"), "mcp"], input=payload, capture_output=True)
        tools = {t["name"]: t for t in json.loads(p.stdout.decode().splitlines()[0])["result"]["tools"]}
        self.assertEqual(tools["loopledger_search_history"]["inputSchema"]["properties"]["limit"]["default"], 50)
        self.assertEqual(tools["loopledger_record_history"]["inputSchema"]["additionalProperties"], False)
        self.assertEqual(sorted(tools["loopledger_record_history"]["inputSchema"]["required"]), ["history_dir", "trace_path"])

    @unittest.skipUnless(PAID, "PR comment is paid")
    def test_ci_check_writes_json_and_sarif(self):
        j = os.path.join(self.d, "c.json")
        s = os.path.join(self.d, "c.sarif")
        r = cli("ci-check", self.p, "--json-out", j, "--sarif-out", s)
        self.assertIn(r.returncode, (0, 1, 2))
        self.assertIn("summary", json.loads(__import__("pathlib").Path(j).read_text()))
        self.assertEqual(json.loads(__import__("pathlib").Path(s).read_text())["version"], "2.1.0")
        self.assertTrue(json.loads(__import__("pathlib").Path(j).read_text())["summary"]["traces"] == 1)


if __name__ == "__main__":
    unittest.main()
