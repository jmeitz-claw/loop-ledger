"""Round 1 behaviour tests (Lite): observable CLI output, exit codes, parsing and detection."""
import json, os, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from loop_ledger_lite.trace_parsers import parse_trace_obj, parse_trace_text, detect_format  # noqa: E402
from loop_ledger_lite import engine as LL  # noqa: E402


def call(cid, name, args, agent=None, usage=None):
    m = {"role": "assistant", "content": "",
         "tool_calls": [{"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}
    if agent:
        m["agent"] = agent
    if usage:
        m["usage"] = usage
    return m


def result(cid, content):
    return {"role": "tool", "tool_call_id": cid, "content": content}


def trace(seq):
    msgs = []
    for i, (agent, tool, args, res) in enumerate(seq):
        msgs.append(call("c%d" % i, tool, args, agent))
        msgs.append(result("c%d" % i, res))
    return parse_trace_obj({"messages": msgs})


def pats(parsed):
    r = LL.analyze_steps(parsed.steps)
    return r, sorted(set(f["pattern"] for f in r["findings"]))


def cli(*args, cwd=ROOT):
    return subprocess.run([sys.executable, "-m", "loop_ledger_lite"] + list(args), capture_output=True, cwd=cwd,
                          env=dict(os.environ, PYTHONPATH=ROOT))


class CliBehaviour(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()

    def write(self, name, obj):
        p = os.path.join(self.d, name)
        with open(p, "w") as fh:
            json.dump(obj, fh)
        return p

    def test_warn_exit_code_is_1(self):
        msgs = []
        for i in range(4):
            msgs += [call("c%d" % i, "read_file", {"path": "a"}), result("c%d" % i, "same")]
        p = self.write("w.json", {"messages": msgs})
        r = cli("budget", p)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn(b"WARN", r.stdout)

    def test_version_and_exit_constants(self):
        r = cli("--version")
        self.assertEqual(r.returncode, 0)
        self.assertIn(b"1.0.1", r.stdout)
        self.assertEqual((LL.EXIT_PASS, LL.EXIT_WARN, LL.EXIT_FAIL, LL.EXIT_ERROR), (0, 1, 2, 3))

    def test_directory_scan_skips_manifest_and_other_files(self):
        msgs = [call("c0", "read_file", {"path": "a"}), result("c0", "x")]
        self.write("a.json", {"messages": msgs})
        self.write("MANIFEST.json", {"messages": msgs})
        self.write("notes.txt", {"messages": msgs})
        r = cli("analyze", self.d, "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        j = json.loads(r.stdout)
        n = j["summary"]["traces"] if isinstance(j, dict) and "summary" in j else 1
        self.assertEqual(n, 1)
        self.assertNotIn("MANIFEST", r.stdout.decode())

    def test_budget_observed_patterns_listed(self):
        msgs = []
        for i in range(4):
            msgs += [call("c%d" % i, "read_file", {"path": "a"}), result("c%d" % i, "same")]
        p = self.write("w.json", {"messages": msgs})
        r = cli("budget", p)
        self.assertIn(b"step_repetition", r.stdout)


class ParserBehaviour(unittest.TestCase):
    def test_usage_tokens_recorded_and_not_estimated(self):
        p = parse_trace_obj({"messages": [call("c0", "read_file", {"path": "a"}, usage={"input_tokens": 11, "output_tokens": 7}),
                                          result("c0", "x")]})
        s = [x for x in p.steps if x.tool_name][0]
        self.assertEqual((s.tokens_in, s.tokens_out), (11, 7))
        self.assertFalse(s.tokens_estimated)
        r = LL.analyze_steps(p.steps)
        self.assertEqual(r["total_tokens"], 18)
        self.assertEqual(r["token_source"], "reported")

    def test_parallel_calls_split_usage(self):
        m = {"role": "assistant", "content": "", "usage": {"input_tokens": 10, "output_tokens": 5}, "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"a\"}"}},
            {"id": "b", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"b\"}"}}]}
        p = parse_trace_obj({"messages": [m, result("a", "x"), result("b", "y")]})
        tools = [x for x in p.steps if x.tool_name]
        self.assertEqual(len(tools), 2)
        self.assertEqual(sum(x.tokens_in for x in tools), 10)
        self.assertEqual(sum(x.tokens_out for x in tools), 5)

    def test_estimated_tokens_positive_without_usage(self):
        p = parse_trace_obj({"messages": [call("c0", "read_file", {"path": "abcdef"}), result("c0", "some output")]})
        s = [x for x in p.steps if x.tool_name][0]
        self.assertTrue(s.tokens_estimated)
        self.assertGreater(s.tokens, 0)

    def test_thinking_block_text(self):
        p = parse_trace_obj({"messages": [{"role": "assistant", "content": [{"type": "thinking", "thinking": "pondering"}]}]})
        self.assertTrue(any("pondering" in (s.text or "") for s in p.steps))

    def test_openhands_history_key_detected(self):
        obj = {"history": [{"id": 1, "source": "agent", "action": "run", "args": {"command": "ls"}},
                           {"id": 2, "source": "agent", "observation": "run", "content": "a.py"}]}
        self.assertEqual(detect_format(obj), "openhands")
        self.assertEqual(parse_trace_obj(obj).format, "openhands")

    def test_openhands_source_only_events_detected(self):
        events = [{"id": 1, "source": "user", "message": "hi"}, {"id": 2, "source": "agent", "action": "run", "args": {"command": "ls"}}]
        self.assertEqual(parse_trace_obj(events).format, "openhands")

    def test_span_list_detected_as_otel(self):
        spans = [{"name": "chat", "spanId": "1", "attributes": {"gen_ai.operation.name": "chat"}}]
        self.assertEqual(detect_format(spans), "otel_genai")
        self.assertEqual(detect_format({"spanId": "1", "name": "chat", "attributes": {}}), "otel_genai")

    def test_anthropic_tool_result_attached(self):
        msgs = [{"role": "assistant", "content": [{"type": "text", "text": "reading"},
                                                   {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "a"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "file body"}]}]
        p = parse_trace_obj({"messages": msgs})
        s = [x for x in p.steps if x.tool_name][0]
        self.assertEqual(s.tool_result, "file body")
        self.assertIn("reading", s.text or "")

    def test_otel_result_from_event(self):
        obj = {"spans": [{"name": "execute_tool grep", "attributes": {"gen_ai.tool.name": "grep"},
                          "events": [{"name": "result", "attributes": {"content": "match"}}]}]}
        p = parse_trace_obj(obj)
        s = [x for x in p.steps if x.tool_name][0]
        self.assertEqual(s.tool_result, "match")


class DetectionBehaviour(unittest.TestCase):
    def test_editor_view_is_not_mutation(self):
        p = trace([("a", "read_file", {"path": "x"}, "same"),
                   ("a", "str_replace_editor", {"command": "view", "path": "y"}, "content"),
                   ("a", "read_file", {"path": "x"}, "same"),
                   ("a", "read_file", {"path": "x"}, "same")])
        r, ps = pats(p)
        self.assertIn("step_repetition", ps)

    def test_editor_edit_is_mutation(self):
        p = trace([("a", "read_file", {"path": "x"}, "same"),
                   ("a", "str_replace_editor", {"command": "str_replace", "path": "x"}, "ok"),
                   ("a", "read_file", {"path": "x"}, "same"),
                   ("a", "read_file", {"path": "x"}, "same")])
        r, ps = pats(p)
        self.assertNotIn("step_repetition", ps)

    def test_shell_reads_are_not_mutations(self):
        for cmd in ("cd /repo && cat x", "python -c 'print(1)'", "sed -n '1,5p' x"):
            p = trace([("a", "bash", {"command": "cat q"}, "same"),
                       ("a", "bash", {"command": cmd}, "ok"),
                       ("a", "bash", {"command": "cat q"}, "same"),
                       ("a", "bash", {"command": "cat q"}, "same")])
            r, ps = pats(p)
            self.assertIn("step_repetition", ps, cmd)

    def test_shell_write_is_mutation(self):
        p = trace([("a", "bash", {"command": "cat q"}, "same"),
                   ("a", "bash", {"command": "echo hi > q"}, "ok"),
                   ("a", "bash", {"command": "cat q"}, "same"),
                   ("a", "bash", {"command": "cat q"}, "same")])
        r, ps = pats(p)
        self.assertNotIn("step_repetition", ps)

    def test_cross_agent_single_calls_not_step_repetition(self):
        p = trace([("a", "read_file", {"path": "x"}, "same"), ("b", "read_file", {"path": "x"}, "same"),
                   ("c", "read_file", {"path": "x"}, "same")])
        r, ps = pats(p)
        self.assertNotIn("step_repetition", ps)
        self.assertIn("duplicate_work", ps)

    def test_cycle_repeat_count(self):
        seq = []
        for i in range(4):
            seq += [("a", "read_file", {"path": "x"}, "same"), ("a", "grep", {"q": "y"}, "same")]
        r, ps = pats(trace(seq))
        cyc = [f for f in r["findings"] if f["pattern"] == "call_cycle"]
        self.assertTrue(cyc)
        self.assertEqual(cyc[0]["repeat_count"], 4)

    def test_retry_storm_counts_failures(self):
        p = trace([("a", "fetch", {"url": "u"}, "Error: timeout")] * 3)
        r, ps = pats(p)
        self.assertIn("retry_storm", ps)
        p2 = trace([("a", "fetch", {"url": "u"}, "Error: timeout")] * 2)
        r2, ps2 = pats(p2)
        self.assertNotIn("retry_storm", ps2)

    def test_ping_pong_two_agents(self):
        seq = []
        for i in range(4):
            seq.append(("agent%d" % (i % 2 + 1), "transfer_to_agent%d" % ((i + 1) % 2 + 1), {"task": "t"}, "ok"))
        r, ps = pats(trace(seq))
        self.assertIn("ping_pong_handoff", ps)


if __name__ == "__main__":
    unittest.main()
