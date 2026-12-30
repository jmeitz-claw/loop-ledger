"""Round 3 behaviour tests."""
import json, os, sys, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PAID = os.path.exists(os.path.join(HERE, "cli.py"))
ROOT = HERE if PAID else os.path.dirname(HERE)
sys.path.insert(0, ROOT)
if PAID:
    import loop_ledger as LL  # noqa: E402
    from trace_parsers import parse_trace_obj, parse_trace_file  # noqa: E402
else:
    from loop_ledger_lite import engine as LL  # noqa: E402
    from loop_ledger_lite.trace_parsers import parse_trace_obj, parse_trace_file  # noqa: E402
import tempfile  # noqa: E402


def chat(calls):
    msgs = [{"role": "user", "content": "do the task"}]
    for i, c in enumerate(calls):
        name, a = c[0], c[1]
        res = c[2] if len(c) > 2 else "same"
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": "c%d" % i, "type": "function", "function": {"name": name, "arguments": json.dumps(a)}}]})
        msgs.append({"role": "tool", "tool_call_id": "c%d" % i, "content": res})
    return {"messages": msgs}


class R3(unittest.TestCase):
    def test_preview_keeps_unicode_arguments_readable(self):
        steps = [s for s in parse_trace_obj(chat([("read_file", {"path": "caf\u00e9.txt"})] * 3)).steps if s.tool_name]
        self.assertIn("caf\u00e9", LL._args_preview(steps[0]))

    def test_openhands_think_action_with_text_is_a_step(self):
        p = parse_trace_obj([{"id": 1, "source": "agent", "action": "think", "args": {"thought": "plan the fix"},
                              "message": "plan the fix"}])
        self.assertTrue(any("plan the fix" in (s.text or "") for s in p.steps), [(s.kind, s.text) for s in p.steps])

    def test_otel_resource_spans_with_scope_spans(self):
        obj = {"resourceSpans": [{"scopeSpans": [{"spans": [
            {"name": "execute_tool grep", "attributes": [{"key": "gen_ai.tool.name", "value": {"stringValue": "grep"}}],
             "startTimeUnixNano": "1"}]}]}]}
        p = parse_trace_obj(obj)
        self.assertTrue(any(s.tool_name == "grep" for s in p.steps), p.format)

    def test_orphan_tool_result_error_flag_is_kept(self):
        p = parse_trace_obj({"messages": [{"role": "user", "content": "x"},
                                          {"role": "tool", "tool_call_id": "missing", "content": "boom", "is_error": True}]})
        orphans = [s for s in p.steps if s.kind == "tool_result"]
        self.assertTrue(orphans and orphans[0].is_error)

    def test_retry_after_error_on_same_target_is_retry_storm(self):
        calls = [("read_file", {"path": "a.py"}, "Error: not found")] * 3 + [("read_file", {"path": "a.py"}, "ok")]
        r = LL.analyze_steps(parse_trace_obj(chat(calls)).steps)
        self.assertIn("retry_storm", [f["pattern"] for f in r["findings"]])

    def test_wasted_step_at_index_zero_is_counted(self):
        obj = {"messages": []}
        for i in range(4):
            obj["messages"].append({"role": "assistant", "content": "", "tool_calls": [
                {"id": "c%d" % i, "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"a\"}"}}]})
            obj["messages"].append({"role": "tool", "tool_call_id": "c%d" % i, "content": "same"})
        r = LL.analyze_steps(parse_trace_obj(obj).steps)
        self.assertEqual(r["wasted_steps"], 3)

    def test_single_pass_reader_matches_text_parser(self):
        d = tempfile.mkdtemp()
        cases = []
        lines = [json.dumps(m) for m in chat([("grep", {"q": str(i % 3)}) for i in range(6)])["messages"]]
        cases.append("\n".join(lines) + "\n")
        cases.append(json.dumps(chat([("grep", {"q": "a"})] * 3), indent=2))
        cases.append("\n".join(lines[:2] + ["{bad"] + lines[2:]))
        cases.append("\ufeff" + "\r\n".join(lines))
        cases.append("   \n")
        for i, text in enumerate(cases):
            p = os.path.join(d, "c%d.jsonl" % i)
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(text)
            mod = sys.modules[parse_trace_file.__module__]
            a = LL.analyze_parsed(parse_trace_file(p))
            with open(p, encoding="utf-8") as fh:
                b = LL.analyze_parsed(mod.parse_trace_text(fh.read(), source=p))
            self.assertEqual(json.dumps(a, sort_keys=True, default=str), json.dumps(b, sort_keys=True, default=str), i)


if __name__ == "__main__":
    unittest.main()
