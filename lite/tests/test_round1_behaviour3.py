"""Round 1 behaviour tests, part 3."""
import json, os, sys, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PAID = os.path.exists(os.path.join(HERE, "cli.py"))
ROOT = HERE if PAID else os.path.dirname(HERE)
sys.path.insert(0, ROOT)
if PAID:
    from trace_parsers import parse_trace_obj  # noqa: E402
    import loop_ledger as LL  # noqa: E402
else:
    from loop_ledger_lite.trace_parsers import parse_trace_obj  # noqa: E402
    from loop_ledger_lite import engine as LL  # noqa: E402


def call(i, name, args, agent=None):
    m = {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c%d" % i, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}
    if agent:
        m["agent"] = agent
    return m


class Part3(unittest.TestCase):
    def test_anthropic_result_with_tool_call_id(self):
        msgs = [{"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "a"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_call_id": "t1", "content": "body via call id"}]}]
        p = parse_trace_obj({"messages": msgs})
        s = [x for x in p.steps if x.tool_name][0]
        self.assertEqual(s.tool_result, "body via call id")

    def test_reasoning_block_text_field(self):
        p = parse_trace_obj({"messages": [{"role": "assistant", "content": [{"type": "reasoning", "text": "reasoned text"}]}]})
        self.assertTrue(any("reasoned text" in (s.text or "") for s in p.steps))

    def test_claude_code_usage_marks_reported(self):
        lines = [{"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": "u1", "name": "Read", "input": {"file_path": "a"}}],
            "usage": {"input_tokens": 9, "output_tokens": 3}}},
            {"type": "user", "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "u1", "content": "x"}]}}]
        p = parse_trace_obj(lines)
        s = [x for x in p.steps if x.tool_name][0]
        self.assertFalse(s.tokens_estimated)
        self.assertEqual(s.tokens, 12)

    def test_one_agent_repeating_among_others_is_repetition(self):
        msgs = [{"role": "user", "content": "x"}]
        seq = [("a", 0), ("b", 1), ("a", 2), ("a", 3)]
        for agent, i in seq:
            msgs.append(call(i, "read_file", {"path": "x"}, agent))
            msgs.append({"role": "tool", "tool_call_id": "c%d" % i, "content": "same"})
        r = LL.analyze_steps(parse_trace_obj({"messages": msgs}).steps)
        self.assertIn("step_repetition", [f["pattern"] for f in r["findings"]])

    def test_sweagent_reported_tokens(self):
        obj = {"trajectory": [{"action": "ls -F", "observation": "a.py", "response": "look", "thought": "t"}],
               "info": {}}
        p = parse_trace_obj(obj)
        self.assertTrue(all(s.tokens >= 0 for s in p.steps))
        self.assertGreater(sum(s.tokens for s in p.steps), 0)


if __name__ == "__main__":
    unittest.main()
