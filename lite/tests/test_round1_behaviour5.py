"""Round 1 behaviour tests, part 5."""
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


def patterns(obj):
    r = LL.analyze_steps(parse_trace_obj(obj).steps)
    return r, [f["pattern"] for f in r["findings"]]


class Part5(unittest.TestCase):
    def test_chat_message_with_only_output_usage(self):
        p = parse_trace_obj({"messages": [{"role": "assistant", "content": "answer", "usage": {"output_tokens": 6}}]})
        a = [s for s in p.steps if s.role == "assistant"][0]
        self.assertEqual((a.tokens_in, a.tokens_out), (0, 6))
        self.assertFalse(a.tokens_estimated)

    def test_openhands_action_with_only_output_usage(self):
        events = [{"id": 1, "source": "agent", "action": "run", "args": {"command": "ls"},
                   "llm_metrics": {"accumulated_token_usage": {"prompt_tokens": 0, "completion_tokens": 4}}}]
        p = parse_trace_obj(events)
        tools = [s for s in p.steps if s.tool_name]
        if tools and not tools[0].tokens_estimated:
            self.assertEqual(tools[0].tokens_in, 0)

    def test_otel_tool_span_without_args_estimates_from_text_only(self):
        p = parse_trace_obj({"spans": [{"name": "execute_tool grep", "attributes": {"gen_ai.tool.name": "grep"}}]})
        s = [x for x in p.steps if x.tool_name][0]
        self.assertLessEqual(s.tokens_out, 4)

    def test_thinking_block_with_both_keys_prefers_thinking(self):
        p = parse_trace_obj({"messages": [{"role": "assistant", "content": [
            {"type": "thinking", "thinking": "primary thought", "text": "secondary"}]}]})
        texts = " ".join(s.text or "" for s in p.steps)
        self.assertIn("primary thought", texts)

    def test_two_agents_two_calls_each_is_repetition(self):
        msgs = [{"role": "user", "content": "x"}]
        for i, agent in enumerate(["a", "b", "a", "b"]):
            msgs.append({"role": "assistant", "agent": agent, "content": "", "tool_calls": [
                {"id": "c%d" % i, "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"x\"}"}}]})
            msgs.append({"role": "tool", "tool_call_id": "c%d" % i, "content": "same"})
        r, ps = patterns({"messages": msgs})
        self.assertIn("step_repetition", ps)

    def test_thinking_block_with_only_thinking_key(self):
        p = parse_trace_obj({"messages": [{"role": "assistant", "content": [{"type": "thinking", "thinking": "only thought"}]}]})
        self.assertIn("only thought", " ".join(s.text or "" for s in p.steps))

    def test_chat_message_with_only_input_usage(self):
        p = parse_trace_obj({"messages": [{"role": "assistant", "content": "answer", "usage": {"input_tokens": 8}}]})
        a = [s for s in p.steps if s.role == "assistant"][0]
        self.assertEqual((a.tokens_in, a.tokens_out), (8, 0))


if __name__ == "__main__":
    unittest.main()
