"""Round 1 behaviour tests, part 4: token accounting and content blocks."""
import json, os, sys, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PAID = os.path.exists(os.path.join(HERE, "cli.py"))
ROOT = HERE if PAID else os.path.dirname(HERE)
sys.path.insert(0, ROOT)
if PAID:
    from trace_parsers import parse_trace_obj, TraceStep  # noqa: E402
    import loop_ledger as LL  # noqa: E402
else:
    from loop_ledger_lite.trace_parsers import parse_trace_obj, TraceStep  # noqa: E402
    from loop_ledger_lite import engine as LL  # noqa: E402


class Part4(unittest.TestCase):
    def test_default_step_tokens_are_zero_and_estimated(self):
        s = TraceStep(0)
        self.assertEqual((s.tokens_in, s.tokens_out, s.tokens), (0, 0, 0))
        self.assertTrue(s.tokens_estimated)

    def test_assistant_text_without_usage_is_estimated(self):
        p = parse_trace_obj({"messages": [{"role": "user", "content": "hello"},
                                          {"role": "assistant", "content": "a fairly long answer without usage data"}]})
        a = [s for s in p.steps if s.role == "assistant"]
        self.assertTrue(a)
        self.assertTrue(all(s.tokens_estimated for s in a))
        self.assertGreater(sum(s.tokens for s in a), 0)
        self.assertEqual(LL.analyze_steps(p.steps)["token_source"], "estimated")

    def test_thinking_block_without_thinking_key_uses_text(self):
        p = parse_trace_obj({"messages": [{"role": "assistant", "content": [{"type": "thinking", "text": "alt thinking"}]}]})
        self.assertTrue(any("alt thinking" in (s.text or "") for s in p.steps))

    def test_sweagent_observation_tokens_estimated_from_result(self):
        obj = {"trajectory": [{"action": "cat big.txt", "observation": "x" * 400, "response": "r", "thought": "t"}]}
        p = parse_trace_obj(obj)
        s = [x for x in p.steps if x.tool_name][0]
        self.assertGreaterEqual(s.tokens_in, 90)

    def test_otel_tool_args_add_estimated_tokens(self):
        small = parse_trace_obj({"spans": [{"name": "execute_tool grep", "attributes": {"gen_ai.tool.name": "grep"}}]})
        big = parse_trace_obj({"spans": [{"name": "execute_tool grep", "attributes": {
            "gen_ai.tool.name": "grep", "gen_ai.tool.call.arguments": json.dumps({"pattern": "y" * 400})}}]})
        ts = sum(s.tokens for s in small.steps if s.tool_name)
        tb = sum(s.tokens for s in big.steps if s.tool_name)
        self.assertGreater(tb, ts + 50)

    def test_openhands_history_source_only(self):
        obj = {"history": [{"id": 1, "source": "user", "message": "hi"},
                           {"id": 2, "source": "agent", "action": "run", "args": {"command": "ls"}}]}
        self.assertEqual(parse_trace_obj(obj).format, "openhands")


if __name__ == "__main__":
    unittest.main()
