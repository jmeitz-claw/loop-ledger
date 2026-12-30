"""Unit tests for LoopLedger v1.0.0 parsers, detectors, budget, CI, history, MCP, CLI."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from loop_ledger_lite.demo import demo_trace as demo_trace_obj
sys.path.insert(0, HERE)

from loop_ledger_lite.trace_parsers import parse_trace_file, parse_trace_obj, parse_trace_text, detect_format, infer_error  # noqa: E402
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
    """seq: list of (agent, tool, args, result) or dict messages."""
    msgs = []
    for i, item in enumerate(seq):
        if isinstance(item, dict):
            msgs.append(item)
            continue
        agent, tool, args, res = item
        cid = "c%d" % i
        msgs.append(call(cid, tool, args, agent))
        msgs.append(result(cid, res))
    return parse_trace_obj({"messages": msgs})


def patterns(parsed, **kw):
    r = LL.analyze_steps(parsed.steps, **kw)
    return r, sorted(set(f["pattern"] for f in r["findings"]))


class ParserTests(unittest.TestCase):
    def test_chat_openai_tool_calls(self):
        p = trace([("agent", "Bash", {"command": "ls"}, "a.py")])
        tools = [s for s in p.steps if s.tool_name]
        self.assertEqual(len(tools), 1)
        self.assertEqual(tools[0].tool_name, "Bash")
        self.assertEqual(tools[0].tool_args, {"command": "ls"})
        self.assertEqual(tools[0].tool_result, "a.py")
        self.assertEqual(p.format, "chat_messages")

    def test_anthropic_blocks_and_usage(self):
        obj = {"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [
                {"type": "text", "text": "looking"},
                {"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "a.py"}}],
             "usage": {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 50}},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "print(1)"}]},
        ]}
        p = parse_trace_obj(obj)
        s = [x for x in p.steps if x.tool_name][0]
        self.assertEqual(s.tool_result, "print(1)")
        self.assertFalse(s.tokens_estimated)
        self.assertEqual(s.tokens_in, 150)
        self.assertEqual(s.tokens_out, 20)
        self.assertEqual(LL.analyze_steps(p.steps)["token_source"], "reported")

    def test_claude_code_jsonl(self):
        lines = [
            {"type": "system", "message": "x"},
            {"type": "assistant", "timestamp": "2026-01-01T00:00:00Z", "message": {"role": "assistant", "content": [
                {"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {"command": "pytest"}}],
                "usage": {"input_tokens": 10, "output_tokens": 5}}},
            {"type": "user", "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "1 passed", "is_error": False}]}},
        ]
        text = "\n".join(json.dumps(x) for x in lines)
        p = parse_trace_text(text)
        self.assertEqual(p.format, "claude_code_jsonl")
        s = [x for x in p.steps if x.tool_name][0]
        self.assertEqual(s.tool_result, "1 passed")
        self.assertEqual(s.timestamp, "2026-01-01T00:00:00Z")
        self.assertFalse(s.tokens_estimated)

    def test_openhands_events(self):
        events = [
            {"id": 1, "source": "user", "action": "message", "message": "fix it"},
            {"id": 2, "source": "agent", "action": "run", "args": {"command": "ls", "thought": "look"}, "message": "Running"},
            {"id": 3, "source": "agent", "observation": "run", "content": "a.py", "extras": {}},
            {"id": 4, "source": "agent", "action": "finish", "args": {"outputs": {}}},
        ]
        p = parse_trace_obj(events)
        self.assertEqual(p.format, "openhands")
        tools = [s for s in p.steps if s.tool_name]
        self.assertEqual(tools[0].tool_name, "execute_bash")
        self.assertEqual(tools[0].tool_result, "a.py")
        self.assertEqual(tools[1].tool_name, "finish")

    def test_sweagent_trajectory(self):
        obj = {"trajectory": [
            {"action": "ls -F", "observation": "a.py", "response": "let me look", "thought": "look"},
            {"action": "submit", "observation": "", "response": "done", "thought": ""},
        ], "info": {}}
        p = parse_trace_obj(obj)
        self.assertEqual(p.format, "sweagent")
        self.assertEqual(p.steps[0].tool_name, "ls")
        self.assertEqual(p.steps[0].tool_args, {"command": "ls -F"})
        self.assertEqual(p.steps[1].tool_name, "submit")

    def test_otel_spans(self):
        obj = {"resourceSpans": [{"scopeSpans": [{"spans": [
            {"name": "execute_tool grep", "startTimeUnixNano": "200", "attributes": [
                {"key": "gen_ai.operation.name", "value": {"stringValue": "execute_tool"}},
                {"key": "gen_ai.tool.name", "value": {"stringValue": "grep"}},
                {"key": "gen_ai.tool.call.arguments", "value": {"stringValue": "{\"pattern\": \"x\"}"}},
                {"key": "gen_ai.agent.name", "value": {"stringValue": "researcher"}}]},
            {"name": "chat gpt", "startTimeUnixNano": "100", "attributes": [
                {"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}},
                {"key": "gen_ai.usage.input_tokens", "value": {"intValue": 30}},
                {"key": "gen_ai.usage.output_tokens", "value": {"intValue": "7"}}]},
        ]}]}]}
        p = parse_trace_obj(obj)
        self.assertEqual(p.format, "otel_genai")
        self.assertEqual(len(p.steps), 2)
        self.assertEqual(p.steps[0].tokens_in, 30)
        self.assertEqual(p.steps[0].tokens_out, 7)
        self.assertEqual(p.steps[1].tool_name, "grep")
        self.assertEqual(p.steps[1].tool_args, {"pattern": "x"})
        self.assertEqual(p.steps[1].agent_id, "researcher")

    def test_multi_agent_sender_fields(self):
        obj = {"messages": [
            {"role": "assistant", "sender": "alice", "content": "", "tool_calls": [
                {"id": "1", "function": {"name": "search", "arguments": "{\"q\": \"a\"}"}}]},
            {"role": "tool", "tool_call_id": "1", "content": "res"},
            {"role": "assistant", "name": "bob", "content": "ok"},
        ]}
        p = parse_trace_obj(obj)
        self.assertEqual(p.steps[0].agent_id, "alice")
        self.assertEqual(p.steps[1].agent_id, "bob")

    def test_handoff_tool_and_field(self):
        obj = {"messages": [
            {"role": "assistant", "agent": "a", "content": "", "tool_calls": [
                {"id": "1", "function": {"name": "transfer_to_b", "arguments": "{}"}}]},
            {"role": "assistant", "agent": "b", "content": "back", "handoff_to": "a"},
        ]}
        p = parse_trace_obj(obj)
        self.assertEqual(p.steps[0].handoff_to, "b")
        self.assertEqual(p.steps[1].handoff_to, "a")

    def test_malformed_jsonl_continues(self):
        good = json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": "x", "name": "Bash", "input": {"command": "ls"}}]}})
        text = good + "\n{\"type\": \"user\", \"message\": {trunc\n" + json.dumps(
            {"type": "user", "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "x", "content": "ok"}]}}) + "\n"
        p = parse_trace_text(text)
        self.assertEqual(len(p.warnings), 1)
        self.assertIn("line 2", p.warnings[0].location)
        self.assertEqual([s for s in p.steps if s.tool_name][0].tool_result, "ok")

    def test_non_object_messages_and_garbage(self):
        p = parse_trace_obj({"messages": ["oops", 3, {"role": "assistant", "content": "hi"}]})
        self.assertEqual(len(p.warnings), 2)
        self.assertEqual(len(p.steps), 1)
        p2 = parse_trace_text("not json at all")
        self.assertTrue(p2.warnings)
        self.assertEqual(p2.steps, [])
        p3 = parse_trace_text("")
        self.assertTrue(p3.warnings)
        p4 = parse_trace_file(os.path.join(HERE, "does-not-exist.json"))
        self.assertTrue(p4.warnings)

    def test_parallel_tool_calls_matched_by_id(self):
        obj = {"messages": [
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "a", "function": {"name": "Read", "arguments": "{\"file_path\": \"a\"}"}},
                {"id": "b", "function": {"name": "Read", "arguments": "{\"file_path\": \"b\"}"}}]},
            {"role": "tool", "tool_call_id": "b", "content": "B"},
            {"role": "tool", "tool_call_id": "a", "content": "A"},
        ]}
        p = parse_trace_obj(obj)
        self.assertEqual([s.tool_result for s in p.steps], ["A", "B"])

    def test_orphan_tool_result_warns(self):
        p = parse_trace_obj({"messages": [{"role": "tool", "tool_call_id": "zz", "content": "x"}]})
        self.assertTrue(p.warnings)
        self.assertEqual(p.steps[0].kind, "tool_result")

    def test_detect_format_unknown(self):
        self.assertEqual(detect_format({"foo": 1}), "unknown")
        self.assertEqual(detect_format([]), "unknown")

    def test_error_inference(self):
        self.assertTrue(infer_error("Traceback (most recent call last):\n  File x"))
        self.assertTrue(infer_error("Exit code 1\nboom"))
        self.assertTrue(infer_error('{"returncode": 2, "output": "x"}'))
        self.assertFalse(infer_error('{"returncode": 0, "output": "FAILED tests mention"}'))
        self.assertFalse(infer_error("=== 3 failed, 10 passed in 1s ==="))
        self.assertTrue(infer_error("anything", True))
        self.assertTrue(infer_error("done\n[Command finished with exit code 1]"))
        self.assertFalse(infer_error("usage: prog [-h]\noptions"))


class DetectorTests(unittest.TestCase):
    def test_step_repetition(self):
        p = trace([("a", "Bash", {"command": "ls"}, "x")] * 4)
        r, pats = patterns(p)
        self.assertIn("step_repetition", pats)
        f = [f for f in r["findings"] if f["pattern"] == "step_repetition"][0]
        self.assertEqual(f["wasted_step_count"], 3)
        self.assertEqual(r["wasted_steps"], 3)

    def test_two_repeats_not_loop(self):
        p = trace([("a", "Bash", {"command": "ls"}, "x")] * 2)
        _, pats = patterns(p)
        self.assertNotIn("step_repetition", pats)

    def test_volatile_fields_ignored(self):
        p = trace([("a", "search", {"q": "x", "request_id": str(i), "timestamp": i}, "same") for i in range(3)])
        _, pats = patterns(p)
        self.assertIn("step_repetition", pats)

    def test_pagination_not_repetition(self):
        p = trace([("a", "Read", {"file_path": "big.py", "offset": o, "limit": 100}, "chunk %d" % o)
                   for o in (0, 100, 200, 300)])
        _, pats = patterns(p)
        self.assertEqual(pats, [])
        p2 = trace([("a", "Bash", {"command": "sed -n '%d,%dp' big.py" % (o, o + 49)}, "lines %d" % o)
                    for o in (1, 50, 100, 150)])
        _, pats2 = patterns(p2)
        self.assertEqual(pats2, [])

    def test_git_status_before_after_edit_not_repetition(self):
        p = trace([
            ("a", "Bash", {"command": "git status --short"}, ""),
            ("a", "Edit", {"file_path": "a.py", "old_string": "x", "new_string": "y"}, "updated"),
            ("a", "Bash", {"command": "git status --short"}, " M a.py"),
            ("a", "Edit", {"file_path": "a.py", "old_string": "y", "new_string": "z"}, "updated"),
            ("a", "Bash", {"command": "git status --short"}, " M a.py"),
        ])
        _, pats = patterns(p)
        self.assertNotIn("step_repetition", pats)

    def test_iterative_edits_not_repetition(self):
        p = trace([("a", "Edit", {"file_path": "a.py", "old_string": "v%d" % i, "new_string": "v%d" % (i + 1)},
                    "updated") for i in range(5)])
        _, pats = patterns(p)
        self.assertNotIn("step_repetition", pats)

    def test_changed_result_not_repetition(self):
        p = trace([("a", "Bash", {"command": "date"}, "t%d" % i) for i in range(4)])
        _, pats = patterns(p)
        self.assertNotIn("step_repetition", pats)

    def test_cycle_repetition(self):
        seq = [("a", "Bash", {"command": "ls"}, "x"), ("a", "Bash", {"command": "pwd"}, "/")] * 3
        _, pats = patterns(trace(seq))
        self.assertIn("step_repetition", pats)

    def test_retry_storm(self):
        p = trace([("a", "Bash", {"command": "python x.py"}, "bash: python: command not found")] * 3)
        r, pats = patterns(p)
        self.assertIn("retry_storm", pats)
        f = [f for f in r["findings"] if f["pattern"] == "retry_storm"][0]
        self.assertEqual(f["wasted_step_count"], 2)
        self.assertNotIn("step_repetition", pats)

    def test_retry_with_changed_args_not_storm(self):
        p = trace([("a", "Bash", {"command": "python x.py"}, "bash: python: command not found"),
                   ("a", "Bash", {"command": "python3 x.py"}, "Traceback (most recent call last):\n err"),
                   ("a", "Bash", {"command": "python3 -X x.py"}, "Exit code 1\nerr")])
        _, pats = patterns(p)
        self.assertNotIn("retry_storm", pats)

    def test_retry_then_success(self):
        p = trace([("a", "Bash", {"command": "make"}, "Exit code 2\nfail"),
                   ("a", "Bash", {"command": "make"}, "Exit code 2\nfail"),
                   ("a", "Bash", {"command": "make"}, "ok")])
        _, pats = patterns(p)
        self.assertNotIn("retry_storm", pats)

    def test_ping_pong_explicit(self):
        msgs = []
        for i, (a, b) in enumerate([("coder", "reviewer"), ("reviewer", "coder"), ("coder", "reviewer"),
                                    ("reviewer", "coder")]):
            msgs.append({"role": "assistant", "agent": a, "content": "over to you", "handoff_to": b})
        _, pats = patterns(parse_trace_obj({"messages": msgs}))
        self.assertIn("ping_pong_handoff", pats)

    def test_ping_pong_three_agents(self):
        msgs = []
        seq = [("a", "b"), ("b", "c"), ("c", "a"), ("a", "b"), ("b", "c")]
        for a, b in seq:
            msgs.append({"role": "assistant", "agent": a, "content": "", "tool_calls": [
                {"id": "h%d" % len(msgs), "function": {"name": "transfer_to_" + b, "arguments": "{}"}}]})
        _, pats = patterns(parse_trace_obj({"messages": msgs}))
        self.assertIn("ping_pong_handoff", pats)

    def test_ping_pong_agent_switches(self):
        seq = []
        for i, ag in enumerate(["planner", "coder", "planner", "coder", "planner"]):
            seq.append((ag, "Bash", {"command": "echo turn %d" % i}, "turn %d" % i))
        _, pats = patterns(trace(seq))
        self.assertIn("ping_pong_handoff", pats)

    def test_handoffs_with_progress_not_ping_pong(self):
        seq = []
        agents = ["coder", "reviewer", "coder", "reviewer"]
        msgs = []
        for i, ag in enumerate(agents):
            cid = "e%d" % i
            msgs.append(call(cid, "Edit", {"file_path": "a.py", "old_string": str(i), "new_string": str(i + 1)}, ag))
            msgs.append(result(cid, "updated"))
            msgs.append({"role": "assistant", "agent": ag, "content": "next",
                         "handoff_to": agents[(i + 1) % 2]})
        _, pats = patterns(parse_trace_obj({"messages": msgs}))
        self.assertNotIn("ping_pong_handoff", pats)

    def test_duplicate_work(self):
        p = trace([("planner", "Read", {"file_path": "a.py"}, "code"),
                   ("researcher", "Read", {"file_path": "a.py"}, "code")])
        r, pats = patterns(p)
        self.assertIn("duplicate_work", pats)
        self.assertEqual(r["wasted_steps"], 1)

    def test_duplicate_after_edit_not_duplicate(self):
        p = trace([("planner", "Read", {"file_path": "a.py"}, "code"),
                   ("coder", "Edit", {"file_path": "a.py", "old_string": "c", "new_string": "d"}, "updated"),
                   ("researcher", "Read", {"file_path": "a.py"}, "dode")])
        _, pats = patterns(p)
        self.assertNotIn("duplicate_work", pats)

    def test_same_agent_not_duplicate_work(self):
        p = trace([("planner", "Read", {"file_path": "a.py"}, "code")] * 2)
        _, pats = patterns(p)
        self.assertNotIn("duplicate_work", pats)

    def test_missed_termination_after_passing_tests(self):
        p = trace([
            ("a", "Edit", {"file_path": "a.py", "old_string": "x", "new_string": "y"}, "updated"),
            ("a", "Bash", {"command": "pytest -q"}, "5 passed in 0.1s"),
            ("a", "Bash", {"command": "pytest -q"}, "5 passed in 0.1s"),
            ("a", "Bash", {"command": "pytest -q"}, "5 passed in 0.1s"),
        ])
        r, pats = patterns(p)
        self.assertIn("missed_termination", pats)

    def test_wrapup_checks_after_pass_not_missed(self):
        p = trace([
            ("a", "Edit", {"file_path": "a.py", "old_string": "x", "new_string": "y"}, "updated"),
            ("a", "Bash", {"command": "pytest -q"}, "5 passed in 0.1s"),
            ("a", "Bash", {"command": "flake8 a.py"}, ""),
            ("a", "Bash", {"command": "git diff"}, "diff"),
        ])
        _, pats = patterns(p)
        self.assertNotIn("missed_termination", pats)

    def test_more_edits_after_pass_not_missed(self):
        p = trace([
            ("a", "Bash", {"command": "pytest -q"}, "5 passed in 0.1s"),
            ("a", "Bash", {"command": "pytest -q"}, "5 passed in 0.1s"),
            ("a", "Edit", {"file_path": "a.py", "old_string": "x", "new_string": "y"}, "updated"),
            ("a", "Bash", {"command": "pytest -q"}, "6 passed in 0.1s"),
        ])
        _, pats = patterns(p)
        self.assertNotIn("missed_termination", pats)

    def test_terminal_tool_then_more_calls(self):
        p = trace([
            ("a", "finish", {}, "done"),
            ("a", "Bash", {"command": "ls"}, "x"),
        ])
        _, pats = patterns(p)
        self.assertIn("missed_termination", pats)

    def test_token_estimation_label(self):
        p = trace([("a", "Bash", {"command": "ls"}, "x")])
        r = LL.analyze_steps(p.steps)
        self.assertEqual(r["token_source"], "estimated")
        self.assertGreater(r["total_tokens"], 0)

    def test_overlapping_waste_counted_once(self):
        r = LL.analyze_steps(parse_trace_obj(demo_trace_obj()).steps)
        union = set()
        for f in r["findings"]:
            union.update(f["wasted_steps"])
        self.assertEqual(r["wasted_steps"], len(union))
        self.assertEqual(sum(r["patterns"][p]["wasted_steps"] for p in LL.PATTERNS), len(union))


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.r = LL.analyze_steps(parse_trace_obj(demo_trace_obj()).steps)
        self.clean = LL.analyze_steps(trace([("a", "Bash", {"command": "ls"}, "x")]).steps)

    def test_pass(self):
        b = LL.evaluate_budget(self.clean)
        self.assertEqual((b["verdict"], b["exit_code"]), ("PASS", 0))
        b = LL.evaluate_budget(self.r, max_waste_pct=99)
        self.assertEqual(b["verdict"], "PASS")

    def test_warn_without_limits(self):
        b = LL.evaluate_budget(self.r)
        self.assertEqual((b["verdict"], b["exit_code"]), ("WARN", 1))

    def test_warn_near_limit(self):
        pct = self.r["waste_step_pct"]
        b = LL.evaluate_budget(self.r, max_waste_pct=pct + 1)
        self.assertEqual(b["verdict"], "WARN")

    def test_fail_pct_and_pattern(self):
        b = LL.evaluate_budget(self.r, max_waste_pct=1)
        self.assertEqual((b["verdict"], b["exit_code"]), ("FAIL", 2))
        b = LL.evaluate_budget(self.clean, fail_on_pattern=["retry_storm"])
        self.assertEqual(b["verdict"], "PASS")
        b = LL.evaluate_budget(self.r, fail_on_pattern=["retry_storm"])
        self.assertEqual(b["verdict"], "FAIL")

    def test_fail_steps_tokens(self):
        self.assertEqual(LL.evaluate_budget(self.r, max_wasted_steps=1)["verdict"], "FAIL")
        self.assertEqual(LL.evaluate_budget(self.r, max_wasted_tokens=1)["verdict"], "FAIL")

    def test_unknown_pattern(self):
        with self.assertRaises(ValueError):
            LL.evaluate_budget(self.r, fail_on_pattern=["nope"])


