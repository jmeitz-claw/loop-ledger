"""Regression tests for real-world false positives and parser issues found on
nvidia/Open-SWE-Traces v2.0 public agent traces (see BENCHMARK_OSS.md)."""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from loop_ledger_lite.trace_parsers import infer_error, parse_trace_obj  # noqa: E402
from loop_ledger_lite import engine as LL  # noqa: E402
from test_engine_paid_port import trace, patterns  # noqa: E402


def submit_review(agent="agent"):
    return [{"role": "assistant", "content": "Submitting.", "tool_calls": [
        {"id": "s1", "type": "function", "function": {"name": "submit", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "s1", "content":
            "OBSERVATION:\nThank you for your work on this issue. Please carefully follow the steps below to help "
            "review your changes.\n\n1. If you made any changes to your code after running the reproduction script..."}]


class HardeningTests(unittest.TestCase):
    def test_sweagent_submit_review_protocol_not_missed_termination(self):
        msgs = []
        p0 = trace([("agent", "Edit", {"file_path": "a.py", "old_string": "x", "new_string": "y"}, "edited")])
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": "e", "function": {"name": "str_replace_editor",
                                     "arguments": json.dumps({"command": "str_replace", "path": "a.py"})}}]})
        msgs.append({"role": "tool", "tool_call_id": "e", "content": "The file a.py has been edited."})
        msgs += submit_review()
        msgs.append({"role": "assistant", "content": "Clean. Submitting again:", "tool_calls": [
            {"id": "g", "function": {"name": "bash", "arguments": "{\"command\": \"git status --short\"}"}}]})
        msgs.append({"role": "tool", "tool_call_id": "g", "content": "OBSERVATION:\nM  a.py"})
        msgs.append({"role": "assistant", "content": "Submitting.", "tool_calls": [
            {"id": "s2", "function": {"name": "submit", "arguments": "{}"}}]})
        _, pats = patterns(parse_trace_obj({"messages": msgs}))
        self.assertNotIn("missed_termination", pats)
        self.assertIsNotNone(p0)

    def test_editor_usage_error_detected(self):
        res = ("OBSERVATION:\nusage: str_replace_editor [-h] [--file_text FILE_TEXT]\n"
               "                          [--view_range VIEW_RANGE VIEW_RANGE]\n"
               "                          command path\n"
               "str_replace_editor: error: argument --view_range: expected 2 arguments\n")
        self.assertTrue(infer_error(res))

    def test_editor_usage_errors_form_retry_storm_only_with_same_args(self):
        res = "OBSERVATION:\nusage: str_replace_editor [-h]\nstr_replace_editor: error: argument --view_range: expected 2 arguments\n"
        same = {"command": "view", "path": "a.py", "view_range": "[10,"}
        p = trace([("agent", "str_replace_editor", same, res)] * 3)
        _, pats = patterns(p)
        self.assertIn("retry_storm", pats)
        diff = trace([("agent", "str_replace_editor", {"command": "view", "path": "a.py", "view_range": "[10,"}, res),
                      ("agent", "str_replace_editor", {"command": "view", "path": "a.py", "view_range": [10, 20]}, "ok"),
                      ("agent", "str_replace_editor", {"command": "view", "path": "a.py", "view_range": "[30,"}, res)])
        _, pats2 = patterns(diff)
        self.assertNotIn("retry_storm", pats2)

    def test_echo_mentioning_black_is_not_mutation(self):
        p = trace([("agent", "bash", {"command": "(python -m black --check a.py 2>/dev/null || echo \"black not installed - skipping\")"},
                    "black not installed - skipping")])
        self.assertFalse(LL.is_mutation(p.steps[0]))

    def test_black_reformat_is_mutation_but_check_is_not(self):
        p = trace([("agent", "bash", {"command": "python -m black utils/x.py"}, "reformatted utils/x.py")])
        self.assertTrue(LL.is_mutation(p.steps[0]))
        p2 = trace([("agent", "bash", {"command": "python -m black --check --diff a.py"}, "would reformat")])
        self.assertFalse(LL.is_mutation(p2.steps[0]))

    def test_python_heredoc_file_write_is_mutation(self):
        cmd = "python - <<'EOF'\npath = 'a.py'\nwith open(path, 'w') as f:\n    f.write('x')\nEOF\ngit diff"
        p = trace([
            ("agent", "bash", {"command": "python repro.py"}, "same output"),
            ("agent", "bash", {"command": cmd}, "diff"),
            ("agent", "bash", {"command": "python repro.py"}, "same output"),
            ("agent", "bash", {"command": "python repro.py"}, "same output"),
        ])
        self.assertTrue(LL.is_mutation(p.steps[1]))
        # reruns separated by a write are verification, and only two identical reruns follow
        _, pats = patterns(p)
        self.assertNotIn("step_repetition", pats)

    def test_wrapup_lint_after_passing_tests_not_missed_termination(self):
        p = trace([
            ("agent", "Edit", {"file_path": "a.py", "old_string": "x", "new_string": "y"}, "updated"),
            ("agent", "Bash", {"command": "python -m pytest -q"}, "28 passed in 0.06s"),
            ("agent", "Read", {"file_path": "a.py", "offset": 46, "limit": 100}, "code"),
            ("agent", "Bash", {"command": "flake8 a.py && mypy a.py"}, "clean"),
            ("agent", "Bash", {"command": "which black isort"}, "/usr/bin/black"),
        ])
        _, pats = patterns(p)
        self.assertNotIn("missed_termination", pats)

    def test_completion_claim_then_fresh_review_not_missed(self):
        msgs = []
        seq = [("Edit", {"file_path": "a.py", "old_string": "x", "new_string": "y"}, "updated", ""),
               ("Bash", {"command": "pytest -q"}, "5 passed in 0.1s", "All tests pass. Let me reconsider the design."),
               ("Bash", {"command": "git diff"}, "diff", "The implementation is complete and all tests pass."),
               ("Bash", {"command": "git status --short"}, " M a.py", "Everything works.")]
        for i, (tool, args, res, text) in enumerate(seq):
            msgs.append({"role": "assistant", "content": text, "tool_calls": [
                {"id": "k%d" % i, "function": {"name": tool, "arguments": json.dumps(args)}}]})
            msgs.append({"role": "tool", "tool_call_id": "k%d" % i, "content": res})
        _, pats = patterns(parse_trace_obj({"messages": msgs}))
        self.assertNotIn("missed_termination", pats)

    def test_openhands_finish_summary_not_counted_as_waste(self):
        msgs = []
        for i in range(2):
            msgs.append({"role": "assistant", "content": "I've implemented the validation. Final review.", "tool_calls": [
                {"id": "v%d" % i, "function": {"name": "str_replace_editor",
                                               "arguments": json.dumps({"command": "view", "path": "a%d.py" % i})}}]})
            msgs.append({"role": "tool", "tool_call_id": "v%d" % i, "content": "code"})
        msgs.append({"role": "assistant", "content": "I've implemented the fix.", "tool_calls": [
            {"id": "f", "function": {"name": "finish", "arguments": "{\"message\": \"done\"}"}}]})
        _, pats = patterns(parse_trace_obj({"messages": msgs}))
        self.assertNotIn("missed_termination", pats)

    def test_rerun_of_passing_tests_after_success_is_missed_termination(self):
        p = trace([
            ("agent", "Edit", {"file_path": "a.py", "old_string": "x", "new_string": "y"}, "updated"),
            ("agent", "execute_bash", {"command": "cd /w && git diff --stat && python -m pytest winrm/tests -q"},
             "29 passed, 9 skipped in 0.06s\n[Command finished with exit code 0]"),
            ("agent", "execute_bash", {"command": "cd /w && git diff"}, "diff"),
            ("agent", "execute_bash", {"command": "cd /w && python -c 'import x' && git status --short && python -m pytest winrm/tests -q"},
             "29 passed, 9 skipped in 0.06s\n[Command finished with exit code 0]"),
            ("agent", "execute_bash", {"command": "cd /w && python -m pytest winrm/tests -q && git status --short -- tests"},
             "29 passed, 9 skipped in 0.06s\n[Command finished with exit code 0]"),
        ])
        r, pats = patterns(p)
        self.assertIn("missed_termination", pats)
        f = [f for f in r["findings"] if f["pattern"] == "missed_termination"][0]
        self.assertEqual(f["wasted_steps"], [3, 4])

    def test_identical_views_of_different_ranges_not_repetition(self):
        p = trace([("agent", "str_replace_editor", {"command": "view", "path": "a.py", "view_range": [i, i + 100]},
                    "lines") for i in (1, 120, 300, 520)])
        _, pats = patterns(p)
        self.assertEqual(pats, [])

    def test_repeated_identical_successful_reads_are_repetition(self):
        p = trace([("agent", "str_replace_editor", {"command": "view", "path": "a.py", "view_range": [1, 100]},
                    "same lines")] * 3)
        _, pats = patterns(p)
        self.assertIn("step_repetition", pats)

    def test_sweagent_chat_rows_parse_without_warnings(self):
        row = {"messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "issue"},
            {"role": "assistant", "content": "look", "reasoning_content": "think", "tool_calls": [
                {"function": {"arguments": "{\"command\": \"ls\"}", "name": "bash"}, "id": "x", "type": "function"}]},
            {"role": "tool", "content": "OBSERVATION:\na.py", "reasoning_content": None, "tool_calls": None},
        ], "trajectory_id": "t", "resolved": 1}
        p = parse_trace_obj(row)
        self.assertEqual(p.warnings, [])
        self.assertEqual(p.metadata["trajectory_id"], "t")
        self.assertEqual([s.tool_result for s in p.steps if s.tool_name], ["OBSERVATION:\na.py"])


if __name__ == "__main__":
    unittest.main()
