"""Built-in LoopLedger demo: a realistic multi-agent trace with planted waste."""
from __future__ import annotations

import json
import time
from typing import Any, Dict, List

from .engine import analyze_steps, evaluate_budget, format_ledger, summarize_results
from .trace_parsers import parse_trace_obj


def _call(cid: str, name: str, args: Dict[str, Any], agent: str) -> Dict[str, Any]:
    return {"role": "assistant", "agent": agent, "content": "",
            "tool_calls": [{"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def _result(cid: str, content: str) -> Dict[str, Any]:
    return {"role": "tool", "tool_call_id": cid, "content": content}


def demo_trace() -> Dict[str, Any]:
    m: List[Dict[str, Any]] = [{"role": "system", "content": "You are a multi-agent software team."},
                               {"role": "user", "content": "Fix the failing parser test in src/parser.py."}]
    n = [0]

    def step(agent: str, name: str, args: Dict[str, Any], result: str) -> None:
        n[0] += 1
        cid = "call_%02d" % n[0]
        m.append(_call(cid, name, args, agent))
        m.append(_result(cid, result))

    # planner explores (legitimate)
    step("planner", "Bash", {"command": "git status --short"}, "")
    step("planner", "Bash", {"command": "ls src tests"}, "parser.py\ntest_parser.py")
    step("planner", "Read", {"file_path": "src/parser.py"}, "def parse(s):\n    return s.split(',')\n")
    # step repetition: planner re-lists the same directory with identical results
    for _ in range(3):
        step("planner", "Bash", {"command": "ls src tests"}, "parser.py\ntest_parser.py")
    # duplicate work: researcher reads the same file the planner already read
    step("researcher", "Read", {"file_path": "src/parser.py"}, "def parse(s):\n    return s.split(',')\n")
    # retry storm: coder runs a test command that errors the same way 3 times
    for _ in range(3):
        step("coder", "Bash", {"command": "python -m pytest tests/test_parser.py"},
             "bash: python: command not found")
    # ping-pong: coder <-> reviewer bounce the task without changing anything
    m.append({"role": "assistant", "agent": "coder", "content": "Tests cannot run here, handing to reviewer.",
              "handoff_to": "reviewer"})
    m.append({"role": "assistant", "agent": "reviewer", "content": "Not my area, back to coder.",
              "handoff_to": "coder"})
    m.append({"role": "assistant", "agent": "coder", "content": "Please review anyway.", "handoff_to": "reviewer"})
    m.append({"role": "assistant", "agent": "reviewer", "content": "Returning to coder.", "handoff_to": "coder"})
    # coder fixes and verifies
    step("coder", "Edit", {"file_path": "src/parser.py", "old_string": "return s.split(',')",
                           "new_string": "return [p.strip() for p in s.split(',')]"}, "The file src/parser.py has been updated.")
    step("coder", "Bash", {"command": "python3 -m pytest tests/test_parser.py"}, "....  [100%]\n4 passed in 0.03s")
    # missed termination: keeps re-checking after the passing run
    step("coder", "Bash", {"command": "git diff --stat"}, " src/parser.py | 2 +-")
    step("coder", "Read", {"file_path": "src/parser.py", "offset": 1, "limit": 40}, "def parse(s): ...")
    step("coder", "Read", {"file_path": "src/parser.py", "offset": 1, "limit": 40}, "def parse(s): ...")
    step("coder", "Bash", {"command": "python3 -m pytest tests/test_parser.py -q"}, "4 passed in 0.03s")
    m.append({"role": "assistant", "agent": "coder", "content": "All tests pass. The fix is complete."})
    return {"messages": m}


def run_demo(as_json: bool = False) -> int:
    t0 = time.perf_counter()
    parsed = parse_trace_obj(demo_trace(), source="demo://multi-agent-parser-fix")
    result = analyze_steps(parsed.steps, source=parsed.source, fmt=parsed.format, warnings=parsed.warnings)
    budget = evaluate_budget(result, max_waste_pct=20.0, fail_on_pattern=["ping_pong_handoff"])
    result["budget"] = budget
    elapsed = time.perf_counter() - t0
    if as_json:
        print(json.dumps({"result": result, "elapsed_s": elapsed},
                         indent=2, sort_keys=True))
        return 0
    print(format_ledger(result))
    print("budget verdict (max waste 20%%, fail on ping_pong_handoff): %s (exit %d)" % (budget["verdict"], budget["exit_code"]))
    print("demo elapsed: %.3fs" % elapsed)
    return 0
