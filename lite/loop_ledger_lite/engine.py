"""LoopLedger: offline multi-agent waste and failure-mode analyzer.

Detects five MAST-grounded waste patterns in normalized agent traces:

  step_repetition     identical / argument-normalized repeated tool calls
  retry_storm         repeated failing calls on the same tool/target, same args
  ping_pong_handoff   A -> B -> A -> B (or A -> B -> C -> A) delegation cycles
  duplicate_work      distinct agents issuing equivalent calls
  missed_termination  tool calls after a clear terminal success signal

Token accounting is honest: reported usage is used when present
(token_source "reported"); otherwise a documented char/4 heuristic is used and
labelled "estimated". Steps claimed by several patterns are counted once.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .trace_parsers import ParsedTrace, TraceStep, parse_trace_file, parse_trace_text

__version__ = "1.0.1"

PATTERNS = ("step_repetition", "retry_storm", "ping_pong_handoff", "duplicate_work", "missed_termination",
            "repeated_call", "call_cycle")

# Loop patterns that fail the gate on their own, independent of the waste budget.
LOOP_PATTERNS = ("repeated_call", "call_cycle")
# Interactive control inputs (terminal interrupts) are legitimately repeated.
_CONTROL_INPUTS = {"c-c", "c-d", "c-z", "ctrl-c", "ctrl+c"}


EXIT_PASS = 0
EXIT_WARN = 1
EXIT_FAIL = 2
EXIT_ERROR = 3

VOLATILE_KEYS = {
    "timestamp", "request_id", "requestid", "call_id", "tool_call_id", "id", "uuid", "nonce",
    "trace_id", "span_id", "description", "thought", "security_risk", "explanation", "reason",
}
PAGINATION_KEYS = {
    "offset", "page", "page_number", "start", "start_line", "end_line", "line_offset", "cursor",
    "skip", "view_range", "from_line", "to_line", "start_line_number", "limit", "max_lines",
}

SHELL_TOOLS = {"bash", "execute_bash", "shell", "run", "run_command", "terminal", "sh", "exec", "command",
               "execute_command", "run_terminal_cmd"}
READ_TOOLS = {"read", "read_file", "view", "cat", "open_file", "view_file", "str_replace_editor_view"}
SEARCH_TOOLS = {"grep", "search", "glob", "find", "rg", "search_files", "codebase_search", "list_dir", "ls",
                "glob_file_search"}
EDIT_TOOLS = {"edit", "str_replace", "write", "write_file", "create", "create_file", "multiedit", "multi_edit",
              "apply_patch", "patch", "insert", "edit_file", "str_replace_based_edit_tool", "delete_file",
              "notebook_edit"}
TERMINAL_TOOLS = {"finish", "submit", "task_complete", "complete", "done", "attempt_completion", "end_task"}

_READ_CMDS = {"ls", "cat", "head", "tail", "pwd", "find", "grep", "rg", "wc", "stat", "file", "tree", "which",
              "echo", "diff", "du", "env", "printenv", "less", "more", "nl", "sort", "uniq", "cut", "awk", "type"}
_GIT_READ = {"status", "diff", "log", "show", "branch", "blame", "rev-parse", "ls-files", "remote", "stash"}
_TEST_CMD = re.compile(r"\b(pytest|py\.test|unittest|tox|nox|npm (?:run )?test|yarn test|pnpm test|go test|cargo test|"
                       r"mvn test|gradle test|make test|jest|vitest|rspec|phpunit|ctest|python\S* -m pytest|"
                       r"manage\.py test|nosetests)\b", re.IGNORECASE)
_WRITE_HINT = re.compile(
    r"(?:^|[\s;&|(])(?:sed\s+(?:-[a-zA-Z]*i|--in-place)|tee\b|mv\s|cp\s|rm\s|touch\s|mkdir\s|patch\b|git\s+(?:apply|checkout|reset|"
    r"stash\s+pop|commit|am|cherry-pick|revert|clean)|chmod\s|ln\s|truncate\s|pip\s+install|npm\s+install|"
    r"python\S*\s+\S*(?:edit|patch|fix|modify|replace)\S*\.py)|>\s*[^&\s]|>>|\bcat\s*>|\bdd\s")
_HEREDOC_WRITE = re.compile(r"(?:cat|tee)\s*(?:>>?)\s*\S+\s*<<|<<\s*['\"]?\w+['\"]?\s*>")
# in-place code formatters / fixers (a --check/--diff invocation only reports)
_FORMATTER = re.compile(r"\b(?:black|isort|autopep8|yapf|ruff(?:\s+format)?|clang-format|gofmt|prettier|cargo\s+fmt|"
                        r"docformatter|autoflake)\b")
_CHECK_ONLY = re.compile(r"--check|--diff|--check-only|--dry-run|(?:^|\s)-n(?:\s|$)")
# python/node scripts that write files
_SCRIPT_WRITE = re.compile(r"open\([^)]*,\s*['\"](?:w|a|w\+|r\+)['\"]|\.write_text\(|\.write_bytes\(|"
                           r"writeFileSync\(|json\.dump\(|fileinput\.input\([^)]*inplace")

_PASS_SUMMARY = re.compile(r"(?:^|\s|=)(\d+) passed\b", re.IGNORECASE)
_FAIL_SUMMARY = re.compile(r"\b(\d+) (?:failed|errors?)\b|\bFAILED\b|\bFAILURES\b", re.IGNORECASE)
_UNITTEST_OK = re.compile(r"^OK(?: \([^)]*\))?\s*$", re.MULTILINE)
_ALL_CHECKS = re.compile(r"\ball checks passed\b", re.IGNORECASE)

_DONE_CLAIM = re.compile(
    r"\b(?:task (?:is |has been )?(?:now )?complete|i(?:'ve| have) (?:successfully )?(?:completed|implemented|fixed|"
    r"finished)|all (?:tests|checks) pass(?:ed)?|the fix is complete|implementation is complete|"
    r"successfully (?:implemented|fixed|completed|resolved)|changes are complete|work is complete)\b",
    re.IGNORECASE)


# ---------------------------------------------------------------------------
# step classification helpers
# ---------------------------------------------------------------------------

def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _strip_volatile(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_volatile(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))
                if str(k).lower() not in VOLATILE_KEYS}
    if isinstance(obj, list):
        return [_strip_volatile(v) for v in obj]
    if isinstance(obj, str):
        return _norm_ws(obj)
    return obj


def command_of(step: TraceStep) -> Optional[str]:
    args = step.tool_args
    if isinstance(args, dict):
        for k in ("command", "cmd", "script", "code"):
            v = args.get(k)
            if isinstance(v, str):
                return v
        return None
    if isinstance(args, str) and (step.tool_name or "").lower() in SHELL_TOOLS:
        return args
    return None


def _split_shell(cmd: str) -> List[str]:
    return [p.strip() for p in re.split(r"\s*(?:&&|\|\||;|\n)\s*", cmd) if p.strip()]


def _segment_is_write(seg: str) -> bool:
    if _HEREDOC_WRITE.search(seg):
        return True
    fm = _FORMATTER.search(seg)
    if fm and not _CHECK_ONLY.search(seg):
        words = seg.replace("(", " ").replace(")", " ").split()
        # the formatter must be invoked, not merely mentioned (e.g. echo "black not installed")
        invoked = any(_FORMATTER.fullmatch(w) or w in ("black", "isort", "autopep8", "yapf", "ruff", "prettier")
                      for w in words[:3])
        if invoked:
            return True
    if _WRITE_HINT.search(seg):
        # redirects to /dev/null are not writes
        stripped = re.sub(r"\d?>\s*/dev/null|2>&1", "", seg)
        if _WRITE_HINT.search(stripped):
            return True
    return False


def is_mutation(step: TraceStep) -> bool:
    """True if the step plausibly changes repository/workspace state."""
    name = (step.tool_name or "").lower()
    if not name:
        return False
    args = step.tool_args if isinstance(step.tool_args, dict) else {}
    if name in EDIT_TOOLS or any(t in name for t in ("edit", "write", "patch", "create_file")):
        if name == "str_replace_editor" and str(args.get("command", "")).lower() == "view":
            return False
        return not step.is_error
    cmd = command_of(step)
    if cmd is not None:
        if _SCRIPT_WRITE.search(cmd):
            return True
        return any(_segment_is_write(seg) for seg in _split_shell(cmd)) or bool(_HEREDOC_WRITE.search(cmd))
    if isinstance(step.tool_args, dict):
        code = step.tool_args.get("code")
        if isinstance(code, str) and _SCRIPT_WRITE.search(code):
            return True
    return False


def is_read_only(step: TraceStep) -> bool:
    name = (step.tool_name or "").lower()
    if not name:
        return False
    if name in READ_TOOLS or name in SEARCH_TOOLS:
        return True
    args = step.tool_args if isinstance(step.tool_args, dict) else {}
    if name == "str_replace_editor":
        return str(args.get("command", "")).lower() == "view"
    cmd = command_of(step)
    if cmd is None:
        return False
    if is_mutation(step):
        return False
    for seg in _split_shell(cmd):
        words = seg.split()
        while words and (words[0] in ("cd",) ):
            # 'cd x && ls' -> skip cd segment handling below
            break
        if not words:
            continue
        w0 = words[0]
        if w0 == "cd":
            continue
        if w0 == "git":
            sub = next((w for w in words[1:] if not w.startswith("-")), "")
            if sub in _GIT_READ:
                continue
            return False
        if w0 == "sed":
            if "-n" in words or any(w.startswith("-n") for w in words[1:2]):
                continue
            return False
        if w0 in _READ_CMDS or _TEST_CMD.search(seg) or w0 in ("python", "python3") and "-c" in words:
            continue
        return False
    return True


def is_test_step(step: TraceStep) -> bool:
    cmd = command_of(step)
    if cmd and _TEST_CMD.search(cmd):
        return True
    name = (step.tool_name or "").lower()
    return name in ("run_tests", "test", "pytest")


def test_passed(step: TraceStep) -> bool:
    res = step.tool_result or ""
    if not res or step.is_error:
        return False
    if _FAIL_SUMMARY.search(res):
        return False
    if _PASS_SUMMARY.search(res) or _UNITTEST_OK.search(res) or _ALL_CHECKS.search(res):
        return True
    return False


def _target_of(step: TraceStep) -> str:
    args = step.tool_args
    if isinstance(args, dict):
        for k in ("path", "file_path", "file", "filename", "target_file", "notebook_path", "dir_path", "directory"):
            v = args.get(k)
            if isinstance(v, str):
                return v
    cmd = command_of(step)
    if cmd:
        paths = re.findall(r"[\w./-]+\.\w+|[\w.-]+/[\w./-]+", cmd)
        if paths:
            return paths[0]
        words = cmd.split()
        return " ".join(words[:2])
    return ""


def call_signature(step: TraceStep) -> str:
    name = (step.tool_name or "").lower()
    args = _strip_volatile(step.tool_args)
    if isinstance(args, dict) and name in SHELL_TOOLS:
        # normalize shell command whitespace only
        pass
    try:
        blob = json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        blob = str(args)
    return name + "|" + blob


def _result_hash(step: TraceStep) -> str:
    res = step.tool_result
    if res is None:
        return "?"
    return hashlib.sha1(_norm_ws(res).encode("utf-8", "replace")).hexdigest()[:16]


def _pagination_only_difference(a: TraceStep, b: TraceStep) -> bool:
    aa, bb = a.tool_args, b.tool_args
    if isinstance(aa, dict) and isinstance(bb, dict):
        ka = {k: v for k, v in _strip_volatile(aa).items()}
        kb = {k: v for k, v in _strip_volatile(bb).items()}
        keys = set(ka) | set(kb)
        diff = {k for k in keys if ka.get(k) != kb.get(k)}
        if diff and diff <= PAGINATION_KEYS:
            return True
    ca, cb = command_of(a), command_of(b)
    if ca and cb and _norm_ws(ca) != _norm_ws(cb):
        # line-range reads: sed -n '10,20p' vs '30,40p', head -n, tail -n +N, sed -n 'Np'
        ta = re.sub(r"\d+", "#", _norm_ws(ca))
        tb = re.sub(r"\d+", "#", _norm_ws(cb))
        if ta == tb and re.search(r"sed\s+-n|head|tail|\bp\b|lines?\b", ca):
            return True
    return False


# ---------------------------------------------------------------------------
# findings
# ---------------------------------------------------------------------------

def _finding(pattern: str, steps: Sequence[int], wasted: Iterable[int], detail: str, agents: Iterable[str],
             confidence: str = "high", extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    steps = sorted(set(steps))
    wasted_l = sorted(set(wasted))
    f = {
        "pattern": pattern,
        "step_start": steps[0] if steps else None,
        "step_end": steps[-1] if steps else None,
        "steps": steps,
        "wasted_steps": wasted_l,
        "wasted_step_count": len(wasted_l),
        "agents": sorted(set(a for a in agents if a)),
        "confidence": confidence,
        "detail": detail,
    }
    if extra:
        f.update(extra)
    return f


def _mutation_prefix(steps: List[TraceStep]) -> List[int]:
    """prefix[k] = number of mutating steps among steps[:k]; makes 'mutation in range' checks O(1)."""
    pref = [0] * (len(steps) + 1)
    for k, s in enumerate(steps):
        pref[k + 1] = pref[k] + (1 if is_mutation(s) else 0)
    return pref


def _mutated_in(pref: List[int], n: int, lo: int, hi: int) -> bool:
    """Same answer as any(is_mutation(steps[k]) for k in range(lo, hi)), clamped to the list."""
    lo = max(lo, 0)
    hi = min(hi, n)
    return hi > lo and pref[hi] > pref[lo]



_ANSI_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]|\x1b\[[0-?]*[ -/]*[@-~]")
_UNSAFE_RE = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]")


_ESC_TXT = r"(?:\\u001b|\\x1b|\\033|\\e)"
_ANSI_TXT_RE = re.compile("(?i)" + _ESC_TXT + r"(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*?(?:\\u0007|\\x07|\x07)|[@-Z\\-_])")
_BIDI_TXT_RE = re.compile(r"(?i)\\u(?:061c|200[ef]|202[a-e]|206[6-9])")


def _strip_unsafe(text: Any) -> str:
    """Remove ANSI sequences and control/bidi characters from text printed to the terminal."""
    s = _ANSI_RE.sub("", str(text))
    return _UNSAFE_RE.sub("", s)


def safe_preview(text: Any, limit: int = 80, markdown: bool = False) -> str:
    """Short single-line preview of trace-controlled text: ANSI sequences and control/bidi
    characters removed; optionally HTML- and markdown-escaped for PR comments."""
    s = str(text)
    s = _ANSI_TXT_RE.sub("", s)
    s = _BIDI_TXT_RE.sub("", s)
    s = _ANSI_RE.sub("", s)
    s = _UNSAFE_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > limit:
        s = s[:limit - 3] + "..."
    if markdown:
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        for ch in "\\`*_{}[]()#+-.!|~":
            s = s.replace(ch, "\\" + ch)
    return s


def _args_preview(step: TraceStep, limit: int = 80) -> str:
    args = step.tool_args
    try:
        blob = json.dumps(args, sort_keys=True, ensure_ascii=False, default=str) if not isinstance(args, str) else args
    except (TypeError, ValueError):
        blob = str(args)
    return safe_preview(blob, limit)


LOOP_FIXES = {
    "repeated_call": "cache the result or stop the agent after the first identical call (add a repeat guard or lower the retry limit)",
    "call_cycle": "break the cycle: add a termination condition or stop alternating between these calls",
}


def _tool_steps(steps: List[TraceStep]) -> List[TraceStep]:
    return [s for s in steps if s.tool_name and s.kind in ("tool_call", "handoff")]


def detect_step_repetition(steps: List[TraceStep], min_repeats: int = 3) -> List[Dict[str, Any]]:
    """Repeated identical calls with no state change and no new observation.

    A repeat is legitimate (not waste) when:
      * the arguments differ only in pagination fields / line ranges,
      * a mutation happened since the previous occurrence and the call is read-only
        (e.g. git status before and after an edit),
      * the result differs from the previous occurrence (new observation).
    """
    tools = _tool_steps(steps)
    findings: List[Dict[str, Any]] = []
    # last occurrence per signature
    groups: Dict[str, List[TraceStep]] = {}
    order: List[str] = []
    for s in tools:
        if (s.tool_name or "").lower() in TERMINAL_TOOLS:
            continue
        sig = call_signature(s)
        if sig not in groups:
            groups[sig] = []
            order.append(sig)
        groups[sig].append(s)

    _pref = _mutation_prefix(steps)
    _n = len(steps)

    def mutated_between(i: int, j: int) -> bool:
        return _mutated_in(_pref, _n, i + 1, j)

    for sig in order:
        occ = groups[sig]
        if len(occ) < 2:
            continue
        run: List[TraceStep] = [occ[0]]
        runs: List[List[TraceStep]] = []
        for prev, cur in zip(occ, occ[1:]):
            legit = False
            if _pagination_only_difference(prev, cur):
                legit = True
            elif mutated_between(prev.step_index, cur.step_index) and not is_mutation(cur):
                legit = True
            elif prev.tool_result is not None and cur.tool_result is not None and \
                    _result_hash(prev) != _result_hash(cur):
                legit = True
            if legit:
                runs.append(run)
                run = [cur]
            else:
                run.append(cur)
        runs.append(run)
        for r in runs:
            if len(r) < min_repeats:
                continue
            per_agent: Dict[str, int] = {}
            for x in r:
                per_agent[x.agent_id] = per_agent.get(x.agent_id, 0) + 1
            if max(per_agent.values()) < 2:
                # each agent issued the call once: redundant cross-agent work, not a loop
                continue
            # error repeats are retry storms; leave them to that detector if all errored
            if all(x.is_error for x in r[1:]):
                continue
            idxs = [x.step_index for x in r]
            wasted = idxs[1:]
            label = r[0].tool_name or "?"
            tgt = _target_of(r[0])
            findings.append(_finding(
                "step_repetition", idxs, wasted,
                "%s%s repeated %d times with identical arguments and no new observation" % (
                    label, (" on " + tgt) if tgt else "", len(r)),
                [x.agent_id for x in r], extra={"tool": label, "target": tgt, "repeat_count": len(r)}))

    # periodic cycles of period 2..4 (A B A B A B) with identical results
    findings.extend(_detect_cycles(steps, tools))
    return findings


def _detect_cycles(steps: List[TraceStep], tools: List[TraceStep], max_period: int = 4,
                   min_cycles: int = 3) -> List[Dict[str, Any]]:
    seq = [s for s in tools if (s.tool_name or "").lower() not in TERMINAL_TOOLS]
    keys = [call_signature(s) + "#" + _result_hash(s) for s in seq]
    n = len(seq)
    out: List[Dict[str, Any]] = []
    i = 0
    while i < n:
        best = None
        for p in range(2, max_period + 1):
            if i + p * min_cycles > n:
                continue
            block = keys[i:i + p]
            if len(set(block)) < 2:
                continue  # pure repetition handled elsewhere
            reps = 1
            while i + (reps + 1) * p <= n and keys[i + reps * p:i + (reps + 1) * p] == block:
                reps += 1
            if reps >= min_cycles:
                best = (p, reps)
                break
        if best is None:
            i += 1
            continue
        p, reps = best
        span = seq[i:i + p * reps]
        if any(is_mutation(s) for s in span):
            i += 1
            continue
        idxs = [s.step_index for s in span]
        wasted = idxs[p:]
        out.append(_finding("step_repetition", idxs, wasted,
                            "cycle of %d calls repeated %d times with identical results" % (p, reps),
                            [s.agent_id for s in span], confidence="medium",
                            extra={"cycle_period": p, "repeat_count": reps,
                                   "tool": ", ".join(sorted(set(s.tool_name or "?" for s in span[:p]))),
                                   "args_preview": " -> ".join("%s %s" % (s.tool_name or "?", _args_preview(s, 40)) for s in span[:p])}))
        i += p * reps
    return out


def _loop_key(step: TraceStep) -> str:
    """Call signature with whitespace runs collapsed (near-identical calls compare equal)."""
    return re.sub(r"\s+", " ", call_signature(step)).strip()


def _is_control_input(step: TraceStep) -> bool:
    cmd = (command_of(step) or "").strip().lower()
    if cmd in _CONTROL_INPUTS:
        return True
    args = step.tool_args
    return isinstance(args, dict) and str(args.get("command", "")).strip().lower() in _CONTROL_INPUTS


def detect_repeated_loops(steps: List[TraceStep], min_repeats: int = 3, max_period: int = 4,
                         min_cycles: int = 3) -> List[Dict[str, Any]]:
    """Exact or near-identical repeated calls, and repeated call cycles, judged on the calls alone.

    Unlike step_repetition this does not depend on tool results (which can be paired loosely or
    truncated differently between identical calls) and its findings fail the gate regardless of
    the waste budget. A run is legitimate, and not reported, when the arguments differ only in
    pagination fields, or when a mutation happened between two occurrences and the repeated call
    is read-only (for example re-reading a file after an edit). Interactive control inputs such as
    C-c are ignored. Findings carry no wasted steps, so waste accounting is unchanged.
    """
    tools = [s for s in _tool_steps(steps) if (s.tool_name or "").lower() not in TERMINAL_TOOLS
             and not _is_control_input(s)]
    keys = [_loop_key(s) for s in tools]
    n = len(tools)
    out: List[Dict[str, Any]] = []
    _pref = _mutation_prefix(steps)
    _n = len(steps)

    def legit(i: int, j: int) -> bool:
        a, b = tools[i], tools[j]
        if _pagination_only_difference(a, b):
            return True
        if _mutated_in(_pref, _n, a.step_index + 1, b.step_index) and not is_mutation(b):
            return True
        # a changed observation (polling that progresses, a retry that then succeeds) is not a loop
        if a.tool_result is not None and b.tool_result is not None and _result_hash(a) != _result_hash(b):
            return True
        return False

    covered: Set[int] = set()
    i = 0
    while i < n:
        j = i + 1
        while j < n and keys[j] == keys[i] and not legit(j - 1, j):
            j += 1
        if j - i >= max(2, min_repeats):
            run = tools[i:j]
            idxs = [s.step_index for s in run]
            label = run[0].tool_name or "?"
            exact = len(set(call_signature(s) for s in run)) == 1
            out.append(_finding("repeated_call", idxs, [],
                                "%s called %d times in a row with %s arguments and no intervening change" % (
                                    label, len(run), "identical" if exact else "near-identical"),
                                [s.agent_id for s in run],
                                extra={"tool": label, "repeat_count": len(run), "near_identical": not exact,
                                       "args_preview": _args_preview(run[0])}))
            covered.update(range(i, j))
            i = j
            continue
        i += 1

    i = 0
    while i < n:
        best = None
        for p in range(2, max_period + 1):
            if i + p * min_cycles > n:
                continue
            block = keys[i:i + p]
            if len(set(block)) < 2:
                continue
            reps = 1
            while i + (reps + 1) * p <= n and keys[i + reps * p:i + (reps + 1) * p] == block:
                reps += 1
            if reps >= min_cycles:
                span_idx = set(range(i, i + p * reps))
                if span_idx & covered:
                    continue
                # legitimate if corresponding calls are pagination-only or separated by a mutation
                ok = True
                for a in range(i, i + p * (reps - 1)):
                    b = a + p
                    if _pagination_only_difference(tools[a], tools[b]):
                        continue
                    if _mutated_in(_pref, _n, tools[a].step_index + 1, tools[b].step_index) \
                            and not is_mutation(tools[b]):
                        continue
                    ok = False
                    break
                if ok:
                    continue
                best = (p, reps)
                break
        if best is None:
            i += 1
            continue
        p, reps = best
        span = tools[i:i + p * reps]
        idxs = [s.step_index for s in span]
        out.append(_finding("call_cycle", idxs, [],
                            "cycle of %d calls repeated %d times with the same arguments" % (p, reps),
                            [s.agent_id for s in span],
                            extra={"cycle_period": p, "repeat_count": reps,
                                   "tool": ", ".join(sorted(set(s.tool_name or "?" for s in span[:p]))),
                                   "args_preview": " -> ".join("%s %s" % (s.tool_name or "?", _args_preview(s, 40)) for s in span[:p])}))
        i += p * reps
    return out


def detect_retry_storms(steps: List[TraceStep], min_failures: int = 3, window: int = 2) -> List[Dict[str, Any]]:
    tools = _tool_steps(steps)
    findings = []
    used: Set[int] = set()
    n = len(tools)
    for i in range(n):
        s = tools[i]
        if not s.is_error or s.step_index in used:
            continue
        sig = call_signature(s)
        chain = [s]
        last_pos = i
        j = i + 1
        while j < n:
            t = tools[j]
            gap = j - last_pos - 1
            if call_signature(t) == sig:
                if not t.is_error:
                    break  # retry succeeded: storm ends, success is not waste
                if gap <= window:
                    chain.append(t)
                    last_pos = j
                else:
                    break
            elif t.is_error and (t.tool_name or "") == (s.tool_name or "") and _target_of(t) == _target_of(s) \
                    and _target_of(s) and gap <= window:
                # same tool and target, args changed but still failing: strategy changed -> stop chain
                break
            j += 1
        if len(chain) >= min_failures:
            idxs = [c.step_index for c in chain]
            used.update(idxs)
            findings.append(_finding("retry_storm", idxs, idxs[1:],
                                     "%s%s failed %d times with unchanged arguments" % (
                                         s.tool_name, (" on " + _target_of(s)) if _target_of(s) else "", len(chain)),
                                     [c.agent_id for c in chain],
                                     extra={"tool": s.tool_name, "target": _target_of(s), "failure_count": len(chain)}))
    return findings


def _handoff_sequence(steps: List[TraceStep]) -> List[Tuple[int, str, str]]:
    """Return (step_index, from_agent, to_agent) handoff events."""
    events: List[Tuple[int, str, str]] = []
    explicit = [s for s in steps if s.handoff_to]
    agents = [s.agent_id for s in steps if s.role == "assistant" and s.agent_id not in ("agent",)]
    distinct = set(agents)
    if explicit:
        for s in explicit:
            events.append((s.step_index, s.agent_id, str(s.handoff_to)))
        return events
    if len(distinct) >= 2:
        prev = None
        for s in steps:
            if s.role != "assistant":
                continue
            if prev is not None and s.agent_id != prev[1]:
                events.append((s.step_index, prev[1], s.agent_id))
            prev = (s.step_index, s.agent_id)
    return events


def detect_ping_pong(steps: List[TraceStep], min_handoffs: int = 3) -> List[Dict[str, Any]]:
    _pref = _mutation_prefix(steps)
    _n = len(steps)
    events = _handoff_sequence(steps)
    findings: List[Dict[str, Any]] = []
    n = len(events)
    i = 0
    while i < n:
        # extend a chain while handoffs bounce among a small set of agents and revisit
        j = i
        while j + 1 < n:
            a_from, a_to = events[j + 1][1], events[j + 1][2]
            if a_from != events[j][2]:
                break
            j += 1
        chain = events[i:j + 1]
        # find bouncing sub-chains: sequence of to-agents that alternates or cycles
        k = 0
        m = len(chain)
        while k < m:
            best_end = None
            for end in range(m - 1, k + min_handoffs - 2, -1):
                sub = chain[k:end + 1]
                tos = [e[2] for e in sub]
                froms = [e[1] for e in sub]
                involved = set(tos) | set(froms)
                if len(sub) < min_handoffs or len(involved) > 3:
                    continue
                revisits = len(tos) - len(set(tos))
                if revisits < 1:
                    continue
                alternating = all(tos[x] != tos[x - 1] for x in range(1, len(tos)))
                if not alternating:
                    continue
                start_step = sub[0][0]
                end_step = sub[-1][0]
                progressed = _mutated_in(_pref, _n, start_step, min(end_step + 1, len(steps)))
                if progressed:
                    continue
                best_end = end
                break
            if best_end is None:
                k += 1
                continue
            sub = chain[k:best_end + 1]
            involved = sorted(set([e[2] for e in sub] + [e[1] for e in sub]))
            start_step = sub[0][0]
            end_step = sub[-1][0]
            span = list(range(start_step, end_step + 1))
            # wasted: everything after the first full round trip (first revisit)
            seen: Set[str] = set()
            revisit_at = None
            for e in sub:
                if e[2] in seen:
                    revisit_at = e[0]
                    break
                seen.add(e[2])
                seen.add(e[1])
            wasted = [x for x in span if revisit_at is not None and x >= revisit_at
                      and steps[x].role == "assistant"]
            path = " -> ".join([sub[0][1]] + [e[2] for e in sub])
            findings.append(_finding("ping_pong_handoff", span, wasted,
                                     "handoff ping-pong %s with no state-changing progress" % path, involved,
                                     extra={"handoff_count": len(sub), "path": path}))
            k = best_end + 1
        i = j + 1
    return findings


def detect_duplicate_work(steps: List[TraceStep]) -> List[Dict[str, Any]]:
    tools = _tool_steps(steps)
    agents = set(s.agent_id for s in tools)
    if len(agents) < 2:
        return []
    groups: Dict[str, List[TraceStep]] = {}
    for s in tools:
        if (s.tool_name or "").lower() in TERMINAL_TOOLS or s.handoff_to:
            continue
        groups.setdefault(call_signature(s), []).append(s)
    findings = []
    for sig, occ in groups.items():
        if len(set(s.agent_id for s in occ)) < 2:
            continue
        first = occ[0]
        dups = []
        for s in occ[1:]:
            if s.agent_id == first.agent_id:
                continue
            # a mutation of the same target between the two calls makes the later call fresh work
            tgt = _target_of(s)
            changed = any(is_mutation(steps[k]) and (not tgt or _target_of(steps[k]) in ("", tgt) or
                                                      tgt in (command_of(steps[k]) or "") or
                                                      tgt == _target_of(steps[k]))
                          for k in range(first.step_index + 1, s.step_index))
            if changed:
                first = s
                continue
            if any(d.agent_id == s.agent_id for d in dups):
                continue
            dups.append(s)
        if dups:
            involved = [first] + dups
            idxs = [x.step_index for x in involved]
            findings.append(_finding("duplicate_work", idxs, [d.step_index for d in dups],
                                     "%d agents ran equivalent %s%s calls" % (
                                         len(set(x.agent_id for x in involved)), first.tool_name,
                                         (" on " + _target_of(first)) if _target_of(first) else ""),
                                     [x.agent_id for x in involved],
                                     extra={"tool": first.tool_name, "target": _target_of(first)}))
    findings.sort(key=lambda f: f["step_start"])
    return findings


_REVIEW_PROTOCOL = re.compile(
    r"please carefully follow the steps below|please review your changes|submit again|"
    r"review the following|before (?:you )?submit", re.IGNORECASE)
_VERIFY_AGAIN = re.compile(
    r"\b(?:verify|verifying|double[- ]check|re-?check|confirm|make sure|one more time|again|final check|"
    r"ensure)\b", re.IGNORECASE)


def _is_review_protocol_terminal(step: TraceStep) -> bool:
    """SWE-agent's submit command answers the first submit with a review checklist and expects a
    second submit; that round trip is harness protocol, not a missed termination."""
    return bool(_REVIEW_PROTOCOL.search(step.tool_result or ""))


def _test_targets(step: TraceStep) -> str:
    cmd = command_of(step) or ""
    m = _TEST_CMD.search(cmd)
    if not m:
        return ""
    rest = cmd[m.end():]
    rest = re.split(r"[|;&]", rest)[0]
    toks = [t for t in rest.split() if not t.startswith("-") and not re.match(r"^\d+$", t)]
    return " ".join(sorted(toks))


def _same_test_rerun(x: TraceStep, steps: List[TraceStep], signal_idx: int) -> bool:
    """A later test run of the same test target as an earlier passing run."""
    if not is_test_step(x) or not test_passed(x):
        return False
    tx = _test_targets(x)
    for s in steps:
        if s.step_index <= signal_idx and is_test_step(s) and test_passed(s) and _test_targets(s) == tx:
            return True
    return False


def detect_missed_termination(steps: List[TraceStep]) -> List[Dict[str, Any]]:
    """Tool calls after a clear terminal success signal with no subsequent edits.

    Signals, in priority order:
      1. a terminal tool (finish/submit/...) whose result is not a harness review checklist,
         followed by more tool calls;
      2. repeated completion claims after the last edit, with tool calls between/after them;
      3. the first passing test run after the last edit, but only when the calls that follow
         re-verify (repeat an earlier call or are announced as another verification).
    Distinct wrap-up checks after a passing test (lint, format check, diff review) are normal
    and are not counted.
    """
    n = len(steps)
    if n == 0:
        return []
    last_mutation = max([s.step_index for s in steps if is_mutation(s)] or [-1])

    def tool_calls_after(idx: int) -> List[TraceStep]:
        return [s for s in steps if s.step_index > idx and s.tool_name and s.role == "assistant"]

    # 1. terminal tool
    for s in steps:
        if (s.tool_name or "").lower() in TERMINAL_TOOLS and s.step_index >= last_mutation and not s.is_error:
            if _is_review_protocol_terminal(s):
                break
            after = tool_calls_after(s.step_index)
            if after:
                wasted = [x.step_index for x in after]
                return [_finding("missed_termination", [s.step_index] + wasted, wasted,
                                 "%d tool call(s) after terminal tool '%s' at step %d" % (
                                     len(after), s.tool_name, s.step_index),
                                 [x.agent_id for x in after],
                                 extra={"signal_step": s.step_index, "signal": "terminal tool '%s'" % s.tool_name})]
            break

    # 2. repeated completion claims, counting only calls after the claim that repeat an
    #    earlier call (a fresh final review or a new check after saying "done" is normal)
    protocol_start = None
    for s in steps:
        if (s.tool_name or "").lower() in TERMINAL_TOOLS and _is_review_protocol_terminal(s):
            protocol_start = s.step_index
            break
    claims = [s.step_index for s in steps if s.role == "assistant" and s.step_index >= last_mutation
              and (protocol_start is None or s.step_index < protocol_start)
              and _DONE_CLAIM.search(s.text or "")]
    if len(claims) >= 2:
        earlier = set(call_signature(s) for s in steps if s.tool_name and s.step_index <= claims[0])
        between = [s for s in tool_calls_after(claims[0])
                   if (s.tool_name or "").lower() not in TERMINAL_TOOLS
                   and (protocol_start is None or s.step_index < protocol_start)
                   and call_signature(s) in earlier]
        if len(between) >= 1 and len(claims) >= 2 and between:
            wasted = [s.step_index for s in between]
            return [_finding("missed_termination", [claims[0]] + wasted, wasted,
                             "%d repeated call(s) after completion was claimed at step %d (claimed %d times)" % (
                                 len(between), claims[0], len(claims)),
                             [s.agent_id for s in between], confidence="medium",
                             extra={"signal_step": claims[0], "signal": "repeated completion claim"})]

    # 3. passing test run followed by redundant re-verification
    signal = None
    for s in steps:
        if s.step_index >= last_mutation and is_test_step(s) and test_passed(s):
            signal = s
            break
    if signal is None:
        return []
    after = tool_calls_after(signal.step_index)
    if not after:
        return []
    earlier = set(call_signature(s) for s in steps if s.tool_name and s.step_index <= signal.step_index)
    redundant = []
    for x in after:
        if (x.tool_name or "").lower() in TERMINAL_TOOLS:
            continue
        if protocol_start is not None and x.step_index > protocol_start:
            continue  # harness review round trip
        repeated = any(t.tool_name and t.step_index < x.step_index and call_signature(t) == call_signature(x)
                       for t in steps) or _same_test_rerun(x, steps, signal.step_index)
        announced = bool(_VERIFY_AGAIN.search((x.text or "")[:240])) and is_test_step(x) and not x.is_error
        if repeated or announced:
            redundant.append(x)
    if len(redundant) < 2:
        return []
    wasted = [x.step_index for x in redundant]
    return [_finding("missed_termination", [signal.step_index] + wasted, wasted,
                     "%d redundant re-verification call(s) after passing test run at step %d with no subsequent edits" % (
                         len(redundant), signal.step_index),
                     [x.agent_id for x in redundant], confidence="medium",
                     extra={"signal_step": signal.step_index, "signal": "passing test run"})]


# ---------------------------------------------------------------------------
# accounting
# ---------------------------------------------------------------------------

def _token_source(steps: List[TraceStep]) -> str:
    agent_steps = [s for s in steps if s.role == "assistant"]
    if not agent_steps:
        return "estimated"
    reported = sum(1 for s in agent_steps if not s.tokens_estimated)
    if reported == len(agent_steps):
        return "reported"
    if reported == 0:
        return "estimated"
    return "mixed"


def _pct(part: int, whole: int) -> float:
    """Percentage that stays finite for arbitrarily large integer token counts."""
    if not whole:
        return 0.0
    try:
        return round(100.0 * part / whole, 2)
    except OverflowError:
        return round(100 * part / whole, 2)  # integer arithmetic, no float conversion


def analyze_steps(steps: List[TraceStep], source: Optional[str] = None, fmt: Optional[str] = None,
                  warnings: Optional[List[Any]] = None, metadata: Optional[Dict[str, Any]] = None,
                  min_repeats: int = 3, min_failures: int = 3) -> Dict[str, Any]:
    findings: List[Dict[str, Any]] = []
    findings += detect_retry_storms(steps, min_failures=min_failures)
    findings += detect_step_repetition(steps, min_repeats=min_repeats)
    findings += detect_repeated_loops(steps, min_repeats=min_repeats)
    findings += detect_ping_pong(steps)
    findings += detect_duplicate_work(steps)
    findings += detect_missed_termination(steps)
    findings.sort(key=lambda f: (f["step_start"] if f["step_start"] is not None else -1, f["pattern"]))

    tok = {s.step_index: s.tokens for s in steps}
    claimed: Set[int] = set()
    per_pattern: Dict[str, Dict[str, Any]] = {p: {"findings": 0, "wasted_steps": 0, "wasted_tokens": 0}
                                              for p in PATTERNS}
    for f in findings:
        w = [x for x in f["wasted_steps"] if x not in claimed]
        f["wasted_tokens"] = sum(tok.get(x, 0) for x in f["wasted_steps"])
        f["wasted_tokens_exclusive"] = sum(tok.get(x, 0) for x in w)
        claimed.update(f["wasted_steps"])
        pp = per_pattern[f["pattern"]]
        pp["findings"] += 1
        pp["wasted_steps"] += len(w)
        pp["wasted_tokens"] += f["wasted_tokens_exclusive"]

    action_steps = [s for s in steps if s.role == "assistant"]
    total_steps = len(action_steps)
    total_tokens = sum(s.tokens for s in action_steps)
    wasted_steps = len([x for x in claimed if 0 <= x < len(steps) and steps[x].role == "assistant"])
    wasted_tokens = sum(tok.get(x, 0) for x in claimed)
    agents = sorted(set(s.agent_id for s in action_steps))
    by_agent: Dict[str, Dict[str, Any]] = {}
    for s in action_steps:
        a = by_agent.setdefault(s.agent_id, {"agent": s.agent_id, "steps": 0, "tokens": 0,
                                            "wasted_steps": 0, "wasted_tokens": 0})
        a["steps"] += 1
        a["tokens"] += s.tokens
    claimed_set = set(claimed)
    for x in sorted(claimed_set):
        if 0 <= x < len(steps) and steps[x].role == "assistant":
            a = by_agent.get(steps[x].agent_id)
            if a is not None:
                a["wasted_steps"] += 1
                a["wasted_tokens"] += tok.get(x, 0)
    agents_waste = []
    for a in by_agent.values():
        a["waste_step_pct"] = round(100.0 * a["wasted_steps"] / a["steps"], 2) if a["steps"] else 0.0
        agents_waste.append(a)
    agents_waste.sort(key=lambda a: (-a["wasted_steps"], -a["wasted_tokens"], a["agent"]))
    return {
        "agents_waste": agents_waste,
        "tool": "loop-ledger",
        "version": __version__,
        "source": source,
        "format": fmt,
        "agents": agents,
        "multi_agent": len([a for a in agents if a != "user"]) > 1,
        "total_steps": total_steps,
        "total_trace_steps": len(steps),
        "tool_calls": len(_tool_steps(steps)),
        "total_tokens": total_tokens,
        "token_source": _token_source(steps),
        "wasted_steps": wasted_steps,
        "wasted_tokens": wasted_tokens,
        "waste_step_pct": round(100.0 * wasted_steps / total_steps, 2) if total_steps else 0.0,
        "waste_token_pct": _pct(wasted_tokens, total_tokens),
        "patterns": per_pattern,
        "pattern_counts": {p: per_pattern[p]["findings"] for p in PATTERNS},
        "findings": findings,
        "parse_warnings": [w.to_dict() if hasattr(w, "to_dict") else w for w in (warnings or [])],
        "metadata": metadata or {},
    }


def analyze_parsed(parsed: ParsedTrace, **kw: Any) -> Dict[str, Any]:
    return analyze_steps(parsed.steps, source=parsed.source, fmt=parsed.format, warnings=parsed.warnings,
                         metadata=parsed.metadata, **kw)


def analyze_file(path: str, fmt: Optional[str] = None, **kw: Any) -> Dict[str, Any]:
    return analyze_parsed(parse_trace_file(path, fmt), **kw)


TRACE_EXTS = (".json", ".jsonl", ".traj", ".ndjson")


def iter_trace_files(path: str) -> List[str]:
    if os.path.isfile(path):
        return [path]
    out = []
    for root, dirs, files in os.walk(path):
        dirs.sort()
        for fn in sorted(files):
            if fn.lower().endswith(TRACE_EXTS) and fn != "MANIFEST.json":
                out.append(os.path.join(root, fn))
    return out


def summarize_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    total_steps = sum(r["total_steps"] for r in results)
    wasted_steps = sum(r["wasted_steps"] for r in results)
    total_tokens = sum(r["total_tokens"] for r in results)
    wasted_tokens = sum(r["wasted_tokens"] for r in results)
    pats = {p: {"traces_flagged": 0, "findings": 0, "wasted_steps": 0} for p in PATTERNS}
    for r in results:
        for p in PATTERNS:
            c = r["patterns"][p]
            pats[p]["findings"] += c["findings"]
            pats[p]["wasted_steps"] += c["wasted_steps"]
            if c["findings"]:
                pats[p]["traces_flagged"] += 1
    flagged = sum(1 for r in results if r["findings"])
    sources = set(r["token_source"] for r in results)
    return {
        "tool": "loop-ledger",
        "version": __version__,
        "traces": len(results),
        "traces_flagged": flagged,
        "total_steps": total_steps,
        "wasted_steps": wasted_steps,
        "waste_step_pct": round(100.0 * wasted_steps / total_steps, 2) if total_steps else 0.0,
        "total_tokens": total_tokens,
        "wasted_tokens": wasted_tokens,
        "waste_token_pct": _pct(wasted_tokens, total_tokens),
        "token_source": sources.pop() if len(sources) == 1 else ("mixed" if sources else "estimated"),
        "patterns": pats,
        "parse_warnings": sum(len(r["parse_warnings"]) for r in results),
    }


# ---------------------------------------------------------------------------
# budget gate
# ---------------------------------------------------------------------------

def evaluate_budget(result: Dict[str, Any], max_waste_pct: Optional[float] = None,
                    max_wasted_steps: Optional[int] = None, max_wasted_tokens: Optional[int] = None,
                    fail_on_pattern: Optional[Iterable[str]] = None, warn_ratio: float = 0.8) -> Dict[str, Any]:
    """Evaluate a waste budget over one analysis result or a directory summary.

    FAIL when a hard limit is exceeded or a --fail-on-pattern pattern is present;
    WARN when usage reaches warn_ratio of a limit, or when no limits are set and
    waste was found; PASS otherwise.
    Exit codes: PASS 0, WARN 1, FAIL 2.
    """
    if "traces" in result and isinstance(result.get("traces"), int):
        pct = result["waste_step_pct"]
        ws = result["wasted_steps"]
        wt = result["wasted_tokens"]
        present = [p for p in PATTERNS if result["patterns"][p]["findings"]]
    else:
        pct = result["waste_step_pct"]
        ws = result["wasted_steps"]
        wt = result["wasted_tokens"]
        present = [p for p in PATTERNS if result["patterns"][p]["findings"]]
    violations: List[str] = []
    warnings: List[str] = []
    limits_set = False
    for name, value, limit in (("waste_step_pct", pct, max_waste_pct), ("wasted_steps", ws, max_wasted_steps),
                               ("wasted_tokens", wt, max_wasted_tokens)):
        if limit is None:
            continue
        limits_set = True
        if value > limit:
            violations.append("%s %.2f exceeds limit %s" % (name, float(value), limit))
        elif limit > 0 and value >= warn_ratio * limit and value > 0:
            warnings.append("%s %.2f is at or above %d%% of limit %s" % (name, float(value), int(warn_ratio * 100), limit))
    for name, limit in (("max_waste_pct", max_waste_pct), ("max_wasted_steps", max_wasted_steps),
                        ("max_wasted_tokens", max_wasted_tokens)):
        if limit is None:
            continue
        if isinstance(limit, float) and (limit != limit or limit in (float("inf"), float("-inf"))):
            raise ValueError("%s must be a finite number, got %s" % (name, limit))
        if limit < 0:
            raise ValueError("%s must not be negative, got %s" % (name, limit))
    fail_patterns = [p.strip() for p in (fail_on_pattern or []) if p and p.strip()]
    if any(p.strip().lower() == "loops" for p in fail_patterns):
        fail_patterns = [p for p in fail_patterns if p.strip().lower() != "loops"] + list(LOOP_PATTERNS)
    for p in fail_patterns:
        if p not in PATTERNS:
            raise ValueError("unknown pattern %r (choose from %s)" % (p, ", ".join(PATTERNS)))
        if p in present:
            violations.append("pattern %s present (--fail-on-pattern)" % p)
    if violations:
        verdict = "FAIL"
    elif warnings:
        verdict = "WARN"
    elif not limits_set and not fail_patterns and (ws > 0 or present):
        verdict = "WARN"
        warnings.append("waste detected and no budget limits configured")
    else:
        verdict = "PASS"
    code = {"PASS": EXIT_PASS, "WARN": EXIT_WARN, "FAIL": EXIT_FAIL}[verdict]
    return {
        "verdict": verdict,
        "exit_code": code,
        "violations": violations,
        "warnings": warnings,
        "limits": {"max_waste_pct": max_waste_pct, "max_wasted_steps": max_wasted_steps,
                   "max_wasted_tokens": max_wasted_tokens, "fail_on_pattern": fail_patterns},
        "observed": {"waste_step_pct": pct, "wasted_steps": ws, "wasted_tokens": wt, "patterns_present": present},
    }


def format_ledger(result: Dict[str, Any]) -> str:
    lines = []
    lines.append("LoopLedger v%s  %s" % (__version__, result.get("source") or ""))
    lines.append("format: %s | agents: %s | steps: %d | tool calls: %d | tokens: %d (%s)" % (
        result.get("format"), _strip_unsafe(", ".join(result.get("agents") or [])) or "-", result["total_steps"],
        result["tool_calls"], result["total_tokens"], result["token_source"]))
    lines.append("wasted steps: %d (%.2f%%) | wasted tokens: %d (%.2f%%)" % (
        result["wasted_steps"], result["waste_step_pct"], result["wasted_tokens"], result["waste_token_pct"]))
    lines.append("")
    lines.append("%-20s %8s %13s %14s" % ("pattern", "findings", "wasted_steps", "wasted_tokens"))
    for p in PATTERNS:
        c = result["patterns"][p]
        lines.append("%-20s %8d %13d %14d" % (p, c["findings"], c["wasted_steps"], c["wasted_tokens"]))
    aw = result.get("agents_waste") or []
    if len([a for a in aw if a["agent"] != "user"]) > 1:
        lines.append("")
        lines.append("waste by agent:")
        lines.append("  %-24s %6s %8s %13s %9s" % ("agent", "steps", "wasted", "wasted_tokens", "waste%"))
        for a in aw:
            lines.append("  %-24s %6d %8d %13d %8.2f%%" % (
                _strip_unsafe(a["agent"])[:24], a["steps"], a["wasted_steps"], a["wasted_tokens"], a["waste_step_pct"]))
    if result["findings"]:
        lines.append("")
        lines.append("findings:")
        for f in result["findings"]:
            lines.append("  [%s] steps %s-%s  wasted %d  %s" % (
                f["pattern"], f["step_start"], f["step_end"], f["wasted_step_count"], _strip_unsafe(f["detail"])))
            if f["pattern"] in LOOP_PATTERNS:
                lines.append("      tool: %s | args: %s | repeated: %s" % (
                    safe_preview(f.get("tool", "?")), safe_preview(f.get("args_preview", "")), f.get("repeat_count", "?")))
                lines.append("      fix: %s" % LOOP_FIXES[f["pattern"]])
    if result.get("parse_warnings"):
        lines.append("")
        lines.append("parse warnings: %d" % len(result["parse_warnings"]))
        for w in result["parse_warnings"][:10]:
            lines.append("  %s: %s" % (w.get("location", ""), w.get("message", "")))
        if len(result["parse_warnings"]) > 10:
            lines.append("  ... +%d more (use --json to see all)" % (len(result["parse_warnings"]) - 10))
    if result.get("budget"):
        b = result["budget"]
        lines.append("")
        lines.append("budget verdict: %s (exit %d)" % (b["verdict"], b["exit_code"]))
        for v in b["violations"]:
            lines.append("  FAIL: " + v)
        for v in b["warnings"]:
            lines.append("  WARN: " + v)
    return "\n".join(lines) + "\n"


class BaselineError(ValueError):
    pass


def _guard_read_path(path):
    """Refuse a relative baseline path that resolves outside the current directory."""
    p = os.fspath(path)
    if os.path.isabs(p):
        return
    root = os.path.realpath(os.getcwd())
    target = os.path.realpath(os.path.abspath(p))
    if target != root and not target.startswith(root + os.sep):
        raise BaselineError("baseline path %r resolves outside the current directory" % p)


def load_baseline(path):
    """Read a saved ledger JSON (analyze --out / ci-check --json-out) and return its metrics."""
    _guard_read_path(path)
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = fh.read()
    except FileNotFoundError:
        raise BaselineError("baseline file not found: %s" % path)
    except IsADirectoryError:
        raise BaselineError("baseline path is a directory: %s" % path)
    except OSError as exc:
        raise BaselineError("cannot read baseline %s: %s" % (path, exc))
    except UnicodeDecodeError:
        raise BaselineError("baseline %s is not UTF-8 JSON" % path)
    try:
        obj = json.loads(data)
    except (ValueError, RecursionError):
        raise BaselineError("baseline %s is not valid JSON" % path)
    if isinstance(obj, dict) and isinstance(obj.get("summary"), dict) and "results" in obj:
        obj = obj["summary"]
    if isinstance(obj, list) and len(obj) == 1:
        obj = obj[0]
    if not isinstance(obj, dict) or "wasted_steps" not in obj:
        raise BaselineError("baseline %s is not a LoopLedger ledger (missing wasted_steps)" % path)
    if "tool" in obj and obj.get("tool") != "loop-ledger":
        raise BaselineError("baseline %s was written by a different tool (%r), not LoopLedger" % (path, obj.get("tool")))
    def _num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and v >= 0 and v != float("inf")
    for key in ("wasted_steps", "wasted_tokens", "waste_step_pct"):
        if key in obj and not _num(obj[key]):
            raise BaselineError("baseline %s has an invalid %s (%r); expected a non-negative number" % (path, key, obj[key]))
    pats = obj.get("patterns")
    if not isinstance(pats, dict):
        raise BaselineError("baseline %s has no patterns object; cannot compare loop findings (schema mismatch)" % path)
    for lp in LOOP_PATTERNS:
        v = pats.get(lp)
        if isinstance(v, dict):
            v = v.get("findings", 0)
        if v is not None and not _num(v):
            raise BaselineError("baseline %s has an invalid %s finding count (%r)" % (path, lp, v))
    if "version" in obj and not isinstance(obj.get("version"), str):
        raise BaselineError("baseline %s has an invalid version (%r)" % (path, obj.get("version")))
    return obj


def _loop_count(obj):
    pats = obj.get("patterns") or {}
    n = 0
    for lp in LOOP_PATTERNS:
        v = pats.get(lp) if isinstance(pats, dict) else None
        if isinstance(v, dict):
            n += int(v.get("findings") or 0)
        elif isinstance(v, int):
            n += v
    return n


def compare_baseline(current, baseline):
    """Return (regressions, improvements) comparing waste and loop findings with a baseline."""
    regs, imps = [], []
    for key in ("wasted_steps", "wasted_tokens", "waste_step_pct"):
        cur, base = current.get(key, 0) or 0, baseline.get(key, 0) or 0
        if cur > base:
            regs.append("%s grew from %s to %s versus baseline" % (key, base, cur))
        elif cur < base:
            imps.append("%s fell from %s to %s versus baseline" % (key, base, cur))
    cl, bl = _loop_count(current), _loop_count(baseline)
    if cl > bl:
        regs.append("repeated-call/cycle findings grew from %d to %d versus baseline" % (bl, cl))
    elif cl < bl:
        imps.append("repeated-call/cycle findings fell from %d to %d versus baseline" % (bl, cl))
    return regs, imps
