"""loop-ledger command line interface (free Lite edition)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

from .engine import (EXIT_ERROR, PATTERNS, __version__, analyze_file, evaluate_budget, load_baseline, compare_baseline, BaselineError, format_ledger,
                         iter_trace_files, summarize_results)

EXIT_WARN = 1

UPGRADE = ("LoopLedger Lite is free and MIT licensed. Team features (MCP server, CI checks with PR comments and SARIF, "
           "GitHub Actions template, saved history and Markdown notes): https://meitzcraft7.gumroad.com/l/kjlksu")
PAID_COMMANDS = {
    "ci-check": "CI checks with PR comments and SARIF",
    "history": "saved waste history",
    "mcp": "the MCP server",
}


def _print_json(obj: Any) -> None:
    sys.stdout.write(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def _analyze_paths(paths: List[str], fmt: Optional[str], min_repeats: int) -> List[Dict[str, Any]]:
    files: List[str] = []
    for p in paths:
        if not os.path.exists(p):
            raise FileNotFoundError("path not found: %s" % p)
        files.extend(iter_trace_files(p))
    if not files:
        raise FileNotFoundError("no trace files found in: %s" % ", ".join(paths))
    return [analyze_file(f, fmt=fmt, min_repeats=min_repeats) for f in files]


def _add_inputs(p: argparse.ArgumentParser) -> None:
    p.add_argument("paths", nargs="+", help="trace files or directories")
    p.add_argument("--format", choices=["claude_code_jsonl", "openhands", "sweagent", "otel_genai", "chat_messages"],
                   help="force a trace format instead of auto-detection")
    p.add_argument("--min-repeats", type=int, default=3, help="identical occurrences needed for step_repetition (default 3)")


def _add_budget(p: argparse.ArgumentParser) -> None:
    p.add_argument("--baseline", help="saved ledger JSON; fail only when waste or loop findings grew versus it")
    p.add_argument("--max-waste-pct", type=float, help="fail if wasted-step percentage exceeds this")
    p.add_argument("--max-wasted-steps", type=int, help="fail if wasted steps exceed this")
    p.add_argument("--max-wasted-tokens", type=int, help="fail if wasted tokens exceed this")
    p.add_argument("--fail-on-pattern", action="append", default=[],
                   help="fail if a pattern is present (repeatable or comma-separated): %s" % ", ".join(PATTERNS))


def _patterns(values: List[str]) -> List[str]:
    out: List[str] = []
    for v in values:
        out.extend(x.strip() for x in v.split(",") if x.strip())
    return out


def _budget(a: argparse.Namespace, target: Dict[str, Any]) -> Dict[str, Any]:
    return evaluate_budget(target, max_waste_pct=a.max_waste_pct, max_wasted_steps=a.max_wasted_steps,
                           max_wasted_tokens=a.max_wasted_tokens, fail_on_pattern=_patterns(a.fail_on_pattern))


def _write_json(path: Optional[str], obj: Any) -> None:
    if not path:
        return
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    _atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def _guard_output_path(path):
    """Refuse a relative output path that leaves the current directory, either through
    '..' or through a symlinked directory, so a hostile name cannot write outside the
    output directory. Absolute paths are an explicit choice by the caller and allowed."""
    p = os.fspath(path)
    if os.path.isabs(p):
        return
    root = os.path.realpath(os.getcwd())
    target = os.path.realpath(os.path.abspath(p))
    if target != root and not target.startswith(root + os.sep):
        raise OSError("output path %r resolves outside the current directory %r (use an absolute path to write elsewhere)" % (p, root))


def _atomic_write_text(path: str, text: str) -> None:
    """Write text to a temp file in the same directory, then os.replace it into place,
    so a failed write (disk full, I/O error, permission) never leaves a partial file.
    The temp file is removed on failure."""
    _guard_output_path(path)
    import tempfile
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".%s." % os.path.basename(path), suffix=".tmp", dir=parent or ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        try:
            mode = os.stat(path).st_mode & 0o777
        except OSError:
            cur = os.umask(0)
            os.umask(cur)
            mode = 0o666 & ~cur
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _unreadable(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    # Traces where nothing could be read: unknown format, zero steps, and parse warnings.
    return [r for r in results if r.get("format") == "unknown" and not r.get("total_steps")
            and r.get("parse_warnings")]


def _report_unreadable(unreadable: List[Dict[str, Any]]) -> int:
    for r in unreadable:
        first = (r.get("parse_warnings") or [{}])[0]
        print("loop-ledger: error: could not read any trace steps from %s (%s)" % (
            r.get("source") or "input", (first.get("message", "unrecognized format") if isinstance(first, dict) else getattr(first, "message", "unrecognized format"))), file=sys.stderr)
    return EXIT_ERROR if unreadable else 0



def _apply_baseline(a, current, b):
    """With --baseline, the exit status depends only on growth versus the baseline."""
    path = getattr(a, "baseline", None)
    if not path:
        return None
    base = load_baseline(path)
    cur = current
    if not (isinstance(cur, dict) and "patterns" in cur):
        cur = current
    regs, imps = compare_baseline(cur, base)
    b["baseline"] = {"path": path, "regressions": regs, "improvements": imps}
    if regs:
        b["verdict"], b["exit_code"] = "FAIL", 2
        b["violations"] = list(b["violations"]) + regs
    else:
        b["verdict"], b["exit_code"] = "PASS", 0
    if not getattr(a, "json", False):
        print("baseline %s: %s" % (path, "REGRESSED" if regs else "no regression"))
        for x in imps:
            print("  improved: " + x)
    return b["exit_code"]


def cmd_analyze(a: argparse.Namespace) -> int:
    results = _analyze_paths(a.paths, a.format, a.min_repeats)
    unreadable = _unreadable(results)
    if a.json:
        _print_json(results[0] if len(results) == 1 else {"summary": summarize_results(results), "results": results})
    else:
        for r in results:
            sys.stdout.write(format_ledger(r))
            sys.stdout.write("\n")
        if len(results) > 1:
            s = summarize_results(results)
            print("TOTAL %d traces | flagged %d | wasted steps %d/%d (%.2f%%) | wasted tokens %d/%d (%.2f%%, %s)" % (
                s["traces"], s["traces_flagged"], s["wasted_steps"], s["total_steps"], s["waste_step_pct"],
                s["wasted_tokens"], s["total_tokens"], s["waste_token_pct"], s["token_source"]))
    if a.out:
        _write_json(a.out, results[0] if len(results) == 1 else {"summary": summarize_results(results), "results": results})
    return _report_unreadable(unreadable)


def cmd_budget(a: argparse.Namespace) -> int:
    results = _analyze_paths(a.paths, a.format, a.min_repeats)
    unreadable = _unreadable(results)
    if unreadable:
        return _report_unreadable(unreadable)
    target = results[0] if len(results) == 1 else summarize_results(results)
    b = _budget(a, target)
    base_code = _apply_baseline(a, target, b)
    if a.json:
        _print_json({"budget": b, "summary": summarize_results(results)})
    else:
        print("budget verdict: %s (exit %d)" % (b["verdict"], b["exit_code"]))
        o = b["observed"]
        print("observed: waste_step_pct %.2f, wasted_steps %d, wasted_tokens %d, patterns %s" % (
            o["waste_step_pct"], o["wasted_steps"], o["wasted_tokens"], ",".join(o["patterns_present"]) or "-"))
        for v in b["violations"]:
            print("  FAIL: " + v)
        for v in b["warnings"]:
            print("  WARN: " + v)
    if a.warn_ok and b["exit_code"] == EXIT_WARN:
        return 0 if base_code is None else base_code
    return b["exit_code"] if base_code is None else base_code


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="loop-ledger",
                                 description="Offline multi-agent loop, retry-storm, ping-pong, duplicate-work and "
                                             "missed-termination waste analyzer (pure stdlib).")
    ap.add_argument("--version", action="version", version="loop-ledger " + __version__ + " (lite)")
    ap.epilog = UPGRADE
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("analyze", help="analyze traces and print the waste ledger")
    _add_inputs(p)
    p.add_argument("--json", action="store_true")
    p.add_argument("--out", help="write JSON result to this file")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("budget", help="evaluate a waste budget (exit 0 PASS, 1 WARN, 2 FAIL)")
    _add_inputs(p)
    _add_budget(p)
    p.add_argument("--json", action="store_true")
    p.add_argument("--warn-ok", action="store_true", help="exit 0 on WARN")
    p.set_defaults(func=cmd_budget)

    p = sub.add_parser("demo", help="run the built-in multi-agent demo")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=lambda a: __import__(__package__ + ".demo", fromlist=["x"]).run_demo(a.json))

    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] in PAID_COMMANDS:
        print("'%s' (%s) is part of the paid LoopLedger edition: https://meitzcraft7.gumroad.com/l/kjlksu"
              % (args_list[0], PAID_COMMANDS[args_list[0]]), file=sys.stderr)
        return EXIT_ERROR
    ap = build_parser()
    a = ap.parse_args(args_list)
    if not getattr(a, "cmd", None):
        ap.print_help()
        return EXIT_ERROR
    try:
        return int(a.func(a))
    except RecursionError:
        print("loop-ledger: error: input is nested too deeply to parse", file=sys.stderr)
        return EXIT_ERROR
    except (FileNotFoundError, ValueError, OSError) as exc:
        print("loop-ledger: error: %s" % exc, file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
