# LoopLedger Lite

See where your AI agents loop, retry or repeat work, and how many steps and tokens that wasted.

Free and MIT licensed. Runs locally on your computer with Python 3.9+ and no dependencies. No account, no telemetry.

## Quickstart

```bash
pip install loop-ledger
loop-ledger demo
loop-ledger analyze traces/
loop-ledger budget traces/ --max-waste-pct 20
```

## What's included

- `loop-ledger analyze TRACE...` prints the waste ledger (terminal or `--json`, `--out` saves JSON).
- `loop-ledger budget TRACE... --max-waste-pct 20` exits 0 PASS, 1 WARN, 2 FAIL.
- Reads Claude Code JSONL, OpenHands, SWE-agent, OpenTelemetry GenAI and chat-message traces.
- `loop-ledger demo` analyzes a built-in multi-agent trace.

## Upgrade

The paid edition adds the MCP server, CI checks with PR comments and SARIF, the GitHub Actions template, saved history and Markdown notes: [LoopLedger on Gumroad](https://meitzcraft7.gumroad.com/l/kjlksu).

Source and docs: [https://github.com/jmeitz-claw/loop-ledger](https://github.com/jmeitz-claw/loop-ledger)


## 1.0.1: repeated calls and cycles

LoopLedger 1.0.1 reports two additional patterns: `repeated_call` (the same call 3 or more times in a row, including whitespace-only differences) and `call_cycle` (a cycle of 2 to 4 calls repeated 3 or more times). They do not change wasted-step counts. Add `--fail-on-pattern loops` to `budget` to fail the build when either is present, even if the waste percentage is under the limit. Budget limits must be finite and non-negative.

## Baseline comparison

Save a ledger with `loop-ledger analyze trace.json --out baseline.json`. Later, `loop-ledger budget new.json --baseline baseline.json` exits 0 when wasted steps, wasted tokens, waste percentage and repeated-call/cycle findings have not grown, and exits 2 when any of them grew. A missing or invalid baseline exits 3.
