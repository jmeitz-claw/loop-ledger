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
