# LoopLedger v1.0.0 — real-world public trace benchmark

Run on Sunday, Dec 27, 2026 (ET). Every number below comes from executing LoopLedger on the files described here. Nothing was published.

## Corpus

- Source: Hugging Face dataset nvidia/Open-SWE-Traces, config v2.0, fetched through the datasets-server rows API (no parquet dependency).
- Sample: the first 24 rows (row offsets 0–23) of each of the five v2.0 harness splits: claudecode, opencode, openhands, sweagent, minisweagent. 120 traces total, 0 truncated cells reported by the API.
- Split sizes reported by the API: claudecode 99,365 rows (the other splits are listed in the dataset metadata).
- Stored in raw/corpus/ with MANIFEST.json (row index, instance_id, trajectory_id, resolved flag, sha256 per row).
- All 120 rows are stored as OpenAI-style chat messages (role / content / tool_calls / tool results), so they exercise the chat_messages adapter. The Claude Code JSONL, OpenHands event, SWE-agent .traj, and OpenTelemetry adapters are covered by unit tests with representative fixtures, not by this corpus.
- These are single-agent software-engineering runs, so ping_pong_handoff and duplicate_work cannot occur in them; those two patterns are evaluated on the labeled multi-agent fixtures below.
- No token usage is recorded in these rows, so every token figure for this corpus is estimated (char/4) and labeled estimated.

## Parse robustness

| Split | Traces | Parsed with 0 warnings | Agent steps | Tool calls | Tool calls flagged as errors |
|---|---:|---:|---:|---:|---:|
| claudecode | 24 | 24 | 1,459 | 1,435 | 119 |
| minisweagent | 24 | 24 | 1,014 | 1,014 | 60 |
| opencode | 24 | 24 | 813 | 789 | 38 |
| openhands | 24 | 24 | 972 | 972 | 81 |
| sweagent | 24 | 24 | 769 | 769 | 46 |
| **Total** | **120** | **120** | **5,027** | **4,979** | **344** |

Parse warnings across the corpus: 0. Analysis of all 120 traces took 1.316 s.

## Detection on the real traces (final code)

| Pattern | Traces flagged | Findings | Wasted steps |
|---|---:|---:|---:|
| step_repetition | 0 | 0 | 0 |
| retry_storm | 0 | 0 | 0 |
| ping_pong_handoff | 0 | 0 | 0 |
| duplicate_work | 0 | 0 | 0 |
| missed_termination | 1 | 1 | 2 |

- Traces flagged: 1 / 120.
- Wasted steps: 2 / 5,027 agent steps (0.04%).
- Wasted tokens: 419 / 4,844,013 estimated tokens (0.01%).
- Budget with --max-waste-pct 5: PASS.

The one finding: openhands_016_5b5b9edd.json (unresolved), missed_termination, steps 40–45, wasted steps 43 and 45. After a passing winrm/tests run at step 40, and with no later edits, the same passing suite was run again at steps 43 and 45 before finish. Manual review rated this a borderline true positive: it is redundant re-verification, though a cautious final re-run is common practice.

Manual review of repeats that were not flagged:
- 13 groups of identical tool-call signatures occurred twice. Most were separated by edits (re-reading a file or git diff after changes) and are legitimate. Two identical failing verification runs (opencode_011 steps 20/23, opencode_016 steps 29/31) were separated by an edit to the verification script.
- minisweagent_012 steps 21 and 24 ran python /tmp/repro.py twice with the same output and no detected write between them. That is a 2x repeat; step_repetition requires 3 identical occurrences, so it is not flagged.
- All 24 sweagent traces end with the submit review protocol (submit, git status check, submit again). These are harness-mandated and not counted as waste.
- 344 tool calls returned errors, but identical failing calls were never repeated 3 times unchanged, so no retry_storm was found.

## Hardening: false positives found and fixed

The first corpus run flagged 21 traces, all as missed_termination. Manual inspection showed these were false positives. Fixes, each covered by test_loop_hardening.py:

1. SWE-agent submit review protocol. The first submit returns "Please carefully follow the steps below to help review your changes", and the agent then checks git status and submits again. 18 sweagent traces were flagged for this. Fixed by not treating a submit whose result is that review checklist as a terminal success, and by ignoring completion claims and calls inside that review round trip.
2. Normal wrap-up after passing tests. Lint, format checks, mypy, and diff review after a passing test run were counted as post-completion burn (claudecode_013, claudecode_014, opencode_001). Fixed: after a passing test run, only redundant re-verification counts (a repeat of an earlier call, a re-run of the same passing test target, or a test re-run announced as another verification), and at least 2 such calls are required.
3. Completion-claim detector too broad. "All tests pass" / "implementation is complete" followed by a fresh final review, or the OpenHands finish summary itself, was flagged. Fixed: claims only count when later calls repeat an earlier call, and terminal tools (finish/submit) after a claim are not waste.
4. echo text mentioning a formatter. echo "black not installed - skipping" was classified as a file mutation because the word "black" appeared (sweagent_002 step 16), which moved the "last edit" marker. Fixed: a formatter counts only when invoked.
5. Missed mutations. Python heredocs that write files (open(path, 'w')) and in-place formatters (black without --check) were not recognized as writes, so later verification re-runs could look like repeats. Fixed.
6. Verification re-runs after writes. The "state changed since last occurrence" exemption applied only to calls classified read-only, so re-running python repro.py after a heredoc edit could count as repetition. Fixed: any non-mutating call after a write is treated as verification.
7. Editor usage errors not recognized. SWE-agent str_replace_editor failures ("usage: ... str_replace_editor: error: argument --view_range") were not marked as errors, hiding potential retry storms. Fixed, along with OpenHands trailing "[Command finished with exit code N]" for non-zero N.
8. Cross-agent duplicates double-labeled. Three agents each running the same grep once was reported as both duplicate_work and step_repetition (labeled fixture ma_duplicate_search_three_agents). Fixed: step_repetition requires one agent to have issued the call at least twice.

After these fixes the corpus has 1 flagged trace, which manual review accepted.

## Labeled evaluation suite

labeled/labeled_eval.json, 193 cases:

| Kind | Cases | Exact match |
|---|---:|---:|
| Real public traces (manual labels) | 120 | 120 |
| Seeded positives: real trace + 3 extra identical read-only calls | 18 | 18 |
| Seeded positives: real trace + same failing call 3 times | 20 | 20 |
| Seeded negatives: real trace + paginated reads at offsets 1/80/160/240 | 5 | 5 |
| Seeded negatives: real trace + git status around successive edits | 15 | 15 |
| Hand-written multi-agent / edge fixtures | 15 | 15 |

Trace-level scores per pattern:

| Pattern | TP | FP | FN | TN | Precision | Recall | FP rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| step_repetition | 21 | 0 | 0 | 172 | 1.00 | 1.00 | 0.00 |
| retry_storm | 21 | 0 | 0 | 172 | 1.00 | 1.00 | 0.00 |
| ping_pong_handoff | 3 | 0 | 0 | 190 | 1.00 | 1.00 | 0.00 |
| duplicate_work | 2 | 0 | 0 | 191 | 1.00 | 1.00 | 0.00 |
| missed_termination | 4 | 0 | 0 | 189 | 1.00 | 1.00 | 0.00 |
| micro | 51 | 0 | 0 | 914 | 1.00 | 1.00 | 0.00 |

Caveats:
- Labels were assigned by the build agent through manual inspection, not by an independent human annotator.
- The seeded and fixture cases were written during development, so a perfect score shows the detectors behave as specified on these cases; it is not an independent accuracy estimate.
- The real corpus contains only one positive, so real-trace recall for loops and retry storms cannot be measured from it. The seeded injections are the recall check for those patterns.
- Ping-pong and duplicate-work positives exist only in the hand-written fixtures (3 and 2 positives).

## Outputs

- run-output/result.json — full per-trace results, per-split stats, summary, budget
- run-output/pr_comment.md — PR comment for the 120-trace corpus
- run-output/results.sarif — SARIF 2.1.0 (1 result)
- labeled/labels_real.json — manual labels for real traces
- run-output/flagged_*_v0.txt, repeats_v*.txt, errruns_v0.txt, sameerr_v0.txt — review dumps from the hardening pass
