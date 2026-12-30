"""trace_parsers: pure-stdlib multi-harness agent trace normalizer.

Normalizes Claude Code JSONL transcripts, OpenHands / SWE-agent trajectories,
OpenTelemetry GenAI span JSON, and generic OpenAI / Anthropic chat logs
(including multi-agent frameworks that tag messages with agent/sender/name)
into one canonical list of TraceStep records.

Malformed or partial input never raises: problems are recorded as parse
warnings and parsing continues with whatever could be recovered.

The module is intentionally standalone (no LoopLedger imports) so other tools
such as TraceReplay can vendor it unchanged.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

__all__ = [
    "TraceStep", "ParsedTrace", "ParseWarning", "parse_trace_file", "parse_trace_text",
    "parse_trace_obj", "detect_format", "FORMATS", "steps_to_dicts", "infer_error",
]

FORMATS = ("claude_code_jsonl", "openhands", "sweagent", "otel_genai", "chat_messages", "unknown")

CHARS_PER_TOKEN = 4  # documented heuristic used only when no usage is reported


@dataclass
class TraceStep:
    step_index: int
    agent_id: str = "agent"
    role: str = "assistant"
    tool_name: Optional[str] = None
    tool_args: Any = None
    tool_result: Optional[str] = None
    is_error: bool = False
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_estimated: bool = True
    timestamp: Optional[str] = None
    handoff_to: Optional[str] = None
    text: str = ""
    kind: str = "message"  # message | tool_call | tool_result | handoff | user
    call_id: Optional[str] = None
    source_index: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def tokens(self) -> int:
        return max(0, int(self.tokens_in or 0)) + max(0, int(self.tokens_out or 0))


@dataclass
class ParseWarning:
    location: str
    message: str

    def to_dict(self) -> Dict[str, str]:
        return {"location": self.location, "message": self.message}


@dataclass
class ParsedTrace:
    steps: List[TraceStep] = field(default_factory=list)
    format: str = "unknown"
    warnings: List[ParseWarning] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    source: Optional[str] = None

    def warn(self, location: str, message: str) -> None:
        self.warnings.append(ParseWarning(location, message))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "format": self.format,
            "steps": [s.to_dict() for s in self.steps],
            "warnings": [w.to_dict() for w in self.warnings],
            "metadata": self.metadata,
        }


def steps_to_dicts(steps: Iterable[TraceStep]) -> List[Dict[str, Any]]:
    return [s.to_dict() for s in steps]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _estimate(chars: int) -> int:
    if chars <= 0:
        return 0
    return max(1, (chars + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN)


def _as_text(value: Any) -> str:
    """Flatten message content (str or list of blocks) into text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, list):
        parts = []
        for block in value:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                btype = block.get("type")
                if btype in ("text", "output_text", "input_text") or ("text" in block and btype is None):
                    parts.append(_as_text(block.get("text")))
                elif btype in ("thinking", "reasoning"):
                    parts.append(_as_text(block.get("thinking") or block.get("text")))
                elif "content" in block and btype in (None, "tool_result"):
                    parts.append(_as_text(block.get("content")))
                elif btype in ("image", "image_url", "document"):
                    parts.append("[image]")
                else:
                    try:
                        parts.append(json.dumps(block, sort_keys=True, ensure_ascii=False))
                    except (TypeError, ValueError):
                        parts.append(str(block))
        return "\n".join(p for p in parts if p)
    if isinstance(value, dict):
        if "text" in value:
            return _as_text(value.get("text"))
        if "content" in value:
            return _as_text(value.get("content"))
        try:
            return json.dumps(value, sort_keys=True, ensure_ascii=False)
        except (TypeError, ValueError):
            return str(value)
    return str(value)


def _maybe_json(value: Any) -> Any:
    if isinstance(value, str):
        s = value.strip()
        if s[:1] in ("{", "["):
            try:
                return json.loads(s)
            except (ValueError, RecursionError):
                return value
    return value


_ERROR_PREFIX = re.compile(
    r"^\s*(?:OBSERVATION:\s*)?(?:error\b|exception\b|traceback \(most recent call last\)|"
    r"command (?:timed out|failed)|timed out\b|timeout\b|fatal:|bash: .*: (?:command not found|No such file)|"
    r"sh: \d+: .*: not found|permission denied|tool execution error|<tool_use_error>|"
    r"your proposed edit has introduced new syntax error|no replacement was performed|"
    r"did not appear verbatim|invalid command|unknown command|is not a valid)|"
    r"^\s*(?:OBSERVATION:\s*)?usage: \S+.*\n(?:.*\n){0,12}?\S+: error: ",
    re.IGNORECASE)
_EXIT_CODE = re.compile(
    r"(?:exit(?:ed with)?(?: code| status)?|return ?code|exit_code|COMMAND_EXIT_CODE)\s*[\"']?\s*[:=]?\s*(-?\d+)",
    re.IGNORECASE)


_OH_EXIT = re.compile(r"Command finished with exit code (-?\d+)")


def infer_error(result: Any, explicit: Optional[bool] = None) -> bool:
    """Decide whether a tool result represents a tool error.

    Explicit flags win. Otherwise only strong signals count: a leading error
    marker, a traceback, or a non-zero exit/return code. Test output that merely
    mentions the word "failed" is NOT treated as a tool error.
    """
    if explicit is True:
        return True
    text = _as_text(result)
    if not text:
        return False
    parsed = _maybe_json(text)
    if isinstance(parsed, dict):
        rc = parsed.get("returncode", parsed.get("exit_code"))
        if isinstance(rc, int) and not isinstance(rc, bool):
            return rc != 0
        if parsed.get("error") and not parsed.get("output"):
            return True
    head = text[:400]
    m = _EXIT_CODE.search(head)
    if m:
        try:
            if int(m.group(1)) != 0:
                return True
        except ValueError:
            pass
    if _ERROR_PREFIX.search(head) or _ERROR_PREFIX.search(text[:1200]):
        return True
    # OpenHands appends "[Command finished with exit code N]" at the end of observations
    tail = _OH_EXIT.findall(text[-300:])
    if tail and tail[-1] != "0":
        return True
    if "Traceback (most recent call last)" in text[:2000]:
        return True
    return False


def _int_or_none(v: Any) -> Optional[int]:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, str) and v.isdigit():
        return int(v)
    return None


def _usage_from(obj: Any) -> Tuple[Optional[int], Optional[int]]:
    if not isinstance(obj, dict):
        return None, None
    usage = obj.get("usage") or obj.get("token_usage") or obj.get("usage_metadata")
    if not isinstance(usage, dict):
        usage = obj
    tin = None
    tout = None
    for k in ("input_tokens", "prompt_tokens", "prompt_token_count", "inputTokens"):
        v = _int_or_none(usage.get(k))
        if v is not None:
            tin = v
            break
    for k in ("output_tokens", "completion_tokens", "candidates_token_count", "outputTokens"):
        v = _int_or_none(usage.get(k))
        if v is not None:
            tout = v
            break
    if tin is not None:
        for k in ("cache_read_input_tokens", "cache_creation_input_tokens"):
            v = _int_or_none(usage.get(k))
            if v is not None:
                tin += v
    return tin, tout


_HANDOFF_TOOL = re.compile(
    r"^(?:transfer_to_|handoff_to_|delegate_to_|send_to_|route_to_|escalate_to_)(.+)$|"
    r"^(?:transfer|handoff|hand_off|delegate|transfer_to_agent|handoff_to_agent)$", re.IGNORECASE)


def _handoff_target(tool_name: Optional[str], args: Any, explicit: Any = None) -> Optional[str]:
    if isinstance(explicit, str) and explicit:
        return explicit
    if isinstance(explicit, dict):
        for k in ("to", "agent", "target"):
            if isinstance(explicit.get(k), str):
                return explicit[k]
    if not tool_name:
        return None
    m = _HANDOFF_TOOL.match(tool_name)
    if not m:
        return None
    if m.group(1):
        return m.group(1)
    if isinstance(args, dict):
        for k in ("agent", "to", "target", "recipient", "agent_name", "to_agent", "name"):
            v = args.get(k)
            if isinstance(v, str) and v:
                return v
    return "unknown"


def _agent_of(msg: Dict[str, Any], default: str) -> str:
    for k in ("agent", "agent_id", "sender", "agent_name"):
        v = msg.get(k)
        if isinstance(v, str) and v:
            return v
    name = msg.get("name")
    if isinstance(name, str) and name and msg.get("role") in ("assistant", "agent", None):
        return name
    return default


# ---------------------------------------------------------------------------
# format detection
# ---------------------------------------------------------------------------

def _looks_like_span(obj: Any) -> bool:
    return isinstance(obj, dict) and ("attributes" in obj or "spanId" in obj or "span_id" in obj) and (
        "name" in obj or "attributes" in obj) and "role" not in obj


def detect_format(obj: Any) -> str:
    if isinstance(obj, dict):
        if "resourceSpans" in obj or "resource_spans" in obj or "scopeSpans" in obj:
            return "otel_genai"
        if isinstance(obj.get("spans"), list):
            return "otel_genai"
        if isinstance(obj.get("trajectory"), list):
            traj = obj["trajectory"]
            first = next((t for t in traj if isinstance(t, dict)), None)
            if first is not None and ("action" in first or "observation" in first) and "role" not in first:
                if "thought" in first or "response" in first or "state" in first:
                    return "sweagent"
                return "openhands"
            return "sweagent"
        for key in ("history", "events"):
            seq = obj.get(key)
            if isinstance(seq, list):
                first = next((t for t in seq if isinstance(t, dict)), None)
                if first is not None and ("action" in first or "observation" in first or "source" in first) \
                        and "role" not in first:
                    return "openhands"
        if isinstance(obj.get("messages"), list):
            return "chat_messages"
        if obj.get("type") in ("assistant", "user", "system", "result", "summary") and "message" in obj:
            return "claude_code_jsonl"
        if _looks_like_span(obj):
            return "otel_genai"
        return "unknown"
    if isinstance(obj, list):
        dicts = [x for x in obj if isinstance(x, dict)]
        if not dicts:
            return "unknown"
        if any("resourceSpans" in x or "resource_spans" in x for x in dicts):
            return "otel_genai"
        if any(x.get("type") in ("assistant", "user", "system", "result", "summary", "queue-operation", "file-history-snapshot")
               and ("message" in x or "sessionId" in x or "session_id" in x or "uuid" in x) for x in dicts):
            return "claude_code_jsonl"
        if any(("action" in x or "observation" in x) and "role" not in x for x in dicts):
            if any("thought" in x or "response" in x for x in dicts):
                return "sweagent"
            return "openhands"
        if any(_looks_like_span(x) for x in dicts):
            return "otel_genai"
        if any("role" in x for x in dicts):
            return "chat_messages"
    return "unknown"


# ---------------------------------------------------------------------------
# chat-style messages (OpenAI / Anthropic / Open-SWE-Traces / multi-agent)
# ---------------------------------------------------------------------------

class _Builder:
    def __init__(self, parsed: ParsedTrace) -> None:
        self.p = parsed
        self.pending: Dict[str, TraceStep] = {}
        self.unmatched: List[TraceStep] = []
        self.default_agent = "agent"

    def add(self, step: TraceStep) -> TraceStep:
        step.step_index = len(self.p.steps)
        self.p.steps.append(step)
        return step

    def attach_result(self, call_id: Optional[str], content: Any, explicit_error: Optional[bool],
                      location: str) -> None:
        target = None
        if call_id and call_id in self.pending:
            target = self.pending.pop(call_id)
        elif not call_id and self.unmatched:
            target = self.unmatched[0]
        elif call_id and self.unmatched:
            # id given but unknown: fall back to oldest unanswered call
            target = self.unmatched[0]
        if target is None:
            self.p.warn(location, "tool result without a matching tool call; kept as observation step")
            self.add(TraceStep(0, agent_id=self.default_agent, role="tool", tool_result=_as_text(content),
                               is_error=infer_error(content, explicit_error), kind="tool_result"))
            return
        if target in self.unmatched:
            self.unmatched.remove(target)
        if target.call_id:
            self.pending.pop(target.call_id, None)
        text = _as_text(content)
        target.tool_result = text if target.tool_result is None else target.tool_result + "\n" + text
        target.is_error = target.is_error or infer_error(content, explicit_error)
        if target.tokens_estimated:
            target.tokens_in += _estimate(len(text))


def _tool_call_parts(tc: Any) -> Tuple[Optional[str], Any, Optional[str]]:
    if not isinstance(tc, dict):
        return None, tc, None
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
    name = fn.get("name") or tc.get("name")
    args = fn.get("arguments", fn.get("input", fn.get("args", tc.get("input"))))
    args = _maybe_json(args)
    cid = tc.get("id") or tc.get("tool_call_id") or tc.get("call_id")
    return (str(name) if name is not None else None), args, (str(cid) if cid is not None else None)


def _parse_chat_messages(messages: List[Any], parsed: ParsedTrace) -> None:
    b = _Builder(parsed)
    agents_seen = set()
    for i, msg in enumerate(messages):
        loc = "messages[%d]" % i
        if not isinstance(msg, dict):
            parsed.warn(loc, "message is not an object; skipped")
            continue
        role = msg.get("role") or ("assistant" if msg.get("tool_calls") else "user")
        role = str(role)
        agent = _agent_of(msg, b.default_agent)
        ts = msg.get("timestamp") or msg.get("created_at")
        ts = str(ts) if ts is not None else None
        content = msg.get("content")
        tin, tout = _usage_from(msg)

        is_result_blocks = isinstance(content, list) and bool(content) and all(
            isinstance(c, dict) and c.get("type") == "tool_result" for c in content)
        if role == "tool" or role == "function" or (role == "user" and is_result_blocks):
            if isinstance(content, list) and any(isinstance(c, dict) and c.get("type") == "tool_result" for c in content):
                for c in content:
                    if isinstance(c, dict) and c.get("type") == "tool_result":
                        b.attach_result(c.get("tool_use_id") or c.get("tool_call_id"), c.get("content"),
                                        c.get("is_error") if isinstance(c.get("is_error"), bool) else None, loc)
            else:
                cid = msg.get("tool_call_id") or msg.get("tool_use_id")
                explicit = msg.get("is_error") if isinstance(msg.get("is_error"), bool) else None
                b.attach_result(str(cid) if cid is not None else None, content, explicit, loc)
            continue

        if role in ("system", "developer"):
            continue

        if role in ("user", "human"):
            # user message may mix text and tool results (Anthropic shape)
            if isinstance(content, list):
                for c in content:
                    if isinstance(c, dict) and c.get("type") == "tool_result":
                        b.attach_result(c.get("tool_use_id") or c.get("tool_call_id"), c.get("content"),
                                        c.get("is_error") if isinstance(c.get("is_error"), bool) else None, loc)
            text = _as_text([c for c in content if not (isinstance(c, dict) and c.get("type") == "tool_result")]
                            if isinstance(content, list) else content)
            if text.strip():
                b.add(TraceStep(0, agent_id="user", role="user", text=text, kind="user", timestamp=ts, source_index=i))
            continue

        if agent != b.default_agent:
            agents_seen.add(agent)
        text_parts = []
        if not isinstance(content, list):
            base_text = _as_text(content)
            if base_text:
                text_parts.append(base_text)
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or msg.get("thinking")
        if isinstance(reasoning, str) and reasoning:
            text_parts.append(reasoning)
        block_calls: List[Any] = []
        block_results: List[Dict[str, Any]] = []
        if isinstance(content, list):
            for c in content:
                if not isinstance(c, dict):
                    if isinstance(c, str):
                        text_parts.append(c)
                    continue
                ctype = c.get("type")
                if ctype == "tool_use":
                    block_calls.append(c)
                elif ctype == "tool_result":
                    block_results.append(c)
                elif ctype in ("text", "output_text"):
                    text_parts.append(_as_text(c.get("text")))
                elif ctype in ("thinking", "reasoning"):
                    text_parts.append(_as_text(c.get("thinking") or c.get("text")))
        for r in block_results:
            b.attach_result(r.get("tool_use_id"), r.get("content"),
                            r.get("is_error") if isinstance(r.get("is_error"), bool) else None, loc)
        calls = list(msg.get("tool_calls") or []) if isinstance(msg.get("tool_calls"), list) else []
        if isinstance(msg.get("function_call"), dict):
            calls.append({"function": msg["function_call"]})
        calls.extend(block_calls)
        text = "\n".join(t for t in text_parts if t)
        explicit_handoff = msg.get("handoff_to") or msg.get("handoff")
        reported = tin is not None or tout is not None
        if calls:
            n = len(calls)
            for j, tc in enumerate(calls):
                name, args, cid = _tool_call_parts(tc)
                target = _handoff_target(name, args, explicit_handoff if j == 0 else None)
                step = TraceStep(0, agent_id=agent, role="assistant", tool_name=name, tool_args=args,
                                 timestamp=ts, text=text if j == 0 else "", source_index=i, call_id=cid,
                                 kind="handoff" if target else "tool_call", handoff_to=target)
                if reported:
                    step.tokens_in = (tin or 0) // n + ((tin or 0) % n if j == 0 else 0)
                    step.tokens_out = (tout or 0) // n + ((tout or 0) % n if j == 0 else 0)
                    step.tokens_estimated = False
                else:
                    try:
                        argchars = len(json.dumps(args, ensure_ascii=False)) if args is not None else 0
                    except (TypeError, ValueError):
                        argchars = len(str(args))
                    step.tokens_out = _estimate(argchars + len(name or "") + (len(text) if j == 0 else 0))
                    step.tokens_estimated = True
                b.add(step)
                if cid:
                    b.pending[cid] = step
                b.unmatched.append(step)
        else:
            target = _handoff_target(None, None, explicit_handoff)
            if not text.strip() and not target:
                continue
            step = TraceStep(0, agent_id=agent, role="assistant", text=text, timestamp=ts, source_index=i,
                             kind="handoff" if target else "message", handoff_to=target)
            if reported:
                step.tokens_in, step.tokens_out = tin or 0, tout or 0
                step.tokens_estimated = False
            else:
                step.tokens_out = _estimate(len(text))
            b.add(step)
    if b.unmatched:
        parsed.metadata["tool_calls_without_result"] = len(b.unmatched)
    if agents_seen:
        parsed.metadata["agents"] = sorted(agents_seen)


# ---------------------------------------------------------------------------
# Claude Code JSONL
# ---------------------------------------------------------------------------

def _parse_claude_code(records: List[Any], parsed: ParsedTrace) -> None:
    messages: List[Dict[str, Any]] = []
    for i, rec in enumerate(records):
        loc = "record[%d]" % i
        if not isinstance(rec, dict):
            parsed.warn(loc, "record is not an object; skipped")
            continue
        rtype = rec.get("type")
        if rtype not in ("assistant", "user"):
            continue
        msg = rec.get("message")
        if isinstance(msg, str):
            msg = {"role": rtype, "content": msg}
        if not isinstance(msg, dict):
            parsed.warn(loc, "record has no message object; skipped")
            continue
        m = dict(msg)
        m.setdefault("role", rtype)
        if rec.get("timestamp") is not None:
            m["timestamp"] = rec.get("timestamp")
        if rec.get("agentId"):
            m["agent"] = str(rec.get("agentId"))
        messages.append(m)
    _parse_chat_messages(messages, parsed)


# ---------------------------------------------------------------------------
# OpenHands events / SWE-agent trajectories
# ---------------------------------------------------------------------------

def _parse_openhands(events: List[Any], parsed: ParsedTrace) -> None:
    b = _Builder(parsed)
    last_action: Optional[TraceStep] = None
    for i, ev in enumerate(events):
        loc = "events[%d]" % i
        if not isinstance(ev, dict):
            parsed.warn(loc, "event is not an object; skipped")
            continue
        ts = ev.get("timestamp")
        ts = str(ts) if ts is not None else None
        extras = ev.get("extras") if isinstance(ev.get("extras"), dict) else {}
        agent = str(ev.get("agent") or ev.get("agent_id") or extras.get("agent") or "agent")
        metrics = ev.get("llm_metrics") if isinstance(ev.get("llm_metrics"), dict) else ev
        tin, tout = _usage_from(metrics)
        if tin is None and tout is None and isinstance(metrics, dict) and isinstance(metrics.get("accumulated_cost"), (int, float)):
            pass
        if "observation" in ev and "action" not in ev:
            content = ev.get("content")
            obs = str(ev.get("observation"))
            explicit = extras.get("error") if isinstance(extras.get("error"), bool) else None
            if obs == "error":
                explicit = True
            if last_action is not None and last_action.tool_result is None:
                last_action.tool_result = _as_text(content)
                last_action.is_error = infer_error(content, explicit)
                if last_action.tokens_estimated:
                    last_action.tokens_in += _estimate(len(last_action.tool_result))
            else:
                b.add(TraceStep(0, agent_id=agent, role="tool", tool_result=_as_text(content),
                                is_error=infer_error(content, explicit), kind="tool_result", timestamp=ts,
                                source_index=i))
            continue
        action = ev.get("action")
        if action is None:
            continue
        action = str(action)
        args = ev.get("args") if isinstance(ev.get("args"), (dict, list)) else {}
        text = _as_text(ev.get("message"))
        thought = args.get("thought") if isinstance(args, dict) else None
        if isinstance(thought, str) and thought and thought not in text:
            text = (text + "\n" + thought).strip()
        source = ev.get("source")
        if source == "user":
            if text.strip() and action in ("message", ""):
                b.add(TraceStep(0, agent_id="user", role="user", text=text, kind="user", timestamp=ts, source_index=i))
            continue
        if action in ("system", "recall", "message", "change_agent_state", "null", "think"):
            if action in ("message", "think") and text.strip():
                b.add(TraceStep(0, agent_id=agent, role="assistant", text=text, timestamp=ts, source_index=i))
            continue
        tool_name = action
        tool_args: Any = args
        if action == "run":
            tool_name = "execute_bash"
        if isinstance(args, dict):
            tool_args = {k: v for k, v in args.items() if k != "thought"}
        target = None
        if action in ("delegate", "handoff"):
            target = str(args.get("agent") or "unknown") if isinstance(args, dict) else "unknown"
        step = TraceStep(0, agent_id=agent, role="assistant", tool_name=tool_name, tool_args=tool_args, text=text,
                         timestamp=ts, source_index=i, kind="handoff" if target else "tool_call", handoff_to=target)
        if tin is not None or tout is not None:
            step.tokens_in, step.tokens_out, step.tokens_estimated = tin or 0, tout or 0, False
        else:
            step.tokens_out = _estimate(len(text) + len(json.dumps(tool_args, default=str)))
        b.add(step)
        last_action = step


def _parse_sweagent(traj: List[Any], parsed: ParsedTrace) -> None:
    b = _Builder(parsed)
    for i, item in enumerate(traj):
        loc = "trajectory[%d]" % i
        if not isinstance(item, dict):
            parsed.warn(loc, "trajectory item is not an object; skipped")
            continue
        action = item.get("action")
        response = _as_text(item.get("response"))
        thought = _as_text(item.get("thought"))
        text = "\n".join(t for t in (response, thought) if t)
        obs = item.get("observation")
        if isinstance(action, dict):
            name = action.get("name") or action.get("tool") or "action"
            args = action.get("arguments", action.get("args"))
        else:
            action_s = _as_text(action).strip()
            if not action_s and not obs:
                continue
            parts = action_s.split(None, 1)
            name = parts[0] if parts else "action"
            args = {"command": action_s} if action_s else {}
        step = TraceStep(0, agent_id=str(item.get("agent") or "agent"), role="assistant", tool_name=str(name),
                         tool_args=_maybe_json(args), tool_result=_as_text(obs) if obs is not None else None,
                         text=text, kind="tool_call", source_index=i)
        step.is_error = infer_error(obs)
        tin, tout = _usage_from(item)
        if tin is not None or tout is not None:
            step.tokens_in, step.tokens_out, step.tokens_estimated = tin or 0, tout or 0, False
        else:
            step.tokens_out = _estimate(len(text) + len(_as_text(action)))
            step.tokens_in = _estimate(len(step.tool_result or ""))
        target = _handoff_target(step.tool_name, step.tool_args)
        if target:
            step.handoff_to, step.kind = target, "handoff"
        b.add(step)


# ---------------------------------------------------------------------------
# OpenTelemetry GenAI spans
# ---------------------------------------------------------------------------

def _attrs(span: Dict[str, Any]) -> Dict[str, Any]:
    raw = span.get("attributes")
    out: Dict[str, Any] = {}
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, list):
        for a in raw:
            if not isinstance(a, dict) or "key" not in a:
                continue
            v = a.get("value")
            if isinstance(v, dict):
                for vk in ("stringValue", "intValue", "doubleValue", "boolValue"):
                    if vk in v:
                        v = v[vk]
                        break
                else:
                    if "arrayValue" in v:
                        v = v["arrayValue"]
            out[str(a["key"])] = v
    return out


def _collect_spans(obj: Any) -> List[Dict[str, Any]]:
    spans: List[Dict[str, Any]] = []
    if isinstance(obj, dict) and ("resourceSpans" in obj or "resource_spans" in obj):
        for rs in obj.get("resourceSpans", obj.get("resource_spans")) or []:
            if not isinstance(rs, dict):
                continue
            for ss in rs.get("scopeSpans", rs.get("scope_spans")) or []:
                if isinstance(ss, dict):
                    spans.extend(s for s in (ss.get("spans") or []) if isinstance(s, dict))
    elif isinstance(obj, dict) and isinstance(obj.get("spans"), list):
        spans = [s for s in obj["spans"] if isinstance(s, dict)]
    elif isinstance(obj, dict) and isinstance(obj.get("scopeSpans"), list):
        for ss in obj["scopeSpans"]:
            if isinstance(ss, dict):
                spans.extend(s for s in (ss.get("spans") or []) if isinstance(s, dict))
    elif isinstance(obj, list):
        for x in obj:
            if isinstance(x, dict) and ("resourceSpans" in x or "resource_spans" in x):
                spans.extend(_collect_spans(x))
            elif isinstance(x, dict):
                spans.append(x)
    elif isinstance(obj, dict):
        spans.append(obj)
    return spans


def _span_start(span: Dict[str, Any]) -> int:
    for k in ("startTimeUnixNano", "start_time_unix_nano", "startTime", "start_time"):
        v = span.get(k)
        if v is None:
            continue
        try:
            return int(v)
        except (TypeError, ValueError):
            return 0
    return 0


def _parse_otel(obj: Any, parsed: ParsedTrace) -> None:
    spans = _collect_spans(obj)
    ordered = sorted(enumerate(spans), key=lambda p: (_span_start(p[1]), p[0]))
    b = _Builder(parsed)
    for i, span in ordered:
        a = _attrs(span)
        op = str(a.get("gen_ai.operation.name") or "")
        tool = a.get("gen_ai.tool.name") or a.get("tool.name")
        name = str(span.get("name") or "")
        agent = str(a.get("gen_ai.agent.name") or a.get("gen_ai.agent.id") or a.get("agent.name") or "agent")
        ts = span.get("startTimeUnixNano") or span.get("start_time")
        ts = str(ts) if ts is not None else None
        status = span.get("status")
        status_error = False
        if isinstance(status, dict):
            status_error = status.get("code") in (2, "STATUS_CODE_ERROR", "ERROR", "Error")
        tin = _int_or_none(a.get("gen_ai.usage.input_tokens", a.get("gen_ai.usage.prompt_tokens")))
        tout = _int_or_none(a.get("gen_ai.usage.output_tokens", a.get("gen_ai.usage.completion_tokens")))
        is_tool = bool(tool) or op == "execute_tool" or name.startswith("execute_tool")
        if is_tool:
            tool_name = str(tool or name.replace("execute_tool", "").strip() or "tool")
            args = _maybe_json(a.get("gen_ai.tool.call.arguments", a.get("tool.arguments", a.get("input.value"))))
            result = a.get("gen_ai.tool.call.result", a.get("tool.result", a.get("output.value")))
            for ev in span.get("events") or []:
                if isinstance(ev, dict) and result is None:
                    ea = _attrs(ev)
                    if "content" in ea:
                        result = ea["content"]
            target = _handoff_target(tool_name, args)
            step = TraceStep(0, agent_id=agent, role="assistant", tool_name=tool_name, tool_args=args,
                             tool_result=_as_text(result) if result is not None else None, timestamp=ts,
                             source_index=i, kind="handoff" if target else "tool_call", handoff_to=target)
            step.is_error = status_error or infer_error(result)
        elif op in ("chat", "generate_content", "text_completion") or "gen_ai.request.model" in a or \
                "gen_ai.response.model" in a or name.startswith(("chat", "generate")):
            text = _as_text(a.get("gen_ai.completion", a.get("gen_ai.output.messages", a.get("output.value", ""))))
            step = TraceStep(0, agent_id=agent, role="assistant", text=text, timestamp=ts, source_index=i,
                             kind="message")
            step.is_error = status_error
        else:
            continue
        if tin is not None or tout is not None:
            step.tokens_in, step.tokens_out, step.tokens_estimated = tin or 0, tout or 0, False
        else:
            extra = len(json.dumps(step.tool_args, default=str)) if step.tool_args is not None else 0
            step.tokens_out = _estimate(len(step.text) + extra)
            step.tokens_in = _estimate(len(step.tool_result or ""))
        b.add(step)
    if spans and not parsed.steps:
        parsed.warn("spans", "no GenAI tool or chat spans recognized")


# ---------------------------------------------------------------------------
# entry points
# ---------------------------------------------------------------------------

def _extract_events(obj: Dict[str, Any]) -> List[Any]:
    for key in ("history", "events", "trajectory"):
        if isinstance(obj.get(key), list):
            return obj[key]
    return []


def parse_trace_obj(obj: Any, fmt: Optional[str] = None, source: Optional[str] = None) -> ParsedTrace:
    parsed = ParsedTrace(source=source)
    try:
        fmt = fmt or detect_format(obj)
        parsed.format = fmt
        if fmt == "chat_messages":
            if isinstance(obj, dict):
                for k in ("trajectory_id", "instance_id", "resolved", "repo"):
                    if k in obj:
                        parsed.metadata[k] = obj[k]
                msgs = obj.get("messages") or []
                _parse_chat_messages(msgs if isinstance(msgs, list) else [], parsed)
            elif isinstance(obj, list):
                _parse_chat_messages(list(obj), parsed)
        elif fmt == "claude_code_jsonl":
            _parse_claude_code(obj if isinstance(obj, list) else [obj], parsed)
        elif fmt == "openhands":
            _parse_openhands(obj if isinstance(obj, list) else _extract_events(obj), parsed)
        elif fmt == "sweagent":
            traj = obj.get("trajectory") if isinstance(obj, dict) else obj
            _parse_sweagent(traj if isinstance(traj, list) else [], parsed)
        elif fmt == "otel_genai":
            _parse_otel(obj, parsed)
        else:
            parsed.warn("root", "unrecognized trace format")
    except Exception as exc:  # never crash on malformed input
        parsed.warn("root", "parser error %s: %s" % (type(exc).__name__, exc))
    for idx, s in enumerate(parsed.steps):
        s.step_index = idx
    return parsed


def _parse_jsonl(text: str, warnings: List[ParseWarning]) -> List[Any]:
    records = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except (ValueError, RecursionError) as exc:
            warnings.append(ParseWarning("line %d" % n, "nested too deeply: JSON line skipped" if isinstance(exc, RecursionError) else "malformed JSON line skipped: %s" % exc))
    return records


def parse_trace_text(text: str, fmt: Optional[str] = None, source: Optional[str] = None) -> ParsedTrace:
    if text.startswith("\ufeff"):
        text = text[1:]
    stripped = text.strip()
    if not stripped:
        p = ParsedTrace(source=source)
        p.warn("root", "empty input")
        return p
    try:
        obj = json.loads(stripped)
    except (ValueError, RecursionError):
        obj = None
        whole_ok = False
    else:
        whole_ok = True
    if whole_ok:
        return parse_trace_obj(obj, fmt, source)
    warnings: List[ParseWarning] = []
    records = _parse_jsonl(text, warnings)
    if not records:
        p = ParsedTrace(source=source)
        p.warnings.extend(warnings)
        p.warn("root", "input is neither JSON nor JSONL")
        return p
    if fmt is None:
        fmt = detect_format(records)
        if fmt == "unknown" and all(isinstance(r, dict) and "role" in r for r in records):
            fmt = "chat_messages"
    p = parse_trace_obj(records, fmt, source)
    p.warnings = warnings + p.warnings
    return p


def parse_trace_file(path: str, fmt: Optional[str] = None) -> ParsedTrace:
    # Pass 1: is the whole file one JSON document? (same rule as parse_trace_text)
    try:
        status, obj = _whole_json_probe(path)
        whole_ok = status == "whole"
    except OSError as exc:
        p = ParsedTrace(source=path)
        p.warn("file", "cannot read file: %s" % exc)
        return p
    if whole_ok:
        return parse_trace_obj(obj, fmt, source=path)
    # Pass 2: JSONL (or garbage / empty). Empty and whitespace-only input keep the old message.
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            head = fh.read(4096)
            if not head.strip("\ufeff").strip() and not fh.read(1):
                rest_blank = True
                while rest_blank:
                    more = fh.read(1 << 16)
                    if not more:
                        break
                    rest_blank = not more.strip()
                if rest_blank:
                    p = ParsedTrace(source=path)
                    p.warn("root", "empty input")
                    return p
        return _parse_trace_file_streaming(path, fmt)
    except OSError as exc:
        p = ParsedTrace(source=path)
        p.warn("file", "cannot read file: %s" % exc)
        return p


_LINE_BREAKS = "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"


def _iter_lines(fh: Any, chunk_size: int = 1 << 16) -> Iterable[str]:
    """Yield lines like str.splitlines() without holding the whole file in memory."""
    buf = ""
    pending_cr = False
    while True:
        chunk = fh.read(chunk_size)
        if not chunk:
            break
        if pending_cr:
            if chunk.startswith("\n"):
                chunk = chunk[1:]
            pending_cr = False
        if chunk.endswith("\r"):
            pending_cr = True
            chunk = chunk[:-1]
        buf += chunk
        start = 0
        i = 0
        n = len(buf)
        while i < n:
            c = buf[i]
            if c in _LINE_BREAKS:
                yield buf[start:i]
                if c == "\r" and i + 1 < n and buf[i + 1] == "\n":
                    i += 1
                start = i + 1
            i += 1
        buf = buf[start:]
    if buf:
        yield buf


def _parse_trace_file_streaming(path: str, fmt: Optional[str]) -> ParsedTrace:
    """JSONL path: parse one line at a time. Caller has checked the file is not one JSON document."""
    warnings: List[ParseWarning] = []
    records: List[Any] = []
    first = True
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for n, line in enumerate(_iter_lines(fh), 1):
            if first:
                first = False
                if line.startswith("\ufeff"):
                    line = line[1:]
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except (ValueError, RecursionError) as exc:
                warnings.append(ParseWarning("line %d" % n, "nested too deeply: JSON line skipped" if isinstance(exc, RecursionError) else "malformed JSON line skipped: %s" % exc))
    if not records:
        p = ParsedTrace(source=path)
        p.warnings.extend(warnings)
        p.warn("root", "input is neither JSON nor JSONL")
        return p
    if fmt is None:
        fmt = detect_format(records)
        if fmt == "unknown" and all(isinstance(r, dict) and "role" in r for r in records):
            fmt = "chat_messages"
    p = parse_trace_obj(records, fmt, path)
    p.warnings = warnings + p.warnings
    return p


def _whole_json_probe(path: str):
    """Decide whether the file is one JSON document without reading a JSONL file fully.
    Returns (status, obj): status 'whole', 'other' (JSONL/invalid) or 'blank'."""
    dec = json.JSONDecoder()
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        buf = fh.read(1 << 16)
        if buf.startswith("\ufeff"):
            buf = buf[1:]
        start = len(buf) - len(buf.lstrip())
        eof = False
        while True:
            if start >= len(buf) and not eof:
                chunk = fh.read(1 << 16)
                if chunk:
                    buf += chunk
                    continue
                eof = True
            if start >= len(buf):
                return "blank", None
            try:
                obj, end = dec.raw_decode(buf, start)
            except (ValueError, RecursionError):
                if eof:
                    return "other", None
                chunk = fh.read(1 << 16)
                if not chunk:
                    eof = True
                buf += chunk
                continue
            # first value decoded; it is a whole document only if the rest is whitespace
            while True:
                if buf[end:].strip():
                    return "other", None
                chunk = fh.read(1 << 16)
                if not chunk:
                    return "whole", obj
                buf = buf[end:]
                end = 0
                buf += chunk
