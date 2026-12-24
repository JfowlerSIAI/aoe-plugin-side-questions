"""Fold `aoe acp history --json` frames into turns, and cut them to a size another model can read."""

import json
from dataclasses import dataclass, field

MESSAGE_CHARS = 12_000
SUMMARY_CHARS = 30_000
OUTPUT_CHARS = 2_500
ARGS_CHARS = 1_500
SHORTENED = ", long output shortened"


@dataclass
class Turn:
    prompt: str = ""
    items: list = field(default_factory=list)  # ["agent", text] or ["tool", dict]


@dataclass
class Session:
    turns: list = field(default_factory=list)
    summary: str = ""
    native_id: str = ""  # the agent's own conversation id
    model: str = ""


def clip(text, limit):
    """Keep both ends: a command's start says what ran and its end says how it went."""
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    return f"{text[:head]}\n[... {len(text) - limit} characters cut ...]\n{text[len(text) - (limit - head):]}"


def fold(lines):
    s = Session()
    tools = {}
    for line in lines:
        if not line.strip():
            continue
        event = json.loads(line).get("event")
        if event == "SessionCleared":
            # The agent no longer knows what came before, so neither should the answer.
            s.turns, s.summary, tools = [], "", {}
            continue
        if not isinstance(event, dict):
            continue
        kind, body = next(iter(event.items()))
        if kind in ("UserPromptSent", "UserDiffCommentsPrompt"):
            if not body.get("synthesized"):
                s.turns.append(Turn(prompt=body.get("text") or body.get("assembled_markdown") or ""))
            continue
        if kind == "AcpSessionAssigned":
            s.native_id = body.get("acp_session_id") or s.native_id
            continue
        if kind == "ConfigOptionsUpdated":
            for option in body.get("options") or body.get("config_options") or []:
                if option.get("id") == "model":
                    s.model = option.get("current_value") or ""
            continue
        if kind == "ConversationCompactionSummary":
            s.summary = body.get("text") or ""
            continue
        if kind not in ("AgentMessageChunk", "ToolCallStarted", "ToolCallUpdated", "ToolCallCompleted"):
            continue
        if not s.turns:
            s.turns.append(Turn())
        items = s.turns[-1].items
        if kind == "AgentMessageChunk":
            message = body.get("message_id")
            if items and items[-1][0] == "agent" and items[-1][2] == message:
                items[-1][1] += body.get("text") or ""
            else:
                items.append(["agent", body.get("text") or "", message])
        elif kind == "ToolCallStarted":
            call = body["tool_call"]
            tool = {"title": call.get("name") or "Tool", "args": call.get("args_preview") or "", "state": "running"}
            tools[call["id"]] = tool
            items.append(["tool", tool])
        elif (tool := tools.get(body.get("tool_call_id"))) is not None:
            if kind == "ToolCallUpdated":
                tool["title"] = body.get("title") or tool["title"]
                tool["args"] = body.get("args_preview") or tool["args"]
                tool["diffs"] = body.get("diffs") or tool.get("diffs")
            else:
                tool["state"] = "failed" if body.get("is_error") else "done"
                tool["output"] = body.get("content") or ""
    return s


def render_tool(tool):
    title, args = tool["title"], tool["args"]
    out = f"[tool, {tool['state']}] {clip(title, ARGS_CHARS)}"
    if args and args != "{}" and title not in args:
        out += f"\n{clip(args, ARGS_CHARS)}"
    if tool.get("diffs"):
        out += f"\n{clip(json.dumps(tool['diffs'], ensure_ascii=False), OUTPUT_CHARS)}"
    if tool.get("output"):
        out += f"\n{clip(tool['output'], OUTPUT_CHARS)}"
    return out


def newest(texts, room):
    """How many of the last texts fit in the room."""
    count = 0
    for text in reversed(texts):
        room -= len(text) + 2
        if room < 0:
            break
        count += 1
    return count


def handoff(session, limit):
    """Return (text, what_it_saw): everything the user and the agent said, then the newest tool calls that fit.

    Tool calls are most of a transcript and age fastest: the model can open a file again, but not an old message.
    """
    turns = session.turns
    if not turns:
        return "", "an empty session"
    parts = []  # (is_tool, text), in order
    for number, turn in enumerate(turns, 1):
        parts.append((False, f"## Turn {number} of {len(turns)}\n\n[user] {clip(turn.prompt, MESSAGE_CHARS)}"))
        for item in turn.items:
            is_tool = item[0] == "tool"
            parts.append((is_tool, render_tool(item[1]) if is_tool else f"[agent] {clip(item[1], MESSAGE_CHARS)}"))
    said = [text for is_tool, text in parts if not is_tool]
    tools = [text for is_tool, text in parts if is_tool]
    if sum(len(text) + 2 for _, text in parts) <= limit:
        return "\n\n".join(text for _, text in parts), (f"all {len(turns)} turns" if len(turns) > 1 else "the only turn") + SHORTENED

    summary = f"## Summary the agent wrote when its context was compacted\n\n{clip(session.summary, SUMMARY_CHARS)}"
    room = limit - len(said[0]) - 300 - (len(summary) if session.summary else 0)  # 300 for the notes below
    # The first prompt is always kept. If the talk alone is too long, a fifth of the room still goes to tool calls.
    talk = newest(said[1:], room if sum(len(text) + 2 for text in said[1:]) <= room * 4 // 5 else room * 4 // 5)
    room -= sum(len(text) + 2 for text in said[len(said) - talk:])
    calls = newest(tools, room)

    skip = {False: len(said) - 1 - talk, True: len(tools) - calls}
    out, saw = [parts[0][1]], []
    if skip[False]:
        out.append(f"[... the next {skip[False]} messages are left out ...]")
        saw.append(f"the first prompt + the last {talk} of {len(said) - 1} other messages")
    else:
        saw.append("the whole conversation")
    if session.summary:
        out.append(summary)
        saw.append("the compaction summary")
    if skip[True]:
        out.append(f"[... the first {skip[True]} of {len(tools)} tool calls are left out below ...]")
        saw.append(f"the last {calls} of {len(tools)} tool calls")
    for is_tool, text in parts[1:]:
        if skip[is_tool]:
            skip[is_tool] -= 1
        else:
            out.append(text)
    return "\n\n".join(out), " + ".join(saw) + SHORTENED
