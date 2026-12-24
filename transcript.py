"""Fold `aoe acp history --json` frames into turns, and cut them to a size another model can read."""

import json
from dataclasses import dataclass, field

FIRST_PROMPT_CHARS = 12_000
SUMMARY_CHARS = 30_000
OUTPUT_CHARS = 2_500
ARGS_CHARS = 1_500
PARTIAL_TURN_CHARS = 5_000
SHORTENED = ", long tool output shortened"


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


def render_items(turn):
    return [f"[agent] {item[1]}" if item[0] == "agent" else render_tool(item[1]) for item in turn.items]


def cut_turn(head, items, room):
    """The prompt and as many of the latest steps as fit."""
    head = clip(head, max(room // 3, 1_000))
    room, tail = room - len(head) - 100, []
    for item in reversed(items):
        if len(item) + 2 > room:
            break
        tail.append(item)
        room -= len(item) + 2
    return "\n\n".join([head, f"[... {len(items) - len(tail)} earlier steps of this turn left out ...]", *reversed(tail)])


def handoff(session, limit):
    """Return (text, what_it_saw): the first prompt, the latest compaction summary, then the newest work that fits."""
    turns = session.turns
    if not turns:
        return "", "an empty session"
    first = f"## The user's first prompt\n\n{clip(turns[0].prompt, FIRST_PROMPT_CHARS)}"
    summary = f"## Summary the agent wrote when its context was compacted\n\n{clip(session.summary, SUMMARY_CHARS)}"
    budget = limit - len(first) - (len(summary) if session.summary else 0)

    kept, partial = [], False
    for index in range(len(turns) - 1, -1, -1):
        head = f"## Turn {index + 1} of {len(turns)}\n\n[user] {turns[index].prompt}"
        items = render_items(turns[index])
        size = len(head) + sum(len(i) + 2 for i in items)
        if size > budget:
            # One turn can be most of a session, so a turn that doesn't fit gives its latest steps.
            if budget > PARTIAL_TURN_CHARS or not kept:
                kept.append(cut_turn(head, items, budget))
                partial = True
            break
        kept.append("\n\n".join([head, *items]))
        budget -= size
    kept.reverse()

    left_out = len(turns) - len(kept)
    if not left_out and not partial:
        return "\n\n".join(kept), (f"all {len(turns)} turns" if len(turns) > 1 else "the only turn") + SHORTENED
    parts, saw = [], []
    if left_out:
        parts.append(first)
        saw.append("first prompt")
    if session.summary:
        parts.append(summary)
        saw.append("compaction summary")
    if left_out:
        parts.append(f"[... {left_out} earlier turn{'s' if left_out > 1 else ''} left out ...]")
    whole = len(kept) - partial
    if whole:
        saw.append(f"last {whole} of {len(turns)} turns")
    if partial:
        saw.append(f"the end of turn {left_out + 1}")
    return "\n\n".join(parts + kept), " + ".join(saw) + SHORTENED
