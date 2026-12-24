"""Fold `aoe acp history --json` frames into turns, and cut them to a size another model can read."""

import json
from dataclasses import dataclass, field

MESSAGE_CHARS = 12_000  # only when the conversation doesn't fit whole
SUMMARY_CHARS = 30_000
OUTPUT_CHARS = 2_500
ARGS_CHARS = 1_500


@dataclass
class Turn:
    prompt: str = ""
    items: list = field(default_factory=list)  # ["agent" or "user", text, id] or ["tool", dict]


@dataclass
class Session:
    turns: list = field(default_factory=list)
    summary: str = ""
    native_id: str = ""  # the agent's own conversation id
    native_whole: bool = True  # False once the agent's own conversation is missing something shown here
    model: str = ""
    agent: str = ""  # set once the session has been switched to another agent
    clears: int = 0
    compacted: bool = False


def clip(text, limit):
    """Keep both ends: a command's start says what ran and its end says how it went."""
    if len(text) <= limit:
        return text
    keep = max(limit - 45, 0)  # room for the note
    head = keep * 2 // 3
    return f"{text[:head]}\n[... {len(text) - keep} characters cut ...]\n{text[len(text) - (keep - head):]}"


def user_text(body):
    text = body.get("text") or body.get("assembledMarkdown") or ""
    files = [a.get("name") or a.get("mime_type") or "file" for a in body.get("attachments") or []]
    return "\n".join([text, *(f"[attached, not shown here: {name}]" for name in files)]).strip()


def fold(lines):
    s = Session()
    tools = {}
    for line in lines:
        if not line.strip():
            continue
        event = json.loads(line).get("event")
        if event == "SessionCleared":
            # The agent no longer knows what came before, so neither should the answer.
            s = Session(model=s.model, agent=s.agent, clears=s.clears + 1)
            tools = {}
            continue
        if event == "ConversationCompacted":
            s.compacted = True
        if not isinstance(event, dict):
            continue
        kind, body = next(iter(event.items()))
        if kind in ("UserPromptSent", "UserDiffCommentsPrompt"):
            if not body.get("synthesized"):
                s.turns.append(Turn(prompt=user_text(body)))
            continue
        if kind == "AgentSwitched":
            s.agent = "claude" if body.get("to") == "claude-code" else body.get("to") or ""
            s.native_whole = False
            continue
        if kind == "SessionContextReset":
            s.native_whole = not s.turns
            continue
        if kind == "Stopped":
            for tool in tools.values():
                if tool["state"] == "running":
                    tool["state"] = "stopped"
            continue
        if kind == "AcpSessionAssigned":
            if (new := body.get("acp_session_id") or s.native_id) != s.native_id:
                s.native_id, s.model = new, ""  # a new conversation says which model it uses next
            continue
        if kind == "ConfigOptionsUpdated":
            options = body.get("options") or body.get("config_options") or []
            s.model = next((o.get("current_value") or "" for o in options if "model" in (o.get("category"), o.get("id"))), "")
            continue
        if kind == "ConversationCompactionSummary":
            s.summary = body.get("text") or ""
            continue
        if kind not in ("AgentMessageChunk", "ElicitationResolved", "ToolCallStarted", "ToolCallUpdated", "ToolCallContent",
                        "ToolCallCompleted"):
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
        elif kind == "ElicitationResolved":
            if answers := body.get("answers"):
                items.append(["user", "\n".join(f"{a['question']}: {a['answer']}" for a in answers), None])
        elif kind == "ToolCallStarted":
            call = body["tool_call"]
            tool = {"title": call.get("name") or "Tool", "args": call.get("args_preview") or "", "state": "running",
                    "diffs": call.get("diffs")}
            tools[call["id"]] = tool
            items.append(["tool", tool])
        elif (tool := tools.get(body.get("tool_call_id"))) is not None:
            if kind == "ToolCallUpdated":
                tool["title"] = body.get("title") or tool["title"]
                tool["args"] = body.get("args_preview") or tool["args"]
                tool["diffs"] = body.get("diffs") or tool.get("diffs")
            elif kind == "ToolCallContent":
                tool["output"] = body.get("content") or ""
            else:
                tool["state"] = "failed" if body.get("is_error") else "done"
                tool["output"] = body.get("content") or tool.get("output") or ""
    return s


def is_long(tool):
    return max(len(tool["title"]), len(tool["args"])) > ARGS_CHARS or len(tool.get("output") or "") > OUTPUT_CHARS or (
        len(json.dumps(tool.get("diffs"), ensure_ascii=False)) > OUTPUT_CHARS)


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


def size(texts):
    return sum(len(text) + 2 for text in texts)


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
        parts.append((False, f"## Turn {number} of {len(turns)}\n\n[user] {turn.prompt}"))
        for item in turn.items:
            parts.append((True, render_tool(item[1])) if item[0] == "tool" else (False, f"[{item[0]}] {item[1]}"))
    said = [text for is_tool, text in parts if not is_tool]
    tools = [text for is_tool, text in parts if is_tool]
    notes = ", long tool output shortened" if any(is_long(i[1]) for t in turns for i in t.items if i[0] == "tool") else ""
    if size(said) + size(tools) <= limit:
        return "\n\n".join(text for _, text in parts), (f"all {len(turns)} turns" if len(turns) > 1 else "the only turn") + notes

    room = limit - 300  # for the notes below
    whole = said
    if size(said) > room:
        said = [clip(text, MESSAGE_CHARS) for text in said]
    if size(said) > room:
        # Still too long: the first prompt stays, then the newest messages.
        first = clip(said[0], room // 2)
        left = room - len(first) - 2
        talk = newest(said[1:], left)
        kept = said[len(said) - talk:]
        left -= size(kept)
        if left > 1_000 and talk < len(said) - 1:
            kept.insert(0, clip(said[len(said) - talk - 1], left - 2))
        said = [first, *kept]
    talk = len(said) - 1
    if said != [whole[0], *whole[len(whole) - talk:]]:
        notes = ", long messages shortened" + notes
    first, said = said[0], said[1:]
    room -= len(first) + 2 + size(said)
    summary = ""
    if session.summary:
        text = clip(session.summary, min(SUMMARY_CHARS, max(room // 2, 1_000)))
        text = f"## Summary the agent wrote when its context was compacted\n\n{text}"
        if len(text) + 2 <= room:
            summary = text
            room -= len(text) + 2
    calls = newest(tools, room)

    out, saw = [first], []
    others = sum(not is_tool for is_tool, _ in parts) - 1
    if talk < others:
        out.append(f"[... the next {others - talk} messages are left out ...]")
        saw.append(f"the first prompt + the last {talk} of {others} other messages")
    else:
        saw.append("the whole conversation")
    if summary:
        out.append(summary)
        saw.append("the compaction summary")
    if calls < len(tools):
        out.append(f"[... the first {len(tools) - calls} of {len(tools)} tool calls are left out below ...]")
        saw.append(f"the last {calls} of {len(tools)} tool calls")
    skip = {False: others - talk, True: len(tools) - calls}
    said, tools = iter(said), iter(tools[len(tools) - calls:])
    for is_tool, _ in parts[1:]:
        if skip[is_tool]:
            skip[is_tool] -= 1
        else:
            out.append(next(tools if is_tool else said))
    return "\n\n".join(out), " + ".join(saw) + notes
