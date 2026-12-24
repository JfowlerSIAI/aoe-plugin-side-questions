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
    id: str = ""
    seq: int = 0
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
    summaries: dict = field(default_factory=dict)  # by compaction
    work: list = field(default_factory=list)  # everything AoE recorded about tools and background agents, as it was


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


def option_text(name, *details):
    return "\n".join([f"- {name}", *(f"  {detail}" for detail in details if detail)])


def question_text(asked):
    lines = list(dict.fromkeys(filter(None, [asked.get("message"), asked.get("title"), asked.get("description")])))
    if asked.get("url"):
        lines.append("[with a link to open, not shown here because it can hold a sign-in code]")
    for question in asked.get("questions") or []:
        title = question.get("title") or question.get("field_key") or ""
        lines += [text for text in (title, question.get("description")) if text and [text] != lines[-1:]]  # often the message again
        skip = "" if question.get("required", True) else ", or skip it"
        if question.get("kind") == "multi_select":
            least, most = question.get("min_items") or (0 if skip else 1), question.get("max_items")
            lines.append("(pick any" + (f", at least {least}" if least else "") + (f", at most {most}" if most else "") + skip + ")")
        elif question.get("options") or skip:
            lines.append(f"({'pick one' if question.get('options') else 'answer'}{skip})")
        lines += [option_text(option.get("label") or option.get("value"), option.get("description"), option.get("preview")) for option in question.get("options") or []]
    return "\n".join(["[asks the user]", *lines])


def fold(lines):
    s = Session()
    tools, streamed, agents, pending, plan_id = {}, {}, {}, {}, None
    for line in lines:
        if not line.strip():
            continue
        line = json.loads(line)
        event, seq = line.get("event"), line.get("seq") or 0
        if event == "SessionCleared":
            # The agent no longer knows what came before, so neither should the answer.
            s = Session(model=s.model, agent=s.agent, clears=s.clears + 1)
            tools, streamed, agents, pending, plan_id = {}, {}, {}, {}, None
            continue
        if event == "ConversationCompacted":
            s.compacted = True
        if not isinstance(event, dict):
            continue
        kind, body = next(iter(event.items()))
        if kind.startswith(("Tool", "Background", "Subagent", "Workflow", "Diff", "Approval")):
            s.work.append(body)
        if kind in ("UserPromptSent", "UserDiffCommentsPrompt"):
            if not body.get("synthesized"):
                id = body.get("prompt_id")
                # AoE sends a message again under the same id when the first try didn't reach the agent.
                s.turns = [t for t in s.turns if not id or t.id != id or t.items]
                s.turns.append(Turn(user_text(body), id or f"user-seq-{seq}", seq))
            continue
        if kind == "PromptHandoffFailed":
            failure = body.get("failure") or {}
            for turn in s.turns:
                if turn.id == body.get("row_id") and turn.seq == failure.get("attempt", turn.seq):
                    turn.prompt += "\n[AoE couldn't deliver this message, so the agent never saw it.]" if failure.get("outcome") == "refused" \
                        else "\n[AoE couldn't confirm that the agent got this message.]"
            continue
        if kind == "AgentSwitched":
            for turn in s.turns:
                turn.items = [item for item in turn.items if item[0] != "plan"]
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
                s.native_whole = s.native_whole and not (s.native_id and s.turns)
                s.native_id, s.model = new, ""  # a new conversation says which model it uses next
            continue
        if kind == "ConfigOptionsUpdated":
            options = body.get("options") or body.get("config_options") or []
            s.model = next((o.get("current_value") or "" for o in options if "model" in (o.get("category"), o.get("id"))), "")
            continue
        if kind == "ConversationCompactionSummary":
            s.summaries[body.get("compaction_id")] = body.get("text")  # the same one can come again, corrected or emptied
            s.summary = next(filter(None, reversed(s.summaries.values())), "")
            continue
        if kind == "PlanRemoved" and body.get("plan_id") != plan_id:
            continue
        if kind in ("PlanUpdated", "TodoListUpdated", "PlanRemoved"):  # only the newest is worth keeping
            plan_id = (body.get("plan") or {}).get("plan_id")
            steps = [f"- [{step['status']}] {step['title']}" for step in (body.get("plan") or {}).get("steps") or []]
            steps += [f"- [{'Done' if todo.get('completed') else 'Pending'}] {todo['text']}" for todo in body.get("todos") or []]
            for turn in s.turns:
                turn.items = [item for item in turn.items if item[0] != "plan"]
            if steps and s.turns:
                s.turns[-1].items.append(["plan", "\n".join(steps), None])
                s.work.append({"plan": steps})
            continue
        if kind == "BackgroundAgentLaunched":
            agents[body.get("agent_id")] = {"title": f"Background agent: {body.get('description') or body.get('agent_id')}", "args": ""}
            continue
        if kind not in ("ElicitationRequested", "ApprovalRequested", "ApprovalResolved", "BackgroundAgentCompleted", "PromptRuntimeError", "AgentStartupError", "PromptRejected", "AgentMessageChunk", "ElicitationResolved", "ToolCallStarted", "ToolCallUpdated", "ToolCallContent",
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
        elif kind in ("PromptRuntimeError", "AgentStartupError", "PromptRejected"):
            items.append(["error", body.get("message") or body.get("reason") or "", None])
        elif kind == "ElicitationRequested":
            asked = body.get("elicitation") or {}
            items.append(["agent", question_text(asked), asked.get("nonce")])
            s.work.append({"question": items[-1][1]})
            pending[asked.get("nonce")] = items[-1], {"Accepted": "[the user accepted]"}, "[not answered]"
        elif kind == "ApprovalRequested":  # an ordinary one is only a tool call that hasn't run yet
            asked = body.get("approval") or {}
            call, plan = asked.get("tool_call") or {}, asked.get("plan")
            if asked.get("choice"):
                lines = ["[asks the user to pick one]", plan or call.get("args_preview") or call.get("name") or ""]  # an agent can put the question in the arguments
                lines += [option_text(option.get("name"), option.get("preview")) for option in asked.get("options") or []]
                ends = {"Cancelled": "[not answered]"}, "[the user picked one; AoE doesn't record which]"
            elif plan:
                lines = ["[asks the user to approve this plan]", plan]
                ends = {"Cancelled": "[not answered]", "Deny": "[the user said no]"}, "[the user said yes]"
            else:
                continue
            items.append(["agent", "\n".join(lines), asked.get("nonce")])
            pending[asked.get("nonce")] = items[-1], *ends
        elif kind == "BackgroundAgentCompleted":
            agent = agents.setdefault(body.get("agent_id"), {"title": "Background agent", "args": ""})
            if "state" not in agent:  # it can be reported twice
                items.append(["tool", agent])
            agent.update(state={"completed": "done"}.get(body.get("status"), body.get("status") or "done"),
                         output=body.get("result") or body.get("warning") or agent.get("output") or "")
        elif kind in ("ElicitationResolved", "ApprovalResolved"):
            item, ends, otherwise = pending.pop(body.get("nonce"), (None, {}, ""))
            if answers := body.get("answers"):
                items.append(["user", "\n".join(f"{a['question']}: {a['answer']}" for a in answers), None])
            elif item:
                item[1] += "\n" + ends.get(body.get("outcome") or body.get("decision"), otherwise)
        elif kind == "ToolCallStarted":
            call = body["tool_call"]
            tool = {"title": call.get("name") or "Tool", "args": call.get("args_preview") or "", "state": "running",
                    "diffs": call.get("diffs"), "prompt": call.get("prompt")}
            again = tools.get(call["id"])
            if again and again["state"] == "running":  # AoE can announce a call a second time, after approval
                again.update({k: v for k, v in tool.items() if v})
            else:
                tools[call["id"]] = tool
                streamed.pop(call["id"], None)
                items.append(["tool", tool])
        else:
            id = body.get("tool_call_id")
            tool = tools.get(id)
            if tool is None or kind == "ToolCallCompleted" and tool["state"] in ("done", "failed"):
                # AoE shows these too: a result whose start it never got, and a second result.
                tool = tools[id] = {"title": "Tool", "args": "", **(tool or {}), "state": "running", "output": ""}
                items.append(["tool", tool])
            if kind == "ToolCallUpdated":
                tool["title"] = body.get("title") or tool["title"]
                tool["args"] = body.get("args_preview") or tool["args"]
                tool["diffs"] = body.get("diffs") or tool.get("diffs")
                tool["prompt"] = body.get("prompt") or tool.get("prompt")
            elif kind == "ToolCallContent":
                streamed[id] = body.get("content") or ""
                if tool["state"] == "running":
                    tool["output"] = streamed[id]
            else:
                tool["state"] = "failed" if body.get("is_error") else "done"
                late = streamed.pop(id, "")
                tool["output"] = body.get("content") or late
    return s


def render_tool(tool, whole=False):
    cut = (lambda text, limit: text) if whole else clip
    title, args = tool["title"], tool.get("prompt") or tool["args"]  # AoE shortens the arguments but keeps a subagent's task whole
    out = f"[tool, {tool['state']}] {cut(title, ARGS_CHARS)}"
    try:
        repeated = list(json.loads(args).values()) == [title]
    except (ValueError, AttributeError):
        repeated = args == title
    if args and args != "{}" and not repeated:
        out += f"\n{cut(args, ARGS_CHARS)}"
    if tool.get("diffs"):
        out += f"\n{cut(json.dumps(tool['diffs'], ensure_ascii=False), OUTPUT_CHARS)}"
    if tool.get("output"):
        out += f"\n{cut(tool['output'], OUTPUT_CHARS)}"
    return out


def size(texts):
    return sum(len(text) + 2 for text in texts)


def widest(texts, room):
    """The longest a message can be if they are all to fit in the room."""
    low, high = 0, max(map(len, texts))
    while low < high:
        middle = (low + high + 1) // 2
        low, high = (middle, high) if sum(min(len(text), middle) + 2 for text in texts) <= room else (low, middle - 1)
    return low


def newest(texts, room):
    """How many of the last texts fit in the room."""
    count = 0
    for text in reversed(texts):
        room -= len(text) + 2
        if room < 0:
            break
        count += 1
    return count


SKIPPED_MESSAGES = "[... the next {} messages are left out ...]"
SKIPPED_CALLS = "[... the first {} of {} tool calls are left out below ...]"


def handoff(session, limit):
    """Return (text, what_it_saw): everything the user and the agent said, then the newest tool calls that fit.

    Tool calls are most of a transcript and age fastest: the model can open a file again, but not an old message.
    """
    turns = session.turns
    title = "## Summary the agent wrote when its context was compacted\n\n"
    if not turns:
        return (title + clip(session.summary, limit - 100), "only the compaction summary") if session.summary else ("", "an empty session")
    parts = []  # (is_tool, text), in order
    for number, turn in enumerate(turns, 1):
        parts.append((False, f"## Turn {number} of {len(turns)}\n\n[user] {turn.prompt}"))
        for item in turn.items:
            parts.append((True, render_tool(item[1], whole=True)) if item[0] == "tool" else (False, f"[{item[0]}] {item[1]}"))
    everything = f"all {len(turns)} turns" if len(turns) > 1 else "the only turn"
    extra = []
    if session.summary:  # it can cover things from before AoE's own record starts
        everything += " + the compaction summary"
        extra = [(False, title + session.summary)]
    whole = lambda parts: "\n\n".join(text for _, text in [parts[0], *extra, *parts[1:]])
    if len(whole(parts)) <= limit:
        return whole(parts), everything
    short = iter([render_tool(item[1]) for turn in turns for item in turn.items if item[0] == "tool"])
    cut = [(is_tool, next(short) if is_tool else text) for is_tool, text in parts]
    notes = ", long tool output shortened" if cut != parts else ""
    parts = cut
    if len(whole(parts)) <= limit:
        return whole(parts), everything + notes
    said = [text for is_tool, text in parts if not is_tool]
    tools = [text for is_tool, text in parts if is_tool]

    # Sizes count two characters after every part, and the last part has none. The two notes below need room too.
    room = limit + 2 - (size([SKIPPED_CALLS.format(len(tools), len(tools))]) if tools else 0)
    if size(said) > room:
        room -= size([SKIPPED_MESSAGES.format(len(said))])
    # When messages have to go, the summary is what is left of them, so it gets its room first.
    kept_back = min(len(title) + len(session.summary) + 2, SUMMARY_CHARS, room // 4) if session.summary and size(said) > room else 0
    room -= kept_back
    uncut = said
    if size(said) > room:
        longest = max(widest(said, room), MESSAGE_CHARS)
        said = [clip(text, longest) for text in said]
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
    if said != [uncut[0], *uncut[len(uncut) - talk:]]:
        notes = ", long messages shortened" + notes
    first, said = said[0], said[1:]
    room += kept_back - len(first) - 2 - size(said)
    summary = ""
    if session.summary:
        left = room - len(title) - 2
        text = title + clip(session.summary, min(SUMMARY_CHARS, max(room // 2, kept_back - len(title) - 2, min(left, 1_000))))
        if left >= min(len(session.summary), 200):
            summary = text
            room -= len(text) + 2
    calls = newest(tools, room)

    out, saw = [first], []
    others = sum(not is_tool for is_tool, _ in parts) - 1
    if talk < others:
        out.append(SKIPPED_MESSAGES.format(others - talk))
        saw.append(f"the first prompt + the last {talk} of {others} other messages")
    else:
        saw.append("the whole conversation")
    if summary:
        out.append(summary)
        saw.append("the compaction summary" if session.summary in summary else "a shortened compaction summary")
    elif session.summary:
        notes += ", no room for the compaction summary"
    if calls < len(tools):
        out.append(SKIPPED_CALLS.format(len(tools) - calls, len(tools)))
        saw.append(f"the last {calls} of {len(tools)} tool calls")
    skip = {False: others - talk, True: len(tools) - calls}
    said, tools = iter(said), iter(tools[len(tools) - calls:])
    for is_tool, _ in parts[1:]:
        if skip[is_tool]:
            skip[is_tool] -= 1
        else:
            out.append(next(tools if is_tool else said))
    return "\n\n".join(out), " + ".join(saw) + notes
