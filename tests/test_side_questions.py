import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import ask
import transcript
import worker


def frame(kind, **body):
    return json.dumps({"seq": 1, "event": {kind: body}})


def prompt(text):
    return frame("UserPromptSent", text=text)


def tool(id, output):
    return [frame("ToolCallStarted", tool_call={"id": id, "name": "Terminal", "args_preview": "{}"}),
            frame("ToolCallUpdated", tool_call_id=id, title=f"run {id}", args_preview="{}"),
            frame("ToolCallCompleted", tool_call_id=id, is_error=False, content=output)]


class Transcript(unittest.TestCase):
    def test_a_short_session_goes_over_whole_with_tool_results_and_the_turn_in_progress(self):
        s = transcript.fold([prompt("goal"), frame("AgentMessageChunk", text="on ", message_id="a"),
                             frame("AgentMessageChunk", text="it", message_id="a"), *tool("t1", "42 passed"),
                             frame("ToolCallStarted", tool_call={"id": "t2", "name": "Edit", "args_preview": "{}"})])
        text, saw = transcript.handoff(s, 100_000)
        for part in ("goal", "[agent] on it", "42 passed", "[tool, running] Edit"):
            self.assertIn(part, text)
        self.assertEqual(saw, "the only turn")

    def test_a_long_session_keeps_everything_said_and_the_newest_tool_calls(self):
        calls = [line for i in range(100) for line in tool(f"step{i}", "x" * 500)]
        s = transcript.fold([prompt("THE GOAL"), frame("AgentMessageChunk", text="EARLY REPLY", message_id="a"), prompt("middle"),
                             *calls, prompt("/compact"), frame("ConversationCompactionSummary", text="THE SUMMARY")])
        text, saw = transcript.handoff(s, 20_000)
        self.assertLessEqual(len(text), 20_000)
        self.assertGreater(len(text), 19_000)
        order = [text.index(part) for part in ("THE GOAL", "THE SUMMARY", "EARLY REPLY", "middle", "run step99\n", "/compact")]
        self.assertEqual(order, sorted(order))
        self.assertNotIn("run step0\n", text)
        kept = text.count("[tool, done]")
        self.assertEqual(saw, f"the whole conversation + the compaction summary + the last {kept} of 100 tool calls")

    def test_a_conversation_too_long_by_itself_keeps_its_first_prompt_and_its_end(self):
        s = transcript.fold([prompt("THE GOAL"), *(prompt(f"message {i} " + "y" * 900) for i in range(50)), *tool("last", "42 passed")])
        text, saw = transcript.handoff(s, 20_000)
        self.assertLessEqual(len(text), 20_000)
        for part in ("THE GOAL", "message 49 "):
            self.assertIn(part, text)
        self.assertNotIn("message 0 ", text)
        self.assertRegex(saw, r"^the first prompt \+ the last \d\d of 50 other messages$")

    def test_a_long_message_is_only_cut_when_the_conversation_does_not_fit(self):
        text = "x" * 8_000 + "MUST KEEP" + "y" * 4_000
        s = transcript.fold([prompt(text), *(line for i in range(60) for line in tool(f"t{i}", "z" * 2_000))])
        kept, saw = transcript.handoff(s, 100_000)
        self.assertIn(text, kept)
        self.assertNotIn("messages shortened", saw)
        kept, saw = transcript.handoff(transcript.fold([prompt("x" * 90_000)]), 20_000)
        self.assertIn("long messages shortened", saw)

    def test_no_more_of_a_long_conversation_goes_than_has_to(self):
        first = "x" * 5_000 + "MUST_KEEP" + "y" * 3_991
        s = transcript.fold([prompt(first), frame("AgentMessageChunk", text="z" * 11_500, message_id="a")])
        text, saw = transcript.handoff(s, 20_000)
        self.assertIn(first, text)
        self.assertGreater(len(text), 19_000)
        self.assertEqual(saw, "the whole conversation, long messages shortened")
        replies = [frame("AgentMessageChunk", text=str(i) * 10_001, message_id=str(i)) for i in range(9)]
        text, saw = transcript.handoff(transcript.fold([prompt("GOAL"), *replies, *(l for i in range(8) for l in tool(f"t{i}", "k" * 2_500))]), 100_000)
        self.assertTrue(all(str(i) * 10_001 in text for i in range(9)))
        self.assertIn("the whole conversation + the last", saw)
        s = transcript.fold([prompt("x" * 9_500), frame("AgentMessageChunk", text="z" * 9_000, message_id="a"), *tool("a", "k" * 2_500),
                             *tool("b", "k" * 400), frame("ConversationCompactionSummary", text="SUMMARY")])
        self.assertIn("SUMMARY", transcript.handoff(s, 20_000)[0])

    def test_any_session_stays_under_the_limit_and_is_described_truthfully(self):
        rng = random.Random(1)
        for _ in range(1_500):
            said, lines = [], []

            def say(top, make):
                said.append(f"<{len(said)}|" + "w" * rng.choice([0, 5, rng.randrange(top)]) + f"|{len(said)}>")
                lines.append(make(said[-1]))
            say(30_000, prompt)
            for i in range(rng.randrange(rng.choice([4, 40]))):
                kind = rng.randrange(4)
                if kind == 0:
                    say(20_000, prompt)
                elif kind == 1:
                    say(15_000, lambda text: frame("AgentMessageChunk", text=text, message_id=str(i)))
                elif kind == 2:
                    lines += tool(f"t{i}", "k" * rng.randrange(9_000))
                else:
                    lines.append(frame("ConversationCompactionSummary", text="s" * rng.randrange(60_000)))
            limit = rng.choice([5_000, 20_000, 100_000])
            text, saw = transcript.handoff(transcript.fold(lines), limit)
            self.assertLessEqual(len(text), limit)
            present = [i for i in range(len(said)) if f"<{i}|" in text and f"|{i}>" in text]
            others = int(re.search(r"the last (\d+) of \d+ other messages", saw)[1]) if "other messages" in saw else len(said) - 1
            self.assertEqual(present, [0, *range(len(said) - others, len(said))], saw)
            self.assertTrue(others or len(said) == 1, saw)
            for i in present:
                self.assertEqual(text.count(f"<{i}|"), 1)
                self.assertTrue(said[i] in text or "long messages shortened" in saw, saw)

    def test_everything_the_user_said_counts_and_tools_end_as_they_really_did(self):
        s = transcript.fold([
            frame("UserDiffCommentsPrompt", assembledMarkdown="FIX LINE 3", comments=[]),
            frame("ElicitationResolved", nonce="n", outcome="accepted", answers=[{"question": "Which DB?", "answer": "Postgres"}]),
            frame("UserPromptSent", text="", attachments=[{"id": "1", "kind": "image", "mime_type": "image/png", "name": "plan.png"}]),
            frame("ToolCallStarted", tool_call={"id": "a", "name": "Edit", "diffs": [{"path": "x.py", "new_text": "NEW"}]}),
            frame("ToolCallContent", tool_call_id="a", content="STREAMED"),
            frame("ToolCallCompleted", tool_call_id="a", is_error=True, content=""),
            frame("ToolCallStarted", tool_call={"id": "b", "name": "Sleep"}), frame("Stopped", reason="cancelled")])
        text, _ = transcript.handoff(s, 100_000)
        for part in ("FIX LINE 3", "[user] Which DB?: Postgres", "plan.png", "NEW", "[tool, failed] Edit", "STREAMED", "[tool, stopped] Sleep"):
            self.assertIn(part, text)

    def test_what_the_agent_is_waiting_for_and_what_others_told_it_are_sent(self):
        asked = {"nonce": "n", "message": "Which one?", "mode": "form", "questions": [{"field_key": "q", "title": "Which one?", "options": [
            {"value": "a", "label": "Postgres", "description": "the usual"}, {"value": "b", "label": "SQLite"}]}]}
        plan = "PLAN " * 2_000 + "THE END"
        step = lambda status: frame("PlanUpdated", plan={"plan_id": "p", "version": 1, "steps": [{"id": "1", "title": "Migrate", "status": status}] if status else []})
        done = lambda result: frame("BackgroundAgentCompleted", agent_id="g", status="completed", tools=[], result=result)
        lines = [prompt("Which should I choose?"), step("Pending"), frame("ToolCallStarted", tool_call={"id": "a", "name": "Agent", "args_preview": '{"prompt": "Look at t"}', "prompt": "Look at the WHOLE TASK"}),
                 frame("BackgroundAgentLaunched", agent_id="g", tool_call_id="a", description="Look around", prompt="", model=""), done("FIRST"), done("FOUND IT"), step("Done"),
                 frame("ApprovalRequested", approval={"nonce": "m", "plan": plan, "tool_call": {}}), frame("ApprovalRequested", approval={"nonce": "o", "tool_call": {}}),
                 frame("ElicitationRequested", elicitation=asked)]
        text, saw = transcript.handoff(transcript.fold(lines), 100_000)
        for part in ("[asks the user]\nWhich one?\n(pick one)\n- Postgres\n  the usual\n- SQLite", plan, "Background agent: Look around\nFOUND IT", "WHOLE TASK", "[plan] - [Done] Migrate"):
            self.assertEqual(text.count(part), 1, part[-50:])
        self.assertEqual((text.count("[plan]"), text.count("Background agent"), "FIRST" in text, saw), (1, 1, False, "the only turn"))
        self.assertNotIn("[plan]", transcript.handoff(transcript.fold([*lines, step(None)]), 100_000)[0])
        self.assertEqual(transcript.fold([step("Done")]).turns, [])

    def test_questions_keep_all_their_options_and_say_how_they_ended(self):
        sent = lambda *lines: transcript.handoff(transcript.fold([prompt("goal"), *lines]), 100_000)[0]
        ask_user = lambda nonce, **asked: frame("ElicitationRequested", elicitation={"nonce": nonce, "message": "Set up", **asked})
        both = [{"value": "p", "label": "Postgres", "preview": "PREVIEW"}, {"value": "s", "label": "SQLite"}]
        text = sent(ask_user("n", questions=[{"field_key": "a", "title": "Production?", "options": both}, {"field_key": "b", "title": "Local?", "options": both, "kind": "multi_select", "min_items": None, "max_items": 2, "required": True},
                                             {"field_key": "region", "options": [], "required": False},
                                             {"field_key": "c", "title": "Extras?", "options": both[1:], "kind": "multi_select", "required": False}]))
        self.assertIn("region\n(answer, or skip it)\nExtras?\n(pick any, or skip it)\n- SQLite", text)
        self.assertIn("Set up\nProduction?\n(pick one)\n- Postgres\n  PREVIEW\n- SQLite\nLocal?\n(pick any, at least 1, at most 2)\n- Postgres\n  PREVIEW\n- SQLite\nregion", text)
        self.assertNotIn("answered", text)
        text = sent(ask_user("n", mode="url", url="https://example.com/?code=SECRET", questions=[]), frame("ElicitationResolved", nonce="n", outcome="Declined"))
        self.assertEqual(("SECRET" in text, "a link to open" in text, "[not answered]" in text), (False, True, True))
        pick = lambda **extra: frame("ApprovalRequested", approval={"nonce": "c", "choice": True, **extra, "options": [{"option_id": "1", "name": "Alpha", "kind": "allow_once", "preview": "DETAIL"},
                                                                                                                {"option_id": "2", "name": "Bravo", "kind": "allow_once"}]})
        for extra, asks in (({"tool_call": {"name": "Pi select", "args_preview": '{"message": "Which plan?"}'}}, '{"message": "Which plan?"}'), ({"plan": "PLAN A OR B"}, "PLAN A OR B")):
            self.assertTrue(sent(pick(**extra)).endswith(f"[asks the user to pick one]\n{asks}\n- Alpha\n  DETAIL\n- Bravo"))
            for decision, says in (("Allow", "doesn't record which]"), ("Deny", "doesn't record which]"), ("Cancelled", "[not answered]")):
                self.assertTrue(sent(pick(**extra), frame("ApprovalResolved", nonce="c", decision=decision)).endswith(says))
        plan = frame("ApprovalRequested", approval={"nonce": "p", "plan": "PLAN", "tool_call": {}})
        for decision, says in (("Allow", "yes"), ("Deny", "no"), ("Cancelled", "[not answered]")):
            self.assertIn(says, sent(plan, frame("ApprovalResolved", nonce="p", decision=decision)).rpartition("PLAN")[2])

    def test_the_plan_sent_is_the_one_the_agent_is_on(self):
        plan = lambda id: frame("PlanUpdated", plan={"plan_id": id, "version": 1, "steps": [{"id": "1", "title": f"STEP {id}", "status": "Pending"}]})
        gone = lambda id: frame("PlanRemoved", plan_id=id)
        for lines, kept in (([plan("a"), plan("b")], "STEP b"), ([plan("a"), plan("b"), gone("a")], "STEP b"), ([plan("a"), gone("a")], ""),
                            ([plan("a"), frame("AgentSwitched", **{"from": "claude", "to": "codex"})], "")):
            text = transcript.handoff(transcript.fold([prompt("goal"), *lines]), 100_000)[0]
            self.assertEqual(text.partition("[plan] - [Pending] ")[2], kept)

    def test_nothing_from_before_a_clear_is_sent(self):
        s = transcript.fold([prompt("secret"), json.dumps({"seq": 2, "event": "SessionCleared"}), prompt("new")])
        self.assertNotIn("secret", transcript.handoff(s, 100_000)[0])
        self.assertEqual(s.clears, 1)

    def test_history_with_a_line_separator_inside_a_message_and_with_a_part_missing(self):
        out = subprocess.CompletedProcess([], 0, json.dumps({"event": {"UserPromptSent": {"text": "a\u2028b"}}}, ensure_ascii=False) + "\n", "")
        with mock.patch("subprocess.run", return_value=out):
            self.assertIn("a\u2028b", transcript.handoff(ask.history("s1"), 100_000)[0])
            out.stderr = "warning: retention window evicted events before seq 0; transcript is partial."
            with self.assertRaisesRegex(ask.AskError, "dropped part"):
                ask.history("s1")


    def test_a_message_just_over_the_limit_is_barely_cut_and_short_tool_output_is_not_cut_at_all(self):
        s = transcript.fold([prompt("x" * 99_740), *tool("t", "y" * 1_000)])
        text, saw = transcript.handoff(s, 100_000)
        self.assertGreater(len(text), 99_000)
        self.assertLessEqual(len(text), 100_000)
        text, saw = transcript.handoff(transcript.fold([prompt("goal"), *tool("t", "y" * 40_000)]), 100_000)
        self.assertIn("y" * 40_000, text)
        self.assertEqual(saw, "the only turn")
        text, saw = transcript.handoff(transcript.fold([prompt("goal"), *tool("t", "y" * 140_000)]), 100_000)
        self.assertEqual(saw, "the only turn, long tool output shortened")

    def test_a_resent_message_counts_once_and_an_undelivered_one_says_so(self):
        def sent(seq, id="p1"):
            return json.dumps({"seq": seq, "event": {"UserPromptSent": {"text": "DO IT", "prompt_id": id}}})
        failed = lambda attempt: frame("PromptHandoffFailed", row_id="p1", failure={"outcome": "refused", "reason": "gone", "attempt": attempt})
        text, saw = transcript.handoff(transcript.fold([sent(4), failed(4), sent(9), failed(4)]), 100_000)
        self.assertEqual((text.count("DO IT"), saw, "couldn't deliver" in text), (1, "the only turn", False))
        self.assertIn("couldn't deliver", transcript.handoff(transcript.fold([sent(4), failed(4)]), 100_000)[0])

    def test_errors_and_uncertain_deliveries_are_reported_as_they_were(self):
        sent = json.dumps({"seq": 4, "event": {"UserPromptSent": {"text": "DO IT", "prompt_id": "p1"}}})
        unsure = frame("PromptHandoffFailed", row_id="p1", failure={"outcome": "unknown", "reason": "gone", "attempt": 4})
        text, _ = transcript.handoff(transcript.fold([sent, unsure, frame("PromptRuntimeError", message="CONTEXT TOO LONG")]), 100_000)
        self.assertIn("couldn't confirm", text)
        self.assertNotIn("never saw", text)
        self.assertIn("[error] CONTEXT TOO LONG", text)

    def test_the_newest_compaction_summary_is_always_there(self):
        summary = lambda id, text: frame("ConversationCompactionSummary", compaction_id=id, text=text)
        for lines, want, gone in (([summary("1", "IMPORTED"), prompt("go on")], "IMPORTED", "?"), ([summary("1", "IMPORTED")], "IMPORTED", "?"),
                                  ([prompt("a"), summary("1", "OLD"), summary("2", "NEW"), summary("1", "OLD, CORRECTED")], "NEW", "OLD"),
                                  ([prompt("a"), summary("1", "OLD"), summary("2", "NEW"), summary("2", "")], "OLD", "NEW")):
            text, saw = transcript.handoff(transcript.fold(lines), 100_000)
            self.assertIn(want, text)
            self.assertNotIn(gone, text)
            self.assertIn("the compaction summary", saw)
        long = [line for i in range(20) for line in (prompt(f"q{i}" + "x" * 2_500), frame("AgentMessageChunk", text="y" * 2_500, message_id=str(i)))]
        for size, says in ((10_000, "the compaction summary"), (90_000, "a shortened compaction summary")):
            text, saw = transcript.handoff(transcript.fold([*long, summary("1", "START" + "s" * size)]), 100_000)
            self.assertIn("START", text)
            self.assertIn(f"+ {says}", saw)
            self.assertLessEqual(len(text), 100_000)
            self.assertGreater(len(text), 90_000)
        # A conversation that fits is all there, even when that leaves no room for the summary.
        note = len(transcript.SKIPPED_CALLS.format(1, 1)) + 2
        for spare in [*range(note, 200), *range(200, 1_500, 50)]:
            said = [line for i in range(10) for line in (prompt(f"q{i}"), frame("AgentMessageChunk", text=f"MARK{i} " + "y" * 1_900, message_id=str(i)))]
            base = len(transcript.handoff(transcript.fold(said), 10**6)[0])
            text, saw = transcript.handoff(transcript.fold([*said, *tool("t", "z" * 9_000), summary("1", "s" * 6_000)]), base + spare)
            self.assertEqual(sum(f"MARK{i} " in text for i in range(10)), 10, spare)
            self.assertIn("the whole conversation", saw)
            self.assertIn("compaction summary", saw)
            self.assertNotIn("messages shortened", saw)
            self.assertLessEqual(len(text), base + spare)
        room = base + note + len("## Summary the agent wrote when its context was compacted\n\n") + 40 + 2
        self.assertIn("s" * 40, transcript.handoff(transcript.fold([*said, *tool("t", "z" * 9_000), summary("1", "s" * 40)]), room)[0])

    def test_a_tool_announced_twice_is_one_call_and_late_output_does_not_replace_its_result(self):
        start = lambda args: frame("ToolCallStarted", tool_call={"id": "a", "name": "Bash", "args_preview": args})
        text, _ = transcript.handoff(transcript.fold([prompt("goal"), start("{}"), start("rm x"), frame("ToolCallCompleted", tool_call_id="a", content="FIRST"),
                                                      frame("ToolCallContent", tool_call_id="a", content="LATER")]), 100_000)
        self.assertEqual((text.count("[tool"), text.count("rm x"), "FIRST" in text, "running" in text), (1, 1, True, False))
        content, done = (lambda text: frame("ToolCallContent", tool_call_id="a", content=text)), (lambda text: frame("ToolCallCompleted", tool_call_id="a", content=text))
        for between in ([], [json.dumps({"seq": 2, "event": "SessionCleared"}), prompt("new")]):
            for first in (done("OWN"), done("")):
                s = transcript.fold([prompt("goal"), start("{}"), content("STREAMED"), first, content("AFTER"), *between, start("true"), done("")])
                self.assertEqual(s.turns[-1].items[-1][1]["output"], "")
        s = transcript.fold([prompt("goal"), start("{}"), content("STREAMED"), done("")])
        self.assertEqual(s.turns[0].items[0][1]["output"], "STREAMED")

    def test_tool_results_and_arguments_are_not_lost(self):
        done = lambda id, out: frame("ToolCallCompleted", tool_call_id=id, is_error=False, content=out)
        text, _ = transcript.handoff(transcript.fold([
            prompt("goal"), done("orphan", "LATE RESULT"),
            frame("ToolCallStarted", tool_call={"id": "a", "name": "ls", "args_preview": '{"command":"ls -lah /src"}'}), done("a", "FIRST"), done("a", "SECOND"),
            frame("ToolCallStarted", tool_call={"id": "b", "name": "make test", "args_preview": '{"command":"make test"}'})]), 100_000)
        for part in ("LATE RESULT", "ls -lah /src", "FIRST", "SECOND"):
            self.assertIn(part, text)
        self.assertEqual(text.count("make test"), 1)


class Asking(unittest.TestCase):
    CODEX = staticmethod(lambda: ["gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.2-sol"])
    GEMINI = staticmethod(lambda: ["gemini-4-neon-high", "gemini-4-neon-medium", "gemini-3.10-flash-low", "gemini-3.10-flash-high",
                                   "gemini-3.8-flash-medium", "gemini-pro-orchestrator"])
    SETTINGS = {"context_chars": 300_000, "effort": "medium", "custom": ["Mine = my-model --fast", "@qwen:7b=ollama run qwen:7b"],
                "gemini_blocked_folders": []}

    @staticmethod
    def row(cwd="/w", tool="codex", **more):
        return {"id": "s1", "tool": tool, "project_path": cwd, **more}

    def resolve(self, name, session_tool, session_model):
        return ask.resolve(name, session_tool, session_model, self.SETTINGS, self.CODEX, self.GEMINI)

    def test_who_is_asked(self):
        self.assertEqual(ask.parse("/btw @Astra does this\nmake sense?"), ("astra", "does this\nmake sense?"))
        self.assertEqual(ask.parse("@opus, why?"), ("opus", "why?"))
        self.assertEqual(ask.parse("@gpt-6.2-sol: why?"), ("gpt-6.2-sol", "why?"))
        self.assertEqual(ask.parse("why @astra here?"), ("", "why @astra here?"))
        self.assertEqual(ask.parse("@src/app.py what is this?"), ("", "@src/app.py what is this?"))
        cases = [("astra", "claude", "fable", "codex", "gpt-6.3-astra"), ("opus", "codex", "gpt-6.2-sol", "claude", "opus"),
                 ("", "claude", "fable", "claude", "fable"), ("", "claude", "default", "claude", ""),
                 ("", "codex", "gpt-6.2-sol", "codex", "gpt-6.2-sol"), ("neon", "codex", "gpt-6.2-sol", "gemini", "gemini-4-neon-medium"),
                 ("", "gemini", "gemini-4-neon-high", "gemini", "gemini-4-neon-medium"), ("", "gemini", "", "gemini", "gemini-4-neon-medium"),
                 ("gemini-4-neon-high", "claude", "fable", "gemini", "gemini-4-neon-high"), ("mine", "opencode", "", "custom", "my-model --fast"),
                 ("flash", "claude", "fable", "gemini", "gemini-3.10-flash-low"), ("gemini-3.8-flash", "claude", "fable", "gemini", "gemini-3.8-flash-medium"),
                 ("gemini-pro-orchestrator", "claude", "fable", "gemini", "gemini-pro-orchestrator"),
                 (ask.parse("@Qwen:7b why?")[0], "claude", "opus", "custom", "ollama run qwen:7b")]
        for name, session_tool, session_model, tool_name, model in cases:
            got = self.resolve(name, session_tool, session_model)
            self.assertEqual((got.tool, got.model), (tool_name, model), name)
        with self.assertRaisesRegex(ask.AskError, "@astra.*@neon.*@mine"):
            self.resolve("nobody", "claude", "fable")
        for wrong in ("my/model = x", "just words", "name ="):
            with self.assertRaisesRegex(ask.AskError, "Other models"):
                ask.resolve("", "claude", "opus", {**self.SETTINGS, "custom": [wrong]}, self.CODEX, self.GEMINI)
        mine = {**self.SETTINGS, "custom": ["neon = my-neon"]}
        for listed in (self.GEMINI, lambda: []):  # the same whether or not agy could be asked
            self.assertEqual(ask.resolve("neon", "claude", "opus", mine, self.CODEX, listed).model, "my-neon")
        listing = subprocess.CompletedProcess([], 0, json.dumps({"models": [{"slug": "deepseek-v4-flash"}, {"slug": "gpt-6.3-astra"}]}), "")
        with mock.patch("subprocess.run", return_value=listing):
            self.assertEqual(ask.codex_models(), ["gpt-6.3-astra"])
        for session_tool, model in (("codex", "mystery"), ("codex", "opus"), ("gemini", "gemini-2-old"), ("opencode", "x")):
            with self.assertRaisesRegex(ask.AskError, "Start with a name"):
                self.resolve("", session_tool, model)

    def test_a_switched_session_belongs_to_its_new_agent(self):
        options = lambda model: frame("ConfigOptionsUpdated", options=[{"id": "agent_model", "category": "model", "current_value": model}])
        s = transcript.fold([frame("AcpSessionAssigned", acp_session_id="old"), options("gpt-6.2-sol"), prompt("goal"),
                             frame("AgentSwitched", **{"from": "codex", "to": "claude", "reason": "user"}),
                             frame("AcpSessionAssigned", acp_session_id="new"), options("opus")])
        self.assertEqual((s.agent, s.model), ("claude", "opus"))
        early = transcript.fold([frame("AcpSessionAssigned", acp_session_id="old"), options("gpt-6.2-sol"), prompt("goal"),
                                 frame("AcpSessionAssigned", acp_session_id="new"), options("opus"),
                                 frame("AgentSwitched", **{"from": "codex", "to": "claude", "reason": "user"})])
        self.assertEqual((early.agent, early.model, early.native_whole), ("claude", "opus", False))
        with mock.patch("ask.native_saved", return_value=True):
            argv, text, _ = ask.build(ask.Answerer("claude", "opus", "Opus"), s, self.row(), "q?", [], self.SETTINGS)
        self.assertNotIn("--resume", argv)
        self.assertIn("goal", text)

    def test_every_answerer_is_read_only_and_only_claude_resumes_a_claude_session(self):
        s = transcript.fold([frame("AcpSessionAssigned", acp_session_id="native"), prompt("goal")])
        build = lambda who, session_tool: ask.build(who, s, self.row(tool=session_tool), "q?", [], self.SETTINGS)
        saved = mock.patch("ask.native_saved", return_value=True)
        saved.start()
        self.addCleanup(mock.patch.stopall)
        argv, text, saw = build(ask.Answerer("codex", "gpt-6.3-astra", "Astra"), "claude")
        self.assertEqual(argv[argv.index("--sandbox") + 1], "read-only")
        self.assertIn("--ignore-user-config", argv)
        self.assertIn("--ignore-rules", argv)  # or the user's "always allow" commands would run outside the sandbox
        self.assertIn("goal", text)
        argv, text, saw = build(ask.Answerer("claude", "opus", "Opus"), "claude")
        self.assertEqual(argv[argv.index("--tools") + 1], "Read,Grep,Glob")
        self.assertIn("--strict-mcp-config", argv)
        self.assertEqual(argv[argv.index("--effort") + 1], "medium")
        self.assertEqual(json.loads(argv[argv.index("--settings") + 1])["env"], {"CLAUDE_CODE_EFFORT_LEVEL": "medium"})
        self.assertIn("--fork-session", argv)
        self.assertEqual((saw, "goal" in text), ("everything the session itself sees", False))
        s.compacted = True
        self.assertIn("goal", build(ask.Answerer("claude", "opus", "Opus"), "claude")[1])
        s.native_whole = False  # Claude lost its own conversation and AoE started it another
        self.assertNotIn("--resume", build(ask.Answerer("claude", "opus", "Opus"), "claude")[0])
        for ids, whole in ((["a", "a"], True), (["a", "b"], False)):  # restarted, and given a new conversation
            restarted = transcript.fold([frame("AcpSessionAssigned", acp_session_id=ids[0]), prompt("goal"),
                                         frame("AcpSessionAssigned", acp_session_id=ids[1]), prompt("next")])
            self.assertEqual(restarted.native_whole, whole)
        s.native_whole = True
        argv, text, _ = build(ask.Answerer("claude", "opus", "Opus"), "codex")
        self.assertNotIn("--resume", argv)
        self.assertIn("goal", text)

    def test_claude_answers_are_labelled_with_the_model_that_gave_them(self):
        who = ask.Answerer("claude", "opus", "Opus")
        stream = lambda *events: "\n".join(map(json.dumps, events))
        said = lambda model, text: {"type": "assistant", "message": {"model": model, "content": [{"type": "text", "text": text}]}}
        out = stream({"type": "system"}, said("claude-opus-5-6", "Let me look. " * 90), said("claude-sonnet-5-6", "Yes."), {"type": "result", "result": "Yes.", "is_error": False})
        self.assertEqual((ask.claude_answer(out, who), who.label), ("Yes.", "claude-sonnet-5-6"))
        with self.assertRaisesRegex(ask.AskError, "usage limit"):
            ask.claude_answer(stream({"type": "result", "result": "usage limit reached", "is_error": True}), who)
        self.assertEqual(ask.claude_answer("not JSON", who), "")
        for error in ("No conversation found with session ID: 0", "Failed to resume session"):  # as Claude Code 2 writes them
            with self.assertRaisesRegex(ask.AskError, ask.CANT_RESUME):
                ask.claude_answer(stream({"type": "result", "subtype": "error_during_execution", "is_error": True, "errors": [error]}), who)

    def test_a_session_that_used_a_private_folder_is_kept_from_gemini(self):
        home = Path.home()
        private = [home / "secret", Path("/w/app/private")]
        used = lambda **call: ask.touched(transcript.fold([prompt("goal"), frame("ToolCallStarted", tool_call={"id": "a", "name": "Read", **call})]), private)
        for args in (f'{{"file_path": "{home}/secret/a.txt"}}', "cat ~/secret/a.txt", "ls $HOME/secret", 'ls "${HOME}/secret"', "cat private/a.txt",
                     "cat ./private/a.txt", "/w/app/private", f"ls {os.path.relpath(home / 'secret', '/w/app')}", '{"command": "cd private && cat a.txt"}',
                     "rg password private", "cat src/../private/a.txt", "cd ~ && cat secret/a.txt", "cd ../app; cat private/a.txt",
                     json.dumps({"command": "echo\ncat private/a.txt"})):
            self.assertTrue(used(args_preview=args), args)
        self.assertTrue(used(diffs=[{"path": "/w/app/private/x.py", "new_text": "x"}]))
        for args in (f"cat {home}/secret-santa.txt", "~/secrets/a", "~/secret.txt", "ls ~", '{"description": "a private word"}'):
            self.assertFalse(used(args_preview=args), args)
        seen = lambda kind, **body: ask.touched(transcript.fold([prompt("goal"), frame(kind, **body)]), private)
        self.assertFalse(seen("ToolCallCompleted", tool_call_id="a", content="a private word"))
        self.assertTrue(seen("ToolCallCompleted", tool_call_id="a", content="private/a.txt: x"))
        self.assertTrue(seen("ToolCallUpdated", tool_call_id="a", args_preview="{}", prompt="Read /w/app/private/a.txt"))
        self.assertTrue(seen("BackgroundAgentCompleted", agent_id="a", status="completed", tools=[{"name": "Read", "title": "~/secret/a.txt"}]))
        self.assertTrue(seen("ElicitationRequested", elicitation={"nonce": "n", "message": "It says SECRET in ~/secret/a.txt. Go on?", "questions": []}))
        self.assertTrue(seen("PlanUpdated", plan={"plan_id": "p", "version": 1, "steps": [{"id": "1", "title": "Read ~/secret/a.txt", "status": "Pending"}]}))
        cleared = transcript.fold([prompt("a"), *tool("t", "~/secret/a.txt"), json.dumps({"seq": 2, "event": "SessionCleared"}), prompt("b")])
        self.assertFalse(ask.touched(cleared, private))
        s = transcript.fold([prompt("goal"), *tool("t", "grep: ~/secret/a.txt: SECRET")])
        with mock.patch("ask.keep_from_gemini", return_value=private), self.assertRaisesRegex(ask.AskError, "may have used"):
            ask.build(ask.Answerer("gemini", "g", "G"), s, self.row("/w/app"), "q?", [], self.SETTINGS)
        with tempfile.TemporaryDirectory() as w:
            Path(w, "real").mkdir()
            os.symlink(f"{w}/real", f"{w}/nickname")
            for name in ("real", "nickname"):  # the one listed is a link, and either name leads there
                with self.assertRaisesRegex(ask.AskError, "may have used"):
                    ask.build(ask.Answerer("gemini", "g", "G"), transcript.fold([prompt("goal"), *tool("t", f"{w}/{name}/a: SECRET")]), self.row("/usr"), "q?", [],
                              {**self.SETTINGS, "gemini_blocked_folders": [f"{w}/nickname"]})

    def test_any_mention_of_a_private_folder_counts_unless_it_is_only_a_full_path_elsewhere(self):
        def ran(*commands):
            asked = [command if command.startswith("{") else json.dumps({"command": command}) for command in commands]
            return transcript.fold([prompt("goal"), *(frame("ToolCallStarted", tool_call={"id": str(i), "name": "Bash", "args_preview": text}) for i, text in enumerate(asked))])

        with tempfile.TemporaryDirectory() as w:
            w = os.path.realpath(w)
            private = [Path(w, folder) for folder in ("app/Client Data", "Old Work/taxes", "Sam's Projects/books", "app/backend/data")]
            for folder in (*private, Path(w, "app/frontend/data"), Path(w, "app/data"), Path(w, "app/docs/taxes")):
                folder.mkdir(parents=True)
                (folder / "demo.json").write_text("{}")
            os.symlink(private[1], f"{w}/app/link")
            os.symlink(private[3], f"{w}/app/docs/taxes/current")
            os.symlink(private[3], f"{w}/app/docs/taxes/my link")
            private.append(Path(w, "app/usr"))
            os.symlink(f"{w}/app/frontend/data", private[1] / "out")
            for commands in (
                    ['cat "Client Data/notes.md"'], ["cat Client\\ Data/notes.md"], ['cd "Client Data" && ls'], ["cat 'Client Data'/a"],
                    ['cd "../Old Work/taxes" && cat notes'], ['rg total "../Old Work/taxes"'], ["cat ../Old\\ Work/taxes/a"], ['cat "../Old Work"/taxes/a'],
                    ['cd "../Old Work" && cat taxes/a'], ['cd ..; cd "Old Work"; cat taxes/a'], [f'cd "{w}/Old Work"', "cat taxes/a"], ["echo don't; cat '../Old Work/taxes/a'"],
                    [f'D="{w}/Old Work"; cat "$D"/taxes/a'], [f'D="{w}/Old Work"; cat ${{D}}/taxes/a'], ["cat ../Old*/taxes/a"], [f"cat '{w}/Old Work/taxes/a'"],
                    [f'{{"file_path": "{w}/Old Work/taxes/a"}}'], [f'{{"command": "cat a", "workdir": "{w}/Old Work/taxes"}}'], [f'{{"command": "cat taxes/a", "workdir": "{w}/Old Work"}}'],
                    ['{"command": "cat \\"../Old Work/taxes/a\\" | hea'], ["""cd "../Sam's Projects" && cat books/notes"""], ['cd -- "../Old Work"; cat taxes/a'],
                    [f'{{"workdir": "{w}/app/backend/scripts", "cmd": "cd .. && cat data/demo.json"}}'], ["cd backend && ls data"], ["cd backend", "ls data"],
                    ["git -C backend show HEAD:data/a"], ["cat backend/data/demo.json"], ["cat data/demo.json"], [f"sqlite3 sqlite:///{w}/app/backend/data/live.db"],
                    [f"python3 -c \"open(Path('{w}/app/backend') / 'data' / 'x')\""], [f"node -e \"read(path.join('{w}/app', 'backend/data/x'))\""], ["node -e \"read(root + '/data/x')\""],
                    [f"cat {w}/a*/backend/data/x"], [f"cat {w}/app/$PART/data/x"], [f"cat {w}/app/{{backend,docs}}/data/x"], [f"cat {w}/app/link/../../Old\\ Work/taxes/a"],
                    ["gh pr view https://github.com/me/taxes/pull/1"], [f"cat {w}/app/docs/taxes/current/a.csv"], ["node -e \"read(root + '/usr/x')\""], ["cat \"$ROOT\"'/usr/x'"],
                    [f'{{"file_path": "{w}/Old Work/taxes/out/demo.json"}}'], [f'{{"file_path": "{w}/app/link/out/taxes/../demo.json"}}'], [f"head {w}/app/docs/taxes/*/a.csv"], [f"cat {w}/app/docs/taxes/demo.json"], ["node -e \"read(root + '/usr/bin/x')\""], [f'{{"file_path": "{w}/app/docs/taxes/current/demo.json"}}'],
                    [f'{{"file_path": "{w}/app/docs/taxes/my link/demo.json"}}'], [f'{{"path": "{w}/app/docs/taxes", "command": "cat taxes/a"}}']):
                self.assertTrue(ask.touched(ran(*commands), private), commands)
            for commands in (
                    ['cat "Client Database/docs.md"'], ['cat "../Old Work/taxes-guide/a"'], ['cat "../Old Work/other/a"'], ["cat data.json; echo $data; x.data"],
                    [f'{{"file_path": "{w}/app/docs/taxes/demo.json"}}'], [f'{{"path": "{w}/app/docs/taxes/"}}'],
                    [f'{{"workdir": "{w}/app/frontend/data", "cmd": "cat demo.json"}}']):
                self.assertFalse(ask.touched(ran(*commands), private), commands)
            for output, counts in (("../Old Work/taxes/a.txt:3: total", True), ("taxes/a.txt:3: total", True), ("backend/data/a: x", True), ("Client Data/a.txt", True),
                                   (f"{w}/app/backend/data/a", True), (f"{w}/app/frontend/data", False), ("/taxes: 3", True), (f"{w}/app/docs/taxes/" + "long " * 2_000, True), ("https://example.com/taxes/a", False),
                                   ("Client Data is a phrase about data and taxes", False)):
                self.assertEqual(bool(ask.touched(transcript.fold([prompt("goal"), *tool("t", output)]), private)), counts, output)

    @unittest.skipUnless(shutil.which("bwrap"), "needs bubblewrap")
    def test_gemini_is_boxed_kept_under_its_message_limit_and_out_of_blocked_folders(self):
        s = transcript.fold([prompt("GOAL"), *(line for i in range(400) for line in tool(f"t{i}", "é" * 2_000)), prompt("last")])
        build = lambda cwd: ask.build(ask.Answerer("gemini", "g", "G"), s, self.row(cwd), "THE QUESTION", [], self.SETTINGS)
        argv, message, saw = build("/w")
        text = json.loads(message)["message"]["content"]
        self.assertLessEqual(len(text.encode()), ask.GEMINI_PROMPT_BYTES)
        self.assertGreater(len(text.encode()), 150_000)
        self.assertTrue("GOAL" in text and text.endswith("THE QUESTION"))
        self.assertEqual((argv[0], argv[argv.index("agy") + 1]), ("bwrap", "--no-server"))
        self.assertIn("write_file(*)", argv[argv.index("--settings") + 1])
        self.assertNotIn("--bind", argv)
        with self.assertRaisesRegex(ask.AskError, "too long for Gemini"):
            ask.build(ask.Answerer("gemini", "g", "G"), s, self.row(), "?" * 180_000, [], self.SETTINGS)
        s = transcript.fold([*(prompt(f"<{i}>" + "x" * 5_000) for i in range(20)), *tool("t", "漢" * 200_000)])
        for limit in (110_000, 200_000, 2_000_000):  # a higher setting never means less of the conversation
            text = json.loads(ask.build(ask.Answerer("gemini", "g", "G"), s, self.row(), "q?", [], {**self.SETTINGS, "context_chars": limit})[1])["message"]["content"]
            self.assertTrue(all(f"<{i}>" + "x" * 5_000 in text for i in range(20)), limit)
            self.assertLessEqual(len(text.encode()), ask.GEMINI_PROMPT_BYTES)

    def test_a_private_project_stays_private_in_its_other_checkouts(self):
        git = lambda cwd, *args: subprocess.run(["git", "-C", cwd, "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True, capture_output=True)
        with tempfile.TemporaryDirectory() as top:
            top = os.path.realpath(top)
            private, other = f"{top}/private", f"{top}/other"
            for repo in (private, other):
                subprocess.run(["git", "init", "-q", repo], check=True)
                git(repo, "commit", "-q", "--allow-empty", "-m", "a")
            git(private, "worktree", "add", "-q", f"{top}/private-worktrees/topic")
            git(private, "worktree", "add", "-q", f"{private}/.wt/inner")
            git(private, "worktree", "add", "-q", f"{top}/folder/clone")
            deep = f"{top}/deep/a/b/c/repo"
            subprocess.run(["git", "init", "-q", deep], check=True)
            git(deep, "commit", "-q", "--allow-empty", "-m", "a")
            git(deep, "worktree", "add", "-q", f"{top}/deep-worktree")
            self.assertIn(f"{top}/deep-worktree", map(str, ask.keep_from_gemini(self.row(other), [f"{top}/deep"])))
            for row in (self.row(f"{top}/private-worktrees/topic"), self.row(f"{private}/.wt/inner"),
                        self.row(f"{top}/gone", worktree={"main_repo_path": private}),
                        self.row(f"{top}/ws", workspace_repos=[{"source_path": private, "worktree_path": f"{top}/ws/private"}])):
                with self.assertRaisesRegex(ask.AskError, "Not sent"):
                    ask.keep_from_gemini(row, [private])
            hidden = ask.keep_from_gemini(self.row(other), [private])
            self.assertEqual([str(p) for p in hidden], [f"{top}/folder/clone", private, f"{private}/.wt/inner", f"{top}/private-worktrees/topic"])
            self.assertIn(f"{top}/private-worktrees/topic", map(str, ask.keep_from_gemini(self.row(other), [f"{top}/folder"])))
            for wrong, why in (("projects/private", "is not a full path"), (f"{top}/missing", "does not exist")):
                with self.assertRaisesRegex(ask.AskError, why):
                    ask.keep_from_gemini(self.row(other), [wrong])

    @unittest.skipUnless(shutil.which("bwrap"), "needs bubblewrap")
    def test_a_private_folder_inside_a_repository_is_hidden_in_every_checkout(self):
        git = lambda *args: subprocess.run(["git", "-C", repo, "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True, capture_output=True)
        with tempfile.TemporaryDirectory(dir="/var/tmp") as top:
            repo = f"{os.path.realpath(top)}/repo"
            for name in ("private", "public"):
                Path(repo, name).mkdir(parents=True)
                Path(repo, name, "f.txt").write_text(name)
            subprocess.run(["git", "init", "-q", repo], check=True)
            git("add", ".")
            git("commit", "-qm", "a")
            git("worktree", "add", "-q", f"{top}/topic")
            for cwd in (repo, f"{repo}/public", f"{top}/topic", f"{top}/topic/public"):
                hidden = ask.keep_from_gemini(self.row(cwd), [f"{repo}/private"])
                look = f"cat {repo}/public/f.txt; ls {repo}/private {top}/topic/private"
                seen = subprocess.run([*ask.box(cwd, *hidden), "sh", "-c", look], capture_output=True, text=True)
                self.assertIn("public", seen.stdout, seen.stderr)
                self.assertNotIn("f.txt", seen.stdout)
            for cwd in (f"{repo}/private", f"{top}/topic/private"):
                with self.assertRaisesRegex(ask.AskError, "keep Gemini out"):
                    ask.keep_from_gemini(self.row(cwd), [f"{repo}/private"])

    @unittest.skipUnless(shutil.which("bwrap"), "needs bubblewrap")
    def test_a_project_inside_aoes_own_folder_is_readable_and_the_rest_of_it_is_not(self):
        with tempfile.TemporaryDirectory(dir="/var/tmp") as home:
            scratch = Path(home, "agent-of-empires/scratch/1")
            scratch.mkdir(parents=True)
            Path(scratch, "note.txt").write_text("SCRATCH")
            Path(home, "agent-of-empires/daemon.sock").write_text("")
            with mock.patch.dict(os.environ, XDG_CONFIG_HOME=home):
                argv = ask.box(str(scratch))
            seen = subprocess.run([*argv, "sh", "-c", f"cat note.txt; echo; ls {home}/agent-of-empires"], capture_output=True, text=True).stdout
            with mock.patch.dict(os.environ, XDG_CONFIG_HOME=home):
                argv = ask.box(home)  # a session in the home folder
            outside = subprocess.run([*argv, "ls", "-A", f"{home}/agent-of-empires"], capture_output=True, text=True)
        self.assertEqual(seen.split(), ["SCRATCH", "scratch"])
        self.assertEqual((outside.returncode, outside.stdout), (0, ""))

    @unittest.skipUnless(shutil.which("bwrap"), "needs bubblewrap")
    def test_a_custom_command_answers_from_stdin_and_cannot_write_or_reach_services(self):
        s = transcript.fold([prompt("GOAL")])
        with tempfile.TemporaryDirectory() as cwd:
            who = ask.Answerer("custom", "sh -c 'grep -o GOAL; echo x > made.txt || echo refused; ls /run'", "mine")
            argv, text, _ = ask.build(who, s, self.row(cwd, "pi"), "q?", [], self.SETTINGS)
            answer = ask.run(who, argv, text, cwd, 10)
            self.assertTrue(answer.startswith("GOAL\nrefused"))
            self.assertLessEqual(set(answer.split()[2:]), {"systemd"})
            self.assertEqual(os.listdir(cwd), [])


class Worker(unittest.TestCase):
    """The real worker process against a stand-in AoE, with fake `aoe`, `codex` and `claude` on PATH."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        fakes = {
            "aoe": f"cat <<'X'\n{prompt('goal')}\nX",
            "codex": 'if [ "$1" = debug ]; then echo \'{"models":[{"slug":"gpt-6.3-astra"}]}\'; exit; fi\n'
                     f'if grep -q SLOW; then echo $$ > "{self.dir.name}/pid"; exec sleep 60; fi\necho "Looks right"',
        }
        for name, body in fakes.items():
            path = Path(self.dir.name, name)
            path.write_text(f"#!/bin/sh\n{body}\n")
            path.chmod(0o755)
        self.worker = subprocess.Popen([ROOT / "bin/start"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                       env={**os.environ, "PATH": f"{self.dir.name}:{os.environ['PATH']}"},
                                       start_new_session=True)
        self.addCleanup(self.worker.stdout.close)
        self.addCleanup(self.worker.wait, 10)
        self.addCleanup(self.worker.stdin.close)
        self.ui, self.calls = {}, []

    def send(self, message):
        self.worker.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        self.worker.stdin.flush()

    def until(self, done):
        """Play the host until `done` accepts a message from the worker."""
        for line in self.worker.stdout:
            message = json.loads(line)
            if method := message.get("method"):
                params = message["params"]
                self.calls.append((method, params))
                if method == "ui.state.set":
                    self.ui[params["slot"]] = params["payload"]
                rows = [{"id": "s1", "tool": "claude", "project_path": self.dir.name}]
                self.send({"id": message["id"], "result": {"sessions": rows} if method == "sessions.list" else {}})
            if done(message):
                return message
        self.fail("the worker exited")

    def until_saved(self, state):
        self.until(lambda m: m.get("method") == "plugin.storage.set" and m["params"]["key"] == "s:s1"
                   and m["params"]["value"][-1]["state"] == state)

    def pane(self):
        self.send({"id": "h-1", "method": "ui.pane.render", "params": {"id": "side", "session_id": "s1"}})
        return self.until(lambda m: m.get("id") == "h-1")["result"]["blocks"]

    def ask(self, text):
        self.until(lambda m: m.get("method") == "ui.state.set" and m["params"]["slot"] == "pane")
        self.send({"method": "side.ask", "params": {"session_id": "s1", "composer": {"text": text}}})

    def test_a_question_is_answered_in_the_pane_and_leaves_the_message_box(self):
        self.ask("@astra does this make sense?")
        self.until_saved("done")
        drafts = [p["payload"]["draft_operation"] for m, p in self.calls if m == "ui.state.set" and "draft_operation" in p["payload"]]
        self.assertEqual([(d["kind"], d["text"]) for d in drafts], [("set-text", "")])
        section = self.pane()[0]
        self.assertEqual(section["title"], "gpt-6.3-astra")
        text = json.dumps(section)
        for part in ("does this make sense?", "Looks right", "Saw the only turn"):
            self.assertIn(part, text)
        self.assertFalse({m for m, _ in self.calls} & {"sessions.message.send", "sessions.turn.send"})
        order = [m if m != "ui.state.set" else "clear" for m, p in self.calls
                 if m == "plugin.storage.set" or "draft_operation" in (p.get("payload") or {})]
        self.assertLess(order.index("plugin.storage.set"), order.index("clear"))

    def test_the_model_ends_with_the_worker(self):
        """AoE kills the worker outright, then signals its process group."""
        self.ask("@astra SLOW question")
        pid = Path(self.dir.name, "pid")
        self.until(lambda m: pid.exists() and pid.read_text().strip() or time.sleep(0.1))
        self.assertEqual(os.getpgid(int(pid.read_text())), self.worker.pid)
        self.worker.kill()
        self.worker.wait(5)
        os.killpg(self.worker.pid, signal.SIGTERM)
        for _ in range(50):
            try:
                os.kill(int(pid.read_text()), 0)
            except ProcessLookupError:
                return
            time.sleep(0.1)
        self.fail("the model is still running")

    def test_a_very_long_name_is_part_of_the_question(self):
        self.assertEqual(ask.parse("@" + "a" * 60_000 + " why?")[0], "")

    def test_a_huge_answer_is_cut_and_not_lost(self):
        host = mock.Mock(call=mock.Mock(return_value={}))
        plugin = worker.Plugin(host)
        plugin.exchanges["s1"] = [{"id": str(n), "question": "q", "answer": "a" * n, "state": "done", "who": "w", "saw": "", "seconds": 1}
                                  for n in (50_000, 15_000)]
        plugin.save("s1")
        self.assertEqual([len(e["answer"]) for e in host.call.call_args_list[0].args[1]["value"]], [15_000])
        for text in ("a" * 61_000, "漢" * 40_000):
            plugin = worker.Plugin(host)
            old = {"id": "0", "question": "OLD", "answer": "a" * 100, "state": "done", "who": "w", "saw": "", "seconds": 1}
            plugin.exchanges["s1"] = [old, {"id": "1", "question": "q", "answer": text, "state": "done", "who": "w", "saw": "", "seconds": 1}]
            plugin.save("s1")
            kept = next(c.args[1]["value"] for c in host.call.call_args_list[::-1] if c.args[1].get("key") == "s:s1")
            self.assertEqual((kept[0]["question"], kept[1]["answer"][:10_000]), ("OLD", text[:10_000]))
            self.assertLess(worker.size(kept), 65_536)
            self.assertLess(worker.size(plugin.render("s1")), 65_536)

    def test_one_bad_reply_from_aoe_does_not_strand_a_question_or_a_session(self):
        rows, broken = [{"id": "s1", "tool": "codex", "project_path": "/w"}, {"id": "s2", "tool": "codex", "project_path": "/w"}], {"s1"}

        def call(method, params):
            if method == "ui.state.set" and params["session_id"] in broken:
                raise RuntimeError("too many entries")
            return {"sessions": rows} if method == "sessions.list" else {}
        host = mock.Mock(call=mock.Mock(side_effect=call))
        plugin = worker.Plugin(host)
        has_button = lambda: {c.args[1]["session_id"] for c in host.call.call_args_list if c.args[0] == "ui.state.set"} - broken
        with mock.patch("sys.stderr"):
            plugin.refresh_sessions()
            self.assertEqual((has_button(), plugin.shown), ({"s2"}, {"s2"}))
            with mock.patch("ask.history", side_effect=ask.AskError("NO HISTORY")), self.assertRaises(RuntimeError):
                plugin.ask("s1", {"composer": {"text": "why?"}})  # only the last update of the pane may fail loudly
        self.assertEqual((plugin.exchanges["s1"][0]["state"], plugin.exchanges["s1"][0]["answer"]), ("failed", "NO HISTORY"))
        broken.clear()
        plugin.refresh_sessions()
        self.assertEqual(plugin.shown, {"s1", "s2"})
        rows.pop()
        plugin.refresh_sessions()
        self.assertEqual({c.args[1]["slot"] for c in host.call.call_args_list if c.args[0] == "ui.state.remove" and c.args[1]["session_id"] == "s2"},
                         {"composer-action", "composer-status", "pane"})

    def test_a_running_question_outlasts_many_newer_ones_and_a_replaced_history_drops_the_old_ones(self):
        plugin = worker.Plugin(mock.Mock(call=mock.Mock(return_value={"sessions": [{"id": "s1", "tool": "codex", "project_path": "/w"}]})))
        old = [{"id": str(n), "question": f"q{n}", "answer": "a", "state": "running" if n == 0 else "done", "native": "same", "clears": 0, "who": "w", "saw": "", "seconds": 1}
               for n in range(worker.KEEP)]
        for native, count in (("same", worker.FOLLOW_UPS), ("other", 0)):
            plugin.exchanges["s1"] = list(old)
            history = transcript.fold([frame("AcpSessionAssigned", acp_session_id=native), prompt("goal")])
            with mock.patch("ask.history", return_value=history), mock.patch("ask.run", return_value="yes"), \
                    mock.patch("ask.codex_models", return_value=["gpt-6.3-astra"]), mock.patch("time.sleep"), \
                    mock.patch.object(plugin, "settings", return_value=dict(worker.DEFAULTS)), \
                    mock.patch("ask.build", return_value=([], "", "")) as build:
                plugin.ask("s1", {"composer": {"text": "@gpt-6.3-astra new?"}})
            self.assertEqual(len(build.call_args.args[4]), count)
            self.assertEqual([e["id"] for e in plugin.exchanges["s1"]][:2], ["0", "2"])
            self.assertEqual(len(plugin.exchanges["s1"]), worker.KEEP)

    def test_claude_answers_from_the_transcript_when_its_own_copy_will_not_open(self):
        plugin = worker.Plugin(mock.Mock(call=mock.Mock(return_value={"sessions": [{"id": "s1", "tool": "claude", "project_path": "/w"}]})))
        history = transcript.fold([frame("AcpSessionAssigned", acp_session_id="n"), prompt("GOAL")])
        tried, why = [], ["Prompt is too long"]

        def run(answerer, argv, prompt, *_):
            tried.append(("--resume" in argv, "GOAL" in prompt))
            if "--resume" in argv:
                raise ask.AskError(why[0])
            return "yes"
        with mock.patch("ask.history", return_value=history), mock.patch("ask.run", side_effect=run), mock.patch("time.sleep"), \
                mock.patch("ask.native_saved", return_value=True), mock.patch.object(plugin, "settings", return_value=dict(worker.DEFAULTS)):
            plugin.ask("s1", {"composer": {"text": "@opus why?"}})
            self.assertEqual(tried, [(True, False), (False, True)])
            self.assertEqual([(e["answer"], e["saw"]) for e in plugin.exchanges["s1"]], [("yes", "the only turn")])
            history.native_whole = True
            for why[0] in ("No answer after 600 seconds, so I stopped it.", "Claude didn't answer: You've hit your limit"):
                tried.clear()
                plugin.ask("s1", {"composer": {"text": "@opus why?"}})
                self.assertEqual((tried, plugin.exchanges["s1"][-1]["answer"]), ([(True, False)], why[0]))  # asking again wouldn't help
                history.native_whole = True

    def test_what_just_finished_and_what_still_runs_are_never_pushed_out(self):
        plugin = worker.Plugin(mock.Mock(call=mock.Mock(return_value={"sessions": [{"id": "s1", "tool": "codex", "project_path": "/w"}]})))
        made = lambda id, state, answer="": {"id": id, "question": id, "answer": answer, "state": state, "who": id, "saw": "", "seconds": 1, "clears": 0}
        newer = [made("newer", "done", "b" * 10_000), made("newest", "done", "c" * 30_000), made("busy", "running")]

        def run(*_):
            plugin.exchanges["s1"] += newer  # asked and answered while this one was being answered
            return "a" * 30_000
        with mock.patch("ask.history", return_value=transcript.fold([prompt("goal")])), mock.patch("ask.run", side_effect=run), mock.patch("time.sleep"), \
                mock.patch("ask.build", return_value=([], "", "")), mock.patch.object(plugin, "settings", return_value=dict(worker.DEFAULTS)):
            plugin.ask("s1", {"composer": {"text": "@opus slow one"}})
        titles = [b.get("title") for b in plugin.render("s1")["blocks"]]
        self.assertEqual(titles[:2], ["busy", "Opus"])
        saved = [c.args[1]["value"] for c in plugin.host.call.call_args_list if c.args[1].get("key") == "s:s1"][-1]
        self.assertEqual(saved[-1]["who"], "Opus")

    def test_an_answer_put_in_the_message_box_is_there_even_after_a_long_question(self):
        plugin = worker.Plugin(mock.Mock())
        for question, answer in (("q" * 4_000, "THE ANSWER!"), ("q", "漢" * 9_000), ("q", '"\n' * 9_000)):
            plugin.exchanges["s1"] = [{"id": "1", "question": question, "answer": answer, "who": "w"}]
            with mock.patch.object(plugin, "edit_draft") as edit:
                plugin.insert("s1", {"id": "1"})
            text = edit.call_args.args[2]
            self.assertIn(answer[:3_000], text)
            self.assertLess(len(text.encode()), 16_384)
            self.assertLess(worker.size(text), 18_000)

    def test_nothing_is_shown_for_a_session_that_has_gone(self):
        plugin = worker.Plugin(mock.Mock())
        plugin.push_status("gone", "Aside answered")
        plugin.push_pane("gone")
        plugin.host.call.assert_not_called()

    def test_a_running_question_can_be_stopped(self):
        self.ask("@astra SLOW question")
        self.until(lambda m: m.get("method") == "ui.state.set" and m["params"]["slot"] == "pane"
                   and time.sleep(1) is None)
        stop = next(b for b in self.pane()[0]["children"] if b.get("method") == "side.stop")
        began = time.monotonic()
        self.send({"method": "side.stop", "params": {"session_id": "s1", **stop["params"]}})
        self.until_saved("failed")
        self.assertLess(time.monotonic() - began, 10)
        self.assertIn("Stopped.", json.dumps(self.pane()))


if __name__ == "__main__":
    unittest.main()
