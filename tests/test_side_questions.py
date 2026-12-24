import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import ask
import transcript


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
        self.assertIn("the only turn", saw)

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
        self.assertEqual(saw, f"the whole conversation + the compaction summary + the last {kept} of 100 tool calls, long output shortened")

    def test_a_conversation_too_long_by_itself_keeps_its_first_prompt_its_end_and_some_tool_calls(self):
        s = transcript.fold([prompt("THE GOAL"), *(prompt(f"message {i} " + "y" * 900) for i in range(50)), *tool("last", "42 passed")])
        text, saw = transcript.handoff(s, 20_000)
        self.assertLessEqual(len(text), 20_000)
        for part in ("THE GOAL", "message 49 ", "42 passed"):
            self.assertIn(part, text)
        self.assertNotIn("message 0 ", text)
        self.assertRegex(saw, r"^the first prompt \+ the last 1\d of 50 other messages, long")

    def test_nothing_from_before_a_clear_is_sent(self):
        s = transcript.fold([prompt("secret"), json.dumps({"seq": 2, "event": "SessionCleared"}), prompt("new")])
        self.assertNotIn("secret", transcript.handoff(s, 100_000)[0])


class Asking(unittest.TestCase):
    CODEX = staticmethod(lambda: ["gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.2-sol"])
    GEMINI = staticmethod(lambda: {"neon": {"high": "gemini-4-neon-high", "medium": "gemini-4-neon-medium"}})
    SETTINGS = {"context_chars": 300_000, "effort": "medium", "custom": ["Mine = my-model --fast"], "gemini_blocked_folders": ["/private"]}

    def resolve(self, name, session_tool, session_model):
        return ask.resolve(name, session_tool, session_model, self.SETTINGS, self.CODEX, self.GEMINI)

    def test_who_is_asked(self):
        self.assertEqual(ask.parse("/btw @Astra does this\nmake sense?"), ("astra", "does this\nmake sense?"))
        self.assertEqual(ask.parse("why @astra here?"), ("", "why @astra here?"))
        self.assertEqual(ask.parse("@src/app.py what is this?"), ("", "@src/app.py what is this?"))
        cases = [("astra", "claude", "fable", "codex", "gpt-6.3-astra"), ("opus", "codex", "gpt-6.2-sol", "claude", "opus"),
                 ("", "claude", "fable", "claude", "fable"), ("", "claude", "default", "claude", ""),
                 ("", "codex", "gpt-6.2-sol", "codex", "gpt-6.2-sol"), ("neon", "codex", "gpt-6.2-sol", "gemini", "gemini-4-neon-medium"),
                 ("gemini-4-neon-high", "claude", "fable", "gemini", "gemini-4-neon-high"), ("mine", "opencode", "", "custom", "my-model --fast")]
        for name, session_tool, session_model, tool_name, model in cases:
            got = self.resolve(name, session_tool, session_model)
            self.assertEqual((got.tool, got.model), (tool_name, model), name)
        with self.assertRaisesRegex(ask.AskError, "@astra.*@neon.*@mine"):
            self.resolve("nobody", "claude", "fable")

    def test_every_answerer_is_read_only_and_only_claude_resumes_a_claude_session(self):
        s = transcript.fold([frame("AcpSessionAssigned", acp_session_id="native"), prompt("goal")])
        build = lambda who, session_tool: ask.build(who, s, session_tool, "q?", [], "/w", self.SETTINGS, "/o")
        argv, text, saw = build(ask.Answerer("codex", "gpt-6.3-astra", "Astra"), "claude")
        self.assertEqual(argv[argv.index("--sandbox") + 1], "read-only")
        self.assertIn("--ignore-user-config", argv)
        self.assertIn("goal", text)
        argv, text, saw = build(ask.Answerer("claude", "opus", "Opus"), "claude")
        self.assertEqual(argv[argv.index("--tools") + 1], "Read,Grep,Glob")
        self.assertIn("--strict-mcp-config", argv)
        self.assertIn("--fork-session", argv)
        self.assertEqual((saw, "goal" in text), ("the full session", False))
        argv, text, _ = build(ask.Answerer("claude", "opus", "Opus"), "codex")
        self.assertNotIn("--resume", argv)
        self.assertIn("goal", text)

    @unittest.skipUnless(shutil.which("bwrap"), "needs bubblewrap")
    def test_gemini_is_boxed_kept_under_its_message_limit_and_out_of_blocked_folders(self):
        s = transcript.fold([prompt("GOAL"), *(line for i in range(400) for line in tool(f"t{i}", "é" * 2_000)), prompt("last")])
        build = lambda cwd: ask.build(ask.Answerer("gemini", "g", "G"), s, "codex", "THE QUESTION", [], cwd, self.SETTINGS, "/o")
        argv, message, saw = build("/w")
        text = json.loads(message)["message"]["content"]
        self.assertLessEqual(len(text.encode()), ask.GEMINI_PROMPT_BYTES)
        self.assertGreater(len(text.encode()), 150_000)
        self.assertTrue("GOAL" in text and text.endswith("THE QUESTION"))
        self.assertEqual((argv[0], argv[argv.index("agy") + 1]), ("bwrap", "--no-server"))
        self.assertIn("write_file(*)", argv[argv.index("--settings") + 1])
        self.assertNotIn("--bind", argv)
        s.summary = "é" * 30_000  # never cut, like the first prompt
        with self.assertRaisesRegex(ask.AskError, "too long for Gemini"):
            ask.build(ask.Answerer("gemini", "g", "G"), s, "codex", "?" * 140_000, [], "/w", self.SETTINGS, "/o")
        with self.assertRaisesRegex(ask.AskError, "/private"):
            build("/private/project")

    @unittest.skipUnless(shutil.which("bwrap"), "needs bubblewrap")
    def test_a_custom_command_answers_from_stdin_and_cannot_write(self):
        s = transcript.fold([prompt("GOAL")])
        with tempfile.TemporaryDirectory() as cwd:
            who = ask.Answerer("custom", "sh -c 'grep -o GOAL; echo x > made.txt || echo refused'", "mine")
            argv, text, _ = ask.build(who, s, "pi", "q?", [], cwd, self.SETTINGS, "/o")
            self.assertEqual(ask.run(who, argv, text, cwd, 10, "/o"), "GOAL\nrefused")
            self.assertEqual(os.listdir(cwd), [])


class Worker(unittest.TestCase):
    """The real worker process against a stand-in AoE, with fake `aoe`, `codex` and `claude` on PATH."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        fakes = {
            "aoe": f"cat <<'X'\n{prompt('goal')}\nX",
            "codex": 'if [ "$1" = debug ]; then echo \'{"models":[{"slug":"gpt-6.3-astra"}]}\'; exit; fi\n'
                     'while [ "$1" != -o ]; do shift; done\nif grep -q SLOW; then sleep 60; fi\necho "Looks right" > "$2"',
        }
        for name, body in fakes.items():
            path = Path(self.dir.name, name)
            path.write_text(f"#!/bin/sh\n{body}\n")
            path.chmod(0o755)
        self.worker = subprocess.Popen([ROOT / "bin/start"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                       env={**os.environ, "PATH": f"{self.dir.name}:{os.environ['PATH']}"})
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

    def pane(self):
        self.send({"id": "h-1", "method": "ui.pane.render", "params": {"id": "side", "session_id": "s1"}})
        return self.until(lambda m: m.get("id") == "h-1")["result"]["blocks"]

    def ask(self, text):
        self.until(lambda m: m.get("method") == "ui.state.set" and m["params"]["slot"] == "pane")
        self.send({"method": "side.ask", "params": {"session_id": "s1", "composer": {"text": text}}})

    def test_a_question_is_answered_in_the_pane_and_leaves_the_message_box(self):
        self.ask("@astra does this make sense?")
        self.until(lambda m: m.get("method") == "plugin.storage.set" and m["params"]["key"] == "s:s1")
        drafts = [p["payload"]["draft_operation"] for m, p in self.calls if m == "ui.state.set" and "draft_operation" in p["payload"]]
        self.assertEqual([(d["kind"], d["text"]) for d in drafts], [("set-text", "")])
        section = self.pane()[0]
        self.assertEqual(section["title"], "gpt-6.3-astra")
        text = json.dumps(section)
        for part in ("does this make sense?", "Looks right", "Saw the only turn"):
            self.assertIn(part, text)
        self.assertFalse({m for m, _ in self.calls} & {"sessions.message.send", "sessions.turn.send"})

    def test_a_running_question_can_be_stopped(self):
        self.ask("@astra SLOW question")
        self.until(lambda m: m.get("method") == "ui.state.set" and m["params"]["slot"] == "pane"
                   and time.sleep(1) is None)
        stop = next(b for b in self.pane()[0]["children"] if b.get("method") == "side.stop")
        began = time.monotonic()
        self.send({"method": "side.stop", "params": {"session_id": "s1", **stop["params"]}})
        self.until(lambda m: m.get("method") == "plugin.storage.set" and m["params"]["key"] == "s:s1")
        self.assertLess(time.monotonic() - began, 10)
        self.assertIn("Stopped.", json.dumps(self.pane()))


if __name__ == "__main__":
    unittest.main()
