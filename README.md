# Side questions for Agent of Empires

Ask a question about a structured session while it works, and pick which model answers. The session never sees the question or the answer.

![The Side questions pane beside a session](screenshot.png)

1. Type a question in the message box, such as `@astra does this approach make sense?`
2. Press **Ask aside** instead of Send. (Enter still sends to the session.)
3. Read the answer in the **Side questions** pane, which opens from the panes menu at the top right. **Put in message box** copies an answer into your draft if you want the session to have it.

## Who answers

| Start with | Answers |
|---|---|
| nothing | The session's own agent and model (Claude and Codex sessions, and Gemini ones whose model `agy` also lists; any other needs a name) |
| `@fable`, `@opus`, `@sonnet`, `@haiku`, `@claude` | That Claude model |
| `@astra`, `@sol`, `@gpt-6.2-sol`, `@codex` | The newest Codex model with that name, or that exact model |
| `@neon`, `@carbon`, `@gemini-4-neon-xhigh`, `@gemini` | That Gemini model, through Google's `agy` command |
| a name you add | Any other model with a command-line tool (your names come before the built-in ones) |

Any of them can answer in any structured session: `@neon` in a Codex session, `@opus` in a Gemini one. Every model runs at the **Reasoning effort** setting, medium by default, whatever level the session or your own settings use. If a model doesn't have that level, the nearest one is used. A name you type with a level in it, such as `@gemini-4-neon-xhigh`, keeps that level, and a model you add runs however its command says. Each answer is headed with the model that gave it, which can be another Claude model if Claude Code had to fall back to one. New Codex and Gemini models work as soon as `codex` and `agy` list them.

To add another model, put a line in the **Other models** setting, as `name = command`. The command gets the question and transcript on standard input and prints its answer. For example, `qwen = ollama run --hidethinking qwen3` makes `@qwen` work. If the model has a small context window, lower the **Transcript size limit**, or its tool may quietly drop part of the transcript.

A question sees up to five of the last answered side questions about the same conversation, so follow-ups work.

## What the answering model sees

- **Claude, asked about a Claude session:** everything the session itself sees now, plus its first prompt if it has been compacted. It resumes a throwaway copy, so a long session costs that much input each time.
- **Anyone else:** the whole transcript, including the turn in progress and any question waiting for you, but not the agent's thinking. If that is over the size limit (100,000 characters by default, roughly 25,000 to 33,000 tokens), long tool output is shortened first. If it is still over, it gets everything you and the agent said, then the latest compaction summary and as many of the newest tool calls as there is room for. If the conversation alone is over the limit, long messages are shortened, and then the oldest are dropped, except the first prompt, and the compaction summary is kept to cover them. Attachments are named, not sent.
- **Gemini** gets at most 188,000 bytes, because `agy` silently drops the end of a longer message.

Claude also gets the transcript when the session was switched from another agent, or when Claude's own copy of the conversation is missing, incomplete or won't open.

Each answer says what it saw.

## Privacy and safety

- The transcript, tool output included, goes to whoever runs the model you name: OpenAI, Anthropic or Google.
- To keep some projects away from Google, list them in **Folders Gemini can't be asked about**. Sessions in those folders are refused, and so are sessions in the same folder of another git worktree of the repository. A separate clone needs its own line. If a folder on the list is missing or mistyped, Gemini is refused everywhere until you fix it. Gemini can't read any of those from other sessions either, and a session whose tool calls mention one of them, by path or just by name, is refused, because its transcript may quote it. That errs on the safe side: a folder with an everyday name such as `data` will get sessions refused that never opened it. What this can't catch: something from those folders that you pasted, that another model quoted in a side answer, that a tool fetched without naming the folder, or that a session in a Docker sandbox read. The list doesn't cover commands you add yourself.
- Answers can't change files. Codex runs in its read-only sandbox, without the commands you have told it to always allow (rules and MCP servers an administrator set for the whole machine still apply), and Claude gets only its Read, Grep and Glob tools. Gemini has no read-only mode, so it runs in a [bubblewrap](https://github.com/containers/bubblewrap) sandbox with commands, file writes and the web refused. None of them can use your own MCP servers.
- A command you add runs in the same bubblewrap sandbox. It can't change files or reach AoE's or the system's service sockets, but it can use the network, including anything listening on `localhost`. Only add commands you trust.
- Read-only is not the same as project-only. The model is told to stay in the project, but it may be able to read any file you can.
- AoE's capability list is a statement, not a sandbox. Like every plugin worker, this one runs as you.

## Install

Needs AoE 1.30 or newer, Python 3.10 or newer, and at least one of `claude`, `codex` and `agy` (1.6 or newer) installed and signed in. Keep them up to date: an old `codex` or `claude` that doesn't know one of the options used here will refuse to answer. Gemini and models you add also need `bwrap`, which is Linux only (on Ubuntu, `sudo apt install bubblewrap`). It has been used on Linux with AoE 1.30.0 and 1.31.0; on a Mac, Claude and Codex should work but nobody has tried it yet.

```sh
aoe plugin install gh:JfowlerSIAI/aoe-plugin-side-questions
```

Or search for "side questions" in the dashboard, under Settings > Plugins. Reload any session page that was already open. There is nothing else to set up: it uses the accounts those tools are signed in to, and their usage limits.

## Limits

- Structured sessions only, and only in the AoE profile the dashboard was started with.
- A side question is text only. A file attached to the message box isn't sent with it, and stays there for your next ordinary message.
- An unnamed question goes to the tool the session is listed under. If you run a session through another agent or provider than its tool's usual one, start with a name.
- If AoE's `replay_events` setting has dropped part of a session's history, side questions about that session are refused. By default AoE keeps everything.
- Pressing **Ask aside** clears the message box in every open tab of that session, because AoE can't limit the change to one tab. An unsent draft in another tab is lost.
- It is a button, not a `/btw` command, because AoE plugins can't add slash commands to the message box.

## Tests

```sh
python3 -m unittest discover -s tests
```
