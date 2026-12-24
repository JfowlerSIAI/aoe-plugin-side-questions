# Side questions for Agent of Empires

Ask a question about a structured session while it works, and pick which model answers. The session never sees the question or the answer.

![The Side questions pane beside a session](screenshot.png)

1. Type a question in the message box, such as `@astra does this approach make sense?`
2. Press **Ask aside** instead of Send. (Enter still sends to the session.)
3. Read the answer in the **Side questions** pane, which opens from the panes menu at the top right. **Put in message box** copies an answer into your draft if you want the session to have it.

## Who answers

| Start with | Answers |
|---|---|
| nothing | The session's own agent and model (Claude and Codex sessions) |
| `@fable`, `@opus`, `@sonnet`, `@haiku`, `@claude` | That Claude model |
| `@astra`, `@sol`, `@gpt-6.2-sol`, `@codex` | The newest Codex model with that name, or that exact model |
| `@neon`, `@carbon`, `@gemini-4-neon-xhigh`, `@gemini` | That Gemini model, through Google's `agy` command |
| a name you add | Any other model with a command-line tool |

Any of them can answer in any structured session: `@neon` in a Codex session, `@opus` in a Gemini one. Codex and Gemini models use the **Reasoning effort** setting (medium by default) unless the name you type includes a level. New Codex and Gemini models work as soon as `codex` and `agy` list them.

To add another model, put a line in the **Other models** setting, as `name = command`. The command gets the question and transcript on standard input and prints its answer. For example, `qwen = ollama run --hidethinking qwen3` makes `@qwen` work. If the model has a small context window, lower the **Transcript size limit**, or its tool may quietly drop part of the transcript.

A question sees the last five answered side questions of the same session, so follow-ups work.

## What the answering model sees

- **Claude, asked about a Claude session:** the full session. It resumes a throwaway copy, so a long session costs that much input each time.
- **Anyone else:** a transcript with tool results, including the turn in progress. If it is over the size limit (100,000 characters by default), it gets everything you and the agent said, the latest compaction summary, and as many of the newest tool calls as fit. Long tool output is always shortened. 100,000 characters is roughly 25,000 to 33,000 tokens. Gemini gets at most 188,000 bytes, because `agy` silently drops the end of a longer message.

Each answer says what it saw.

## Privacy and safety

- The transcript, tool output included, goes to whoever runs the model you name: OpenAI, Anthropic or Google.
- To keep some projects away from Google, list them in **Folders Gemini can't be asked about**. Sessions in those folders are refused, and Gemini can't read those folders from other sessions. It can still see anything another session's transcript quotes from them.
- Answers can't change files. Codex runs in its read-only sandbox and Claude gets only its Read, Grep and Glob tools. Gemini has no read-only mode, so it runs in a [bubblewrap](https://github.com/containers/bubblewrap) sandbox with commands, file writes and the web refused. None of them can use your MCP servers.
- A command you add runs in the same bubblewrap sandbox, but it can still use the network and any service on your computer.
- Read-only is not the same as project-only. The model is told to stay in the project, but it may be able to read any file you can.
- AoE's capability list is a statement, not a sandbox. Like every plugin worker, this one runs as you.

## Install

Needs AoE 1.30 or newer, Python 3.10 or newer, and at least one of `claude`, `codex` and `agy` installed and signed in. Gemini and models you add also need `bwrap` (Linux only; on Ubuntu, `sudo apt install bubblewrap`).

```sh
aoe plugin install ./aoe-plugin-side-questions
```

## Limits

- Structured sessions only.
- It is a button, not a `/btw` command, because AoE plugins can't add slash commands to the message box.

## Tests

```sh
python3 -m unittest discover -s tests
```
