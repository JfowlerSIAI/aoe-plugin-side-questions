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

A question sees the last five answered side questions of the same session, so follow-ups work.

## What the answering model sees

- **Claude, asked about a Claude session:** the full session. It resumes a throwaway copy, so a long session costs that much input each time.
- **Anyone else:** a transcript with tool results, including the turn in progress. If it is over the size limit (300,000 characters by default), it gets the first prompt, the latest compaction summary and the newest work that fits. Long tool output is always shortened.

Each answer says what it saw.

## Privacy and safety

- Asking a Codex model about a Claude session sends that transcript, tool output included, to OpenAI. The reverse sends it to Anthropic.
- Answers can't change files. Codex runs in its read-only sandbox and Claude gets only its Read, Grep and Glob tools. Both run without your MCP servers.
- Read-only is not the same as project-only. The model is told to stay in the project, but Codex's sandbox lets it read any file you can.
- AoE's capability list is a statement, not a sandbox. Like every plugin worker, this one runs as you.

## Install

Needs AoE 1.30 or newer, Python 3.10 or newer, and `claude` or `codex` installed and signed in.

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
