"""Agent of Empires worker: JSON-RPC over stdio, a button in the message box and a pane of answers."""

import json
import queue
import sys
import threading
import time
import uuid

import ask

DEFAULTS = {"effort": "medium", "context_chars": 100_000, "timeout_secs": 600, "custom": [], "gemini_blocked_folders": []}
SKIP = ["archived", "trashed"]  # AoE says when these come back, but not when a snoozed session wakes
KEEP = 20  # exchanges per session
FOLLOW_UPS = 5  # earlier exchanges a new question sees
PANE_BYTES = 60_000  # the host's cap is 64 KiB
STORED_SESSIONS = 60  # the host's cap is 64 keys
DRAFT_BYTES = 15_000  # the host's cap is 16 KiB
WHERE = "Answers are in the Side questions pane. Open it from the small arrow at the top right."
HELP = (
    "Type a question in the message box, then press **Ask aside** instead of Send. The session never sees it.\n\n"
    "Start with a name to choose who answers: `@astra does this approach make sense?` "
    "Claude, Codex and Gemini models work in any session: `@opus`, `@astra`, `@neon` and so on. "
    "Without one, the session's own model answers."
)


def size(value):
    """Bytes as AoE counts them."""
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode())


def shortened(e):
    """An exchange cut to fit the host's limits by itself."""
    cut = lambda text, limit: text if len(text) <= limit else text[:limit] + "\n\n[Too long to keep in full.]"
    return {**e, "question": cut(e["question"], 3_000), "answer": cut(e["answer"], 10_000)}


class Host:
    def __init__(self, out):
        self.out, self.lock, self.serial, self.waiting = out, threading.Lock(), 0, {}

    def send(self, frame):
        with self.lock:
            self.out.write(json.dumps({"jsonrpc": "2.0", **frame}) + "\n")
            self.out.flush()

    def call(self, method, params):
        reply = queue.Queue()
        with self.lock:
            self.serial += 1
            number = self.serial
            self.waiting[number] = reply
        self.send({"id": number, "method": method, "params": params})
        try:
            frame = reply.get(timeout=15)
        except queue.Empty:
            raise RuntimeError(f"{method}: no reply") from None
        finally:
            self.waiting.pop(number, None)
        if "error" in frame:
            raise RuntimeError(f"{method}: {frame['error'].get('message')}")
        return frame.get("result") or {}


class Plugin:
    def __init__(self, host):
        self.host, self.lock, self.saving = host, threading.RLock(), threading.Lock()
        self.rows, self.exchanges, self.running, self.drafts = {}, {}, {}, {}
        self.shown = set()  # sessions that have the button
        self.recent = []

    # Sessions

    def start(self):
        self.recent = self.host.call("plugin.storage.get", {"key": "sessions"}).get("value") or []
        self.refresh_sessions()

    def refresh_sessions(self):
        rows = {r["id"]: r for r in self.host.call("sessions.list", {"exclude": SKIP}).get("sessions", [])}
        with self.lock:
            self.rows = rows
            new, gone = rows.keys() - self.shown, self.shown - rows.keys()
            self.shown = set(rows)
        for sid in gone:  # AoE limits how much one plugin can show
            for slot, id in (("composer-action", "ask"), ("composer-status", "status"), ("pane", "side")):
                self.guard(self.set_ui, slot, id, sid, None)
        for sid in new:
            try:
                self.show(sid)
            except Exception as error:
                print(f"side questions: {error!r}", file=sys.stderr, flush=True)
                with self.lock:
                    self.shown.discard(sid)  # tried again next time

    def show(self, sid):
        if sid in self.recent and sid not in self.exchanges:
            saved = self.host.call("plugin.storage.get", {"key": f"s:{sid}"}).get("value") or []
            for e in saved:
                if e["state"] == "running":
                    e.update(state="failed", answer="AoE or the plugin restarted before this was answered.")
            with self.lock:
                self.exchanges.setdefault(sid, saved)
        self.push_button(sid)
        self.push_pane(sid)

    def save(self, sid):
        with self.saving:
            self.save_now(sid)

    def save_now(self, sid):
        with self.lock:
            value = [dict(e) for e in self.exchanges.get(sid, [])]
            self.recent = [sid, *(s for s in self.recent if s != sid)]
            dropped, self.recent = self.recent[STORED_SESSIONS:], self.recent[:STORED_SESSIONS]
            recent = list(self.recent)
        if size(value[-1:]) > PANE_BYTES:
            value[-1] = shortened(value[-1])
        while len(value) > 1 and size(value) > PANE_BYTES:
            value.pop(0)
        for old in dropped:
            self.host.call("plugin.storage.remove", {"key": f"s:{old}"})
        self.host.call("plugin.storage.set", {"key": f"s:{sid}", "value": value})
        self.host.call("plugin.storage.set", {"key": "sessions", "value": recent})

    # What the dashboard shows

    def set_ui(self, slot, id, sid, payload):
        if payload and sid not in self.rows:
            return  # it was archived or deleted meanwhile
        method = "ui.state.set" if payload else "ui.state.remove"
        params = {"slot": slot, "id": id, "session_id": sid, **({"payload": payload} if payload else {})}
        self.host.call(method, params)

    def push_button(self, sid, draft=None):
        payload = {"label": "Ask aside", "method": "side.ask", "icon": "message-circle-question",
                   "tooltip": "Ask this as a side question. The session won't see it. Start with @astra, @opus, @neon, ... to choose who answers."}
        self.set_ui("composer-action", "ask", sid, {**payload, "draft_operation": draft} if draft else payload)

    def edit_draft(self, sid, kind, text):
        edit = self.drafts[sid] = str(uuid.uuid4())
        self.push_button(sid, {"kind": kind, "id": edit, "text": text})
        # The dashboard polls twice a second after a click, slower on a phone. Take the edit back before a reload can replay it.
        time.sleep(4)
        if self.drafts.get(sid) == edit:  # a newer edit takes itself back
            self.push_button(sid)

    def push_pane(self, sid):
        self.set_ui("pane", "side", sid, {"title": "Side questions", "icon": "message-circle-question",
                                          "default_location": "right"})

    def push_status(self, sid, text=None, tone="info"):
        self.set_ui("composer-status", "status", sid, {"text": text, "tone": tone, "tooltip": WHERE} if text else None)

    def render(self, sid):
        with self.lock:
            exchanges = [dict(e) for e in reversed(self.exchanges.get(sid, []))]
        exchanges.sort(key=lambda e: e["state"] != "running")  # those have the Stop button
        if not exchanges:
            return {"title": "Side questions", "default_location": "right", "blocks": [{"kind": "markdown", "text": HELP}]}
        blocks, used = [], 0
        for e in exchanges:
            block = self.block(e)
            used += size(block)
            if used > PANE_BYTES:
                if blocks:
                    blocks.append({"kind": "note", "text": "Older side questions don't fit here."})
                    break
                block = self.block(shortened(e))
                used = size(block)
            blocks.append(block)
        blocks.append({"kind": "action", "label": "Clear answered questions", "method": "side.clear", "icon": "trash-2"})
        return {"title": "Side questions", "default_location": "right", "blocks": blocks}

    @staticmethod
    def block(e):
        quoted = "\n".join(f"> {line}" for line in e["question"].splitlines())
        children = [{"kind": "markdown", "text": quoted}]
        if e["state"] == "running":
            children += [{"kind": "note", "text": "Answering...", "tone": "info"},
                         {"kind": "action", "label": "Stop", "method": "side.stop", "params": {"id": e["id"]}, "icon": "square"}]
        elif e["state"] == "failed":
            children.append({"kind": "markdown", "text": e["answer"], "tone": "danger"})
        else:
            children += [{"kind": "markdown", "text": e["answer"]},
                         {"kind": "note", "text": f"Saw {e['saw']}. Took {e['seconds']}s."},
                         {"kind": "action", "label": "Put in message box", "method": "side.insert",
                          "params": {"id": e["id"]}, "icon": "corner-down-left"}]
        return {"kind": "section", "title": e["who"], "boxed": True, "children": children}

    # Actions

    def ask(self, sid, params):
        text = ((params.get("composer") or {}).get("text") or "").strip()
        name, question = ask.parse(text)
        if not question:
            self.push_status(sid, "Type a question first", "warn")
            return
        e = {"id": uuid.uuid4().hex, "who": f"@{name}" if name else "This session's model", "question": question,
             "answer": "", "saw": "", "seconds": 0, "state": "running"}
        with self.lock:
            before = self.exchanges.get(sid, [])
            earlier = [x for x in before if x["state"] == "done"][-FOLLOW_UPS:]
            extra = [x["id"] for x in before if x["state"] != "running"][:max(len(before) + 1 - KEEP, 0)]
            self.exchanges[sid] = [*(x for x in before if x["id"] not in extra), e]
        self.guard(self.push_pane, sid)
        self.guard(self.push_status, sid, "Answering aside...")
        self.guard(self.save, sid)  # before the message box is cleared, so a restart can't lose the question
        threading.Thread(target=self.edit_draft, args=(sid, "set-text", ""), daemon=True).start()
        self.answer(sid, name, e, earlier)

    def answer(self, sid, name, e, earlier):
        began = time.monotonic()
        try:
            session = ask.history(sid)
            self.refresh_sessions()  # after the history, so Gemini's folder check sees where the session is now
            row = self.rows[sid]
            settings = self.settings()
            # None from before a /clear, or from another conversation this session has had.
            earlier = [x for x in earlier if x.get("clears", 0) == session.clears
                       and x.get("native", session.native_id) == session.native_id]
            answerer = ask.resolve(name, session.agent or row["tool"], session.model, settings)
            argv, prompt, saw = ask.build(answerer, session, row, e["question"], earlier, settings)
            with self.lock:
                e.update(who=answerer.label, saw=saw, clears=session.clears, native=session.native_id)
            self.guard(self.push_pane, sid)

            def started(process):
                self.running[e["id"]] = process
                if e["state"] != "running":  # "Stop" was pressed before there was a process to end
                    ask.stop(process)

            attempt = lambda: ask.run(answerer, argv, prompt, row["project_path"],
                                      max(settings["timeout_secs"] - round(time.monotonic() - began), 1), started)
            try:
                answer, state = attempt(), "done"
            except ask.AskError as error:
                if "--resume" not in argv or e["state"] != "running" or not ask.CANT_RESUME.search(str(error)):
                    raise
                session.native_whole = False  # Claude couldn't reopen its own copy, or it has no room left: AoE's will do
                argv, prompt, saw = ask.build(answerer, session, row, e["question"], earlier, settings)
                answer, state = attempt(), "done"
                e["saw"] = saw
            e["who"] = answerer.label  # Claude's says which model it really was
        except ask.AskError as error:
            answer, state = str(error), "failed"
        except Exception as error:  # The pane must never be left saying "Answering".
            print(f"side question failed: {error!r}", file=sys.stderr, flush=True)
            answer, state = f"Something went wrong: {error}", "failed"
        finally:
            self.running.pop(e["id"], None)
        with self.lock:
            if e["state"] == "running":  # "Stop" already settled it otherwise
                e.update(answer=answer, state=state, seconds=round(time.monotonic() - began))
            # Newest answer first, so one that took long isn't the first to be dropped.
            if e in (kept := self.exchanges.get(sid, [])):
                kept.remove(e)
                kept.append(e)
        self.guard(self.save, sid)
        self.guard(self.push_status, sid, "Aside answered" if e["state"] == "done" else "Aside failed",
                   "success" if e["state"] == "done" else "warn")
        self.push_pane(sid)

    def settings(self):
        values = {k: self.host.call("config.get", {"key": k}).get("value") for k in DEFAULTS}
        return {k: DEFAULTS[k] if v is None else v for k, v in values.items()}

    def find(self, sid, params):
        with self.lock:
            return next((e for e in self.exchanges.get(sid, []) if e["id"] == params.get("id")), None)

    def stop(self, sid, params):
        e = self.find(sid, params)
        if e and e["state"] == "running":
            with self.lock:
                e.update(state="failed", answer="Stopped.")
            if process := self.running.get(e["id"]):
                ask.stop(process)
        self.push_pane(sid)

    def insert(self, sid, params):
        if e := self.find(sid, params):
            question, answer, cut = e["question"], e["answer"], ""
            if len(question) > 300:
                question = question[:300] + "..."
            while size(answer) > DRAFT_BYTES - 2_000:
                answer, cut = answer[:len(answer) * 9 // 10], "\n[cut]"
            self.edit_draft(sid, "insert-text", f"{e['who']}, asked on the side \"{question}\", said:\n\n{answer}{cut}")
        self.push_pane(sid)

    def clear(self, sid, _params):
        with self.lock:
            self.exchanges[sid] = [e for e in self.exchanges.get(sid, []) if e["state"] == "running"]
        self.push_status(sid)
        self.push_pane(sid)
        self.save(sid)

    # Messages from the host

    def notified(self, method, params):
        sid = params.get("session_id")
        actions = {"side.ask": self.ask, "side.stop": self.stop, "side.insert": self.insert, "side.clear": self.clear}
        if method in actions and sid:
            actions[method](sid, params)
        elif method == "session.lifecycle.changed":
            self.refresh_sessions()

    def requested(self, method, params):
        if method != "ui.pane.render":
            raise LookupError(method)
        sid = params["session_id"]
        if not any(e["state"] == "running" for e in self.exchanges.get(sid, [])):
            # Opening the pane is how an answer gets read, so the badge has done its job.
            threading.Thread(target=self.guard, args=(self.push_status, sid), daemon=True).start()
        return self.render(sid)

    @staticmethod
    def guard(work, *args):
        try:
            work(*args)
        except Exception as error:
            print(f"side questions: {error!r}", file=sys.stderr, flush=True)

    def handle(self, frame):
        method, params = frame["method"], frame.get("params") or {}
        if "id" not in frame:
            self.guard(self.notified, method, params)
            return
        try:
            self.host.send({"id": frame["id"], "result": self.requested(method, params)})
        except LookupError:
            self.host.send({"id": frame["id"], "error": {"code": -32601, "message": "Method not found"}})


def main():
    host = Host(sys.stdout)
    plugin = Plugin(host)
    threading.Thread(target=plugin.guard, args=(plugin.start,), daemon=True).start()
    for line in sys.stdin:
        try:
            frame = json.loads(line)
        except ValueError:
            continue
        if "method" in frame:
            threading.Thread(target=plugin.handle, args=(frame,), daemon=True).start()
        elif waiting := host.waiting.get(frame.get("id")):
            waiting.put(frame)
    for process in list(plugin.running.values()):
        ask.stop(process)


if __name__ == "__main__":
    main()
