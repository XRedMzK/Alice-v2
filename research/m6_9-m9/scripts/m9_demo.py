"""Two live Alice processes, normal dialogue, automatic SLEEP and a verified cold start."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import select
import subprocess
import sys
import time


class Chat:
    def __init__(self, instance, process, transcript):
        self.instance = instance
        self.process = process
        self.transcript = transcript

    def read(self):
        if not select.select([self.process.stdout], [], [], 240)[0]:
            raise TimeoutError(f"{self.instance} timed out")
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"{self.instance} exited before replying")
        return json.loads(line)

    def request(self, payload):
        self.process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        reply = self.read()
        if reply["type"] == "error":
            raise RuntimeError(reply)
        return reply

    def record(self, **fields):
        self.transcript.write(json.dumps({"instance": self.instance, "pid": self.process.pid, **fields},
                                         ensure_ascii=False) + "\n")
        self.transcript.flush()

    def say(self, text):
        reply = self.request({"text": text})
        self.record(question=text, reply=reply)
        print(f"{self.instance} · {text}\n{reply['text']}", flush=True)
        return reply

    def expect(self, question, text):
        reply = self.say(question)
        if reply["text"] != text or reply["input_mode"] != "single_turn":
            raise RuntimeError(f"{self.instance} returned an unexpected neural response")

    def status(self):
        return self.request({"status": True})

    def await_publication(self, previous=None):
        deadline = time.monotonic() + 240
        while time.monotonic() < deadline:
            state = self.status()
            if (state["version"] and state["version"] != previous and state["pending"] == 0
                    and state["mode"] == "IDLE" and any(row["outcome"] == "committed"
                    and row["version"] == state["version"] for row in state["background"])):
                self.record(publication=state)
                modes = " → ".join(["ACTIVE", *(edge["to"] for edge in state["transitions"])])
                print(f"{self.instance} · {modes} · W_mem {state['version']} · W_fast {state['pending']}", flush=True)
                return state["version"]
            if any(row["outcome"] in ("error", "unpublished") for row in state["background"]):
                raise RuntimeError(f"{self.instance} failed to publish: {state['background']}")
            time.sleep(.1)
        raise TimeoutError(f"{self.instance} did not complete automatic publication")


@contextmanager
def instance(name, folder, seed, transcript):
    command = [sys.executable, "-m", "scripts.m9_chat", "--store", str(folder / name), "--seed", str(seed),
               "--jsonl", "--context-turns", "1", "--idle-seconds", "4", "--sleep-seconds", "2"]
    with (folder / (name + ".log")).open("a") as log:
        proc = subprocess.Popen(command, cwd=Path(__file__).resolve().parents[1], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
        try:
            chat = Chat(name, proc, transcript)
            ready = chat.read()
            if ready != {"type": "ready", "pid": proc.pid}:
                raise RuntimeError(f"Unexpected ready receipt: {ready}")
            chat.record(ready=ready)
            yield chat
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            proc.stdout.close()
            if proc.returncode:
                raise RuntimeError(f"{name} exited with code {proc.returncode}, see {log.name}")


CURRENT = "Что ты любишь сейчас?"
PREVIOUS = "Что ты любила перед этим?"
TIMELINE = "Как менялись твои любимые десерты от первого до нынешнего?"


def run(folder, seed):
    folder.mkdir(parents=True, mode=0o700, exist_ok=False)
    with (folder / "dialogue.jsonl").open("x", encoding="utf-8") as trace:
        def pair(stack):
            return [stack.enter_context(instance(name, folder, seed, trace)) for name in ("A", "B")]

        with ExitStack() as live:
            a, b = pair(live)
            initial_pids = {a.process.pid, b.process.pid}
            for chat, dessert in ((a, "торты"), (b, "пироги")):
                write = chat.say("Ты любишь " + dessert)
                chat.say("Сколько сторон у квадрата?")
                state = chat.status()
                if (not write["acquired"] or write["event_id"] in state["active_ids"]
                        or state["pending"] != 1 or state["version"]):
                    raise RuntimeError("Source was not acquired and archived before fast recall")
                chat.expect(CURRENT, dessert)
            a_version = a.await_publication()
            b_version = b.await_publication()
            a.expect(CURRENT, "торты")
            b.expect(CURRENT, "пироги")
            updated = b.say("Теперь ты любишь мороженое")
            b.say("Сколько дней в неделе?")
            if not updated["acquired"] or updated["event_id"] in b.status()["active_ids"]:
                raise RuntimeError("Update was not acquired and archived")
            b.expect(CURRENT, "мороженое")
            b_version = b.await_publication(b_version)
            a.expect(CURRENT, "торты")

        with ExitStack() as cold:
            a, b = pair(cold)
            if (initial_pids & {a.process.pid, b.process.pid} or a.status()["version"] != a_version
                    or b.status()["version"] != b_version or a.status()["pending"] or b.status()["pending"]):
                raise RuntimeError("Cold processes did not reopen the published versions")
            a.expect(CURRENT, "торты")
            b.expect(CURRENT, "мороженое")
            b.expect(PREVIOUS, "пироги")
            b.expect(TIMELINE, "пироги\nмороженое")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="new directory for two instances and transcript")
    parser.add_argument("--seed", type=int, choices=(7201, 7202, 7203), default=7201)
    args = parser.parse_args()
    run(args.run.resolve(), args.seed)


if __name__ == "__main__":
    main()
