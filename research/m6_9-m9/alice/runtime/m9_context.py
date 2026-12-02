"""Durable owner-scoped dialogue inbox, active context and acknowledged episode archive."""
from __future__ import annotations

from contextlib import closing, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3

from alice.memory.neural import MemoryAccessError, MemoryCapacityError, MemoryCompatibilityError


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def private_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.is_symlink() or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077:
        raise MemoryAccessError(f"Runtime directory must be private to this OS user: {path}")
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return path


def packed(data):
    return json.dumps(data, separators=(",", ":"), sort_keys=True, ensure_ascii=False, allow_nan=False)


def verified_source(row):
    body = row["body"]
    if not isinstance(body, str) or digest(body) != row["digest"]:
        raise MemoryCompatibilityError("Active source differs from its accepted delivery digest")
    return body


def verified_reply(row, event_id):
    serialized = row["reply"]
    if not isinstance(serialized, str) or digest(serialized) != row["reply_sha256"]:
        raise MemoryCompatibilityError("Active reply differs from its committed digest")
    reply = json.loads(serialized)
    if not isinstance(reply, dict) or reply.get("event_id") != event_id:
        raise MemoryCompatibilityError("Reply differs from the accepted delivery ID")
    return reply


@contextmanager
def connection(path):
    if path.is_symlink():
        raise MemoryAccessError("Unexpected dialogue database symlink")
    with closing(sqlite3.connect(path, timeout=5)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA synchronous=FULL")
        with db:
            yield db


class DialogueJournal:
    def __init__(self, root, scope, abi):
        folder = private_dir(private_dir(root) / digest(scope))
        self.scope = scope
        # One executive owns this scope. A killed process releases the lease in the kernel.
        self.lease = os.open(folder, os.O_DIRECTORY)
        self.live = folder / "active.sqlite3"
        self.archive = folder / "episodes.sqlite3"
        try:
            fcntl.flock(self.lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with connection(self.live) as db:
                db.executescript("""
                    CREATE TABLE IF NOT EXISTS identity (scope TEXT, abi TEXT);
                    CREATE TABLE IF NOT EXISTS turns (
                        seq INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, digest TEXT NOT NULL,
                        body TEXT, reply TEXT, archived INTEGER NOT NULL DEFAULT 0, archive_sha256 TEXT,
                        no_write TEXT, write_intent TEXT, reply_sha256 TEXT);
                    CREATE INDEX IF NOT EXISTS active ON turns(archived,seq);
                """)
                db.execute("BEGIN IMMEDIATE")
                columns = {r["name"] for r in db.execute("PRAGMA table_info(turns)")}
                if "archive_sha256" not in columns:
                    db.execute("ALTER TABLE turns ADD COLUMN archive_sha256 TEXT")
                if "no_write" not in columns:
                    db.execute("ALTER TABLE turns ADD COLUMN no_write TEXT")
                if "write_intent" not in columns:
                    db.execute("ALTER TABLE turns ADD COLUMN write_intent TEXT")
                if "reply_sha256" not in columns:
                    db.execute("ALTER TABLE turns ADD COLUMN reply_sha256 TEXT")
                    db.create_function("hash_reply", 1, digest, deterministic=True)
                    db.execute("UPDATE turns SET reply_sha256=hash_reply(reply) WHERE archived=0 AND reply IS NOT NULL")
                identities = [tuple(row) for row in db.execute("SELECT scope,abi FROM identity")]
                if not identities:
                    db.execute("INSERT INTO identity VALUES(?,?)", (scope, abi))
                elif identities != [(scope, abi)]:
                    raise MemoryCompatibilityError("Dialogue owner or neural ABI changed")
            os.fsync(self.lease)
        except BaseException:
            self.close()
            raise

    def close(self):
        os.close(self.lease)

    def enqueue(self, event_id, text, max_pending, max_live, admit=None):
        fingerprint = digest(text)
        with connection(self.live) as db:
            row = db.execute("SELECT digest FROM turns WHERE id=?", (event_id,)).fetchone()
            if row:
                if row[0] != fingerprint:
                    raise MemoryCompatibilityError("Event ID reused with different user text")
                return
            live, pending = db.execute(
                "SELECT count(*),count(*) FILTER (WHERE reply IS NULL) FROM turns WHERE archived=0"
            ).fetchone()
            if pending >= max_pending or live >= max_live:
                raise MemoryCapacityError("Dialogue inbox is full; retry delivery with the same ID")
            if admit is not None:
                admit(text)
            db.execute("INSERT INTO turns(id,digest,body) VALUES(?,?,?)", (event_id, fingerprint, text))

    def pending(self):
        with connection(self.live) as db:
            return list(db.execute(
                "SELECT id,body,digest,no_write,write_intent FROM turns WHERE archived=0 AND reply IS NULL ORDER BY seq"
            ))

    def record_no_write(self, event_id, fingerprint, reason):
        if reason not in ("no_observation", "value_exceeds_memory_capacity"):
            raise ValueError("Invalid no-write decision")
        with connection(self.live) as db:
            updated = db.execute("""UPDATE turns SET no_write=? WHERE id=? AND digest=? AND archived=0
                                    AND reply IS NULL AND write_intent IS NULL AND (no_write IS NULL OR no_write=?)""",
                                 (reason, event_id, fingerprint, reason))
            if updated.rowcount != 1:
                raise MemoryCompatibilityError("No-write decision differs from its pending delivery")

    def prepare_write(self, event_id, fingerprint, ticket):
        serialized = packed(ticket)
        with connection(self.live) as db:
            updated = db.execute("""UPDATE turns SET write_intent=? WHERE id=? AND digest=? AND archived=0
                                    AND reply IS NULL AND no_write IS NULL AND (write_intent IS NULL OR write_intent=?)""",
                                 (serialized, event_id, fingerprint, serialized))
            if updated.rowcount != 1:
                raise MemoryCompatibilityError("Prepared write differs from its pending delivery")

    def history(self, limit):
        recent = []
        with connection(self.live) as db:
            for turn in db.execute("""SELECT id,body,digest,reply,reply_sha256 FROM turns
                                      WHERE archived=0 AND reply IS NOT NULL ORDER BY seq DESC"""):
                if len(recent) == limit:
                    break
                reply = verified_reply(turn, turn["id"])
                if reply.get("error") is None:
                    recent.append((verified_source(turn), reply["text"]))
        result = []
        for source, response in reversed(recent):
            result.extend(({"role": "user", "content": source}, {"role": "assistant", "content": response}))
        return result

    def complete(self, event_id, reply):
        if not isinstance(reply, dict) or reply.get("event_id") != event_id:
            raise MemoryCompatibilityError("Reply differs from the accepted delivery ID")
        serialized = packed(reply)
        with connection(self.live) as db:
            updated = db.execute("""UPDATE turns SET reply=?,reply_sha256=?,no_write=NULL,write_intent=NULL
                                    WHERE id=? AND archived=0 AND reply IS NULL""",
                                 (serialized, digest(serialized), event_id))
            if updated.rowcount != 1:
                raise RuntimeError("Missing pending dialogue turn")

    def result(self, event_id):
        with connection(self.live) as db:
            row = db.execute("SELECT archived,body,reply,reply_sha256,digest,seq,archive_sha256 FROM turns WHERE id=?",
                             (event_id,)).fetchone()
        if row is None:
            return None
        if not row["archived"]:
            verified_source(row)
            return verified_reply(row, event_id) if row["reply"] is not None else None
        raw = self._archived(event_id)
        if row["archive_sha256"] and row["archive_sha256"] != digest(raw):
            raise MemoryCompatibilityError("Archived reply differs from the acknowledged episode digest")
        episode = json.loads(raw)
        if (episode.get("scope") != self.scope or episode["event_id"] != event_id
                or episode["sequence"] != row["seq"] or episode["source_sha256"] != row["digest"]
                or digest(episode["source"]) != row["digest"] or episode["reply"]["event_id"] != event_id):
            raise MemoryCompatibilityError("Archived reply differs from its owner or source event")
        return episode["reply"]

    def _archived(self, event_id):
        with connection(self.archive) as db:
            row = db.execute("SELECT episode,sha FROM episodes WHERE id=?", (event_id,)).fetchone()
        if row is None or digest(row["episode"]) != row["sha"]:
            raise IOError("Durable episode readback failed")
        return row["episode"]

    def prune(self, retain):
        """A FULL-synchronous archive commit and exact readback precede active eviction."""
        with connection(self.live) as db:
            stale = list(db.execute(
                """SELECT id,seq,body,digest,reply,reply_sha256 FROM turns WHERE archived=0 AND reply IS NOT NULL
                   ORDER BY seq DESC LIMIT -1 OFFSET ?""", (retain,)
            ))
        for row in reversed(stale):
            episode = packed({"schema": "alice.dialogue-episode.v1", "scope": self.scope,
                              "event_id": row["id"], "sequence": row["seq"], "source": verified_source(row),
                              "source_role": "user", "reply_role": "assistant",
                              "source_sha256": row["digest"], "reply": verified_reply(row, row["id"])})
            with connection(self.archive) as db:
                db.execute("CREATE TABLE IF NOT EXISTS episodes(id TEXT PRIMARY KEY,episode TEXT,sha TEXT)")
                db.execute("INSERT OR IGNORE INTO episodes VALUES(?,?,?)", (row["id"], episode, digest(episode)))
            os.fsync(self.lease)
            if self._archived(row["id"]) != episode:
                raise IOError("Episode differs from its active source")
            with connection(self.live) as db:
                fingerprint = digest(episode)
                updated = db.execute("""UPDATE turns SET archived=1,archive_sha256=?,body=NULL,reply=NULL,reply_sha256=NULL
                                        WHERE id=? AND seq=? AND archived=0 AND body=? AND digest=? AND reply=? AND reply_sha256=?""",
                                     (fingerprint, row["id"], row["seq"], row["body"], row["digest"],
                                      row["reply"], row["reply_sha256"]))
                if not updated.rowcount:
                    ack = db.execute("SELECT archived,archive_sha256 FROM turns WHERE id=?", (row["id"],)).fetchone()
                    if ack is None or tuple(ack) != (1, fingerprint):
                        raise MemoryCompatibilityError("Active episode changed before archive acknowledgement")

    def status(self):
        with connection(self.live) as db:
            active = [row[0] for row in db.execute("SELECT id FROM turns WHERE archived=0 ORDER BY seq")]
            archived = db.execute("SELECT count(*) FROM turns WHERE archived=1").fetchone()[0]
            pending = db.execute("SELECT count(*) FROM turns WHERE archived=0 AND reply IS NULL").fetchone()[0]
        return {"active_ids": active, "archived": archived, "inbox": pending}
