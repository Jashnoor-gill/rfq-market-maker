"""SQLite audit trail and durable per-session action deduplication."""
import json
import sqlite3
import uuid


def encode(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True)


class Store:
    def __init__(self, path):
        self.session_id = uuid.uuid4().hex
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA journal_mode=WAL")
        # WAL + NORMAL survives process crashes; only an OS crash can lose the last commits.
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS events (
                seq INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
                recipient TEXT NOT NULL, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS actions (
                session_id TEXT, dealer_id TEXT, action_id TEXT,
                request TEXT NOT NULL, response TEXT NOT NULL,
                PRIMARY KEY(session_id, dealer_id, action_id));
            CREATE TABLE IF NOT EXISTS accounts (
                session_id TEXT, dealer_id TEXT, payload TEXT NOT NULL,
                PRIMARY KEY(session_id, dealer_id));
        """)

    def lookup(self, name, action_id):
        row = self.db.execute(
            "SELECT request,response FROM actions WHERE session_id=? AND dealer_id=? AND action_id=?",
            (self.session_id, name, action_id),
        ).fetchone()
        return (json.loads(row[0]), json.loads(row[1])) if row else None

    def commit(self, events, accounts=None, action=None):
        result = []
        with self.db:
            for name, account in (accounts or {}).items():
                self.db.execute("INSERT OR REPLACE INTO accounts VALUES (?,?,?)",
                                (self.session_id, name, encode(account)))
            if action:
                name, action_id, request, response = action
                self.db.execute("INSERT INTO actions VALUES (?,?,?,?,?)",
                                (self.session_id, name, action_id, encode(request), encode(response)))
            for recipient, payload in events:
                cursor = self.db.execute("INSERT INTO events(session_id,recipient,payload) VALUES (?,?,?)",
                                         (self.session_id, recipient, encode(payload)))
                result.append((recipient, {**payload, "seq": cursor.lastrowid,
                                            "session_id": self.session_id}))
        return result

    def close(self):
        self.db.close()
