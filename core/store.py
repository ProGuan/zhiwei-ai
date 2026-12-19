"""本地存储：SQLite 保存会话与消息，聊天记录可一键导出为训练语料。

数据库文件位于 work/zhiwei.db，纯本地文件，不监听任何端口。
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

from . import corpus as C
from . import paths as P

_lock = threading.RLock()
_conn: sqlite3.Connection | None = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL DEFAULT '新对话',
    model TEXT DEFAULT '',
    created REAL,
    updated REAL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conv_id INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created REAL,
    FOREIGN KEY(conv_id) REFERENCES conversations(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_msg_conv ON messages(conv_id);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
"""


def db() -> sqlite3.Connection:
    global _conn
    with _lock:
        if _conn is None:
            P.ensure_dirs()
            _conn = sqlite3.connect(str(P.DB_FILE), check_same_thread=False)
            _conn.row_factory = sqlite3.Row
            _conn.execute("PRAGMA foreign_keys = ON")
            _conn.executescript(SCHEMA)
            _conn.commit()
        return _conn


def close():
    global _conn
    with _lock:
        if _conn is not None:
            _conn.commit()
            _conn.close()
            _conn = None


# ---------------- 会话 ----------------
def create_conversation(title: str = "新对话", model: str = "") -> int:
    now = time.time()
    with _lock:
        cur = db().execute(
            "INSERT INTO conversations(title, model, created, updated) VALUES(?,?,?,?)",
            (title, model, now, now),
        )
        db().commit()
        return int(cur.lastrowid)


def list_conversations() -> list[dict]:
    with _lock:
        rows = db().execute(
            "SELECT c.id, c.title, c.model, c.updated,"
            " (SELECT COUNT(*) FROM messages m WHERE m.conv_id=c.id) AS n "
            "FROM conversations c ORDER BY c.updated DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def rename_conversation(cid: int, title: str):
    with _lock:
        db().execute("UPDATE conversations SET title=?, updated=? WHERE id=?", (title, time.time(), cid))
        db().commit()


def delete_conversation(cid: int):
    with _lock:
        db().execute("DELETE FROM messages WHERE conv_id=?", (cid,))
        db().execute("DELETE FROM conversations WHERE id=?", (cid,))
        db().commit()


def clear_all_conversations():
    with _lock:
        db().execute("DELETE FROM messages")
        db().execute("DELETE FROM conversations")
        db().commit()


# ---------------- 消息 ----------------
def add_message(cid: int, role: str, content: str, model: str = "") -> int:
    now = time.time()
    with _lock:
        cur = db().execute(
            "INSERT INTO messages(conv_id, role, content, created) VALUES(?,?,?,?)",
            (cid, role, content, now),
        )
        if model:
            db().execute("UPDATE conversations SET model=?, updated=? WHERE id=?", (model, now, cid))
        else:
            db().execute("UPDATE conversations SET updated=? WHERE id=?", (now, cid))
        db().commit()
        return int(cur.lastrowid)


def get_messages(cid: int) -> list[dict]:
    with _lock:
        rows = db().execute(
            "SELECT id, role, content, created FROM messages WHERE conv_id=? ORDER BY id ASC", (cid,)
        ).fetchall()
    return [dict(r) for r in rows]


def history_pairs(cid: int) -> list[tuple[str, str]]:
    return [(m["role"], m["content"]) for m in get_messages(cid)]


def delete_last_assistant(cid: int):
    with _lock:
        row = db().execute(
            "SELECT id FROM messages WHERE conv_id=? AND role='assistant' ORDER BY id DESC LIMIT 1", (cid,)
        ).fetchone()
        if row:
            db().execute("DELETE FROM messages WHERE id=?", (row["id"],))
            db().commit()


# ---------------- 设置 ----------------
def set_setting(key: str, value) -> None:
    with _lock:
        db().execute(
            "INSERT INTO settings(key, value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, json.dumps(value, ensure_ascii=False)),
        )
        db().commit()


def get_setting(key: str, default=None):
    with _lock:
        row = db().execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    if not row:
        return default
    try:
        return json.loads(row["value"])
    except Exception:
        return default


def all_settings() -> dict:
    with _lock:
        rows = db().execute("SELECT key, value FROM settings").fetchall()
    out = {}
    for r in rows:
        try:
            out[r["key"]] = json.loads(r["value"])
        except Exception:
            out[r["key"]] = r["value"]
    return out


# ---------------- 语料导出 ----------------
def export_chat_to_corpus(cids: list[int] | None = None, target: str | Path | None = None) -> dict:
    """把本机聊天记录追加进用户语料库，实现"越聊越聪明"的闭环。"""
    target = Path(target) if target else P.USER_CORPUS
    target.parent.mkdir(parents=True, exist_ok=True)
    if cids is None:
        cids = [c["id"] for c in list_conversations()]

    convs: C.Conversations = []
    for cid in cids:
        msgs = get_messages(cid)
        conv: C.Conversation = []
        for m in msgs:
            if m["role"] in ("user", "assistant") and m["content"].strip():
                conv.append((m["role"], m["content"].strip()))
        if any(r == "assistant" for r, _ in conv):
            convs.append(conv)

    existing, _ = C.load_corpus(target) if target.exists() else ([], [])
    merged = C.merge_convs(existing, convs)
    merged, dropped = C.dedupe(merged)
    C.save_corpus(merged, target)
    return {"added": len(convs), "total": len(merged), "dropped": dropped, "path": str(target)}


def corpus_summary() -> dict:
    out = {}
    for label, path in (("内置语料", P.SEED_CORPUS), ("我的语料", P.USER_CORPUS)):
        if Path(path).exists():
            convs, _ = C.load_corpus(path)
            out[label] = {"file": str(path), **C.stats(convs)}
        else:
            out[label] = {"file": str(path), "conversations": 0, "turns": 0, "chars": 0}
    return out
