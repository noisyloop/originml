"""Explicit local memory storage; no automatic fact extraction."""
import sqlite3
import re
from pathlib import Path

def _terms(text):
    return set(re.findall(r"\w+",text.casefold()))

class MemoryStore:
    def __init__(self,path="memory.sqlite3"):
        if str(path)!=":memory:":
            Path(path).parent.mkdir(parents=True,exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY, content TEXT NOT NULL,
            created TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY, session TEXT NOT NULL,
            role TEXT NOT NULL, content TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS session_messages ON messages(session,id);
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY, value TEXT NOT NULL);
        """)

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()

    def remember(self,content):
        if not content.strip():
            raise ValueError("Empty memory")
        with self.db:
            return self.db.execute("INSERT INTO memories(content) VALUES (?)",(content,)).lastrowid

    def memories(self):
        return [dict(r) for r in self.db.execute("SELECT * FROM memories ORDER BY id DESC")]

    def search(self,query,limit=5):
        if type(limit) is not int or limit<0:
            raise ValueError("Invalid limit")
        terms = _terms(query)
        ranked = [(len(terms & _terms(r["content"])),r) for r in self.memories()]
        ranked.sort(key=lambda pair:(pair[0],pair[1]["id"]),reverse=True)
        return [r for score,r in ranked if score][:limit]

    def edit(self,id,content):
        if not content.strip():
            raise ValueError("Empty memory")
        with self.db:
            return bool(self.db.execute("UPDATE memories SET content=? WHERE id=?",(content,id)).rowcount)

    def forget(self,id):
        with self.db:
            return bool(self.db.execute("DELETE FROM memories WHERE id=?",(id,)).rowcount)

    def append(self,session,role,content):
        if role not in ("user","assistant") or not session:
            raise ValueError("Invalid message")
        with self.db:
            self.db.execute("INSERT INTO messages(session,role,content) VALUES (?,?,?)",(session,role,content))

    def history(self,session,limit=10):
        if type(limit) is not int or limit<0:
            raise ValueError("Invalid limit")
        rows = self.db.execute("SELECT role,content FROM messages WHERE session=? ORDER BY id DESC LIMIT ?",(session,limit))
        return [dict(r) for r in reversed(list(rows))]

    def clear_history(self,session):
        with self.db:
            self.db.execute("DELETE FROM messages WHERE session=?",(session,))

    def set_setting(self,key,value):
        with self.db:
            self.db.execute("INSERT INTO settings VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",(key,value))

    def get_setting(self,key,default=""):
        row = self.db.execute("SELECT value FROM settings WHERE key=?",(key,)).fetchone()
        return row[0] if row else default
