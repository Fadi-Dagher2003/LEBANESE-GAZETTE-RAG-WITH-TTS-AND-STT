import json
import os
import uuid
import sqlite3
from datetime import datetime


CHAT_REGISTRY = "chats.json"
MEMORY_DB = "rag_memory.db"


# ============================================================
# REGISTRY (chats.json)
# ============================================================
def load_chats() -> dict:
    if not os.path.exists(CHAT_REGISTRY):
        return {}
    try:
        with open(CHAT_REGISTRY, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def save_chats(chats: dict):
    """Atomic write — prevents corrupted chats.json on crash."""
    tmp = CHAT_REGISTRY + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(chats, f, indent=2, ensure_ascii=False)
    os.replace(tmp, CHAT_REGISTRY)


def create_chat(
    title: str = "New Chat",
    embedding_model_key: str = None,
    collection_name: str = None,
    source_documents: list = None,
    llm_key: str = None,
) -> str:
    chats = load_chats()
    thread_id = str(uuid.uuid4())
    chats[thread_id] = {
        "title": title,
        "created": datetime.now().isoformat(),
        "embedding_model_key": embedding_model_key,
        "collection_name": collection_name,
        "source_documents": source_documents or [],
        "llm_key": llm_key,
    }
    save_chats(chats)
    return thread_id


def update_chat(thread_id: str, **kwargs):
    """Update any field of a chat (title, collection_name, etc)."""
    chats = load_chats()
    if thread_id in chats:
        chats[thread_id].update(kwargs)
        save_chats(chats)


def rename_chat(thread_id: str, new_title: str):
    update_chat(thread_id, title=new_title)


def get_chat_title(thread_id: str) -> str:
    chats = load_chats()
    return chats.get(thread_id, {}).get("title", "Untitled")


def get_chat_meta(thread_id: str) -> dict:
    chats = load_chats()
    return chats.get(thread_id, {})


# ============================================================
# HARD DELETE (registry + LangGraph memory)
# ============================================================
def _get_memory_tables(db_path: str) -> list[str]:
    """List every table in rag_memory.db that has a thread_id column."""
    if not os.path.exists(db_path):
        return []
    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [row[0] for row in cur.fetchall()]
        # Keep only tables that actually contain a thread_id column
        useful = []
        for t in tables:
            try:
                cur.execute(f"PRAGMA table_info({t})")
                cols = [row[1] for row in cur.fetchall()]
                if "thread_id" in cols:
                    useful.append(t)
            except sqlite3.OperationalError:
                continue
        conn.close()
        return useful
    except Exception:
        return []
    
def delete_chat(thread_id: str, db_path: str = MEMORY_DB):
    """Deletion disabled: does NOT touch chats.json or the database."""
    print(f"[delete_chat] ignored request for thread {thread_id}")
    return


def delete_chat1(thread_id: str, db_path: str = MEMORY_DB):
    """Delete a chat from BOTH the registry and LangGraph memory.

    Detects the actual SQLite tables by inspecting the schema,
    so this works across LangGraph versions.
    """
    # 1. Remove from chats.json
    chats = load_chats()
    chats.pop(thread_id, None)
    save_chats(chats)

    # 2. Remove from rag_memory.db
    if not os.path.exists(db_path):
        return

    tables = _get_memory_tables(db_path)
    if not tables:
        return

    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        for table in tables:
            try:
                cur.execute(f"DELETE FROM {table} WHERE thread_id = ?", (thread_id,))
            except sqlite3.OperationalError:
                pass  # some tables may be read-only or have different schema
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Warning: could not clean rag_memory.db: {e}")


def delete_all_chats(db_path: str = MEMORY_DB):
    """Wipe the registry and every LangGraph checkpoint."""
    if os.path.exists(CHAT_REGISTRY):
        os.remove(CHAT_REGISTRY)

    if not os.path.exists(db_path):
        return

    tables = _get_memory_tables(db_path)
    if not tables:
        return

    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        for table in tables:
            try:
                cur.execute(f"DELETE FROM {table}")
            except sqlite3.OperationalError:
                pass
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Warning: could not wipe rag_memory.db: {e}")