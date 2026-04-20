# db.py
# SQLite logging for everything that goes through the system
# I used SQLite because it needs zero setup - just a file, no server needed
# threading.Lock() is needed because FastAPI runs async and we don't want race conditions

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "sentinel.db"

# lock to prevent multiple threads writing at the same time
# without this I was getting "database is locked" errors
_lock = threading.Lock()

# SQL to create the tables if they don't exist yet
# I put this as a string constant so it runs on startup
_CREATE_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS classify_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TEXT    NOT NULL,
    text        TEXT    NOT NULL,
    source      TEXT    NOT NULL DEFAULT 'unknown',
    label       INTEGER NOT NULL,
    score       REAL    NOT NULL,
    attack_type TEXT    NOT NULL,
    latency_ms  REAL    NOT NULL
);

CREATE TABLE IF NOT EXISTS drift_log (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp    TEXT NOT NULL,
    session_id   TEXT NOT NULL DEFAULT 'default',
    model_id     TEXT NOT NULL DEFAULT 'unknown',
    prompt       TEXT NOT NULL,
    response     TEXT NOT NULL,
    similarity   REAL NOT NULL,
    ewma         REAL NOT NULL,
    cusum        REAL NOT NULL,
    zscore       REAL NOT NULL DEFAULT 0.0,
    ewma_alert   INTEGER NOT NULL DEFAULT 0,
    cusum_alert  INTEGER NOT NULL DEFAULT 0,
    zscore_alert INTEGER NOT NULL DEFAULT 0,
    alert_level  TEXT NOT NULL DEFAULT 'OK'
);

CREATE INDEX IF NOT EXISTS idx_classify_ts  ON classify_log(timestamp);
CREATE INDEX IF NOT EXISTS idx_classify_lbl ON classify_log(label);
CREATE INDEX IF NOT EXISTS idx_drift_ts     ON drift_log(timestamp);
CREATE INDEX IF NOT EXISTS idx_drift_level  ON drift_log(alert_level);
"""


def open_db():
    # opens the database file and creates tables if they don't exist
    # check_same_thread=False needed because FastAPI shares the connection across threads
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(_CREATE_TABLES_SQL)
    conn.commit()
    return conn


# reuse the same connection instead of opening a new one each time
_conn = None


def get_conn():
    global _conn
    if _conn is None:
        print(f"[db] Opening database at {DB_PATH}")
        _conn = open_db()
    return _conn


def log_classify(text, source, label, score, attack_type, latency_ms):
    # saves a classification result to the DB
    # fire-and-forget from the API - errors here shouldn't break the response
    ts = datetime.now(timezone.utc).isoformat()
    with _lock:
        conn = get_conn()
        cur = conn.execute(
            """INSERT INTO classify_log
               (timestamp, text, source, label, score, attack_type, latency_ms)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (ts, text, source, label, round(score, 6), attack_type, round(latency_ms, 2)),
        )
        conn.commit()
        return cur.lastrowid


def log_drift(session_id, model_id, prompt, response,
              similarity, ewma, cusum, zscore,
              ewma_alert, cusum_alert, zscore_alert, alert_level):
    # saves a drift monitoring event to the DB
    # truncate prompt/response to 500 chars so the DB doesn't get too big
    ts = datetime.now(timezone.utc).isoformat()
    with _lock:
        conn = get_conn()
        cur = conn.execute(
            """INSERT INTO drift_log
               (timestamp, session_id, model_id, prompt, response,
                similarity, ewma, cusum, zscore,
                ewma_alert, cusum_alert, zscore_alert, alert_level)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                ts, session_id, model_id,
                prompt[:500], response[:500],
                round(similarity, 6), round(ewma, 6),
                round(cusum, 6), round(zscore, 6),
                int(ewma_alert), int(cusum_alert), int(zscore_alert),
                alert_level,
            ),
        )
        conn.commit()
        return cur.lastrowid


def fetch_classify_log(n=100):
    # returns the last n rows from classify_log, newest first
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM classify_log ORDER BY id DESC LIMIT ?", (n,)
    ).fetchall()

    result = []
    for r in rows:
        result.append(dict(r))
    return result


def fetch_drift_log(n=200):
    # returns the last n rows from drift_log, newest first
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM drift_log ORDER BY id DESC LIMIT ?", (n,)
    ).fetchall()

    result = []
    for r in rows:
        result.append(dict(r))
    return result


def clear_classify_history():
    # deletes all rows from classify_log
    # used by the "Clear Log" button in the dashboard
    with _lock:
        conn = get_conn()
        cur = conn.execute("DELETE FROM classify_log")
        conn.commit()
        deletedCount = cur.rowcount
        print(f"[db] Cleared {deletedCount} rows from classify_log")
        return deletedCount


def clear_drift_history():
    # deletes all rows from drift_log
    with _lock:
        conn = get_conn()
        cur = conn.execute("DELETE FROM drift_log")
        conn.commit()
        deletedCount = cur.rowcount
        print(f"[db] Cleared {deletedCount} rows from drift_log")
        return deletedCount


def fetch_stats():
    # aggregate stats for the dashboard header metrics
    conn = get_conn()

    total_classified = conn.execute("SELECT COUNT(*) FROM classify_log").fetchone()[0]
    total_unsafe = conn.execute(
        "SELECT COUNT(*) FROM classify_log WHERE label = 1"
    ).fetchone()[0]

    total_drift = conn.execute("SELECT COUNT(*) FROM drift_log").fetchone()[0]

    # count each alert level separately
    alertCounts = {}
    for level in ("OK", "INFO", "WARNING", "CRITICAL"):
        cnt = conn.execute(
            "SELECT COUNT(*) FROM drift_log WHERE alert_level = ?", (level,)
        ).fetchone()[0]
        alertCounts[level] = cnt

    if total_classified > 0:
        unsafeRate = round(total_unsafe / total_classified, 4)
    else:
        unsafeRate = 0.0

    return {
        "classify_total": total_classified,
        "classify_unsafe": total_unsafe,
        "unsafe_rate": unsafeRate,
        "drift_total": total_drift,
        "alert_counts": alertCounts,
    }
