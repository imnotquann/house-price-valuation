"""SQLite log of estimates and reported sale prices; this is what monitoring reads.

On Render's free tier the disk is wiped on every restart, so point PREDICTION_DB at a
mounted volume (or swap this module for Postgres) before relying on it.
"""
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

DB = Path(os.environ.get("PREDICTION_DB", Path(__file__).resolve().parents[1] / "logs" / "predictions.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id TEXT PRIMARY KEY, created_at TEXT, model_version TEXT, listing TEXT,
    estimate REAL, low_90 REAL, high_90 REAL, sold_price REAL, sold_at TEXT
)"""


def connect():
    DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB)
    con.execute(SCHEMA)
    return con


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save_prediction(pid, listing, result):
    with closing(connect()) as con, con:
        con.execute("INSERT INTO predictions VALUES (?,?,?,?,?,?,?,NULL,NULL)",
                    (pid, now(), result["model_version"], json.dumps(listing), result["estimate"], *result["range_90"]))


def save_sale(pid, price):
    with closing(connect()) as con, con:
        return con.execute("UPDATE predictions SET sold_price=?, sold_at=? WHERE id=?", (price, now(), pid)).rowcount > 0


def load_all():
    with closing(connect()) as con:
        con.row_factory = sqlite3.Row
        return [dict(r) for r in con.execute("SELECT * FROM predictions ORDER BY created_at")]
