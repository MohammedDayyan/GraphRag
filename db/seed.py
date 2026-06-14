"""
db/seed.py — Seed SQLite database from data/startups.json
"""

import sqlite3
import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
DB_PATH   = BASE_DIR / "db" / "database.db"
SCHEMA_PATH = BASE_DIR / "db" / "schema.sql"
DATA_PATH = BASE_DIR / "data" / "startups.json"


def seed():
    # Remove old DB if exists (clean slate)
    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Apply schema
    with open(SCHEMA_PATH, "r") as f:
        cursor.executescript(f.read())

    # Load seed data
    with open(DATA_PATH, "r") as f:
        data = json.load(f)

    # Insert startups
    for s in data["startups"]:
        cursor.execute(
            "INSERT INTO startups (id, name, sector, city, founding_year, description) VALUES (?,?,?,?,?,?)",
            (s["id"], s["name"], s["sector"], s["city"], s["founding_year"], s["description"])
        )

    # Insert investors
    for inv in data["investors"]:
        cursor.execute(
            "INSERT INTO investors (id, name, type) VALUES (?,?,?)",
            (inv["id"], inv["name"], inv["type"])
        )

    # Insert funding rounds
    for fr in data["funding_rounds"]:
        cursor.execute(
            "INSERT INTO funding_rounds (id, startup_id, stage, amount_usd, year) VALUES (?,?,?,?,?)",
            (fr["id"], fr["startup_id"], fr["stage"], fr["amount_usd"], fr["year"])
        )

    # Insert investments
    for inv in data["investments"]:
        cursor.execute(
            "INSERT OR IGNORE INTO investments (investor_id, round_id) VALUES (?,?)",
            (inv["investor_id"], inv["round_id"])
        )

    conn.commit()
    conn.close()

    # Stats
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    stats = {
        "startups":       cur.execute("SELECT COUNT(*) FROM startups").fetchone()[0],
        "investors":      cur.execute("SELECT COUNT(*) FROM investors").fetchone()[0],
        "funding_rounds": cur.execute("SELECT COUNT(*) FROM funding_rounds").fetchone()[0],
        "investments":    cur.execute("SELECT COUNT(*) FROM investments").fetchone()[0],
    }
    conn.close()
    return stats


if __name__ == "__main__":
    stats = seed()
    print("✅ Database seeded:")
    for k, v in stats.items():
        print(f"   {k}: {v} records")
