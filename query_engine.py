"""
query_engine.py — Execute SQL queries against the SQLite knowledge graph
"""

import sqlite3
from pathlib import Path
from typing import List, Dict, Any, Optional

DB_PATH = Path(__file__).parent / "db" / "database.db"

# Schema description injected into Groq prompts
SCHEMA_CONTEXT = """
SQLite database schema for Indian Startup Funding Knowledge Graph:

TABLE startups (
    id            INTEGER PRIMARY KEY,
    name          TEXT,      -- startup name (e.g. 'Zepto', 'CRED', 'Razorpay')
    sector        TEXT,      -- e.g. 'FinTech', 'EdTech', 'EV', 'Quick Commerce', 'AI', 'HealthTech', 'Logistics', 'E-Commerce', 'FoodTech', 'InsurTech', 'SpaceTech', 'D2C', 'AutoTech', 'HotelTech', 'HomeServices', 'Consumer Electronics'
    city          TEXT,      -- e.g. 'Bengaluru', 'Mumbai', 'Delhi', 'Gurugram', 'Chennai', 'Pune'
    founding_year INTEGER,
    description   TEXT
);

TABLE investors (
    id   INTEGER PRIMARY KEY,
    name TEXT,   -- e.g. 'Sequoia Capital India', 'Tiger Global Management', 'SoftBank Vision Fund', 'Y Combinator'
    type TEXT    -- 'VC' | 'PE' | 'Accelerator' | 'Sovereign Fund' | 'Corporate'
);

TABLE funding_rounds (
    id         INTEGER PRIMARY KEY,
    startup_id INTEGER REFERENCES startups(id),
    stage      TEXT,      -- 'Pre-Seed' | 'Seed' | 'Series A' | 'Series B' | 'Series C' | 'Series D' | 'Series E'
    amount_usd INTEGER,   -- amount in USD (e.g. 50000000 = $50M)
    year       INTEGER    -- year of the round (2013-2024)
);

TABLE investments (
    investor_id INTEGER REFERENCES investors(id),
    round_id    INTEGER REFERENCES funding_rounds(id)
);

VIEW v_funding_summary:
    columns: startup, sector, city, founding_year, stage, amount_usd, round_year, investors

IMPORTANT SQL RULES:
- Always use table aliases for clarity
- For investor names, use LIKE with % for fuzzy matching
- amount_usd stores raw USD (divide by 1000000 to show in millions)
- Use ROUND(amount_usd/1000000.0, 1) to show amounts in $M
- JOIN investments inv ON fr.id = inv.round_id JOIN investors i ON i.id = inv.investor_id to get investor names
- Use GROUP_CONCAT(DISTINCT i.name, ', ') to list multiple investors per round
- Always GROUP BY fr.id when joining investments to avoid duplicate rows
"""


def get_connection() -> sqlite3.Connection:
    """Return a database connection with row_factory for dict-like access."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def run_query(sql: str) -> List[Dict[str, Any]]:
    """
    Execute a SQL query and return results as a list of dicts.
    Returns an error dict on failure.
    """
    sql = sql.strip()
    # Strip markdown code fences if Groq wraps the SQL
    if sql.startswith("```"):
        lines = sql.split("\n")
        sql = "\n".join(l for l in lines if not l.startswith("```")).strip()

    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute(sql)
        rows = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return rows
    except sqlite3.Error as e:
        return [{"error": str(e), "sql": sql}]


def get_db_stats() -> Dict[str, int]:
    """Return row counts for all tables."""
    conn = get_connection()
    cur = conn.cursor()
    stats = {
        "startups":       cur.execute("SELECT COUNT(*) FROM startups").fetchone()[0],
        "investors":      cur.execute("SELECT COUNT(*) FROM investors").fetchone()[0],
        "funding_rounds": cur.execute("SELECT COUNT(*) FROM funding_rounds").fetchone()[0],
        "investments":    cur.execute("SELECT COUNT(*) FROM investments").fetchone()[0],
    }
    conn.close()
    return stats


def get_all_sectors() -> List[str]:
    conn = get_connection()
    rows = conn.execute("SELECT DISTINCT sector FROM startups ORDER BY sector").fetchall()
    conn.close()
    return [r[0] for r in rows]


def get_all_cities() -> List[str]:
    conn = get_connection()
    rows = conn.execute("SELECT DISTINCT city FROM startups ORDER BY city").fetchall()
    conn.close()
    return [r[0] for r in rows]
