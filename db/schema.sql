-- ============================================================
-- Startup Funding Knowledge Graph — SQLite Schema
-- ============================================================

CREATE TABLE IF NOT EXISTS startups (
    id            INTEGER PRIMARY KEY,
    name          TEXT    NOT NULL,
    sector        TEXT    NOT NULL,
    city          TEXT    NOT NULL,
    founding_year INTEGER NOT NULL,
    description   TEXT
);

CREATE TABLE IF NOT EXISTS investors (
    id   INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    type TEXT NOT NULL   -- VC | PE | Accelerator | Angel | Sovereign Fund | Corporate
);

CREATE TABLE IF NOT EXISTS funding_rounds (
    id         INTEGER PRIMARY KEY,
    startup_id INTEGER NOT NULL REFERENCES startups(id),
    stage      TEXT    NOT NULL,  -- Pre-Seed | Seed | Series A | Series B | Series C | Series D | Series E
    amount_usd INTEGER NOT NULL,  -- in USD
    year       INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS investments (
    investor_id INTEGER NOT NULL REFERENCES investors(id),
    round_id    INTEGER NOT NULL REFERENCES funding_rounds(id),
    PRIMARY KEY (investor_id, round_id)
);

-- Useful views
CREATE VIEW IF NOT EXISTS v_funding_summary AS
SELECT
    s.name          AS startup,
    s.sector,
    s.city,
    s.founding_year,
    fr.stage,
    fr.amount_usd,
    fr.year         AS round_year,
    GROUP_CONCAT(i.name, ', ') AS investors
FROM startups s
JOIN funding_rounds fr ON s.id = fr.startup_id
JOIN investments inv    ON fr.id = inv.round_id
JOIN investors i        ON i.id = inv.investor_id
GROUP BY fr.id;
