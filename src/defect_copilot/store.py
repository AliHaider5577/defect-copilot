"""SQLite store for structured data: the incident history and the log of every inspection.

Structured questions ("how many flips on MN-2 in November?") are answered with SQL, not RAG:
SQL counts and filters exactly, a vector search can't.

Safety: the LLM never gets write access. Its free-form SQL tool opens the database READ-ONLY and accepts a single
SELECT statement only. Writing (logging an inspection) is done by our own code.
"""

from __future__ import annotations

import csv
import json
import re
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS incidents (
    incident_id TEXT PRIMARY KEY, date TEXT, line TEXT, product TEXT, defect_type TEXT,
    root_cause TEXT, action TEXT, manual_section TEXT, downtime_min INTEGER);
CREATE TABLE IF NOT EXISTS inspections (
    id INTEGER PRIMARY KEY AUTOINCREMENT, time TEXT, line TEXT, product TEXT, image TEXT,
    score REAL, threshold REAL, verdict TEXT, defect_type TEXT, severity TEXT, report_json TEXT);
"""

SCHEMA_FOR_LLM = """Table incidents(incident_id, date 'YYYY-MM-DD', line, product, defect_type, root_cause, action,
manual_section, downtime_min). Table inspections(id, time 'YYYY-MM-DD HH:MM:SS', line, product, image, score,
threshold, verdict 'PASS'|'DEFECT', defect_type, severity)."""


class Store:
    def __init__(self, db_path: str | Path, incidents_csv: str | Path | None = None):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._rw() as con:
            con.executescript(SCHEMA)
            n = con.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]
            if n == 0 and incidents_csv:
                with open(incidents_csv) as f:
                    rows = list(csv.DictReader(f))
                con.executemany(
                    "INSERT INTO incidents VALUES (:incident_id,:date,:line,:product,:defect_type,:root_cause,"
                    ":action,:manual_section,:downtime_min)", rows)

    def _rw(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _ro(self) -> sqlite3.Connection:
        return sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)

    def today(self) -> str:
        """The demo's 'today' = the last date in the incident log, so results don't depend on when you run it."""
        with self._ro() as con:
            return con.execute("SELECT MAX(date) FROM incidents").fetchone()[0]

    # ----- fixed, parameterised queries (safe and predictable) -----
    def incident_summary(self, product: str, defect_type: str | None = None, line: str | None = None,
                         days: int = 90) -> dict:
        since = (datetime.fromisoformat(self.today()) - timedelta(days=days)).date().isoformat()
        where, args = ["product = ?", "date >= ?"], [product, since]
        if defect_type:
            where.append("defect_type = ?")
            args.append(defect_type)
        if line:
            where.append("line = ?")
            args.append(line)
        w = " AND ".join(where)
        with self._ro() as con:
            total, downtime, last = con.execute(
                f"SELECT COUNT(*), COALESCE(SUM(downtime_min),0), MAX(date) FROM incidents WHERE {w}", args).fetchone()
            by_type = dict(con.execute(f"SELECT defect_type, COUNT(*) FROM incidents WHERE {w} "
                                       "GROUP BY defect_type ORDER BY 2 DESC", args).fetchall())
            by_line = dict(con.execute(f"SELECT line, COUNT(*) FROM incidents WHERE {w} "
                                       "GROUP BY line ORDER BY 2 DESC", args).fetchall())
            causes = [{"root_cause": c, "count": n, "manual_section": s} for c, n, s in con.execute(
                f"SELECT root_cause, COUNT(*), manual_section FROM incidents WHERE {w} "
                "GROUP BY root_cause ORDER BY 2 DESC LIMIT 3", args).fetchall()]
        return {"product": product, "defect_type": defect_type, "line": line, "period": f"{since} to {self.today()}",
                "incidents": total, "downtime_min": downtime, "last_incident": last,
                "by_type": by_type, "by_line": by_line, "top_root_causes": causes}

    def recent_incidents(self, product: str | None = None, defect_type: str | None = None, line: str | None = None,
                         n: int = 5) -> list[dict]:
        where, args = ["1=1"], []
        for col, val in (("product", product), ("defect_type", defect_type), ("line", line)):
            if val:
                where.append(f"{col} = ?")
                args.append(val)
        with self._ro() as con:
            con.row_factory = sqlite3.Row
            rows = con.execute(f"SELECT * FROM incidents WHERE {' AND '.join(where)} "
                               "ORDER BY date DESC LIMIT ?", args + [int(n)]).fetchall()
        return [dict(r) for r in rows]

    # ----- inspection log (written by our code, never by the LLM) -----
    def log_inspection(self, line: str, product: str, image: str, score: float, threshold: float, verdict: str,
                       defect_type: str | None = None, severity: str | None = None, report: dict | None = None,
                       time: str | None = None) -> int:
        time = time or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._rw() as con:
            cur = con.execute("INSERT INTO inspections (time,line,product,image,score,threshold,verdict,defect_type,"
                              "severity,report_json) VALUES (?,?,?,?,?,?,?,?,?,?)",
                              (time, line, product, image, score, threshold, verdict, defect_type, severity,
                               json.dumps(report, default=str) if report else None))
            return cur.lastrowid

    def recent_flags(self, line: str, defect_type: str, hours: int = 8, now: str | None = None) -> int:
        """How many times this defect type was flagged on this line in the last `hours` (rule QP-03)."""
        now_dt = datetime.fromisoformat(now) if now else datetime.now()
        since = (now_dt - timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")
        with self._ro() as con:
            return con.execute("SELECT COUNT(*) FROM inspections WHERE line=? AND defect_type=? AND verdict='DEFECT' "
                               "AND time >= ?", (line, defect_type, since)).fetchone()[0]

    # ----- free-form SQL for the agent: read-only, SELECT only -----
    def run_select(self, sql: str, max_rows: int = 50) -> dict:
        s = sql.strip().rstrip(";").strip()
        if ";" in s:
            return {"error": "Only one statement is allowed."}
        if not re.match(r"(?is)^\s*(select|with)\b", s):
            return {"error": "Only SELECT queries are allowed. The database is read-only for the assistant."}
        try:
            with self._ro() as con:  # even if a write slipped through, a read-only connection refuses it
                cur = con.execute(s)
                cols = [d[0] for d in cur.description] if cur.description else []
                rows = cur.fetchmany(max_rows + 1)
        except sqlite3.Error as e:
            return {"error": f"SQL error: {e}"}
        return {"columns": cols, "rows": [list(r) for r in rows[:max_rows]], "truncated": len(rows) > max_rows}
