"""
Prediction Store (append-only)
================================

Why append-only matters here
-----------------------------
The entire point of this package is to let the answer to "can an LLM pick
stocks?" be no. That claim is only credible if the prediction log cannot be
quietly edited after the fact. A store that lets you UPDATE a thesis's
direction or confidence once you know how the ticker actually moved is not
a prediction log -- it is a place to write down what you wish you had
predicted, discovered retroactively. Every backtest-fraud story worth
telling involves exactly this move, usually unintentional: a parameter
tweaked, a trade timestamp nudged, a losing call quietly reworded.

So the schema draws a hard line: the columns holding the thesis itself
(direction, confidence, claims, evidence, ...) are written once, at
`log_thesis()` time, and never touched again by any function in this
module. The only mutation this module permits is `mark_resolved()`, and it
only ever fills in the *outcome* columns (`realized_return`, `correct`,
`resolved_at`), which start NULL and can be set exactly once per row. Once
an outcome is recorded, `mark_resolved()` refuses to overwrite it -- if you
need to correct a scoring bug, that is a reason to add a new row or a
separate audit table, not to mutate history.

This is "append-only in spirit" rather than enforced by a database
constraint (SQLite makes UPDATE-proofing a single column awkward without a
trigger), but the module's public API never exposes a way to touch a
thesis's content column, and `mark_resolved` is the only function that
issues an UPDATE at all.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS theses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    as_of TEXT NOT NULL,
    horizon_days INTEGER NOT NULL,
    direction TEXT NOT NULL,
    confidence REAL NOT NULL,
    expected_move_pct REAL NOT NULL,
    key_claims TEXT NOT NULL,
    risks TEXT NOT NULL,
    evidence TEXT NOT NULL,
    analyst_name TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    logged_at TEXT NOT NULL,
    realized_return REAL,
    correct INTEGER,
    resolved_at TEXT
)
"""

INDEX_STATEMENTS = (
    "CREATE INDEX IF NOT EXISTS idx_theses_ticker ON theses(ticker)",
    "CREATE INDEX IF NOT EXISTS idx_theses_analyst ON theses(analyst_name)",
    "CREATE INDEX IF NOT EXISTS idx_theses_as_of ON theses(as_of)",
)


def get_connection(db_path) -> sqlite3.Connection:
    """
    Open a SQLite connection and ensure the theses table exists.

    Args:
        db_path: Path to the SQLite database file (":memory:" for an
            ephemeral in-process database, useful in tests).

    Returns:
        sqlite3.Connection with row_factory set to sqlite3.Row.
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute(SCHEMA)
    for stmt in INDEX_STATEMENTS:
        conn.execute(stmt)
    conn.commit()
    return conn


def log_thesis(conn: sqlite3.Connection, thesis) -> int:
    """
    Append a thesis to the log. This is the only way content ever enters
    the table -- there is no corresponding "update_thesis".

    Args:
        conn: Open connection from get_connection().
        thesis: A schema.Thesis instance.

    Returns:
        The row id of the newly inserted thesis.
    """
    cursor = conn.execute(
        """
        INSERT INTO theses (
            ticker, as_of, horizon_days, direction, confidence,
            expected_move_pct, key_claims, risks, evidence,
            analyst_name, model, prompt_version, logged_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            thesis.ticker,
            thesis.as_of.isoformat(),
            thesis.horizon_days,
            thesis.direction,
            thesis.confidence,
            thesis.expected_move_pct,
            json.dumps(thesis.key_claims),
            json.dumps(thesis.risks),
            json.dumps(thesis.evidence),
            thesis.analyst_name,
            thesis.model,
            thesis.prompt_version,
            datetime.now(timezone.utc).isoformat(),
        ),
    )
    conn.commit()
    return cursor.lastrowid


def get_theses(
    conn: sqlite3.Connection,
    ticker: str | None = None,
    analyst_name: str | None = None,
    start_date=None,
    end_date=None,
    resolved: bool | None = None,
) -> list[dict]:
    """
    Query the log with optional filters.

    Args:
        conn: Open connection from get_connection().
        ticker: If given, only return rows for this ticker.
        analyst_name: If given, only return rows from this analyst.
        start_date: If given (date, datetime, or ISO string), only return
            rows with as_of >= this date.
        end_date: If given, only return rows with as_of <= this date.
        resolved: If True, only rows with an outcome recorded. If False,
            only rows still awaiting resolution. If None (default), no
            filter on resolution state.

    Returns:
        List of dicts, one per matching row, newest as_of first. Each dict
        contains every thesis field plus "id", "logged_at",
        "realized_return", "correct" (as a bool or None), and
        "resolved_at".
    """
    clauses = []
    params: list = []

    if ticker is not None:
        clauses.append("ticker = ?")
        params.append(ticker)
    if analyst_name is not None:
        clauses.append("analyst_name = ?")
        params.append(analyst_name)
    if start_date is not None:
        clauses.append("as_of >= ?")
        params.append(_coerce_date_str(start_date))
    if end_date is not None:
        clauses.append("as_of <= ?")
        params.append(_coerce_date_str(end_date))
    if resolved is True:
        clauses.append("resolved_at IS NOT NULL")
    elif resolved is False:
        clauses.append("resolved_at IS NULL")

    query = "SELECT * FROM theses"
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY as_of DESC, id DESC"

    rows = conn.execute(query, params).fetchall()
    return [_row_to_dict(row) for row in rows]


def mark_resolved(
    conn: sqlite3.Connection,
    thesis_id: int,
    realized_return: float,
    correct: bool,
    resolved_at=None,
) -> None:
    """
    Record the realized outcome for a thesis. Fills in the outcome columns
    only -- the thesis's own content is never touched.

    Args:
        conn: Open connection from get_connection().
        thesis_id: id of the thesis to resolve.
        realized_return: Actual return over the thesis's horizon, as a
            fraction (e.g. 0.032 for +3.2%).
        correct: Whether the thesis's direction call matched the realized
            outcome.
        resolved_at: Timestamp of resolution (defaults to now, UTC).

    Raises:
        ValueError: If no thesis with that id exists, or if it has already
            been resolved. Resolving twice would mean silently overwriting
            a historical outcome, which is exactly what this module exists
            to prevent.
    """
    row = conn.execute(
        "SELECT resolved_at FROM theses WHERE id = ?", (thesis_id,)
    ).fetchone()
    if row is None:
        raise ValueError(f"no thesis with id {thesis_id}")
    if row["resolved_at"] is not None:
        raise ValueError(
            f"thesis {thesis_id} was already resolved at {row['resolved_at']}; "
            "outcomes are immutable once recorded"
        )

    resolved_at = resolved_at or datetime.now(timezone.utc)
    if isinstance(resolved_at, (date, datetime)):
        resolved_at = resolved_at.isoformat()

    conn.execute(
        """
        UPDATE theses
        SET realized_return = ?, correct = ?, resolved_at = ?
        WHERE id = ? AND resolved_at IS NULL
        """,
        (realized_return, int(bool(correct)), resolved_at, thesis_id),
    )
    conn.commit()


def _coerce_date_str(value) -> str:
    """Normalize a date-like filter argument to an ISO date string."""
    if isinstance(value, (date, datetime)):
        return value.isoformat()[:10]
    return str(value)


def _row_to_dict(row: sqlite3.Row) -> dict:
    """Convert a raw SQLite row into a JSON-friendly dict, decoding the
    list columns and the resolved/unresolved boolean."""
    data = dict(row)
    data["key_claims"] = json.loads(data["key_claims"])
    data["risks"] = json.loads(data["risks"])
    data["evidence"] = json.loads(data["evidence"])
    data["correct"] = None if data["correct"] is None else bool(data["correct"])
    return data
