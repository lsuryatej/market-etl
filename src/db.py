"""
Database Integration Module
Stores historical OHLCV data in a local SQLite database so multiple
symbols can accumulate over time without re-downloading, and can be
queried without going back to Parquet files.
"""

import argparse
import sqlite3

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS prices (
    symbol TEXT NOT NULL,
    date TEXT NOT NULL,
    open REAL,
    high REAL,
    low REAL,
    close REAL,
    volume REAL,
    PRIMARY KEY (symbol, date)
)
"""


def get_connection(db_path):
    """
    Open a SQLite connection and ensure the prices table exists.

    Args:
        db_path: Path to the SQLite database file

    Returns:
        sqlite3.Connection
    """
    conn = sqlite3.connect(db_path)
    conn.execute(SCHEMA)
    conn.commit()
    return conn


def save_ohlcv(df, symbol, db_path):
    """
    Upsert OHLCV rows for a symbol into the database.

    Existing rows for the same (symbol, date) are overwritten, so this is
    safe to re-run after downloading fresh or corrected data.

    Args:
        df: DataFrame with a DatetimeIndex and Open/High/Low/Close/Volume columns
        symbol: Symbol to store rows under
        db_path: Path to the SQLite database file

    Returns:
        Number of rows written
    """
    conn = get_connection(db_path)
    try:
        records = [
            (
                symbol,
                index.strftime("%Y-%m-%d"),
                float(row["Open"]),
                float(row["High"]),
                float(row["Low"]),
                float(row["Close"]),
                float(row["Volume"]),
            )
            for index, row in df.iterrows()
        ]
        conn.executemany(
            """
            INSERT OR REPLACE INTO prices (symbol, date, open, high, low, close, volume)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )
        conn.commit()
        return len(records)
    finally:
        conn.close()


def load_ohlcv(symbol, db_path, start_date=None, end_date=None):
    """
    Load stored OHLCV rows for a symbol.

    Args:
        symbol: Symbol to query
        db_path: Path to the SQLite database file
        start_date: Optional inclusive start date filter, 'YYYY-MM-DD'
        end_date: Optional inclusive end date filter, 'YYYY-MM-DD'

    Returns:
        DataFrame indexed by date (DatetimeIndex) with Open/High/Low/Close/Volume
    """
    conn = get_connection(db_path)
    try:
        query = "SELECT date, open, high, low, close, volume FROM prices WHERE symbol = ?"
        params = [symbol]

        if start_date:
            query += " AND date >= ?"
            params.append(start_date)
        if end_date:
            query += " AND date <= ?"
            params.append(end_date)
        query += " ORDER BY date"

        df = pd.read_sql_query(query, conn, params=params, parse_dates=["date"])
        df = df.set_index("date")
        df.columns = ["Open", "High", "Low", "Close", "Volume"]
        return df
    finally:
        conn.close()


def list_symbols(db_path):
    """
    List distinct symbols stored in the database.

    Args:
        db_path: Path to the SQLite database file

    Returns:
        List of symbol strings
    """
    conn = get_connection(db_path)
    try:
        rows = conn.execute("SELECT DISTINCT symbol FROM prices ORDER BY symbol").fetchall()
        return [r[0] for r in rows]
    finally:
        conn.close()


def main():
    """CLI entry point for loading a Parquet file into the database or querying it back."""
    parser = argparse.ArgumentParser(description="Store or query OHLCV data in SQLite")
    parser.add_argument("--db", type=str, required=True, help="Path to SQLite database file")
    parser.add_argument("--symbol", type=str, required=True, help="Symbol to store/query")
    parser.add_argument(
        "--data", type=str, default=None, help="Parquet file to load into the database"
    )
    parser.add_argument(
        "--show", action="store_true", help="Print the stored data for --symbol after loading"
    )

    args = parser.parse_args()

    if args.data:
        df = pd.read_parquet(args.data)
        n = save_ohlcv(df, args.symbol, args.db)
        print(f"Stored {n} rows for {args.symbol} in {args.db}")

    if args.show or not args.data:
        stored = load_ohlcv(args.symbol, args.db)
        print(f"\n{len(stored)} rows stored for {args.symbol}:")
        print(stored.tail(10))


if __name__ == "__main__":
    main()
