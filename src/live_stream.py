"""
Near-Real-Time Streaming Module
Polls Yahoo Finance for the latest price at a fixed interval and appends
each tick to a CSV file. Free yfinance has no push/websocket feed, so this
polling loop is the practical way to approximate real-time updates.
"""

import argparse
import csv
import os
import time
from datetime import datetime, timezone

import yfinance as yf


def fetch_latest_price(symbol):
    """
    Fetch the most recent traded price for a symbol.

    Args:
        symbol: Stock symbol (e.g., 'RELIANCE.NS')

    Returns:
        Dict with keys: timestamp (UTC ISO string), symbol, price, volume
    """
    ticker = yf.Ticker(symbol)
    info = ticker.fast_info

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "symbol": symbol,
        "price": info["lastPrice"],
        "volume": info["lastVolume"],
    }


def append_tick(path, tick):
    """
    Append a single tick to a CSV file, writing a header if the file is new.

    Args:
        path: CSV file path
        tick: Dict with keys timestamp, symbol, price, volume
    """
    file_exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp", "symbol", "price", "volume"])
        if not file_exists:
            writer.writeheader()
        writer.writerow(tick)


def stream(symbol, out_path, interval_seconds=5, duration_seconds=None):
    """
    Poll a symbol's price at a fixed interval and append ticks to a CSV file.

    Args:
        symbol: Stock symbol to poll
        out_path: CSV file to append ticks to
        interval_seconds: Seconds to wait between polls
        duration_seconds: Stop after this many seconds; None runs until
            interrupted (Ctrl+C)
    """
    start = time.monotonic()
    print(f"Streaming {symbol} to {out_path} every {interval_seconds}s "
          f"({'until interrupted' if duration_seconds is None else f'for {duration_seconds}s'})")

    try:
        while duration_seconds is None or (time.monotonic() - start) < duration_seconds:
            try:
                tick = fetch_latest_price(symbol)
                append_tick(out_path, tick)
                print(f"{tick['timestamp']}  {symbol}  {tick['price']}")
            except Exception as e:
                print(f"Poll failed: {e}")

            time.sleep(interval_seconds)
    except KeyboardInterrupt:
        print("\nStopped by user.")


def main():
    """CLI entry point for polling a symbol's live price."""
    parser = argparse.ArgumentParser(
        description="Poll a symbol's near-real-time price and append it to a CSV file"
    )
    parser.add_argument("--symbol", type=str, required=True, help="Stock symbol, e.g. AAPL")
    parser.add_argument("--out", type=str, required=True, help="Output CSV path")
    parser.add_argument(
        "--interval", type=int, default=5, help="Seconds between polls (default: 5)"
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=None,
        help="Total seconds to run; omit to run until Ctrl+C",
    )

    args = parser.parse_args()
    stream(args.symbol, args.out, args.interval, args.duration)


if __name__ == "__main__":
    main()
