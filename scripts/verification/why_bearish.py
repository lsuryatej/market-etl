"""
Claude said "down" 55.6% of the time in a market that rose 58% of the time.
Hypothesis: it is reading overbought technical signals (high RSI, high
stochastic, price near the 52-week high) and calling mean reversion, which
is textbook technical analysis and is exactly what does not work.
"""
import os, sqlite3, sys, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats
from agent.context import build_context

DB = os.path.join(ROOT, "data", "agent_eval_claude_pilot.db")
con = sqlite3.connect(DB)
cl = pd.read_sql_query(
    "SELECT * FROM theses WHERE resolved_at IS NOT NULL AND analyst_name='ClaudeAnalyst'", con
)
con.close()

tickers = sorted(cl.ticker.unique())
raw = yf.download(tickers, start="2019-01-01", end="2025-01-01", auto_adjust=True, progress=False)
price = {t: pd.DataFrame({f: raw[f][t] for f in ["Open", "High", "Low", "Close", "Volume"]}).dropna()
         for t in tickers}

rows = []
for _, r in cl.iterrows():
    df = price[r.ticker]
    as_of = pd.Timestamp(r.as_of)
    if as_of not in df.index:
        continue
    ctx = build_context(df, r.ticker, as_of.date(), horizon_days=5)
    d = ctx.to_dict()
    ind = d.get("indicators", {})
    rows.append({
        "direction": r.direction, "correct": r.correct,
        "actual_up": int(r.realized_return > 0),
        "rsi": ind.get("RSI"), "stoch_k": ind.get("Stoch_K"),
        "pct_from_52w_high": d.get("pct_from_52w_high"),
    })

t = pd.DataFrame(rows).dropna()
print(f"reconstructed context for {len(t)} of {len(cl)} theses\n")

print("=== mean indicator value by the direction Claude called ===")
print(f"{'indicator':<22}{'said UP':>10}{'said DOWN':>11}{'t-test p':>11}")
for col in ["rsi", "stoch_k", "pct_from_52w_high"]:
    up = t[t.direction == "up"][col]
    dn = t[t.direction == "down"][col]
    p = stats.ttest_ind(up, dn, equal_var=False).pvalue
    print(f"{col:<22}{up.mean():>10.2f}{dn.mean():>11.2f}{p:>11.4f}")

print("\n=== does a high RSI actually predict a down move? ===")
hi = t[t.rsi > 60]
lo = t[t.rsi < 40]
mid = t[(t.rsi >= 40) & (t.rsi <= 60)]
print(f"{'RSI bucket':<16}{'n':>5}{'realized up-rate':>19}{'Claude said down':>19}")
for label, g in [("RSI > 60", hi), ("RSI 40-60", mid), ("RSI < 40", lo)]:
    if len(g) < 5:
        continue
    print(f"{label:<16}{len(g):>5}{g.actual_up.mean():>19.3f}"
          f"{(g.direction == 'down').mean():>19.3f}")

print("\n=== the punchline ===")
overbought = t[t.rsi > 60]
if len(overbought) >= 10:
    said_down = (overbought.direction == "down").mean()
    went_up = overbought.actual_up.mean()
    print(f"  On overbought days (RSI > 60, n={len(overbought)}):")
    print(f"    Claude called DOWN {said_down:.1%} of the time")
    print(f"    the market actually went UP {went_up:.1%} of the time")
    print(f"    accuracy on those days: {overbought.correct.mean():.3f}")
