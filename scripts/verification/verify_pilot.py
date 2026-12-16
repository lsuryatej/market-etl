"""Recompute the pilot headline numbers straight from the DB, and look at calibration."""
import os
import sqlite3
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB = os.path.join(ROOT, "data", "agent_eval_claude_pilot.db")
con = sqlite3.connect(DB)
df = pd.read_sql_query("SELECT * FROM theses WHERE resolved_at IS NOT NULL", con)

df["prob_up"] = np.where(df.direction == "up", df.confidence, 1 - df.confidence)
df["actual_up"] = (df.realized_return > 0).astype(int)
df["correct_calc"] = ((df.direction == "up").astype(int) == df.actual_up).astype(int)
df["brier"] = (df.prob_up - df.actual_up) ** 2

print("disagreements with stored `correct`:", int((df.correct_calc != df.correct).sum()), "of", len(df))

rows = []
for name, g in df.groupby("analyst_name"):
    rows.append({"analyst": name, "n": len(g),
                 "accuracy": g.correct_calc.mean(), "brier": g.brier.mean()})
t = pd.DataFrame(rows).sort_values("accuracy", ascending=False)
print("\n=== recomputed ===")
print(t.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

base = df[df.analyst_name == "AlwaysUpAnalyst"]
print(f"\nmeasured up-rate: {base.actual_up.mean():.4f}")

print("\n=== ClaudeAnalyst vs AlwaysUp, paired McNemar ===")
b = base.set_index(["ticker", "as_of"]).correct_calc
c = df[df.analyst_name == "ClaudeAnalyst"].set_index(["ticker", "as_of"]).correct_calc
j = pd.concat([c.rename("c"), b.rename("b")], axis=1).dropna()
n01 = int(((j.c == 0) & (j.b == 1)).sum())
n10 = int(((j.c == 1) & (j.b == 0)).sum())
p = stats.binomtest(n10, n10 + n01, 0.5).pvalue
print(f"  claude-only-right={n10}  baseline-only-right={n01}  p={p:.4f}  -> "
      f"{'WORSE' if n10 < n01 else 'better'}")

print("\n=== ClaudeAnalyst calibration: stated vs realized ===")
cl = df[df.analyst_name == "ClaudeAnalyst"].copy()
print(f"  confidence range used: {cl.confidence.min():.2f} to {cl.confidence.max():.2f}")
print(f"  direction split: {cl.direction.value_counts().to_dict()}")
print(f"\n  {'stated':>10}{'n':>6}{'predicted':>11}{'realized':>10}{'gap':>9}")
for lo in [0.5, 0.55, 0.6, 0.65, 0.7, 0.8]:
    hi = lo + (0.05 if lo < 0.7 else 0.1)
    b_ = cl[(cl.prob_up >= lo) & (cl.prob_up < hi)]
    if len(b_) < 5:
        continue
    print(f"  {lo:.2f}-{hi:.2f}{len(b_):>6}{b_.prob_up.mean():>11.3f}"
          f"{b_.actual_up.mean():>10.3f}{b_.prob_up.mean()-b_.actual_up.mean():>+9.3f}")

print("\n=== how often did Claude say 'down'? ===")
down = cl[cl.direction == "down"]
print(f"  {len(down)} of {len(cl)} ({len(down)/len(cl):.1%})")
if len(down):
    print(f"  accuracy when saying down: {down.correct_calc.mean():.4f}")
    print(f"  actual up-rate on those days: {down.actual_up.mean():.4f}")
up = cl[cl.direction == "up"]
print(f"  accuracy when saying up:   {up.correct_calc.mean():.4f}  (n={len(up)})")

con.close()
