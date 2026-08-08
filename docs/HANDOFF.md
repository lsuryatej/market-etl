# Handoff: where this stands and what's next

Written 2026-08-08, for whoever (human or Claude) picks this branch back up. Read this before touching anything — it will save you from re-deriving conclusions that are already nailed down, and from re-litigating decisions that were made deliberately.

## What this project is

`market-etl` started as a data pipeline and became a **quant research platform with an honest-measurement thesis**: most backtested trading edges are noise, and the interesting engineering problem is building infrastructure that proves that rather than infrastructure that hides it. Every result in this repo — the strategy backtests, the LLM-analyst evaluation, the portfolio construction study, the India cost study — was built to be falsifiable and was then actually checked against raw data, not trusted from a subagent's summary.

Four findings anchor the whole project, in `README.md` and expanded in `docs/FINDINGS.md`, `docs/AGENT_EVAL.md`, `docs/PORTFOLIO.md`, `docs/INDIA.md`:

1. **MACD does not generalize.** In-sample it looks like an edge; walk-forward, it's worse than a coin flip on direction (48.26% accuracy) and underperforms buy-and-hold net of costs (Sharpe 0.723 vs 1.005).
2. **No analyst beats "always predict up," including a real LLM.** A live Claude Haiku 4.5 analyst (295 real API-graded predictions, ticker/date pairs never seen during prompt design) scored 48.47% directional accuracy against a 57.97% base rate — worse than doing nothing. See the mechanism finding below.
3. **No portfolio optimizer beats naive 1/N out of sample.** Reproduces DeMiguel-Garlappi-Uppal (2009): risk parity, minimum variance, and max-Sharpe all lose to equal-weight after estimation error is accounted for.
4. **Indian equity costs (~33bps round trip, mostly STT) destroy the same strategies that are marginal in the US (~4bps).** Mean edge -0.301, t=-10.27, p=1.7e-14 across the study — not a rounding-error difference, structurally different.

Finding #2 has a mechanism, not just a number: `scripts/verification/why_bearish.py` reconstructed the exact point-in-time context Claude saw for every graded prediction and checked what it was reacting to. Claude called "down" specifically on overbought days (high RSI, high stochastic, near 52-week highs) — textbook mean-reversion technical reasoning — and those days went up anyway. It wasn't randomly wrong, it was **systematically wrong in the direction of doing textbook technical analysis**, which is exactly the reasoning style that doesn't work in modern equity markets. This script and its sibling `scripts/verification/verify_pilot.py` (recomputes every headline stat straight from `data/agent_eval_claude_pilot.db`, zero disagreements found) were run to verify the pilot before it got written up. Run either directly with the repo venv, e.g. `venv/bin/python scripts/verification/verify_pilot.py`.

## Current state (verified, not asserted)

- **374 tests pass**, fully offline, ~9.5s (`/Users/suryatejlalam/market-etl/venv/bin/python -m pytest tests/ -q`). Note: the bare `python3` on PATH is Python 3.14 with no `pandas` installed — you must use the repo's venv at `/Users/suryatejlalam/market-etl/venv/bin/python`, or activate it, or the test run will fail on `ModuleNotFoundError: No module named 'pandas'` before it even reaches your code.
- **CI** (`.github/workflows/tests.yml`) runs the same suite on Python 3.11 and 3.12, push and PR. No test touches the network — the dashboard tests in particular have an autouse fixture that blocks it.
- **Branch**: `worktree-market-etl-macd-stoch`, even with `origin/worktree-market-etl-macd-stoch` (nothing unpushed as of this doc).
- **PR #1**: open, not merged — https://github.com/lsuryatej/market-etl/pull/1. Never merge this without running the human checklist below first.
- **Local dashboard** (`dashboard/`, FastAPI + vanilla JS, no CDN): built, tested (32 dedicated tests), and manually verified in a real browser — ran an actual backtest through the UI (`AAPL · MACD · COMPARE`, 251 rows returned), confirmed no layout overflow. Start it with `python scripts/run_dashboard.py`; it was NOT left running (the background process was reaped between sessions), so it needs a fresh start.
- **ClaudeAnalyst** (`src/agent/analysts.py`) is wired to the real Anthropic API and has one documented, fixed bug worth knowing about if you touch it again: the structured-output schema originally declared `minimum`/`maximum` on the confidence field, which the API's `output_config.format.schema` rejects outright (400 on every call). Fixed by removing the bounds and adding client-side `_normalize_confidence` to flip (direction, confidence) pairs when confidence reports below 0.5. If you add more structured-output schemas anywhere in this repo, don't put numeric bounds on `number`-typed fields — test a real API call before assuming a schema is accepted.

## What's NOT done — the actual open item

**The public-facing showcase page (`site`/artifact — methodology + findings + live interactive demos) was never built.** A Sonnet subagent was assigned it, got as far as loading the design skill and calibrating a palette, and then failed mid-task:

```
You've hit your monthly spend limit · raise it at claude.ai/settings/usage
```

This is the **Claude Code account-level monthly spend limit** (tied to `claude.ai/settings/usage`), not a problem with the `ANTHROPIC_API_KEY` used for the live ClaudeAnalyst pilot — those are two separate budgets. Nothing was written to disk; there is no partial `showcase.html` anywhere to resume from.

The design plan that was decided before the failure, in case you want to hand it to a fresh agent or build it yourself:
- **Palette**: cool off-white `#F6F7F9` ground / deep blue-slate `#111519` dark mode / muted ochre `#B8801C` single accent. Both light and dark themes via CSS custom properties, no naive inversion.
- **Type**: monospace with `tabular-nums` for anything numeric (Sharpe ratios, p-values, cost bps), a single ~65ch reading column for prose, full-bleed for interactive panels.
- **Content scope** (the user asked for "everything... methodology, findings, how we got there, live interactable"):
  - The four findings above, told with the mechanism, not just the headline number
  - Live sliders: Deflated Sharpe Ratio vs. number-of-trials (shows how DSR degrades as you p-hack more configs), cost drag calculator (US ~4bps vs. India ~33bps side by side), Kelly-fraction overestimation demo, effective-N vs. four-portfolio-weight-sliders
  - Static charts: RSI-bucket accuracy breakdown (the mean-reversion mechanism from finding #2), Claude's calibration curve (stated confidence vs. realized frequency), portfolio-method comparison (1/N vs. risk parity vs. min-variance out of sample)
- Before resuming: reload the `artifact-design` skill fresh rather than trusting this summary of it, and re-verify the specific numbers you're wiring into the sliders against `docs/FINDINGS.md` / `docs/AGENT_EVAL.md` / `docs/PORTFOLIO.md` / `docs/INDIA.md` directly rather than against this handoff doc, since those source docs are the ones that get updated if a study is re-run.

Check your Claude Code usage page before starting this — if the monthly limit hasn't reset or been raised, spawning another subagent will fail at the same wall it failed at before.

## Known loose ends (not blocking, but real)

- **VZ ticker showed a positive edge across all three strategies** in the generalization study — flagged in earlier analysis as almost certainly a false positive given ~48 total (ticker × strategy) tests were run and no multiple-testing correction was applied per-ticker. Never separately investigated. If someone asks "wait, doesn't VZ work?", this is why, and it's exactly the kind of result finding #1 predicts you should distrust.
- **The user's own non-worktree checkout of `market-etl`** (i.e., `/Users/suryatejlalam/market-etl` itself, not this worktree) had `notebooks/eda.ipynb` truncated to 1 byte last it was checked. This worktree's copy is fine (restored from a clean HEAD checkout). The corruption on the main checkout was deliberately left alone rather than touched without being asked — if it's still broken, it needs the user's own attention or an explicit request to fix it.

## Before merging PR #1 to main — what to actually test

Don't just skim the diff. This PR rewrites `predict.py`, adds four new subsystems (`agent/`, `portfolio/`, `brief.py`, `dashboard/`), and changes `requirements.txt`. Concretely:

1. **Run the full suite from a clean environment**, not just this worktree's venv, to catch anything that silently depended on state left over from development:
   ```bash
   python -m venv /tmp/market-etl-clean-venv
   /tmp/market-etl-clean-venv/bin/pip install -r requirements.txt
   /tmp/market-etl-clean-venv/bin/python -m pytest tests/ -q
   ```
   Expect 374 passed, no network calls, under ~30s.

2. **Confirm nothing in the test suite silently hits the live Anthropic API.** `tests/test_agent.py` has a `sdk_absent` fixture (`monkeypatch.setitem(sys.modules, "anthropic", None)`) specifically so ClaudeAnalyst tests exercise the "SDK not installed" path instead of making real calls. If you add `ANTHROPIC_API_KEY` to your env before running tests and the suite takes noticeably longer than ~10s, something is making real calls and costing money — stop and check `test_agent.py` before proceeding.

3. **Run `predict.py` end to end** and confirm it still prints the negative finding rather than a suspiciously good one — if someone "fixed" it into looking profitable, that's a red flag for reintroduced leakage, not a win:
   ```bash
   python -m src.predict
   ```
   Expect: walk-forward directional accuracy near 48%, net Sharpe under buy-and-hold.

4. **Start the dashboard and click through all four panels by hand** (Backtest, Portfolio, Daily brief, Agent theses) — the test suite covers the API layer but a UI regression (broken button wiring, a silently-empty chart) won't show up in `pytest`:
   ```bash
   python scripts/run_dashboard.py
   # open http://127.0.0.1:8000/, run at least one backtest and one risk computation
   ```

5. **Check `git diff main -- requirements.txt`** specifically — this PR adds `fastapi`, `uvicorn`, `jinja2`, `httpx`, and the `anthropic` SDK. Confirm none of these conflict with anything else you're running in the same environment as `main`, and that you're comfortable with the new dependency surface (the `anthropic` SDK in particular means a merged `main` can make live paid API calls if `ANTHROPIC_API_KEY` is set and `ClaudeAnalyst` code paths are invoked — that's intentional but worth being deliberate about).

6. **Re-read the CI run on the PR itself** (`gh pr checks 1`) rather than trusting local green — confirm both the 3.11 and 3.12 matrix legs are green, not just one.

7. Only after all of the above: `gh pr merge 1` (squash or merge, your call) — nothing in this session did this, and nothing should without you explicitly deciding to.

## Quick reference

| Thing | Where |
|---|---|
| Findings summary | `README.md`, `docs/FINDINGS.md` |
| LLM analyst methodology + pilot results | `docs/AGENT_EVAL.md` |
| Portfolio construction study | `docs/PORTFOLIO.md` |
| India cost study | `docs/INDIA.md` |
| Concepts glossary (DSR, PSR, purged K-fold, etc.) | `docs/CONCEPTS.md` |
| Live pilot verification scripts | `scripts/verification/{why_bearish,verify_pilot}.py` |
| Prediction log DB | `data/agent_eval_claude_pilot.db` |
| Open PR | https://github.com/lsuryatej/market-etl/pull/1 |
