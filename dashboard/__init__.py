"""
Dashboard Package
==================

A local, read-only FastAPI front end over the research modules in `src/`.
This package does not reimplement any strategy, risk, or evaluation math --
it wraps `backtest.py`, `metrics.py`, `costs.py`, `portfolio/risk.py`,
`brief.py`, `brief_render.py`, and `agent/store.py` + `agent/evaluate.py`
with JSON endpoints and a single HTML page, the same discipline `brief.py`
already follows for its own content/rendering split.

Nothing here is investment advice. Every panel reports what a backtest,
a portfolio's risk statistics, or an analyst's track record actually show;
none of it tells a viewer to buy, sell, or hold anything. See
`dashboard/static/app.js`'s footer disclaimer and `brief_render.DISCLAIMER`,
which the Daily Brief panel reuses verbatim.
"""
