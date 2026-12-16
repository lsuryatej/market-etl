"""
Dashboard API
=============

Why this module exists
-----------------------
The dashboard is a thin JSON wrapper. Every number a panel shows comes from
a function that already exists in `src/` and is already unit-tested there
(`backtest.py`, `metrics.py`, `costs.py`, `portfolio/risk.py`, `brief.py`,
`brief_render.py`, `agent/store.py`, `agent/evaluate.py`). This module's own
job is narrow: turn an HTTP request into the right function call, and turn
that function's pandas/numpy output into plain JSON the browser can render
-- nothing here recomputes a metric that already lives in `src/`.

Path setup mirrors tests/conftest.py
-------------------------------------
`src/` is a flat module tree, not an installable package: modules inside it
import each other by bare name (e.g. `from indicators import ...` inside
backtest.py). That only works if `src/` itself is on `sys.path`, so this
module inserts it exactly the way `tests/conftest.py` does for the test
suite, once, before any `src/` import below.

JSON safety
-----------
Every function in `src/` returns pandas Series/DataFrames and numpy scalars,
none of which `json.dumps` can serialize directly, and many of which contain
NaN (a metric that could not be computed, e.g. Sharpe on a strategy with
zero variance) which is not valid JSON at all. `_sanitize()` is the single
place that walks a result and converts it: NaN/inf become `null`, numpy
scalars become native Python, Timestamps become ISO date strings, Series
and DataFrames become dicts/lists of dicts. Every route funnels its
response through it exactly once, right before returning.
"""

from __future__ import annotations

import sys
from datetime import date, datetime, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = str(REPO_ROOT / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

import backtest as backtest_mod
import brief as brief_mod
import brief_render as brief_render_mod
from agent import evaluate as agent_evaluate
from agent import store as agent_store
from costs import IndiaEquityCostModel, USEquityCostModel, turnover_stats
from data_loader import download_data
from metrics import summarize as summarize_returns
from portfolio import risk as portfolio_risk

DATA_DIR = REPO_ROOT / "data"

AGENT_DB_PATHS = {
    "main": DATA_DIR / "agent_eval.db",
    "claude_pilot": DATA_DIR / "agent_eval_claude_pilot.db",
}

COST_MODELS = ("us", "india", "zero")

# How far back to reach for a ticker that has no local Parquet cache. Kept
# modest (5 years) so an interactive download stays within a few seconds
# for a liquid, actively traded name.
DOWNLOAD_LOOKBACK_DAYS = 5 * 365

router = APIRouter()


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class TickerNotFoundError(Exception):
    """Raised when a ticker has no local Parquet cache and a download
    either failed or came back empty. Routes catch this and turn it into a
    404 with a readable message instead of a stack trace, so a typo'd
    ticker degrades gracefully in the UI."""


# ---------------------------------------------------------------------------
# JSON sanitization
# ---------------------------------------------------------------------------

def _sanitize(obj):
    """
    Recursively convert a value tree that may contain pandas/numpy objects
    into plain Python types that `json.dumps` (and therefore FastAPI's
    default encoder) can always handle.

    Args:
        obj: Any value -- dict, list, tuple, pandas Series/DataFrame,
            numpy scalar, Timestamp/date, float, or a JSON-primitive.

    Returns:
        The same structure with every pandas/numpy leaf replaced by a
        native Python equivalent, and every NaN/inf replaced by None
        (JSON has no representation for "not a number").
    """
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, pd.Series):
        return _sanitize(obj.to_dict())
    if isinstance(obj, pd.DataFrame):
        # Only fold the index into a column when it actually carries
        # information (e.g. compare_strategies' strategy-name index).
        # A plain RangeIndex means the caller already flattened it (or it
        # was never meaningful), and re-adding it would inject a spurious
        # "index" column alongside the real one.
        if isinstance(obj.index, pd.RangeIndex):
            return [_sanitize(row) for row in obj.to_dict("records")]
        return [_sanitize(row) for row in obj.reset_index().to_dict("records")]
    if isinstance(obj, pd.Index):
        return [_sanitize(v) for v in obj.tolist()]
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        value = float(obj)
        return None if not np.isfinite(value) else value
    if isinstance(obj, float):
        return None if not np.isfinite(obj) else obj
    return obj


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _local_parquet_path(ticker):
    """Path convention already used under data/: lowercase symbol,
    .parquet extension (see data/aapl.parquet, data/spy.parquet)."""
    return DATA_DIR / f"{ticker.strip().lower()}.parquet"


def list_local_tickers():
    """
    Tickers with a cached Parquet file under data/.

    Returns:
        Sorted list of uppercase ticker symbols. Empty if data/ does not
        exist or holds no Parquet files -- the fresh-install case every
        panel's empty state has to handle.
    """
    if not DATA_DIR.exists():
        return []
    return sorted(p.stem.upper() for p in DATA_DIR.glob("*.parquet"))


def load_price_data(ticker, allow_download=True):
    """
    Load OHLCV data for a ticker: a local Parquet cache first, a yfinance
    download second.

    Args:
        ticker: Stock symbol, case-insensitive.
        allow_download: If False, never attempt a network call -- used for
            optional lookups (e.g. a benchmark ticker) where a missing
            cache should silently disable a feature rather than trigger a
            download the caller did not ask for.

    Returns:
        DataFrame with a DatetimeIndex and at least a Close column.

    Raises:
        TickerNotFoundError: No local cache, and either downloads are
            disabled, the download raised, or it returned no rows. This is
            the one error type every route catches to render a clean
            message instead of a stack trace.
    """
    ticker = (ticker or "").strip()
    if not ticker:
        raise TickerNotFoundError("no ticker provided")

    path = _local_parquet_path(ticker)
    if path.exists():
        return pd.read_parquet(path)

    if not allow_download:
        raise TickerNotFoundError(
            f"no local data for {ticker!r} in data/, and downloads are disabled "
            "for this lookup"
        )

    end = date.today()
    start = end - timedelta(days=DOWNLOAD_LOOKBACK_DAYS)
    try:
        df = download_data(
            ticker.upper(), start.isoformat(), end.isoformat(),
            max_retries=1, retry_delay=0,
        )
    except Exception as exc:  # yfinance can raise a wide variety of things
        raise TickerNotFoundError(
            f"could not find {ticker!r} locally and the download failed: {exc}"
        ) from exc

    if df is None or df.empty:
        raise TickerNotFoundError(f"no data available for {ticker!r}")
    return df


def get_benchmark_returns(index, benchmark_ticker):
    """
    Best-effort benchmark return series for alpha/beta, aligned to `index`.

    Downloads are deliberately disabled here: a benchmark is a nice-to-have
    that should degrade to "no benchmark" silently rather than surprise a
    user with a second network call and a second point of failure for
    every backtest request.

    Args:
        index: DatetimeIndex to align the benchmark returns to.
        benchmark_ticker: Ticker symbol, or falsy to skip entirely.

    Returns:
        Series of per-period returns aligned to `index`, or None if no
        benchmark ticker was given or it has no local cache.
    """
    if not benchmark_ticker:
        return None
    try:
        bench_df = load_price_data(benchmark_ticker, allow_download=False)
    except TickerNotFoundError:
        return None
    return bench_df["Close"].pct_change().reindex(index).fillna(0.0)


def get_cost_model(name):
    """
    Resolve a cost-model name from the UI into the matching model instance.

    Args:
        name: One of "us", "india", "zero" (case-insensitive).

    Returns:
        A cost model exposing cost_bps_per_side(), or None for "zero"
        (backtest.backtest() treats cost_model=None as "no costs").

    Raises:
        ValueError: If name is not one of the recognized options.
    """
    key = (name or "us").strip().lower()
    if key == "us":
        return USEquityCostModel()
    if key == "india":
        return IndiaEquityCostModel()
    if key == "zero":
        return backtest_mod.ZERO_COST
    raise ValueError(f"unknown cost model {name!r}; choose from {COST_MODELS}")


def _equity_curve_payload(index, series_dict):
    """Build the {dates, series} shape every backtest response chart uses."""
    return {
        "dates": list(index),
        "series": {name: list(s.values) for name, s in series_dict.items()},
    }


# ---------------------------------------------------------------------------
# Backtest panel
# ---------------------------------------------------------------------------

class BacktestRequest(BaseModel):
    ticker: str
    strategy: str = "macd"
    cost_model: str = "us"
    mode: str = "compare"
    benchmark_ticker: str | None = "spy"
    splits: int = Field(default=5, ge=2, le=20)
    initial_capital: float = Field(default=100_000.0, gt=0)


def _run_compare(df, strategy, cost_model, benchmark_returns, initial_capital):
    """compare mode: rank every strategy, chart the selected one vs
    buy-and-hold, both under the same cost model."""
    table = backtest_mod.compare_strategies(
        df, benchmark_returns=benchmark_returns, cost_model=cost_model,
    ).reset_index().rename(columns={"index": "strategy"})

    strat_result = backtest_mod.backtest(
        df, strategy, cost_model, initial_capital=initial_capital
    )
    bh_result = backtest_mod.backtest(
        df, "buy_and_hold", cost_model, initial_capital=initial_capital
    )

    return {
        "table": table,
        "equity_curve": _equity_curve_payload(df.index, {
            "strategy": strat_result["equity"],
            "buy_and_hold": bh_result["equity"],
        }),
        "turnover": turnover_stats(strat_result["position"]),
        "total_cost_drag": float(strat_result["cost"].sum()),
        "notes": (
            f"Deflated Sharpe corrects for having tested "
            f"{len(backtest_mod.STRATEGIES)} strategies here. Below about 0.95, "
            "a strategy's edge is not distinguishable from having gotten lucky "
            "in the search."
        ),
    }


def _run_sweep(df, strategy, cost_model, initial_capital):
    """sweep mode: every parameter combination in-sample, then chart the
    best combination's equity curve against buy-and-hold."""
    table = backtest_mod.sweep_parameters(df, strategy, cost_model=cost_model)
    if table.empty:
        raise HTTPException(400, f"no parameter grid available for {strategy!r}")

    metric_cols = {"sharpe_ratio", "annualized_return", "max_drawdown"}
    param_cols = [c for c in table.columns if c not in metric_cols]
    # Pulled per-column (table[col].iloc[0]), not via table.iloc[0]: a
    # row sliced across mixed-dtype columns upcasts every value to a
    # common dtype (e.g. an int param becomes 10.0), and rolling-window
    # functions like compute_sma reject a float window.
    best_params = {}
    for col in param_cols:
        value = table[col].iloc[0]
        best_params[col] = value.item() if hasattr(value, "item") else value

    strat_result = backtest_mod.backtest(
        df, strategy, cost_model, initial_capital=initial_capital, **best_params
    )
    bh_result = backtest_mod.backtest(
        df, "buy_and_hold", cost_model, initial_capital=initial_capital
    )

    return {
        "table": table,
        "best_params": best_params,
        "equity_curve": _equity_curve_payload(df.index, {
            "strategy": strat_result["equity"],
            "buy_and_hold": bh_result["equity"],
        }),
        "turnover": turnover_stats(strat_result["position"]),
        "total_cost_drag": float(strat_result["cost"].sum()),
        "notes": (
            "In-sample only, every row here has seen the data it is scored "
            "on. The gap between the best row and the median is how much of "
            "this edge is parameter mining rather than signal; walk-forward "
            "mode is the honest read."
        ),
    }


def _run_walk_forward(df, strategy, cost_model, splits, initial_capital):
    """walk-forward mode: parameters chosen only on prior data per fold,
    stitched out-of-sample returns charted against buy-and-hold over the
    same stitched dates."""
    result = backtest_mod.walk_forward_optimize(
        df, strategy, n_splits=splits, cost_model=cost_model
    )
    folds = result["folds"]
    if not folds:
        raise HTTPException(
            400,
            "walk-forward produced no completed folds; try fewer splits or "
            "a ticker with more history",
        )

    table = [
        {
            "fold": f["fold"],
            "params": ", ".join(f"{k}={v}" for k, v in sorted(f["params"].items())),
            "in_sample_sharpe": f["in_sample_sharpe"],
            "out_of_sample_sharpe": f["out_of_sample_sharpe"],
            "n_train": f["n_train"],
            "n_test": f["n_test"],
        }
        for f in folds
    ]

    oos_returns = result["oos_returns"]
    asset_returns = df["Close"].pct_change().reindex(oos_returns.index).fillna(0.0)
    strat_equity = initial_capital * (1 + oos_returns).cumprod()
    bh_equity = initial_capital * (1 + asset_returns).cumprod()

    is_mean = float(np.nanmean([f["in_sample_sharpe"] for f in folds]))
    oos_mean = float(np.nanmean([f["out_of_sample_sharpe"] for f in folds]))

    return {
        "table": table,
        "equity_curve": _equity_curve_payload(oos_returns.index, {
            "strategy": strat_equity,
            "buy_and_hold": bh_equity,
        }),
        "turnover": None,
        "total_cost_drag": None,
        "n_trials": result["n_trials"],
        "mean_in_sample_sharpe": is_mean,
        "mean_out_of_sample_sharpe": oos_mean,
        "overfitting_gap": is_mean - oos_mean,
        "notes": (
            "Out-of-sample is the honest column: each fold's parameters were "
            "chosen using only the data before it. A large gap versus "
            "in-sample means most of the in-sample edge was fitting, not a "
            "real pattern."
        ),
    }


def _run_cost_impact(df, strategy, cost_model, initial_capital):
    """cost-impact mode: same strategy, same signal, with and without
    costs, so the drag from turnover is visible on its own."""
    with_costs = backtest_mod.backtest(
        df, strategy, cost_model, initial_capital=initial_capital
    )
    without = backtest_mod.backtest(
        df, strategy, backtest_mod.ZERO_COST, initial_capital=initial_capital
    )
    bh_result = backtest_mod.backtest(
        df, "buy_and_hold", cost_model, initial_capital=initial_capital
    )

    free = summarize_returns(without["net_return"])
    real = summarize_returns(with_costs["net_return"])

    table = []
    for key in ("annualized_return", "sharpe_ratio", "max_drawdown", "total_return"):
        a, b = free.get(key), real.get(key)
        delta = (
            b - a
            if a is not None and b is not None and np.isfinite(a) and np.isfinite(b)
            else None
        )
        table.append({"metric": key, "no_costs": a, "with_costs": b, "delta": delta})

    return {
        "table": table,
        "equity_curve": _equity_curve_payload(df.index, {
            "strategy_with_costs": with_costs["equity"],
            "strategy_no_costs": without["equity"],
            "buy_and_hold": bh_result["equity"],
        }),
        "turnover": turnover_stats(with_costs["position"]),
        "total_cost_drag": float(with_costs["cost"].sum()),
        "notes": (
            "Costs scale with turnover: strategies that trade more give back "
            "more of their gross edge to the spread, slippage, and fees "
            "modeled in costs.py."
        ),
    }


_MODE_ALIASES = {
    "compare": "compare",
    "sweep": "sweep",
    "walk-forward": "walk_forward",
    "walk_forward": "walk_forward",
    "cost-impact": "cost_impact",
    "cost_impact": "cost_impact",
}


@router.post("/api/backtest")
def run_backtest(payload: BacktestRequest):
    """
    Run one backtest mode for one ticker/strategy/cost-model combination
    and return metrics, an equity-curve chart payload, and turnover/cost
    figures.

    Raises:
        HTTPException 400: Unknown strategy, cost model, or mode.
        HTTPException 404: Ticker has no local data and could not be
            downloaded.
    """
    if payload.strategy not in backtest_mod.STRATEGIES:
        raise HTTPException(
            400,
            f"unknown strategy {payload.strategy!r}; choose from "
            f"{sorted(backtest_mod.STRATEGIES)}",
        )
    try:
        cost_model = get_cost_model(payload.cost_model)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    mode = _MODE_ALIASES.get(payload.mode.strip().lower())
    if mode is None:
        raise HTTPException(
            400,
            f"unknown mode {payload.mode!r}; choose from compare, sweep, "
            "walk-forward, cost-impact",
        )

    try:
        df = load_price_data(payload.ticker)
    except TickerNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc

    if df.empty or "Close" not in df.columns:
        raise HTTPException(400, f"data for {payload.ticker!r} has no usable Close column")

    benchmark_returns = get_benchmark_returns(df.index, payload.benchmark_ticker)

    if mode == "compare":
        result = _run_compare(df, payload.strategy, cost_model, benchmark_returns, payload.initial_capital)
    elif mode == "sweep":
        result = _run_sweep(df, payload.strategy, cost_model, payload.initial_capital)
    elif mode == "walk_forward":
        result = _run_walk_forward(df, payload.strategy, cost_model, payload.splits, payload.initial_capital)
    else:
        result = _run_cost_impact(df, payload.strategy, cost_model, payload.initial_capital)

    result.update({
        "ticker": payload.ticker.strip().upper(),
        "strategy": payload.strategy,
        "cost_model": payload.cost_model,
        "mode": payload.mode,
        "n_rows": len(df),
        "date_start": df.index.min(),
        "date_end": df.index.max(),
    })
    return _sanitize(result)


# ---------------------------------------------------------------------------
# Portfolio panel
# ---------------------------------------------------------------------------

class PortfolioRequest(BaseModel):
    tickers: list[str]
    weights: list[float] | None = None
    benchmark_ticker: str | None = "spy"


@router.post("/api/portfolio")
def run_portfolio(payload: PortfolioRequest):
    """
    Compute the full portfolio risk suite (portfolio.risk.risk_report) for
    a set of tickers and weights, plus a correlation matrix for the
    heatmap and the top risk contributors already surfaced by
    risk_report's component_risk_contribution.

    Raises:
        HTTPException 400: No tickers given, weights/tickers length
            mismatch, or weights that do not sum to ~1.0.
        HTTPException 404: A ticker has no local data and could not be
            downloaded.
    """
    tickers = [t.strip().upper() for t in payload.tickers if t.strip()]
    if not tickers:
        raise HTTPException(400, "at least one ticker is required")
    if len(set(tickers)) != len(tickers):
        raise HTTPException(400, "tickers must be unique")

    if payload.weights is not None:
        if len(payload.weights) != len(tickers):
            raise HTTPException(
                400,
                f"got {len(payload.weights)} weights for {len(tickers)} tickers; "
                "they must be the same length",
            )
        total = sum(payload.weights)
        if abs(total - 1.0) > 0.01:
            raise HTTPException(
                400, f"weights must sum to 1.0 (got {total:.4f})"
            )
        weights = pd.Series(payload.weights, index=tickers, dtype=float)
    else:
        weights = pd.Series(1.0 / len(tickers), index=tickers, dtype=float)

    price_data = {}
    for ticker in tickers:
        try:
            price_data[ticker] = load_price_data(ticker)
        except TickerNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc

    returns = pd.DataFrame(
        {t: price_data[t]["Close"].pct_change() for t in tickers}
    ).dropna(how="all")
    if len(returns) < 3:
        raise HTTPException(
            400, "not enough overlapping history across these tickers to compute risk"
        )

    benchmark_returns = get_benchmark_returns(returns.index, payload.benchmark_ticker)

    report = portfolio_risk.risk_report(weights, returns, benchmark_returns=benchmark_returns)
    correlation = returns[tickers].corr()

    component = report["component_risk_contribution"].sort_values(ascending=False)
    top_contributors = [
        {"ticker": t, "contribution": float(v)} for t, v in component.head(5).items()
    ]

    return _sanitize({
        "tickers": tickers,
        "weights": weights.to_dict(),
        "n_periods": len(returns),
        "report": report,
        "top_risk_contributors": top_contributors,
        "correlation": {
            "labels": tickers,
            "matrix": correlation.loc[tickers, tickers].values.tolist(),
        },
    })


# ---------------------------------------------------------------------------
# Daily brief panel
# ---------------------------------------------------------------------------

class BriefRequest(BaseModel):
    tickers: list[str]
    as_of: str | None = None
    weights: dict[str, float] | None = None
    benchmark_ticker: str | None = "spy"
    agent_db: str | None = None


@router.post("/api/brief")
def run_brief(payload: BriefRequest):
    """
    Compose and render a daily brief for a watchlist, reusing
    brief.generate_brief for the content and brief_render.render_markdown
    for the text.

    Raises:
        HTTPException 400: No tickers given, or a weight key that is not
            in the watchlist.
        HTTPException 404: A ticker has no local data and could not be
            downloaded.
    """
    tickers = [t.strip().upper() for t in payload.tickers if t.strip()]
    if not tickers:
        raise HTTPException(400, "at least one ticker is required")

    price_data = {}
    for ticker in tickers:
        try:
            price_data[ticker] = load_price_data(ticker)
        except TickerNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc

    as_of = payload.as_of or min(df.index.max() for df in price_data.values()).date().isoformat()

    weights = None
    if payload.weights:
        weights = pd.Series(
            {k.strip().upper(): v for k, v in payload.weights.items()}, dtype=float
        )
        missing = set(weights.index) - set(price_data)
        if missing:
            raise HTTPException(
                400,
                f"portfolio weights reference tickers not in the watchlist: {sorted(missing)}",
            )

    benchmark_returns = None
    if payload.benchmark_ticker:
        any_index = next(iter(price_data.values())).index
        benchmark_returns = get_benchmark_returns(any_index, payload.benchmark_ticker)

    conn = None
    if payload.agent_db:
        db_path = AGENT_DB_PATHS.get(payload.agent_db)
        if db_path is not None and db_path.exists():
            conn = agent_store.get_connection(str(db_path))

    try:
        brief_dict = brief_mod.generate_brief(
            price_data, as_of, weights=weights,
            benchmark_returns=benchmark_returns, conn=conn,
        )
    finally:
        if conn is not None:
            conn.close()

    markdown = brief_render_mod.render_markdown(brief_dict)
    return _sanitize({"brief": brief_dict, "markdown": markdown})


# ---------------------------------------------------------------------------
# Agent theses panel
# ---------------------------------------------------------------------------

@router.get("/api/agent/theses")
def agent_theses(db: str = "main", n_bins: int = 5):
    """
    Per-analyst accuracy, Brier score, calibration, and a reliability
    (calibration) curve, read from the append-only prediction store.

    Args:
        db: Which store to read -- "main" (data/agent_eval.db) or
            "claude_pilot" (data/agent_eval_claude_pilot.db).
        n_bins: Confidence bins for the calibration curve.

    Raises:
        HTTPException 400: `db` is not a recognized key.

    Returns:
        `{"available": False, ...}` with a plain-language message if the
        database file does not exist yet (fresh-install case) or has no
        resolved theses; otherwise `{"available": True, ...}` with the
        comparison table and per-analyst calibration bins.
    """
    if db not in AGENT_DB_PATHS:
        raise HTTPException(400, f"unknown db {db!r}; choose from {sorted(AGENT_DB_PATHS)}")

    path = AGENT_DB_PATHS[db]
    if not path.exists():
        return _sanitize({
            "available": False,
            "db": db,
            "message": (
                f"No agent evaluation database found at data/{path.name}. Run "
                "scripts/agent_eval.py to generate one."
            ),
        })

    conn = agent_store.get_connection(str(path))
    try:
        theses = agent_store.get_theses(conn, resolved=True)
    finally:
        conn.close()

    if not theses:
        return _sanitize({
            "available": True,
            "db": db,
            "message": "This database has no resolved theses yet.",
            "analysts": [],
        })

    by_analyst: dict[str, list] = {}
    for row in theses:
        by_analyst.setdefault(row["analyst_name"], []).append(row)

    compare_table = agent_evaluate.compare_analysts(by_analyst).reset_index()
    calibration = {
        name: agent_evaluate.calibration_table(rows, n_bins=n_bins).to_dict("records")
        for name, rows in by_analyst.items()
    }

    return _sanitize({
        "available": True,
        "db": db,
        "n_resolved": len(theses),
        "compare_table": compare_table.to_dict("records"),
        "calibration": calibration,
    })


# ---------------------------------------------------------------------------
# Shared metadata
# ---------------------------------------------------------------------------

@router.get("/api/meta")
def meta():
    """
    Dropdown/empty-state data for every panel in one call: which local
    tickers exist, which strategies and cost models are available, and
    which agent databases are present.
    """
    return {
        "tickers": list_local_tickers(),
        "strategies": sorted(backtest_mod.STRATEGIES),
        "cost_models": list(COST_MODELS),
        "agent_dbs": {name: path.exists() for name, path in AGENT_DB_PATHS.items()},
        "data_dir_exists": DATA_DIR.exists(),
    }
