"""
Portfolio Study: does anything beat 1/N once you trade it walk-forward and pay for it?
=========================================================================================

The question
------------
DeMiguel, Garlappi and Uppal (2009), "Optimal Versus Naive Diversification,"
tested fourteen portfolio optimizers against naive equal weight (1/N) and
found that none of them reliably beat 1/N out of sample, once estimation
error is accounted for. This script re-runs that question on this
codebase's implementations (`src/portfolio/construction.py`): equal_weight,
inverse_volatility, risk_parity, minimum_variance, and maximum_sharpe -- the
last two run under both sample covariance and Ledoit-Wolf shrinkage, so the
shrinkage effect can be read on its own -- plus a SPY buy-and-hold benchmark
for context.

Why walk-forward is non-negotiable
-----------------------------------
Every optimizer here except equal_weight is a function of a covariance
matrix, and maximum_sharpe also depends on a mean-return vector, both
estimated from historical data. Fit weights and score them on the SAME
data and you are not testing whether the optimizer found a good portfolio;
you are testing whether it can describe history it has already seen, which
any optimizer with enough free parameters will do. That collapses the
entire point of this study. This script fits weights on a rolling
estimation window (756 trading days, about three years, by default), holds
those weights -- letting them drift with daily returns -- over the
following out-of-sample quarter, charges the transaction cost of every
rebalance trade with `costs.USEquityCostModel` via the `rebalance` module,
then rolls the window forward one quarter and repeats. No weight vector is
ever evaluated on a day it was fit on. `validation.walk_forward_splits`
supplies the train/test index bookkeeping.

Usage
-----
    python scripts/portfolio_study.py
    python scripts/portfolio_study.py --tickers AAPL MSFT JNJ XOM KO --start 2012-01-01
    python scripts/portfolio_study.py --train-window 504 --rebalance-freq monthly
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats as scipy_stats

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import metrics  # noqa: E402
import validation  # noqa: E402
from costs import USEquityCostModel  # noqa: E402
from portfolio import construction, rebalance, risk  # noqa: E402

warnings.filterwarnings("ignore")

# 27 US large caps spanning tech, healthcare, financials, staples, discretionary,
# energy, industrials, and telecom -- deliberately including names that lost or
# went nowhere for most of the last decade (INTC, CSCO, GE, T, F, DIS, MRK) rather
# than only the era's winners.
DEFAULT_TICKERS = [
    "AAPL", "MSFT", "NVDA", "CSCO", "INTC", "ORCL",
    "JNJ", "PFE", "MRK", "UNH",
    "JPM", "BAC", "GS",
    "KO", "PG", "WMT", "MCD", "DIS", "F", "HD",
    "XOM", "CVX",
    "GE", "MMM", "HON",
    "VZ", "T",
]
DEFAULT_START = "2010-01-01"
DEFAULT_END = "2025-01-01"
DEFAULT_BENCHMARK = "SPY"
DEFAULT_TRAIN_WINDOW = 756  # trading days, roughly 3 years
PERIODS_PER_YEAR = metrics.TRADING_DAYS_PER_YEAR

FREQ_TRADING_DAYS = {"monthly": 21, "quarterly": 63}

METHOD_CONFIGS = [
    ("equal_weight", construction.equal_weight, {}),
    ("inverse_volatility", construction.inverse_volatility, {}),
    ("risk_parity (ledoit_wolf)", construction.risk_parity, {"cov_method": "ledoit_wolf"}),
    ("minimum_variance (sample)", construction.minimum_variance, {"cov_method": "sample"}),
    ("minimum_variance (ledoit_wolf)", construction.minimum_variance, {"cov_method": "ledoit_wolf"}),
    ("maximum_sharpe (sample)", construction.maximum_sharpe, {"cov_method": "sample"}),
    ("maximum_sharpe (ledoit_wolf)", construction.maximum_sharpe, {"cov_method": "ledoit_wolf"}),
]
N_TRIALS = len(METHOD_CONFIGS)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def download_with_retry(tickers, start, end, max_retries=4, retry_delay=8):
    """
    Download OHLCV data for a list of tickers, retrying on transient
    yfinance/network failures.

    Args:
        tickers: list of ticker strings
        start, end: date strings
        max_retries: number of attempts before giving up
        retry_delay: seconds between attempts

    Returns:
        Raw DataFrame as returned by yf.download, with MultiIndex
        (field, ticker) columns since more than one symbol is requested

    Raises:
        RuntimeError: if every attempt fails or returns empty data
    """
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            df = yf.download(
                tickers, start=start, end=end, auto_adjust=True,
                progress=False, group_by="column", threads=True,
            )
            if df is None or df.empty:
                raise ValueError("empty response")
            return df
        except Exception as exc:  # yfinance raises a variety of things
            last_error = exc
            print(f"  download attempt {attempt}/{max_retries} failed: {exc}")
            if attempt < max_retries:
                time.sleep(retry_delay)
    raise RuntimeError(f"download failed after {max_retries} attempts: {last_error}")


def build_returns(tickers, benchmark, start, end, min_coverage=0.95):
    """
    Download tickers + benchmark in one batch, extract Close prices, and
    build a common daily-return matrix.

    Any ticker missing from the download, or covering less than
    `min_coverage` of the trading days the rest of the universe has, is
    dropped and reported rather than silently ignored (a bad way to find
    out is a walk-forward split with a NaN-poisoned covariance matrix).
    After dropping thin tickers, rows are inner-joined (`dropna(how="any")`)
    so every method in the study sees the exact same date index.

    Args:
        tickers: list of ticker strings (the investable universe)
        benchmark: ticker string for the buy-and-hold context benchmark
        start, end: date strings
        min_coverage: minimum fraction of the modal row count a ticker's
            Close series must have (non-NaN) to be kept

    Returns:
        Tuple of (returns: DataFrame, spy_returns: Series, excluded: list
        of (ticker, reason) tuples)
    """
    all_symbols = list(dict.fromkeys(tickers + [benchmark]))
    print(f"Downloading {len(all_symbols)} symbols ({start} to {end}) ...")
    raw = download_with_retry(all_symbols, start, end)

    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    modal_rows = close.notna().sum().median()

    excluded = []
    kept = []
    for t in tickers:
        if t not in close.columns:
            excluded.append((t, "missing from download response"))
            continue
        coverage = close[t].notna().sum()
        if coverage < min_coverage * modal_rows:
            excluded.append((t, f"only {coverage:.0f}/{modal_rows:.0f} trading days present"))
            continue
        kept.append(t)

    if excluded:
        print("Excluded tickers:")
        for t, reason in excluded:
            print(f"  {t}: {reason}")

    prices = close[kept].dropna(how="any")
    returns = prices.pct_change().dropna(how="any")

    if benchmark not in close.columns:
        raise RuntimeError(f"benchmark {benchmark!r} failed to download; cannot build context comparison")
    spy_returns = close[benchmark].pct_change().dropna()

    print(f"Universe: {len(kept)}/{len(tickers)} tickers kept, "
          f"{len(returns)} common trading days ({returns.index.min().date()} to "
          f"{returns.index.max().date()})")

    return returns, spy_returns, excluded


# ---------------------------------------------------------------------------
# Walk-forward fitting and simulation
# ---------------------------------------------------------------------------

def build_splits(n_samples, train_window, test_size):
    """
    Rolling walk-forward splits: a fixed-length training window immediately
    followed by one out-of-sample rebalance period, rolled forward one
    period at a time across the whole sample.

    Thin wrapper around `validation.walk_forward_splits` that works out how
    many folds fit in the data (`n_splits`) so the caller does not have to.

    Args:
        n_samples: total number of daily observations
        train_window: length of the rolling training window, in trading days
        test_size: length of each out-of-sample period, in trading days

    Returns:
        List of (train_idx, test_idx) index-array tuples
    """
    n_splits = (n_samples - train_window) // test_size
    if n_splits < 1:
        raise ValueError(
            f"not enough data for even one fold: {n_samples} samples, "
            f"train_window={train_window}, test_size={test_size}"
        )
    return list(validation.walk_forward_splits(
        n_samples, n_splits=n_splits, test_size=test_size,
        expanding=False, train_size=train_window,
        min_train_size=train_window, purge=0,
    ))


def fit_weights_per_fold(name, returns, splits, weight_fn, weight_kwargs):
    """
    Fit portfolio weights once per fold, using ONLY that fold's training
    window. This is the line that makes the whole study out-of-sample: the
    weights produced here are never touched again against the data used to
    produce them, only against the following fold's unseen test window.

    Args:
        name: method label, used only in diagnostic prints
        returns: full daily-return DataFrame, columns = assets
        splits: list of (train_idx, test_idx) from `build_splits`
        weight_fn: one of the `portfolio.construction` functions
        weight_kwargs: kwargs to pass to `weight_fn` (e.g. cov_method)

    Returns:
        Tuple of (fold_weights, n_fallback) where fold_weights is a list of
        (test_idx, weights) pairs and n_fallback counts folds where the
        optimizer failed to converge and construction.py's own fallback
        silently substituted equal weight (visible here via the
        RuntimeWarning it raises).
    """
    assets = returns.columns
    fold_weights = []
    n_fallback = 0

    for train_idx, test_idx in splits:
        if len(test_idx) == 0:
            continue
        train_ret = returns.iloc[train_idx]

        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                w = weight_fn(train_ret, **weight_kwargs)
            if any("falling back to equal weight" in str(rec.message) for rec in caught):
                n_fallback += 1
        except ValueError as exc:
            print(f"  [{name}] fold ending {train_ret.index[-1].date()}: "
                  f"{exc}; using equal weight for this fold")
            w = construction.equal_weight(train_ret)
            n_fallback += 1

        w = w.reindex(assets).fillna(0.0)
        total = float(w.sum())
        w = w / total if total > 0 else pd.Series(1.0 / len(assets), index=assets)
        fold_weights.append((test_idx, w))

    return fold_weights, n_fallback


def simulate_from_weights(returns, fold_weights, cost_model):
    """
    Day-step the out-of-sample period given a fixed sequence of per-fold
    target weights, letting weights drift with daily returns within a fold
    and charging the transition cost -- via `rebalance.rebalance_trades`
    and `rebalance.rebalance_cost` -- at the first day of each new fold,
    when the portfolio moves from wherever the prior fold's drift left it
    to the new fold's freshly-fit target.

    The cost-charging mechanics mirror `rebalance.simulate_rebalancing`:
    a day's return is marked to market first, then any cost due that day is
    subtracted from that same day's return, so a cost is never charged
    against a stale prior-day value.

    Args:
        returns: full daily-return DataFrame, columns = assets
        fold_weights: list of (test_idx, target_weights) from
            `fit_weights_per_fold`
        cost_model: a cost model (e.g. USEquityCostModel()), or None to
            simulate frictionlessly

    Returns:
        Dict with:
            daily_returns: Series of realized per-day portfolio returns
            per_fold_returns: Series of compounded return per fold, indexed
                by fold number
            total_turnover: sum of per-rebalance turnover (fraction of
                portfolio value) across the whole simulation
            total_cost: cumulative dollar-equivalent cost (portfolio starts
                at 1.0, so this is cost per dollar invested at inception)
            total_cost_drag: sum of per-rebalance cost-as-fraction-of-value,
                uncompounded -- the additive "percentage points of return
                given up to costs" number
            n_rebalances: number of rebalance events (== number of folds
                with at least one out-of-sample day)
    """
    assets = returns.columns
    weights = pd.Series(0.0, index=assets)  # start flat / all cash
    portfolio_value = 1.0

    dates, daily_returns, fold_ids = [], [], []
    total_turnover = 0.0
    total_cost = 0.0
    total_cost_drag = 0.0
    n_rebalances = 0

    for fold_id, (test_idx, target) in enumerate(fold_weights):
        test_ret = returns.iloc[test_idx]

        for i, (date, day_ret) in enumerate(test_ret.iterrows()):
            day_ret = day_ret.fillna(0.0)
            grown = weights * (1 + day_ret)
            growth_factor = float(grown.sum())

            if growth_factor == 0:
                day_return = 0.0
                weights_post_growth = grown
            else:
                day_return = growth_factor - 1.0
                weights_post_growth = grown / growth_factor
            portfolio_value *= (1 + day_return)

            if i == 0:
                trade_notional = rebalance.rebalance_trades(weights_post_growth, target, portfolio_value)
                turnover = float(trade_notional.abs().sum()) / portfolio_value if portfolio_value > 0 else 0.0
                total_turnover += turnover
                n_rebalances += 1

                if cost_model is not None:
                    cost = rebalance.rebalance_cost(weights_post_growth, target, portfolio_value, cost_model)
                    total_cost += cost
                    cost_drag = cost / portfolio_value if portfolio_value > 0 else 0.0
                    total_cost_drag += cost_drag
                    day_return -= cost_drag
                    portfolio_value *= (1 - cost_drag)

                weights = target.copy()
            else:
                weights = weights_post_growth

            dates.append(date)
            daily_returns.append(day_return)
            fold_ids.append(fold_id)

    daily = pd.Series(daily_returns, index=pd.DatetimeIndex(dates), name="return")
    fold_id_series = pd.Series(fold_ids, index=daily.index)
    per_fold_returns = daily.groupby(fold_id_series).apply(lambda s: float((1 + s).prod() - 1))

    return {
        "daily_returns": daily,
        "per_fold_returns": per_fold_returns,
        "total_turnover": float(total_turnover),
        "total_cost": float(total_cost),
        "total_cost_drag": float(total_cost_drag),
        "n_rebalances": n_rebalances,
    }


def evaluate_method(name, returns, splits, weight_fn, weight_kwargs, cost_model):
    """
    Fit one method across every fold, simulate it both frictionlessly
    (gross) and with costs (net), and summarize both.

    Args:
        name: method label
        returns: full daily-return DataFrame
        splits: walk-forward splits from `build_splits`
        weight_fn, weight_kwargs: identify the construction method
        cost_model: cost model for the net simulation

    Returns:
        Dict of results, gross and net metrics plus the raw return series
        needed for the pairwise statistical comparisons downstream
    """
    fold_weights, n_fallback = fit_weights_per_fold(name, returns, splits, weight_fn, weight_kwargs)
    effective_ns = [risk.concentration(w)["effective_n"] for _, w in fold_weights]

    gross = simulate_from_weights(returns, fold_weights, cost_model=None)
    net = simulate_from_weights(returns, fold_weights, cost_model=cost_model)

    gross_summary = metrics.summarize(gross["daily_returns"], n_trials=1)
    net_summary = metrics.summarize(net["daily_returns"], n_trials=1)

    n_years = len(net["daily_returns"]) / PERIODS_PER_YEAR

    return {
        "name": name,
        "n_folds": len(fold_weights),
        "n_fallback_to_equal_weight": n_fallback,
        "mean_effective_n": float(np.mean(effective_ns)) if effective_ns else np.nan,
        "annualized_return_gross": gross_summary["annualized_return"],
        "annualized_vol_gross": gross_summary["annualized_volatility"],
        "sharpe_gross": gross_summary["sharpe_ratio"],
        "max_drawdown_gross": gross_summary["max_drawdown"],
        "annualized_turnover": net["total_turnover"] / n_years if n_years > 0 else np.nan,
        "total_cost_drag": net["total_cost_drag"],
        "annualized_cost_drag": net["total_cost_drag"] / n_years if n_years > 0 else np.nan,
        "annualized_return_net": net_summary["annualized_return"],
        "annualized_vol_net": net_summary["annualized_volatility"],
        "sharpe_net": net_summary["sharpe_ratio"],
        "max_drawdown_net": net_summary["max_drawdown"],
        "daily_returns_net": net["daily_returns"],
        "per_fold_returns_net": net["per_fold_returns"],
    }


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def compare_to_equal_weight(method_result, ew_result):
    """
    Paired comparison of a method's net-of-cost out-of-sample returns
    against equal weight's, on the identical dates and identical folds.

    Args:
        method_result, ew_result: dicts from `evaluate_method`

    Returns:
        Dict with the paired t-test on daily return differences and the
        fraction of rebalance periods (folds) the method beat equal weight
    """
    daily = pd.DataFrame({
        "method": method_result["daily_returns_net"],
        "ew": ew_result["daily_returns_net"],
    }).dropna()

    if len(daily) >= 2 and daily["method"].std() > 0:
        tstat, pval = scipy_stats.ttest_rel(daily["method"], daily["ew"])
    else:
        tstat, pval = np.nan, np.nan

    folds = pd.DataFrame({
        "method": method_result["per_fold_returns_net"],
        "ew": ew_result["per_fold_returns_net"],
    }).dropna()
    wins = int((folds["method"] > folds["ew"]).sum())
    n_compared_folds = len(folds)

    return {
        "mean_daily_diff": float(daily["method"].mean() - daily["ew"].mean()) if len(daily) else np.nan,
        "t_stat": float(tstat) if tstat == tstat else np.nan,  # NaN-safe
        "p_value": float(pval) if pval == pval else np.nan,
        "wins_vs_ew": wins,
        "n_compared_folds": n_compared_folds,
        "win_rate_vs_ew": wins / n_compared_folds if n_compared_folds else np.nan,
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_results_table(results):
    header = (
        f"{'Method':<32}{'AnnRet(g)':>10}{'Vol(g)':>8}{'Sharpe(g)':>10}"
        f"{'MaxDD(g)':>9}{'Turnover':>10}{'CostDrag':>10}{'Sharpe(n)':>10}{'EffN':>7}"
    )
    print("\n" + header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['name']:<32}{r['annualized_return_gross']:>9.2%} "
            f"{r['annualized_vol_gross']:>7.2%} {r['sharpe_gross']:>9.3f} "
            f"{r['max_drawdown_gross']:>8.2%} {r['annualized_turnover']:>9.2f} "
            f"{r['annualized_cost_drag']:>9.2%} {r['sharpe_net']:>9.3f} "
            f"{r['mean_effective_n']:>6.2f}"
        )


def print_stats_table(stats_rows):
    header = f"{'Method':<32}{'MeanDailyDiff':>15}{'t-stat':>9}{'p-value':>10}{'WinsVsEW':>12}"
    print("\n" + header)
    print("-" * len(header))
    for s in stats_rows:
        print(
            f"{s['name']:<32}{s['mean_daily_diff']:>+15.6f}{s['t_stat']:>9.3f}"
            f"{s['p_value']:>10.4f}{s['wins_vs_ew']:>6d}/{s['n_compared_folds']:<5d}"
            f"({s['win_rate_vs_ew']:.0%})"
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Walk-forward test of whether any portfolio.construction optimizer "
            "beats naive 1/N out of sample, net of transaction costs."
        )
    )
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS,
                        help="Investable universe (default: 27 US large caps across sectors)")
    parser.add_argument("--benchmark", default=DEFAULT_BENCHMARK,
                        help="Buy-and-hold context benchmark ticker")
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=DEFAULT_END)
    parser.add_argument("--train-window", type=int, default=DEFAULT_TRAIN_WINDOW,
                        help="Trading days in the rolling estimation window (default 756, ~3 years)")
    parser.add_argument("--rebalance-freq", choices=sorted(FREQ_TRADING_DAYS), default="quarterly",
                        help="How often weights are refit and the portfolio rebalanced")
    parser.add_argument("--out", default=str(REPO_ROOT / "data" / "portfolio_study_results.csv"),
                        help="Path to write the main results CSV")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    returns, spy_returns, excluded = build_returns(args.tickers, args.benchmark, args.start, args.end)

    test_size = FREQ_TRADING_DAYS[args.rebalance_freq]
    splits = build_splits(len(returns), args.train_window, test_size)
    oos_start_date = returns.index[splits[0][1][0]]
    oos_end_date = returns.index[splits[-1][1][-1]]
    print(f"\n{len(splits)} walk-forward folds, {args.rebalance_freq} rebalancing, "
          f"{args.train_window}-day rolling training window")
    print(f"Out-of-sample span: {oos_start_date.date()} to {oos_end_date.date()}")

    cost_model = USEquityCostModel()

    results = []
    for name, fn, kwargs in METHOD_CONFIGS:
        print(f"\nFitting {name} across {len(splits)} folds ...")
        results.append(evaluate_method(name, returns, splits, fn, kwargs, cost_model))

    ew_result = next(r for r in results if r["name"] == "equal_weight")

    stats_rows = []
    for r in results:
        cmp = compare_to_equal_weight(r, ew_result)
        cmp["name"] = r["name"]
        stats_rows.append(cmp)

    best = max(results, key=lambda r: r["sharpe_net"] if r["sharpe_net"] == r["sharpe_net"] else -np.inf)
    trial_sharpes = [r["sharpe_net"] for r in results if r["sharpe_net"] == r["sharpe_net"]]
    dsr_best = metrics.deflated_sharpe_ratio(
        best["daily_returns_net"], n_trials=N_TRIALS, trial_sharpes=trial_sharpes,
        periods_per_year=PERIODS_PER_YEAR,
    )

    # SPY buy-and-hold, evaluated over the identical out-of-sample window every
    # method was tested on, for context. Frictionless: a single decade-plus buy
    # and hold pays one entry cost that is immaterial once annualized.
    spy_oos = spy_returns.reindex(ew_result["daily_returns_net"].index).fillna(0.0)
    spy_summary = metrics.summarize(spy_oos, n_trials=1)

    print_results_table(results)
    print(f"\nSPY buy-and-hold (context only, same OOS window): "
          f"AnnRet {spy_summary['annualized_return']:.2%}  Vol {spy_summary['annualized_volatility']:.2%}  "
          f"Sharpe {spy_summary['sharpe_ratio']:.3f}  MaxDD {spy_summary['max_drawdown']:.2%}")

    print_stats_table(stats_rows)

    print(f"\nBest method by net Sharpe: {best['name']} (Sharpe {best['sharpe_net']:.3f})")
    print(f"Deflated Sharpe Ratio ({best['name']}, n_trials={N_TRIALS}): {dsr_best:.4f}")

    for r in results:
        if r["n_fallback_to_equal_weight"] > 0:
            print(f"  note: {r['name']} fell back to equal weight in "
                  f"{r['n_fallback_to_equal_weight']}/{r['n_folds']} folds (solver non-convergence)")

    # ---- persist ----
    results_df = pd.DataFrame([
        {k: v for k, v in r.items() if k not in ("daily_returns_net", "per_fold_returns_net")}
        for r in results
    ]).set_index("name")
    stats_df = pd.DataFrame(stats_rows).set_index("name")
    combined = results_df.join(stats_df, how="left")
    combined.loc["SPY_buy_and_hold", "annualized_return_gross"] = spy_summary["annualized_return"]
    combined.loc["SPY_buy_and_hold", "annualized_vol_gross"] = spy_summary["annualized_volatility"]
    combined.loc["SPY_buy_and_hold", "sharpe_gross"] = spy_summary["sharpe_ratio"]
    combined.loc["SPY_buy_and_hold", "max_drawdown_gross"] = spy_summary["max_drawdown"]

    combined.to_csv(out_path)
    print(f"\nSaved results to {out_path}")

    meta = {
        "n_tickers_requested": len(args.tickers),
        "n_tickers_used": len(returns.columns),
        "excluded_tickers": "; ".join(f"{t}:{reason}" for t, reason in excluded) or "none",
        "start": args.start,
        "end": args.end,
        "train_window_days": args.train_window,
        "rebalance_freq": args.rebalance_freq,
        "n_folds": len(splits),
        "oos_start": str(oos_start_date.date()),
        "oos_end": str(oos_end_date.date()),
        "best_method": best["name"],
        "best_method_sharpe_net": best["sharpe_net"],
        "deflated_sharpe_best": dsr_best,
        "n_trials": N_TRIALS,
    }
    meta_path = out_path.with_name(out_path.stem + "_meta.csv")
    pd.Series(meta).to_csv(meta_path, header=["value"])
    print(f"Saved run metadata to {meta_path}")


if __name__ == "__main__":
    main()
