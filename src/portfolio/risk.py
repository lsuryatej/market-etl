"""
Portfolio-Level Risk
=====================

Why this module exists
-----------------------
`metrics.py` answers "how risky is this one return series." This module
answers the harder question: "how risky is this *combination* of return
series, and which piece of it is actually driving that risk."

The single most important idea here is that risk does not add up the way
position size does. A portfolio that is 5% one stock and 5% another stock
is not simply "10% risk" unless those two stocks move independently. If
they are highly correlated, the two 5% positions behave like one 10%
position in a single risk factor. If they are negatively correlated, the
combination can carry less risk than either position alone. Weight tells
you exposure; it does not tell you risk. `marginal_risk_contribution` and
`component_risk_contribution` exist to separate the two.

The second idea worth internalizing before reading further: a benign
correlation matrix computed on calm-market history is not a promise of
future diversification. Correlations across risky assets tend to rise
toward 1 exactly during crashes, which is exactly when diversification is
supposed to protect you. `correlation_summary` reports the calm-market
number because that is usually all the data supports, but the number
should be read as an optimistic upper bound on how much protection you
actually have in a stress scenario, not a guarantee.

Conventions
-----------
`weights` is a pandas Series indexed by asset identifier (ticker), summing
to (approximately) 1.0 for a fully invested long-only portfolio, though
nothing here requires that; short weights and cash-drag portfolios (weights
summing to less than 1) both work.

`returns` is a DataFrame of per-period fractional returns, one column per
asset, indexed by date. Every function here aligns to `weights.index`
first, so extra columns in `returns` that are not held are simply ignored.
"""

import numpy as np
import pandas as pd

from metrics import (
    TRADING_DAYS_PER_YEAR,
    alpha_beta,
    conditional_value_at_risk,
    max_drawdown,
    value_at_risk,
)


def _clean_weights(weights):
    """Coerce to a float Series, no reindexing performed here."""
    return pd.Series(weights).astype(float)


def portfolio_returns(weights, returns):
    """
    Weighted portfolio return series from asset-level returns.

    Rows where any held asset is missing a return are dropped rather than
    treated as a zero return for that asset. Silently substituting zero
    for a missing return understates that asset's true move and quietly
    biases the combined series; dropping the row is the honest choice,
    even though it costs data.

    Args:
        weights: Series of portfolio weights, indexed by asset
        returns: DataFrame of per-period returns, one column per asset,
            must contain every asset in `weights.index`

    Returns:
        Series of per-period weighted portfolio returns

    Raises:
        KeyError: If an asset in `weights` has no matching column in
            `returns`
    """
    w = _clean_weights(weights)
    aligned = returns[w.index].astype(float).dropna(how="any")
    return aligned.mul(w, axis=1).sum(axis=1).rename("portfolio_return")


def portfolio_volatility(weights, cov, periods_per_year=None):
    """
    Portfolio standard deviation from weights and a covariance matrix:
    sqrt(w' Cov w).

    This is the quadratic form that all the risk-contribution machinery
    below is built on. `cov` should be a per-period covariance (e.g. from
    `returns.cov()`); the result is in that same periodicity unless
    `periods_per_year` is given, in which case it is scaled by
    sqrt(periods_per_year) to match `metrics.annualized_volatility`.

    Args:
        weights: Series of portfolio weights, indexed by asset
        cov: Covariance matrix (DataFrame) covering at least every asset
            in `weights`
        periods_per_year: If given, annualizes the result by
            sqrt(periods_per_year); if None, returns the raw per-period
            volatility implied by `cov`'s periodicity

    Returns:
        Portfolio volatility as a non-negative float
    """
    w = _clean_weights(weights)
    c = cov.loc[w.index, w.index].astype(float)

    variance = float(w.values @ c.values @ w.values)
    # Floating point can push a near-zero variance slightly negative;
    # clip rather than let sqrt raise or silently return NaN.
    variance = max(variance, 0.0)

    vol = np.sqrt(variance)
    if periods_per_year is not None:
        vol *= np.sqrt(periods_per_year)
    return float(vol)


def portfolio_var_cvar(weights, returns, confidence=0.95):
    """
    Value at Risk and Conditional VaR of the combined portfolio return
    series, reusing `metrics.value_at_risk` / `conditional_value_at_risk`
    on the weighted series rather than reimplementing the quantile logic.

    Args:
        weights: Series of portfolio weights, indexed by asset
        returns: DataFrame of per-period returns, one column per asset
        confidence: Confidence level, e.g. 0.95

    Returns:
        Dict with "var" and "cvar", both positive fractions representing
        a loss
    """
    port_ret = portfolio_returns(weights, returns)
    return {
        "var": value_at_risk(port_ret, confidence),
        "cvar": conditional_value_at_risk(port_ret, confidence),
    }


def marginal_risk_contribution(weights, cov):
    """
    Marginal risk contribution of each asset: the rate at which total
    portfolio volatility changes for an infinitesimal increase in that
    asset's weight, i.e. d(portfolio_vol)/d(w_i) = (Cov w)_i / portfolio_vol.

    This is where the "risk is not the same as weight" idea becomes a
    number. An asset's marginal contribution depends on its covariance
    with *every other holding*, not on its size in isolation: a small
    position in something uncorrelated with the rest of the book can have
    a low, even negative, marginal contribution (it dampens total risk),
    while a small position in something highly correlated with the
    portfolio's largest holding can have an outsized marginal contribution,
    because it is effectively doubling down on an existing bet.

    Args:
        weights: Series of portfolio weights, indexed by asset
        cov: Covariance matrix (DataFrame) covering at least every asset
            in `weights`

    Returns:
        Series of marginal risk contributions, indexed by asset, in the
        same units as `portfolio_volatility(weights, cov)`
    """
    w = _clean_weights(weights)
    c = cov.loc[w.index, w.index].astype(float)

    port_vol = portfolio_volatility(w, c)
    if port_vol == 0:
        return pd.Series(0.0, index=w.index)

    cov_w = c.values @ w.values
    return pd.Series(cov_w / port_vol, index=w.index)


def component_risk_contribution(weights, cov):
    """
    Component risk contribution of each asset: marginal risk contribution
    scaled by that asset's weight, w_i * MCR_i.

    The defining identity is that these components sum *exactly* to total
    portfolio volatility (an application of Euler's theorem to the
    fact that volatility is homogeneous of degree 1 in the weights). That
    identity is what makes component contribution useful as an attribution
    tool: it is a genuine decomposition of "where the risk comes from,"
    not an approximation, so component contributions can be ranked and
    compared directly against each other and against the portfolio total.

    Args:
        weights: Series of portfolio weights, indexed by asset
        cov: Covariance matrix (DataFrame) covering at least every asset
            in `weights`

    Returns:
        Series of component risk contributions, indexed by asset,
        summing to `portfolio_volatility(weights, cov)`
    """
    w = _clean_weights(weights)
    mcr = marginal_risk_contribution(w, cov)
    return w * mcr


def concentration(weights):
    """
    Herfindahl-Hirschman Index (HHI) and effective number of holdings.

    HHI is the sum of squared weights. It is a standard concentration
    measure precisely because it is squared: a portfolio with one 60%
    position and nine 4.4% positions is not meaningfully "a ten-stock
    portfolio" just because ten names appear on the statement, and HHI
    reflects that (it is dominated by the 60% term) where a simple count
    of holdings would not.

    Effective N, 1/HHI, translates HHI back into an intuitive unit: "this
    portfolio behaves, risk-wise, like an equally-weighted portfolio of
    this many names." Ten positions where one is 60% has an effective N
    around 2.6, not 10, which is a more honest description of how
    diversified the book actually is.

    Args:
        weights: Series of portfolio weights, indexed by asset

    Returns:
        Dict with "hhi" (in [0, 1] for a fully invested long-only
        portfolio) and "effective_n"
    """
    w = _clean_weights(weights)
    hhi = float((w ** 2).sum())
    effective_n = (1.0 / hhi) if hhi > 0 else np.nan
    return {"hhi": hhi, "effective_n": effective_n}


def correlation_summary(returns):
    """
    Summary of pairwise correlations across a return DataFrame: mean,
    median, max, and the single most-correlated pair.

    Read this alongside the module docstring's warning: pairwise
    correlations estimated from calm-market history routinely understate
    how correlated assets become during a crash. A mean pairwise
    correlation of 0.2 today does not mean the portfolio will behave like
    twenty independent bets when it matters; correlations across risky
    assets have a well-documented tendency to converge toward 1 in a
    broad selloff, which is exactly when the diversification this number
    implies is needed most and least available.

    Args:
        returns: DataFrame of per-period returns, one column per asset
            (at least two columns are required to form a pair)

    Returns:
        Dict with "mean_correlation", "median_correlation",
        "max_correlation", and "max_pair" (a tuple of the two asset
        identifiers), or all-NaN / None values if fewer than two assets
        are provided
    """
    corr = returns.astype(float).corr()
    assets = list(corr.columns)

    pairs = []
    for i in range(len(assets)):
        for j in range(i + 1, len(assets)):
            value = corr.iloc[i, j]
            if not np.isnan(value):
                pairs.append((assets[i], assets[j], float(value)))

    if not pairs:
        return {
            "mean_correlation": np.nan,
            "median_correlation": np.nan,
            "max_correlation": np.nan,
            "max_pair": None,
        }

    values = [p[2] for p in pairs]
    top = max(pairs, key=lambda p: p[2])

    return {
        "mean_correlation": float(np.mean(values)),
        "median_correlation": float(np.median(values)),
        "max_correlation": float(top[2]),
        "max_pair": (top[0], top[1]),
    }


def portfolio_beta(weights, returns, benchmark_returns):
    """
    Portfolio beta against a benchmark, reusing `metrics.alpha_beta` on
    the combined weighted return series rather than averaging individual
    asset betas (which would ignore how the assets co-move with each
    other and with the benchmark).

    Args:
        weights: Series of portfolio weights, indexed by asset
        returns: DataFrame of per-period asset returns
        benchmark_returns: Series of per-period benchmark returns, aligned
            by date to `returns`

    Returns:
        Portfolio beta as a float, or NaN if it cannot be estimated
    """
    port_ret = portfolio_returns(weights, returns)
    return alpha_beta(port_ret, benchmark_returns)["beta"]


def drawdown_series(portfolio_returns):
    """
    Peak-to-current drawdown at every point along a portfolio return
    series, as a negative fraction.

    Where `metrics.max_drawdown` returns a single worst number,
    this returns the full path, useful for plotting how long a portfolio
    spent underwater and how deep it got at each point, not just at the
    single worst moment.

    Args:
        portfolio_returns: Series of per-period portfolio returns

    Returns:
        Series of drawdowns (<=0), same index as the (NaN-dropped) input
    """
    r = pd.Series(portfolio_returns).astype(float).dropna()
    if r.empty:
        return r
    equity = (1 + r).cumprod()
    running_peak = equity.cummax()
    return (equity / running_peak - 1).rename("drawdown")


def risk_report(weights, returns, benchmark_returns=None, confidence=0.95,
                periods_per_year=TRADING_DAYS_PER_YEAR):
    """
    Compute the full portfolio risk suite in one call.

    Args:
        weights: Series of portfolio weights, indexed by asset
        returns: DataFrame of per-period returns, one column per asset
        benchmark_returns: Optional benchmark return series for beta
        confidence: Confidence level for VaR/CVaR
        periods_per_year: Number of return periods in a year, used to
            annualize volatility

    Returns:
        Dict covering volatility, VaR/CVaR, max drawdown, concentration,
        correlation summary, and per-asset marginal/component risk
        contributions (the last two as Series, not scalars)
    """
    w = _clean_weights(weights)
    aligned_returns = returns[w.index].astype(float)
    cov = aligned_returns.cov()

    port_ret = portfolio_returns(w, returns)
    var_cvar = portfolio_var_cvar(w, returns, confidence)
    conc = concentration(w)
    corr = correlation_summary(aligned_returns)

    report = {
        "n_assets": int(len(w)),
        "portfolio_volatility": portfolio_volatility(w, cov),
        "annualized_volatility": portfolio_volatility(w, cov, periods_per_year),
        "var": var_cvar["var"],
        "cvar": var_cvar["cvar"],
        "max_drawdown": max_drawdown(port_ret),
        "hhi": conc["hhi"],
        "effective_n": conc["effective_n"],
        "mean_correlation": corr["mean_correlation"],
        "median_correlation": corr["median_correlation"],
        "max_correlation": corr["max_correlation"],
        "max_correlation_pair": corr["max_pair"],
        "marginal_risk_contribution": marginal_risk_contribution(w, cov),
        "component_risk_contribution": component_risk_contribution(w, cov),
    }

    if benchmark_returns is not None:
        report["beta"] = portfolio_beta(w, returns, benchmark_returns)

    return report


def format_risk_report(report, title="Portfolio Risk Report"):
    """
    Render a `risk_report()` dict as an aligned, human-readable block of
    text, in the same style as `metrics.format_summary`.

    Args:
        report: Dict produced by `risk_report()`
        title: Heading to print above the metrics

    Returns:
        Formatted multi-line string
    """
    percent_keys = {
        "portfolio_volatility", "annualized_volatility", "var", "cvar",
        "max_drawdown", "mean_correlation", "median_correlation",
        "max_correlation",
    }
    labels = {
        "n_assets": "Holdings",
        "portfolio_volatility": "Volatility (per period)",
        "annualized_volatility": "Volatility (annualized)",
        "var": "VaR",
        "cvar": "CVaR",
        "max_drawdown": "Max drawdown",
        "hhi": "HHI",
        "effective_n": "Effective N",
        "mean_correlation": "Mean correlation",
        "median_correlation": "Median correlation",
        "max_correlation": "Max correlation",
        "max_correlation_pair": "Most correlated pair",
        "beta": "Beta",
    }

    lines = [title, "-" * len(title)]
    for key, label in labels.items():
        if key not in report:
            continue
        value = report[key]
        if value is None:
            rendered = "n/a"
        elif isinstance(value, float) and np.isnan(value):
            rendered = "n/a"
        elif key == "n_assets":
            rendered = f"{int(value)}"
        elif key == "effective_n":
            rendered = f"{value:.2f}"
        elif key == "max_correlation_pair":
            rendered = f"{value[0]} / {value[1]}"
        elif key in percent_keys:
            rendered = f"{value:.2%}"
        else:
            rendered = f"{value:.3f}"
        lines.append(f"  {label:<28}{rendered:>16}")

    if "component_risk_contribution" in report:
        ccr = report["component_risk_contribution"].sort_values(ascending=False)
        lines.append("")
        lines.append("  Component risk contribution")
        for asset, value in ccr.items():
            lines.append(f"    {str(asset):<26}{value:.4f}")

    return "\n".join(lines)
