"""
Portfolio Construction
=======================

Why this module exists
-----------------------
`sizing.py` answers "how big is one position." This module answers the
next question: given several assets you have decided to hold, how do you
split capital across them?

Every function here takes a returns DataFrame (columns = assets, rows =
per-period returns) and returns a weights `pd.Series` indexed by asset,
summing to 1.0. All methods are long-only unless the docstring says
otherwise.

**Equal weight is the benchmark, not a strawman.** DeMiguel, Garlappi &
Uppal (2009) tested fourteen optimized portfolio construction methods
against naive 1/N across multiple datasets and found that none reliably
beat it out of sample, after accounting for estimation error. The
mean-variance machinery below is real and useful, but it earns its
complexity only when it beats 1/N on data the method did not see. Treat
`equal_weight` as the thing every other function in this file has to
justify beating, not a placeholder to replace.

**Covariance estimation matters as much as the optimizer.** Every
optimizer here (`risk_parity`, `minimum_variance`, `maximum_sharpe`)
consumes a covariance matrix, and the quality of that matrix bounds the
quality of the answer no matter how carefully the optimization itself is
solved. See `covariance_matrix` for why the default is Ledoit-Wolf
shrinkage rather than the plain sample covariance.

**On convergence and concentration.** Mean-variance optimizers are
notorious for turning small estimation errors into extreme, concentrated
weights (100% in one asset, large short-like tilts at the cap boundary).
Every optimizer here accepts `max_weight` to cap concentration, and falls
back to equal weight (with a warning) rather than returning whatever a
non-converged solver last tried, since a silently-wrong-but-plausible
weight vector is worse than an obviously conservative one.

References
----------
DeMiguel, V., Garlappi, L., and Uppal, R. (2009). "Optimal Versus Naive
Diversification: How Inefficient is the 1/N Portfolio Strategy?" Review of
Financial Studies.

Ledoit, O. and Wolf, M. (2004). "Honey, I Shrunk the Sample Covariance
Matrix." Journal of Portfolio Management.
"""

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from metrics import TRADING_DAYS_PER_YEAR


def _validate_returns(returns, require_multiple_assets=False):
    """
    Shared input validation for every constructor in this module.

    Args:
        returns: Candidate returns DataFrame
        require_multiple_assets: If True, also reject single-asset input.
            Only meaningful for methods that make an allocation *decision*
            between assets (risk parity, minimum variance, maximum
            Sharpe); equal weight and inverse volatility are well-defined
            (and trivial) on a single asset, so they do not require this.

    Raises:
        ValueError: If returns is not a non-empty DataFrame with at least
            one column, if any column is entirely NaN, or (when required)
            if there is only one asset
    """
    if not isinstance(returns, pd.DataFrame) or returns.empty or returns.shape[1] == 0:
        raise ValueError("returns must be a non-empty DataFrame with at least one asset column")

    all_nan_cols = returns.columns[returns.isna().all()].tolist()
    if all_nan_cols:
        raise ValueError(f"columns are entirely NaN: {all_nan_cols}")

    if require_multiple_assets and returns.shape[1] < 2:
        raise ValueError(
            "this method allocates across assets and is meaningless with "
            f"a single asset (got {returns.shape[1]} column); use "
            "equal_weight or inverse_volatility instead"
        )


def _validate_max_weight(max_weight, n_assets):
    """
    Check that a concentration cap is achievable given the asset count.

    Args:
        max_weight: Cap on any single weight, or None for no cap
        n_assets: Number of assets being allocated across

    Raises:
        ValueError: If max_weight is not in (0, 1], or is too tight to
            let weights sum to 1.0 across n_assets positions
    """
    if max_weight is None:
        return
    if not (0 < max_weight <= 1):
        raise ValueError(f"max_weight must be in (0, 1], got {max_weight}")
    if max_weight * n_assets < 1.0 - 1e-9:
        raise ValueError(
            f"max_weight={max_weight} on {n_assets} assets cannot sum to "
            f"1.0 (max achievable total is {max_weight * n_assets:.4f})"
        )


def _equal_weight_fallback(assets, reason):
    """Equal-weight Series with a warning, used whenever an optimizer bails."""
    warnings.warn(f"falling back to equal weight: {reason}", RuntimeWarning, stacklevel=3)
    return pd.Series(1.0 / len(assets), index=assets)


def covariance_matrix(returns, method="ledoit_wolf"):
    """
    Estimate the per-period covariance matrix of asset returns.

    This choice matters more than it looks. Sample covariance is an
    unbiased estimator, but "unbiased" is not the same as "good enough to
    optimize against." With N assets and T observations, sample
    covariance needs T much larger than N to be well conditioned; with a
    typical research window (a few years of daily data) and a portfolio of
    more than a handful of names, T/N is often uncomfortably small. A
    badly conditioned covariance matrix has near-collinear directions with
    tiny estimated variance, and a mean-variance optimizer will find them
    and bet heavily on them, mistaking estimation noise for a genuine
    low-risk opportunity. The result is extreme, unstable weights that
    reshuffle completely if you resample the same underlying process.

    Ledoit-Wolf shrinkage addresses this by blending the sample covariance
    toward a structured target (implicitly, a scaled identity matrix) with
    a shrinkage intensity chosen analytically to minimize expected
    estimation error. It gives up a little bias for a large reduction in
    variance, and in practice this trade improves out-of-sample portfolio
    behavior more reliably than switching objective functions does. This
    is why it, not sample covariance, is the default here.

    Args:
        returns: DataFrame of per-period returns, columns = assets
        method: "ledoit_wolf" (default) or "sample"

    Returns:
        DataFrame covariance matrix, indexed and columned by asset

    Raises:
        ValueError: If returns is empty, has all-NaN columns, or method is
            not one of "sample" / "ledoit_wolf"
    """
    _validate_returns(returns)
    if method not in ("sample", "ledoit_wolf"):
        raise ValueError(f"method must be 'sample' or 'ledoit_wolf', got {method!r}")

    clean = returns.dropna(how="any")
    if len(clean) < 2:
        raise ValueError("need at least 2 fully-observed rows to estimate a covariance matrix")

    if method == "sample":
        cov = clean.cov()
    else:
        lw = LedoitWolf().fit(clean.values)
        cov = pd.DataFrame(lw.covariance_, index=clean.columns, columns=clean.columns)

    return cov


def risk_contributions(weights, cov):
    """
    Fraction of total portfolio variance contributed by each asset.

    Asset i's contribution to portfolio variance is w_i * (Sigma w)_i;
    dividing by total portfolio variance (w' Sigma w) normalizes these to
    fractions that sum to 1.0, which is the natural unit for comparing
    "how much of the portfolio's risk does this position drive" across
    assets with very different weights.

    This is the definition risk parity optimizes against: a risk-parity
    portfolio is exactly the weight vector where every entry of this
    function's output is equal (1/N each).

    Args:
        weights: Array-like of portfolio weights, summing to 1.0
        cov: Covariance matrix aligned to the same asset order as weights
            (DataFrame or ndarray)

    Returns:
        numpy array of risk contribution fractions, summing to 1.0

    Raises:
        ValueError: If portfolio variance is zero or negative (a
            degenerate covariance matrix, or all-zero weights)
    """
    w = np.asarray(weights, dtype=float)
    c = np.asarray(cov, dtype=float)

    portfolio_var = w @ c @ w
    if portfolio_var <= 0:
        raise ValueError(
            f"portfolio variance is {portfolio_var}; risk contributions are "
            "undefined without positive portfolio risk"
        )

    marginal_contribution = c @ w
    return (w * marginal_contribution) / portfolio_var


def equal_weight(returns):
    """
    1/N across all assets.

    This is the benchmark, not a placeholder. DeMiguel, Garlappi & Uppal
    (2009) found that fourteen more sophisticated construction methods,
    tested out of sample across multiple real datasets, failed to reliably
    beat naive 1/N once estimation error was accounted for -- the
    optimizers' theoretical edge was real in-sample and evaporated out of
    sample. Any method in this module that cannot beat equal weight on
    data it did not see is not worth the estimation risk and complexity it
    adds. Use this function's output as the yardstick, not the fallback.

    Args:
        returns: DataFrame of per-period returns, columns = assets

    Returns:
        Series of weights, each exactly 1/N, indexed by asset

    Raises:
        ValueError: If returns is empty or has an all-NaN column
    """
    _validate_returns(returns)
    n = returns.shape[1]
    return pd.Series(1.0 / n, index=returns.columns)


def inverse_volatility(returns):
    """
    Weight each asset in inverse proportion to its own volatility.

    A cheap, stable approximation to risk balancing: it gives less capital
    to noisier assets without needing to estimate the full covariance
    matrix (and its off-diagonal correlations), which makes it far more
    stable than a mean-variance optimizer when data is short. It is not
    the same thing as risk parity -- see `risk_parity`'s docstring for
    why -- but it is a reasonable, low-estimation-risk default when you
    want *something* better than 1/N and do not trust a full covariance
    estimate yet.

    Args:
        returns: DataFrame of per-period returns, columns = assets

    Returns:
        Series of weights proportional to 1 / volatility, summing to 1.0

    Raises:
        ValueError: If returns is empty, has an all-NaN column, or an
            asset has zero volatility (inverse vol is undefined)
    """
    _validate_returns(returns)
    vol = returns.std(ddof=1)
    if (vol == 0).any():
        zero_vol = vol.index[vol == 0].tolist()
        raise ValueError(f"assets with zero volatility have undefined inverse-vol weight: {zero_vol}")

    inv_vol = 1.0 / vol
    return inv_vol / inv_vol.sum()


def _solve_with_fallback(objective, n_assets, asset_names, max_weight, reason_label,
                         constraints=None):
    """
    Shared scipy.optimize.minimize (SLSQP) driver for the optimizers below.

    Starts from equal weight, enforces sum(w) = 1 and 0 <= w <= max_weight,
    and falls back to equal weight with a warning if the solver does not
    converge -- an unconverged result is not "approximately right," it is
    the solver's last guess, and returning it silently would be worse than
    admitting the optimization failed.

    Args:
        objective: Callable(weights_array) -> scalar to minimize
        n_assets: Number of assets
        asset_names: Index to attach to the result Series
        max_weight: Per-asset cap, or None for no cap beyond 1.0
        reason_label: Short description used in the fallback warning
        constraints: Extra scipy constraint dicts beyond the sum-to-1
            equality constraint (which is always included)

    Returns:
        Series of weights indexed by asset_names
    """
    upper = max_weight if max_weight is not None else 1.0
    bounds = [(0.0, upper)] * n_assets
    x0 = np.full(n_assets, 1.0 / n_assets)

    all_constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    if constraints:
        all_constraints.extend(constraints)

    result = minimize(
        objective, x0, method="SLSQP", bounds=bounds,
        constraints=all_constraints, options={"maxiter": 1000, "ftol": 1e-12},
    )

    if not result.success or np.any(np.isnan(result.x)):
        return _equal_weight_fallback(asset_names, f"{reason_label} ({result.message})")

    weights = np.clip(result.x, 0.0, None)
    weights = weights / weights.sum()
    return pd.Series(weights, index=asset_names)


def risk_parity(returns, cov_method="ledoit_wolf", max_weight=None):
    """
    Solve for weights where every asset contributes equal risk to the
    portfolio.

    This is a genuinely different objective from `inverse_volatility`, and
    the two are often confused. Inverse-vol weighting ignores
    correlation entirely; risk parity accounts for it, because an asset's
    actual contribution to portfolio risk depends on how it co-moves with
    everything else, not just its own volatility. Two assets with
    identical volatility contribute unequal risk if one is highly
    correlated with the rest of the book and the other is a diversifier --
    inverse-vol weights them the same; risk parity does not. The two
    approaches coincide only in the special case where all pairwise
    correlations are equal, which real portfolios do not have. Solving
    this numerically (rather than approximating with 1/vol) is the whole
    point of offering this function separately.

    Solved by minimizing the sum of squared differences between each
    asset's risk contribution (see `risk_contributions`) and the equal
    target 1/N, subject to weights summing to 1 and an optional
    concentration cap.

    Args:
        returns: DataFrame of per-period returns, columns = assets
        cov_method: Covariance estimator, passed to `covariance_matrix`
        max_weight: Optional cap on any single asset's weight

    Returns:
        Series of weights summing to 1.0, each asset contributing
        approximately equal risk

    Raises:
        ValueError: If returns is empty, has fewer than 2 assets, has an
            all-NaN column, or max_weight is infeasible for the asset count
    """
    _validate_returns(returns, require_multiple_assets=True)
    n = returns.shape[1]
    _validate_max_weight(max_weight, n)

    cov = covariance_matrix(returns, method=cov_method).values
    target = 1.0 / n

    def objective(w):
        contributions = risk_contributions(w, cov) if (w @ cov @ w) > 0 else np.full(n, target)
        return float(np.sum((contributions - target) ** 2))

    return _solve_with_fallback(objective, n, returns.columns, max_weight,
                                "risk parity optimizer did not converge")


def minimum_variance(returns, cov_method="ledoit_wolf", max_weight=None):
    """
    Solve for the long-only portfolio with the lowest possible variance.

    The minimum-variance portfolio ignores expected returns entirely and
    optimizes purely for stability, which is precisely what makes it
    useful: it isolates whether the covariance estimate alone (no
    return-forecasting error mixed in) can produce a sensible portfolio.
    It also tends to be the most reliable corner of the mean-variance
    frontier in practice, since expected-return estimates are far noisier
    than covariance estimates.

    Args:
        returns: DataFrame of per-period returns, columns = assets
        cov_method: Covariance estimator, passed to `covariance_matrix`
        max_weight: Optional cap on any single asset's weight

    Returns:
        Series of weights summing to 1.0 minimizing portfolio variance

    Raises:
        ValueError: If returns is empty, has fewer than 2 assets, has an
            all-NaN column, or max_weight is infeasible for the asset count
    """
    _validate_returns(returns, require_multiple_assets=True)
    n = returns.shape[1]
    _validate_max_weight(max_weight, n)

    cov = covariance_matrix(returns, method=cov_method).values

    def objective(w):
        return float(w @ cov @ w)

    return _solve_with_fallback(objective, n, returns.columns, max_weight,
                                "minimum variance optimizer did not converge")


def maximum_sharpe(returns, risk_free_rate=0.0, cov_method="ledoit_wolf",
                   max_weight=None, periods_per_year=TRADING_DAYS_PER_YEAR):
    """
    Solve for the tangency portfolio: the long-only weights that maximize
    annualized Sharpe ratio.

    This is the most estimation-hungry function in the module, because
    unlike `minimum_variance` and `risk_parity` it depends on expected
    returns, and expected returns are the hardest quantity in finance to
    estimate reliably (historical mean return over a few years of data is
    a genuinely poor forecast of future mean return, far noisier than the
    same window's covariance estimate). Treat the output with more
    skepticism than `minimum_variance`'s, and treat both with more
    skepticism than `equal_weight`'s -- see this module's docstring.

    Historical arithmetic mean return is annualized by `periods_per_year`
    and compared against `risk_free_rate` (also annualized) to form the
    Sharpe ratio being maximized; the covariance matrix is annualized the
    same way so both terms are in consistent units.

    Args:
        returns: DataFrame of per-period returns, columns = assets
        risk_free_rate: Annualized risk-free rate as a fraction
        cov_method: Covariance estimator, passed to `covariance_matrix`
        max_weight: Optional cap on any single asset's weight
        periods_per_year: Number of return periods in a year

    Returns:
        Series of weights summing to 1.0 maximizing annualized Sharpe ratio

    Raises:
        ValueError: If returns is empty, has fewer than 2 assets, has an
            all-NaN column, or max_weight is infeasible for the asset count
    """
    _validate_returns(returns, require_multiple_assets=True)
    n = returns.shape[1]
    _validate_max_weight(max_weight, n)

    cov = covariance_matrix(returns, method=cov_method).values * periods_per_year
    mean_returns = returns.mean().values * periods_per_year

    def objective(w):
        port_return = w @ mean_returns
        port_vol = np.sqrt(max(w @ cov @ w, 1e-18))
        return -(port_return - risk_free_rate) / port_vol

    return _solve_with_fallback(objective, n, returns.columns, max_weight,
                                "maximum Sharpe optimizer did not converge")
