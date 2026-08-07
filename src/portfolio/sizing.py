"""
Position Sizing
===============

Why this module exists
-----------------------
`backtest.py` decides *whether* to be long; this module decides *how much*.
That second question is where most retail accounts actually blow up. A
strategy with a real edge and terrible sizing still goes to zero; a
strategy with a mediocre edge and disciplined sizing survives to compound.
Getting the entry signal right is necessary and, on its own, not close to
sufficient.

Two families of sizing logic live here, and they answer different
questions:

**Risk-based sizing** (`fixed_fractional`) asks "how many shares can I buy
such that, if my stop is hit, I lose no more than X% of capital?" It needs
a stop price and says nothing about how volatile the asset is otherwise.

**Volatility-based sizing** (`volatility_target`) asks "how much of this
asset do I need to hold so its contribution to my portfolio's risk matches
a target, regardless of how volatile the asset happens to be?" This is
what makes positions comparable across assets: a 5% position in a
60%-vol biotech is not the same bet as a 5% position in a utility, even
though the capital allocated looks identical on a statement. Volatility
targeting normalizes for that before you compare bet sizes.

**Kelly sizing** (`kelly_fraction`, `fractional_kelly`, `kelly_from_returns`)
answers a third, harder question: given a known edge, what fraction of
capital *maximizes long-run geometric growth*? See the docstrings on those
functions for why the honest answer is "less than what the formula says."
"""

import numpy as np
import pandas as pd


def fixed_fractional(capital, risk_fraction, entry_price, stop_price):
    """
    Size a position so that a stop-out loses exactly `risk_fraction` of
    capital, regardless of how far away the stop is set.

    This is the standard way discretionary and systematic traders alike
    size individual trades: decide how much you are willing to lose (in
    dollars) before deciding how many shares that buys. A tight stop
    buys more shares for the same dollar risk than a wide stop, which is
    the entire point -- the position size compensates for the stop
    distance so that every trade risks the same amount.

    Args:
        capital: Total account capital available, in dollars
        risk_fraction: Fraction of capital to risk on this trade if the
            stop is hit (e.g. 0.01 for 1%)
        entry_price: Intended entry price per share
        stop_price: Stop-loss price per share

    Returns:
        Number of shares to buy (float; round down for a real order)

    Raises:
        ValueError: If capital <= 0, risk_fraction is not in (0, 1], or
            entry_price equals stop_price (division by zero risk distance)
    """
    if capital <= 0:
        raise ValueError(f"capital must be positive, got {capital}")
    if not (0 < risk_fraction <= 1):
        raise ValueError(f"risk_fraction must be in (0, 1], got {risk_fraction}")
    per_share_risk = abs(entry_price - stop_price)
    if per_share_risk == 0:
        raise ValueError("entry_price and stop_price must differ; "
                          "a zero-distance stop implies infinite shares")

    dollars_at_risk = capital * risk_fraction
    return dollars_at_risk / per_share_risk


def volatility_target(capital, target_annual_vol, asset_annual_vol, max_leverage=1.0):
    """
    Size a position so it contributes a target amount of annualized
    volatility to the portfolio, capped by a maximum leverage.

    This is what makes positions comparable across assets. Allocating "5%
    of capital" to a name is not a consistent unit of risk: 5% in a
    utility stock at 15% annual vol is a mild bet, while 5% in a 60%-vol
    biotech carries four times the risk for the same capital outlay.
    Volatility targeting inverts the question -- instead of picking a
    capital fraction and living with whatever risk falls out, you pick the
    risk you want and let the capital fraction fall out.

    The implied position weight is `target_annual_vol / asset_annual_vol`,
    capped at `max_leverage` so a very low-vol asset does not imply an
    absurd, capital-exceeding position size.

    Args:
        capital: Total account capital available, in dollars
        target_annual_vol: Desired annualized volatility contribution, as
            a fraction (e.g. 0.10 for 10%)
        asset_annual_vol: The asset's own annualized volatility, as a
            fraction (see `metrics.annualized_volatility`)
        max_leverage: Maximum position size as a multiple of capital
            (1.0 means the position can never exceed 100% of capital)

    Returns:
        Position size in dollars

    Raises:
        ValueError: If capital <= 0, target_annual_vol < 0, or
            asset_annual_vol <= 0 (zero vol makes the ratio undefined,
            not infinitely safe)
    """
    if capital <= 0:
        raise ValueError(f"capital must be positive, got {capital}")
    if target_annual_vol < 0:
        raise ValueError(f"target_annual_vol must be non-negative, got {target_annual_vol}")
    if asset_annual_vol <= 0:
        raise ValueError(f"asset_annual_vol must be positive, got {asset_annual_vol}")

    weight = min(target_annual_vol / asset_annual_vol, max_leverage)
    return capital * weight


def kelly_fraction(win_prob, win_loss_ratio):
    """
    Full Kelly criterion: the capital fraction that maximizes long-run
    geometric growth for a bet with a known win probability and payoff
    ratio.

    Formula: f* = p - (1 - p) / b, where p is the win probability and b is
    the win/loss ratio (average win size divided by average loss size,
    both expressed as multiples of the amount risked).

    Read this number as a warning label, not a recommendation. Full Kelly
    maximizes growth rate *only if your edge estimate (p and b) is exact*.
    It never is -- p and b are estimated from a finite, noisy sample, and
    Kelly's growth-optimality comes bundled with volatility that most
    people cannot actually sit through: a full-Kelly bettor routinely sees
    drawdowns of 50% or more on the way to that optimal long-run growth,
    even when the edge is real.

    The failure mode that matters most: overestimate your edge by 2x and
    bet full Kelly on the overestimate, and you are betting at 2x the true
    optimal fraction. That is not merely suboptimal -- it is the region
    where expected geometric growth turns *negative*. The Kelly curve is
    symmetric around its peak and crosses back to zero growth at exactly
    2x the optimal fraction, so a routine sizing error (not a bad edge,
    just an overconfident estimate of a real one) can turn a positive-edge
    strategy into a guaranteed long-run loser. This is why practitioners
    use `fractional_kelly` instead of this function directly.

    Args:
        win_prob: Probability of a winning trade, in [0, 1]
        win_loss_ratio: Average win size divided by average loss size
            (e.g. 2.0 means wins are twice as large as losses on average)

    Returns:
        Kelly fraction of capital to bet. Can be negative or zero when the
        edge is negative or absent (a negative expected-value bet has no
        positive Kelly fraction; the honest answer is to not take it, and
        the formula reflects that rather than being clamped to look safe)

    Raises:
        ValueError: If win_prob is not in [0, 1] or win_loss_ratio <= 0
    """
    if not (0 <= win_prob <= 1):
        raise ValueError(f"win_prob must be in [0, 1], got {win_prob}")
    if win_loss_ratio <= 0:
        raise ValueError(f"win_loss_ratio must be positive, got {win_loss_ratio}")

    return win_prob - (1 - win_prob) / win_loss_ratio


def fractional_kelly(win_prob, win_loss_ratio, fraction=0.25):
    """
    Kelly fraction scaled down by `fraction`, which is the version of
    Kelly sizing people should actually use.

    Full Kelly is the mathematically optimal growth rate under a known,
    exact edge. Real edges are estimated, not known, and the estimation
    error alone justifies betting smaller: see `kelly_fraction` for why
    overestimating your edge and betting full Kelly on it can drive
    long-run growth negative. Betting a quarter to a half of full Kelly
    gives up some growth rate in exchange for a large reduction in
    drawdown and a wide margin of safety against an edge that is smaller
    than you think -- a trade nearly everyone should take. A quarter-Kelly
    bettor whose edge estimate is 2x too optimistic is still betting only
    half of true full Kelly, comfortably on the growing side of the curve;
    a full-Kelly bettor with the same error is on the losing side.

    Args:
        win_prob: Probability of a winning trade, in [0, 1]
        win_loss_ratio: Average win size divided by average loss size
        fraction: Fraction of full Kelly to actually bet. 0.25 (quarter
            Kelly) and 0.5 (half Kelly) are the common practitioner
            choices; 0.25 is the more conservative default here because
            edge estimates from a backtest are usually more optimistic
            than the edge that survives into live trading

    Returns:
        `fraction` times the full Kelly fraction, exactly

    Raises:
        ValueError: If win_prob is not in [0, 1], win_loss_ratio <= 0, or
            fraction is not in (0, 1]
    """
    if not (0 < fraction <= 1):
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    return fraction * kelly_fraction(win_prob, win_loss_ratio)


def kelly_from_returns(returns):
    """
    Continuous-form Kelly fraction estimated directly from a return
    series, using the mean/variance approximation (f* = mean / variance).

    The discrete win/loss Kelly formula needs a binary win probability and
    payoff ratio, which fits a trade log but not a continuous return
    series like a strategy's daily P&L. The mean/variance form is the
    continuous-time analogue: for a return stream with mean mu and
    variance sigma^2 per period, growth is approximately maximized by
    betting mu / sigma^2 of capital. It carries the identical warning as
    the discrete form -- mu and sigma^2 are estimated from a finite
    sample, full Kelly on a noisy estimate is fragile, and a fractional
    approach (multiply the result by 0.25-0.5) is the practical version.

    Args:
        returns: Series of per-period fractional returns

    Returns:
        Estimated Kelly fraction. NaN if fewer than 2 observations, or 0.0
        if the sample variance is effectively zero (no risk means the
        formula is undefined, not infinitely favorable)
    """
    r = pd.Series(returns).astype(float).dropna()
    if len(r) < 2:
        return np.nan

    variance = float(r.var(ddof=1))
    # A truly constant series can still produce a nonzero float here from
    # summation error (e.g. ~1e-34), which would otherwise blow up into a
    # nonsensical fraction when divided into. Treat anything below this
    # threshold as the zero-risk case it actually is.
    if variance < 1e-15:
        return 0.0

    return float(r.mean()) / variance
