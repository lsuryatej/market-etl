"""
Rebalancing
===========

Why this module exists
-----------------------
Left alone, a portfolio's weights do not stay put. Winners grow as a
fraction of the book and losers shrink, purely as a mechanical consequence
of compounding different returns on different assets. Rebalancing is the
act of trading back toward a target allocation, and it is not free in
either direction:

- **It costs money.** Every rebalance is a set of trades, and every trade
  crosses a spread and pays whatever the cost model charges.
- **It has an opinion about the world.** Selling winners and buying losers
  to restore fixed weights is a bet that returns mean-revert: an
  overweight winner is more likely to underperform from here, and an
  underweight loser is more likely to catch up. That bet is often right,
  which is why rebalancing has a long empirical record of adding value.
  It is not always right: in a genuinely trending market, a stock that
  has run up keeps running, and trimming it repeatedly to hold a fixed
  weight caps exactly the gains a buy-and-hold investor would have kept.
  A frequently-rebalanced trending portfolio can underperform one that is
  never rebalanced at all, net of the costs paid to keep second-guessing
  the trend.

Given both of those, **band-based rebalancing tends to beat calendar-based
rebalancing** in practice. A calendar rule (rebalance every month,
regardless of drift) trades even when drift is trivial, paying costs for
no real risk-reduction benefit, and it can also miss a large drift that
happens to build up between two scheduled dates. A band rule (rebalance
only once drift exceeds a threshold) trades exactly when the portfolio's
actual risk has moved meaningfully away from target and stays quiet
otherwise, which is usually both cheaper and more responsive.

Conventions
-----------
Weights (current and target) are pandas Series indexed by asset
identifier. `portfolio_value` is expressed in whatever currency the cost
model expects (dollars for `USEquityCostModel`, rupees for
`IndiaEquityCostModel`).
"""

import numpy as np
import pandas as pd

from costs import BPS

_FREQUENCY_CODES = {
    "daily": "D",
    "weekly": "W",
    "monthly": "M",
    "quarterly": "Q",
}


def _align(current_weights, target_weights):
    """Union-align two weight Series, filling missing entries with 0."""
    current = pd.Series(current_weights).astype(float)
    target = pd.Series(target_weights).astype(float)
    idx = current.index.union(target.index)
    return current.reindex(idx, fill_value=0.0), target.reindex(idx, fill_value=0.0)


def drift(current_weights, target_weights):
    """
    Per-asset and total drift between the portfolio's current weights and
    its target weights.

    Per-asset drift is signed (current minus target): positive means that
    asset has grown into an overweight, negative means it has shrunk into
    an underweight. Total drift sums the *absolute* per-asset drift, so an
    asset that grew from 10% to 15% (drift +5pp) and one that shrank from
    10% to 5% (drift -5pp) both contribute 5pp to the total, rather than
    canceling out, since both represent a portfolio that has moved away
    from its intended shape.

    Args:
        current_weights: Series of current portfolio weights, indexed by
            asset
        target_weights: Series of target weights, indexed by asset

    Returns:
        Dict with "per_asset" (signed Series, current minus target) and
        "total" (sum of absolute per-asset drift, a float)
    """
    current, target = _align(current_weights, target_weights)
    per_asset = (current - target).rename("drift")
    return {"per_asset": per_asset, "total": float(per_asset.abs().sum())}


def needs_rebalance(current_weights, target_weights, band=0.05):
    """
    Whether any single asset's absolute drift has reached the tolerance
    band.

    The band is a threshold, not a soft signal: an asset sitting exactly
    at the band edge has already drifted the maximum tolerable amount, so
    the boundary itself counts as "needs rebalancing" (the comparison is
    `>=`, not `>`). Drift strictly inside the band is left alone; trading
    away trivial drift pays cost for no real risk-reduction benefit, which
    is the core case for band-based over calendar-based rebalancing (see
    the module docstring).

    Args:
        current_weights: Series of current portfolio weights, indexed by
            asset
        target_weights: Series of target weights, indexed by asset
        band: Tolerance band per asset, as a fraction (0.05 = 5
            percentage points)

    Returns:
        True if any asset's absolute drift is >= band
    """
    d = drift(current_weights, target_weights)
    return bool((d["per_asset"].abs() >= band).any())


def rebalance_trades(current_weights, target_weights, portfolio_value):
    """
    Currency-denominated trades required to move from current to target
    weights.

    Args:
        current_weights: Series of current portfolio weights, indexed by
            asset
        target_weights: Series of target weights, indexed by asset
        portfolio_value: Total portfolio value in currency units

    Returns:
        Series of trade sizes in currency, indexed by asset. Positive
        means buy, negative means sell.
    """
    current, target = _align(current_weights, target_weights)
    return ((target - current) * portfolio_value).rename("trade")


def _side_cost_bps(cost_model, side):
    """
    Cost of trading one side, in basis points, from whichever cost model
    was supplied.

    `USEquityCostModel.cost_bps_per_side()` takes no side argument (its
    regulatory fees are handled inside `trade_cost`, not this helper);
    `IndiaEquityCostModel.cost_bps_per_side(side)` does, because stamp
    duty applies to buys only. Trying the side-aware call first and
    falling back keeps this module usable with either model, or any
    other object that implements the same duck-typed interface.
    """
    try:
        return cost_model.cost_bps_per_side(side)
    except TypeError:
        return cost_model.cost_bps_per_side()


def rebalance_cost(current_weights, target_weights, portfolio_value, cost_model):
    """
    Total cost of executing the trades required to reach target weights.

    Each asset's trade is charged at the buy-side or sell-side cost rate
    depending on its direction; this matters for cost models (like
    `IndiaEquityCostModel`) where the two sides are not priced the same.

    Args:
        current_weights: Series of current portfolio weights, indexed by
            asset
        target_weights: Series of target weights, indexed by asset
        portfolio_value: Total portfolio value in currency units
        cost_model: A cost model exposing `cost_bps_per_side()` (optionally
            accepting a "buy"/"sell" side argument), e.g.
            `costs.USEquityCostModel` or `costs.IndiaEquityCostModel`

    Returns:
        Total cost in the same currency as `portfolio_value`
    """
    trades = rebalance_trades(current_weights, target_weights, portfolio_value)

    total_cost = 0.0
    for notional in trades:
        if abs(notional) < 1e-12:
            continue
        side = "buy" if notional > 0 else "sell"
        bps = _side_cost_bps(cost_model, side)
        total_cost += abs(notional) * bps * BPS

    return float(total_cost)


def _period_keys(index, frequency):
    """
    Period label for each date under the given calendar frequency.

    Args:
        index: A pandas DatetimeIndex
        frequency: Calendar frequency key into _FREQUENCY_CODES

    Returns:
        PeriodIndex of period labels

    Raises:
        TypeError: If the index carries no dates. Calendar rebalancing is
            meaningless without them, and failing here with a clear message
            beats failing deeper with an attribute error.
    """
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError(
            f"Calendar rebalancing at frequency {frequency!r} needs a "
            f"DatetimeIndex, got {type(index).__name__}. Either index the "
            f"returns by date, or use frequency='never' with a band to "
            f"rebalance purely on drift."
        )
    return index.to_period(_FREQUENCY_CODES[frequency])


def simulate_rebalancing(returns, target_weights, frequency="monthly",
                          band=None, cost_model=None):
    """
    Walk a return series forward, letting weights drift with performance
    and rebalancing back to target on a calendar schedule, a drift band,
    or both, charging trading costs at every rebalance.

    This is the tool for answering "what does rebalancing actually cost
    me, and does it help or hurt on this data." Two things it makes
    visible that a pure return comparison would not:

    1. **Rebalancing sells winners and buys losers.** That harvests mean
       reversion when it is present, but caps momentum when it is not.
       There is no frequency that is unconditionally correct; the right
       answer depends on whether the underlying assets tend to revert or
       trend, which is unknowable in advance and can differ across the
       simulated period.
    2. **Every rebalance costs money**, so a naive comparison of "final
       portfolio value under monthly vs. quarterly rebalancing" that
       ignores cost is comparing two different, unfairly cheap worlds. Set
       `cost_model` to see the real tradeoff.

    Calendar and band triggers combine with OR: a rebalance happens on any
    date that is either a new period under `frequency` or (if `band` is
    given) has drifted past the tolerance band, whichever comes first.
    Passing `frequency="never"` with a `band` gives pure band-based
    rebalancing; passing `band=None` with a frequency gives pure
    calendar-based rebalancing; `frequency="never"` and `band=None`
    together is buy-and-hold (weights drift forever, never corrected).

    Args:
        returns: DataFrame of per-period asset returns, one column per
            asset, columns must cover every asset in `target_weights`
        target_weights: Series of target weights, indexed by asset
        frequency: One of "daily", "weekly", "monthly", "quarterly",
            "never"
        band: Optional tolerance band (see `needs_rebalance`); if None,
            only the calendar schedule triggers rebalancing
        cost_model: Optional cost model (see `rebalance_cost`); if None,
            rebalancing is free

    Returns:
        Dict with:
            "returns": Series of realized per-period portfolio returns
                (net of any rebalancing cost)
            "turnover": total turnover across the simulation, as a
                fraction of portfolio value summed over every rebalance
            "total_cost": total currency cost paid to rebalancing, 0.0 if
                `cost_model` is None
            "n_rebalances": number of rebalance events triggered
            "rebalance_dates": list of dates on which a rebalance fired

    Raises:
        ValueError: If `frequency` is not a recognized value
    """
    if frequency not in _FREQUENCY_CODES and frequency != "never":
        raise ValueError(
            f"frequency must be one of {sorted(_FREQUENCY_CODES)} or 'never', "
            f"got {frequency!r}"
        )

    target = pd.Series(target_weights).astype(float)
    target = target / target.sum()
    assets = target.index

    r = returns[assets].astype(float).dropna(how="any")
    if r.empty:
        return {
            "returns": pd.Series(dtype=float),
            "turnover": 0.0,
            "total_cost": 0.0,
            "n_rebalances": 0,
            "rebalance_dates": [],
        }

    period_keys = _period_keys(r.index, frequency) if frequency != "never" else None

    weights = target.copy()
    portfolio_value = 1.0
    period_returns = []
    total_turnover = 0.0
    total_cost = 0.0
    rebalance_dates = []
    prev_period = None

    for i, (date, day_returns) in enumerate(r.iterrows()):
        grown = weights * (1 + day_returns)
        growth_factor = float(grown.sum())
        day_return = growth_factor - 1.0
        weights = grown / growth_factor if growth_factor != 0 else grown
        # Mark the portfolio's value to today's return *before* pricing any
        # rebalance, so a rebalance is costed against today's actual value
        # rather than yesterday's stale one.
        portfolio_value *= (1 + day_return)

        trigger = False
        if period_keys is not None:
            current_period = period_keys[i]
            if prev_period is not None and current_period != prev_period:
                trigger = True
            prev_period = current_period

        if band is not None and needs_rebalance(weights, target, band):
            trigger = True

        if trigger:
            trade_notional = rebalance_trades(weights, target, portfolio_value)
            turnover = float(trade_notional.abs().sum()) / portfolio_value
            total_turnover += turnover

            if cost_model is not None:
                cost = rebalance_cost(weights, target, portfolio_value, cost_model)
                total_cost += cost
                cost_drag = cost / portfolio_value
                day_return -= cost_drag
                portfolio_value *= (1 - cost_drag)

            weights = target.copy()
            rebalance_dates.append(date)

        period_returns.append(day_return)

    return {
        "returns": pd.Series(period_returns, index=r.index, name="portfolio_return"),
        "turnover": float(total_turnover),
        "total_cost": float(total_cost),
        "n_rebalances": len(rebalance_dates),
        "rebalance_dates": rebalance_dates,
    }
