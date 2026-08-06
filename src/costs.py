"""
Transaction Cost Models
=======================

Why this module exists
----------------------
A backtest with zero transaction costs is not a conservative estimate of
reality -- it is a different universe. Costs scale with *turnover*, so the
strategies that look best on paper (fast signals, frequent flips) are exactly
the ones costs punish hardest. A crossover strategy that trades 50 times a
year and shows +8% annualized can be flat or negative once you charge it for
the spread it had to cross each time.

The cost of one round trip in a liquid US large cap is small -- a few basis
points -- but "small" compounds. At 100 round trips a year and 5bps a side,
you are handing over roughly 10% of notional annually in friction.

Cost components modeled here
----------------------------
**Bid-ask spread**: You buy at the ask and sell at the bid. The midpoint price
in your OHLCV data is not a price you can actually transact at. You pay
roughly half the spread on entry and half on exit.

**Slippage / market impact**: Your order moves the price against you, and the
price drifts between your decision and your fill. Modeled here as a flat
basis-point charge; realistic for retail size in liquid names, optimistic for
large orders in illiquid ones.

**Commission**: Effectively $0 at most US retail brokers since 2019. Kept
configurable because it is not zero everywhere (notably for Indian residents
buying US equities through intermediaries).

**Regulatory fees (US, sell side only)**:
  - SEC Section 31 fee, charged on the notional value of sales. The rate is
    reset annually by the SEC, so treat the default as approximate.
  - FINRA Trading Activity Fee (TAF), charged per share sold and capped per
    trade.

These regulatory fees are genuinely tiny for retail size. They are included
because knowing they exist -- and that they apply asymmetrically to sells --
is part of understanding what actually happens to an order.

A note on currency for Indian residents holding US equities
-----------------------------------------------------------
If you fund a US brokerage account from India under the LRS, the forex
conversion markup (commonly 0.5%-1.0%) typically dwarfs every trading cost
modeled above. That is a cost on *capital deployed*, not on turnover, so it
is not part of the per-trade models here -- but when you evaluate whether a
US strategy is worth running from India, it belongs in the arithmetic.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

BPS = 1e-4  # one basis point


@dataclass
class USEquityCostModel:
    """
    Transaction costs for US equities from a retail account.

    All rates are configurable because they change over time and differ by
    broker. Defaults describe a liquid large cap at a commission-free US
    retail broker.

    Attributes:
        commission_per_trade: Flat fee per order, in dollars
        commission_per_share: Per-share fee, in dollars
        spread_bps: Full quoted bid-ask spread in basis points. You are
            charged half of this per side, since you cross from the midpoint
            to either the bid or the ask.
        slippage_bps: Adverse price movement per side, in basis points
        sec_fee_rate: SEC Section 31 fee as a fraction of sale notional
            (sell side only). Reset annually by the SEC.
        finra_taf_per_share: FINRA Trading Activity Fee per share (sell only)
        finra_taf_cap: Maximum FINRA TAF per trade, in dollars
    """

    commission_per_trade: float = 0.0
    commission_per_share: float = 0.0
    spread_bps: float = 2.0
    slippage_bps: float = 1.0
    sec_fee_rate: float = 0.0000278
    finra_taf_per_share: float = 0.000166
    finra_taf_cap: float = 8.30

    def trade_cost(self, price, shares, side):
        """
        Total dollar cost of a single trade.

        Args:
            price: Execution reference price (the midpoint you observed)
            shares: Number of shares traded (positive)
            side: "buy" or "sell"

        Returns:
            Total cost in dollars

        Raises:
            ValueError: If side is not "buy" or "sell", or shares is negative
        """
        if side not in ("buy", "sell"):
            raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")
        if shares < 0:
            raise ValueError(f"shares must be non-negative, got {shares}")

        notional = price * shares

        # You cross half the spread to get filled, then the market moves
        # against you by roughly the slippage estimate.
        spread_cost = notional * (self.spread_bps / 2) * BPS
        slippage_cost = notional * self.slippage_bps * BPS

        commission = self.commission_per_trade + self.commission_per_share * shares

        # Regulatory fees apply to sales only.
        regulatory = 0.0
        if side == "sell":
            regulatory += notional * self.sec_fee_rate
            regulatory += min(self.finra_taf_per_share * shares, self.finra_taf_cap)

        return spread_cost + slippage_cost + commission + regulatory

    def cost_bps_per_side(self):
        """
        Approximate cost of one side of a round trip, in basis points of
        notional, ignoring the fixed and per-share components.

        This is the number to use in a vectorized backtest where positions
        are expressed as fractions of capital rather than share counts.

        Returns:
            Cost in basis points (not a fraction -- 3.0 means 3bps)
        """
        return self.spread_bps / 2 + self.slippage_bps

    def round_trip_bps(self):
        """
        Approximate cost of a full round trip (buy then sell) in basis points.

        Returns:
            Cost in basis points
        """
        return 2 * self.cost_bps_per_side()


@dataclass
class IndiaEquityCostModel:
    """
    Transaction costs for Indian equity delivery trades (NSE).

    Included as a secondary model because Indian costs are structurally
    different from US costs and much larger: Securities Transaction Tax
    alone is 0.1% per side on delivery, which is roughly 50x the entire
    round-trip friction of a liquid US large cap. Strategies that are
    marginally profitable in the US can be structurally impossible in India
    purely on cost grounds.

    Rates are as of recent years and change with regulation -- verify them
    against your broker's current contract note before trusting any number
    this produces.

    Attributes:
        brokerage_per_trade: Flat brokerage per order, in rupees
        brokerage_rate: Brokerage as a fraction of turnover
        stt_rate: Securities Transaction Tax, charged on both sides for
            delivery trades
        exchange_txn_rate: Exchange transaction charge as a fraction
        sebi_rate: SEBI turnover fee as a fraction
        stamp_duty_rate: Stamp duty, buy side only
        gst_rate: GST charged on (brokerage + exchange transaction charges)
        spread_bps: Full quoted spread in basis points
        slippage_bps: Adverse movement per side in basis points
    """

    brokerage_per_trade: float = 0.0
    brokerage_rate: float = 0.0
    stt_rate: float = 0.001
    exchange_txn_rate: float = 0.0000297
    sebi_rate: float = 0.000001
    stamp_duty_rate: float = 0.00015
    gst_rate: float = 0.18
    spread_bps: float = 5.0
    slippage_bps: float = 3.0

    def trade_cost(self, price, shares, side):
        """
        Total rupee cost of a single delivery trade.

        Args:
            price: Execution reference price
            shares: Number of shares traded (positive)
            side: "buy" or "sell"

        Returns:
            Total cost in rupees

        Raises:
            ValueError: If side is invalid or shares is negative
        """
        if side not in ("buy", "sell"):
            raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")
        if shares < 0:
            raise ValueError(f"shares must be non-negative, got {shares}")

        notional = price * shares

        brokerage = self.brokerage_per_trade + notional * self.brokerage_rate
        exchange_txn = notional * self.exchange_txn_rate
        gst = (brokerage + exchange_txn) * self.gst_rate

        stt = notional * self.stt_rate  # both sides for delivery
        sebi = notional * self.sebi_rate
        stamp = notional * self.stamp_duty_rate if side == "buy" else 0.0

        spread_cost = notional * (self.spread_bps / 2) * BPS
        slippage_cost = notional * self.slippage_bps * BPS

        return (
            brokerage + exchange_txn + gst + stt + sebi + stamp
            + spread_cost + slippage_cost
        )

    def cost_bps_per_side(self, side="buy"):
        """
        Approximate cost of one side in basis points of notional, ignoring
        the flat per-trade brokerage.

        Args:
            side: "buy" or "sell" -- matters because stamp duty is buy-only

        Returns:
            Cost in basis points
        """
        rate = (
            self.brokerage_rate * (1 + self.gst_rate)
            + self.exchange_txn_rate * (1 + self.gst_rate)
            + self.stt_rate
            + self.sebi_rate
            + (self.stamp_duty_rate if side == "buy" else 0.0)
        )
        return rate / BPS + self.spread_bps / 2 + self.slippage_bps

    def round_trip_bps(self):
        """Approximate cost of a full round trip in basis points."""
        return self.cost_bps_per_side("buy") + self.cost_bps_per_side("sell")


def apply_costs_to_positions(positions, cost_bps_per_side):
    """
    Convert a series of target positions into a per-period cost drag.

    In a vectorized backtest, a position is a fraction of capital (0.0 = flat,
    1.0 = fully long). Cost is incurred whenever that fraction *changes*, in
    proportion to how much of the portfolio had to be traded.

    Turnover at time t is |position_t - position_{t-1}|. Going from flat to
    fully long is 1.0 of turnover and costs one full side. A strategy that
    holds a constant position pays nothing, no matter how long it holds --
    which is the entire reason low-turnover strategies survive costs that
    destroy high-turnover ones.

    Args:
        positions: Series of target positions as fractions of capital
        cost_bps_per_side: Cost of trading 100% of the portfolio once, in
            basis points

    Returns:
        Series of per-period cost, expressed as a negative return drag
        (e.g. -0.0003 means the strategy lost 3bps to costs that period)
    """
    positions = pd.Series(positions).fillna(0)
    if positions.empty:
        return positions

    turnover = positions.diff().abs().fillna(0.0)
    # Period zero has no previous position to diff against, so its turnover is
    # the cost of establishing the initial position from flat.
    turnover.iloc[0] = abs(positions.iloc[0])

    return -turnover * cost_bps_per_side * BPS


def turnover_stats(positions, periods_per_year=252):
    """
    Summarize how much a strategy trades.

    Turnover is the single best predictor of whether a backtest will survive
    contact with real costs. Reporting it alongside returns makes cost
    sensitivity visible instead of hidden.

    Args:
        positions: Series of target positions as fractions of capital
        periods_per_year: Trading periods per year

    Returns:
        Dict with total_turnover, annualized_turnover, n_trades, and
        avg_holding_periods
    """
    positions = pd.Series(positions).fillna(0)
    changes = positions.diff().fillna(0)
    changes.iloc[0] = positions.iloc[0]

    total_turnover = changes.abs().sum()
    n_periods = len(positions)
    years = n_periods / periods_per_year

    n_trades = int((changes.abs() > 1e-12).sum())
    avg_holding = n_periods / n_trades if n_trades > 0 else np.nan

    return {
        "total_turnover": float(total_turnover),
        "annualized_turnover": float(total_turnover / years) if years > 0 else np.nan,
        "n_trades": n_trades,
        "avg_holding_periods": float(avg_holding),
    }
