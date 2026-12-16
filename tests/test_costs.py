"""
Tests for costs.py -- transaction cost models and turnover accounting.

What these tests protect
-------------------------
A backtest is only as honest as its cost model. Two failure modes matter:
1. The per-trade arithmetic is wrong (wrong fee, wrong side, wrong rate),
   which silently biases every backtest built on top of it.
2. `apply_costs_to_positions` mis-measures turnover, which either hides
   the cost of a high-turnover strategy or overcharges a low-turnover one.

Both are checked against hand-computed dollar amounts, not just against
"is it in a plausible range" -- cost bugs are exactly the kind of error
that looks fine until you compare it to arithmetic done by hand.
"""

import numpy as np
import pandas as pd
import pytest

from costs import (
    IndiaEquityCostModel,
    USEquityCostModel,
    apply_costs_to_positions,
    turnover_stats,
)


class TestUSEquityCostModel:
    def test_buy_cost_matches_hand_calculation(self):
        """
        price=$200, shares=100 -> $20,000 notional.
        spread: 20000 * (2.0/2 bps) = 20000 * 0.0001 = $2.00
        slippage: 20000 * 1.0 bps = 20000 * 0.0001 = $2.00
        commission: $0 (default retail broker)
        regulatory: $0 (buy side is exempt from SEC/FINRA fees)
        total: $4.00 exactly.
        """
        model = USEquityCostModel()
        cost = model.trade_cost(200, 100, "buy")
        assert cost == pytest.approx(4.00, abs=1e-9)

    def test_sell_cost_matches_hand_calculation(self):
        """
        Same $200 x 100 shares trade, sell side, adds the two regulatory
        fees that only apply to sales:
          SEC Section 31 fee: 20000 * 0.0000278 = $0.556
          FINRA TAF: min(0.000166 * 100, 8.30) = min(0.0166, 8.30) = $0.0166
        spread ($2.00) + slippage ($2.00) + SEC ($0.556) + TAF ($0.0166)
        = $4.5726 exactly.
        """
        model = USEquityCostModel()
        cost = model.trade_cost(200, 100, "sell")
        assert cost == pytest.approx(4.5726, abs=1e-9)

    def test_buy_has_no_regulatory_fees(self):
        """
        SEC Section 31 and FINRA TAF apply only to sales. A buy of any
        size should differ from the equivalent sell by exactly the
        regulatory component -- if a buy ever includes SEC/TAF, the side
        check in trade_cost() has broken.
        """
        model = USEquityCostModel()
        buy = model.trade_cost(price=100, shares=500, side="buy")
        sell = model.trade_cost(price=100, shares=500, side="sell")
        notional = 100 * 500
        sec = notional * model.sec_fee_rate
        taf = min(model.finra_taf_per_share * 500, model.finra_taf_cap)
        assert sell - buy == pytest.approx(sec + taf, abs=1e-9)
        assert sec > 0 and taf > 0  # sanity: the fees we're isolating are nonzero

    def test_finra_taf_is_capped_per_trade(self):
        """
        FINRA TAF is per-share but capped per trade. A large enough sell
        should hit the cap rather than scaling linearly with shares
        forever -- otherwise a single huge order would pay an absurd fee.
        """
        model = USEquityCostModel()
        huge_shares = 1_000_000  # 1,000,000 * 0.000166 = $166, far above the $8.30 cap
        cost = model.trade_cost(price=10, shares=huge_shares, side="sell")
        notional = 10 * huge_shares
        spread = notional * (model.spread_bps / 2) * 1e-4
        slippage = notional * model.slippage_bps * 1e-4
        sec = notional * model.sec_fee_rate
        expected = spread + slippage + sec + model.finra_taf_cap
        assert cost == pytest.approx(expected, abs=1e-6)

    def test_rejects_invalid_side(self):
        """An unrecognized side is a programming error, not a valid trade -- it must raise, not silently cost $0."""
        model = USEquityCostModel()
        with pytest.raises(ValueError):
            model.trade_cost(price=100, shares=10, side="hold")

    def test_rejects_negative_shares(self):
        """Negative share counts are meaningless; direction is expressed by `side`, not sign."""
        model = USEquityCostModel()
        with pytest.raises(ValueError):
            model.trade_cost(price=100, shares=-10, side="buy")

    def test_round_trip_bps_is_twice_one_side(self):
        """round_trip_bps() should just be 2x cost_bps_per_side() -- a buy followed by a sell, no free lunch in between."""
        model = USEquityCostModel()
        assert model.round_trip_bps() == pytest.approx(2 * model.cost_bps_per_side())


class TestIndiaEquityCostModel:
    def test_stt_dominates_us_costs(self):
        """
        STT alone (0.1% per side) should dwarf the entire US round-trip
        friction (a few bps). This is the module's central claim -- that
        India costs are structurally larger, not just modestly larger --
        so it deserves a direct numeric check, not just a docstring.
        """
        india = IndiaEquityCostModel()
        us = USEquityCostModel()
        assert india.stt_rate / 1e-4 > us.round_trip_bps()

    def test_stamp_duty_only_on_buy_side(self):
        """Stamp duty is a buy-only charge in India; selling the same notional should cost strictly less."""
        model = IndiaEquityCostModel()
        buy = model.trade_cost(price=1000, shares=100, side="buy")
        sell = model.trade_cost(price=1000, shares=100, side="sell")
        notional = 1000 * 100
        assert buy - sell == pytest.approx(notional * model.stamp_duty_rate, abs=1e-6)

    def test_rejects_invalid_side(self):
        model = IndiaEquityCostModel()
        with pytest.raises(ValueError):
            model.trade_cost(price=100, shares=10, side="hodl")


class TestApplyCostsToPositions:
    def test_initial_position_costs_a_full_side(self):
        """
        Going from flat (implicit zero before period 0) to fully long is a
        turnover of 1.0 -- establishing the position from nothing costs
        one full side, same as any other 100% trade.
        """
        positions = pd.Series([1.0, 1.0, 1.0])
        cost = apply_costs_to_positions(positions, cost_bps_per_side=10.0)
        assert cost.iloc[0] == pytest.approx(-10.0 * 1e-4, abs=1e-12)

    def test_holding_constant_position_costs_nothing(self):
        """
        A strategy that enters once and holds should pay for the entry
        and nothing else -- turnover after the first period is zero, so
        cost should be zero for every subsequent period, regardless of
        how long the position is held.
        """
        positions = pd.Series([1.0] * 10)
        cost = apply_costs_to_positions(positions, cost_bps_per_side=10.0)
        assert (cost.iloc[1:] == 0).all()

    def test_full_flip_costs_two_sides(self):
        """Flat -> long -> flat is 1.0 of turnover twice: entering and fully exiting, at one side's cost each."""
        positions = pd.Series([1.0, 0.0])
        cost = apply_costs_to_positions(positions, cost_bps_per_side=10.0)
        assert cost.iloc[0] == pytest.approx(-10.0 * 1e-4, abs=1e-12)
        assert cost.iloc[1] == pytest.approx(-10.0 * 1e-4, abs=1e-12)

    def test_empty_positions_returns_empty(self):
        """An empty position series should not crash the cost model -- it should just produce no cost rows."""
        cost = apply_costs_to_positions(pd.Series([], dtype=float), cost_bps_per_side=10.0)
        assert len(cost) == 0

    def test_nan_positions_treated_as_flat(self):
        """NaN positions (e.g. before an indicator warms up) should be treated as flat (0), not propagate NaN into the cost series."""
        positions = pd.Series([np.nan, 1.0, 1.0])
        cost = apply_costs_to_positions(positions, cost_bps_per_side=10.0)
        assert not cost.isna().any()


class TestTurnoverStats:
    def test_buy_and_hold_has_one_trade(self):
        """A constant fully-invested position should register exactly one trade: the initial entry."""
        positions = pd.Series([1.0] * 100)
        stats = turnover_stats(positions, periods_per_year=252)
        assert stats["n_trades"] == 1
        assert stats["avg_holding_periods"] == pytest.approx(100.0)

    def test_no_trades_gives_nan_avg_holding(self):
        """
        A permanently flat position has zero trades, and 'average holding
        period' is undefined for zero trades -- it must come back as NaN,
        not raise a ZeroDivisionError or silently report 0.
        """
        positions = pd.Series([0.0] * 50)
        stats = turnover_stats(positions, periods_per_year=252)
        assert stats["n_trades"] == 0
        assert np.isnan(stats["avg_holding_periods"])

    def test_total_turnover_sums_absolute_changes(self):
        """total_turnover is the sum of |position changes|, including the implicit entry from flat at period 0 -- this is the number the cost model is driven by, so it needs to match a hand sum exactly."""
        positions = pd.Series([1.0, 0.0, 1.0, 0.0])
        stats = turnover_stats(positions, periods_per_year=252)
        # entry 1.0, exit 1.0, re-entry 1.0, exit 1.0
        assert stats["total_turnover"] == pytest.approx(4.0)
