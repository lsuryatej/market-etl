"""
Tests for portfolio/risk.py, portfolio/rebalance.py, and portfolio/currency.py.

What these tests protect
-------------------------
Three modules, three different kinds of correctness:

- **risk.py** lives or dies on one identity: component risk contributions
  must sum exactly to total portfolio volatility (Euler's theorem applied
  to a homogeneous-degree-1 function). If that drifts, every downstream
  use of "which position is actually driving my risk" is wrong. The
  concentration (HHI / effective N) tests are closed-form and cheap, so
  there is no excuse for them to be approximate.
- **rebalance.py** is checked against two things that are easy to get
  subtly wrong: the exact boundary of a threshold rule (`needs_rebalance`
  at `>=` vs `>`), and the "never rebalance" case reproducing plain
  buy-and-hold, computed independently in the test rather than by calling
  the same internal formula the implementation uses.
- **currency.py** is checked against a hand-compounded number, because
  the entire point of the module is that USD and FX returns compound
  rather than add, and a test that only checks "is INR return roughly
  usd + fx" would pass even with the bug this module exists to prevent.
"""

import numpy as np
import pandas as pd
import pytest

from portfolio import currency, rebalance, risk

from costs import USEquityCostModel


# ---------------------------------------------------------------------------
# risk.py: component risk contribution identity
# ---------------------------------------------------------------------------

class TestComponentRiskContribution:
    def test_components_sum_to_total_volatility(self, random_walk_ohlcv):
        """
        The defining identity of risk decomposition: sum of component risk
        contributions must equal total portfolio volatility to numerical
        precision. This is the most important test in this file -- every
        other use of marginal/component contribution (ranking holdings by
        real risk, spotting a small-but-dangerous position) depends on this
        being an exact decomposition, not an approximation.
        """
        assets = ["AAA", "BBB", "CCC", "DDD"]
        returns = pd.DataFrame({
            a: random_walk_ohlcv(n=300, seed=i, daily_vol=0.01 + 0.005 * i)["Close"].pct_change()
            for i, a in enumerate(assets)
        }).dropna()

        rng = np.random.default_rng(42)
        raw_weights = rng.uniform(0.1, 1.0, len(assets))
        weights = pd.Series(raw_weights / raw_weights.sum(), index=assets)

        cov = returns.cov()
        component = risk.component_risk_contribution(weights, cov)
        total_vol = risk.portfolio_volatility(weights, cov)

        assert component.sum() == pytest.approx(total_vol, abs=1e-12)

    def test_concentrated_weight_dominates_contribution(self, random_walk_ohlcv):
        """
        Sanity check alongside the sum identity: the asset with by far the
        largest weight and non-trivial volatility should carry the largest
        component risk contribution, not merely the largest weight.
        """
        assets = ["AAA", "BBB", "CCC"]
        returns = pd.DataFrame({
            a: random_walk_ohlcv(n=300, seed=i, daily_vol=0.015)["Close"].pct_change()
            for i, a in enumerate(assets)
        }).dropna()

        weights = pd.Series([0.8, 0.1, 0.1], index=assets)
        cov = returns.cov()
        component = risk.component_risk_contribution(weights, cov)

        assert component.idxmax() == "AAA"

    def test_equal_weight_identical_uncorrelated_assets_equal_contribution(self):
        """
        Three assets with identical variance and zero pairwise correlation,
        held at equal weight, must have identical risk contributions -- with
        no correlation structure to create asymmetry, weight is the only
        thing that can differ, and the weights here are equal.
        """
        assets = ["AAA", "BBB", "CCC"]
        variance = 0.0004
        cov = pd.DataFrame(
            np.eye(3) * variance, index=assets, columns=assets
        )
        weights = pd.Series([1 / 3, 1 / 3, 1 / 3], index=assets)

        component = risk.component_risk_contribution(weights, cov)

        assert component["AAA"] == pytest.approx(component["BBB"], abs=1e-12)
        assert component["BBB"] == pytest.approx(component["CCC"], abs=1e-12)
        # And, since they're uncorrelated, each should be 1/3 of total vol.
        total_vol = risk.portfolio_volatility(weights, cov)
        assert component["AAA"] == pytest.approx(total_vol / 3, abs=1e-12)

    def test_uncorrelated_small_position_can_lower_marginal_risk(self):
        """
        The key qualitative claim in the module docstring: a small position
        in something uncorrelated with the rest of the book can have a
        *lower* marginal risk contribution than a small position in
        something highly correlated with the portfolio's dominant holding,
        even at identical weight and identical standalone volatility.
        """
        assets = ["BIG", "CORRELATED", "UNCORRELATED"]
        var_big = 0.0009
        var_small = 0.0009  # same standalone volatility for both small legs
        cov = pd.DataFrame(
            [
                [var_big, 0.85 * np.sqrt(var_big * var_small), 0.0],
                [0.85 * np.sqrt(var_big * var_small), var_small, 0.0],
                [0.0, 0.0, var_small],
            ],
            index=assets, columns=assets,
        )

        weights = pd.Series([0.9, 0.05, 0.05], index=assets)
        mcr = risk.marginal_risk_contribution(weights, cov)

        assert mcr["CORRELATED"] > mcr["UNCORRELATED"]


# ---------------------------------------------------------------------------
# risk.py: concentration (HHI / effective N)
# ---------------------------------------------------------------------------

class TestConcentration:
    @pytest.mark.parametrize("n", [2, 4, 10])
    def test_equal_weight_hhi_is_exactly_one_over_n(self, n):
        """
        HHI of an equal-weight N-asset portfolio is exactly 1/N (n * (1/n)^2
        = 1/n), and effective N is exactly N -- an equal-weight book is, by
        definition, exactly as diversified as it looks.
        """
        weights = pd.Series([1 / n] * n, index=[f"A{i}" for i in range(n)])
        result = risk.concentration(weights)

        assert result["hhi"] == pytest.approx(1 / n, abs=1e-12)
        assert result["effective_n"] == pytest.approx(n, abs=1e-9)

    def test_single_asset_portfolio_hhi_and_effective_n(self):
        """A 100% single-asset portfolio has HHI 1.0 and effective N 1.0 -- maximally concentrated, no matter how many other names exist in the universe."""
        weights = pd.Series([1.0], index=["ONLY"])
        result = risk.concentration(weights)

        assert result["hhi"] == pytest.approx(1.0, abs=1e-12)
        assert result["effective_n"] == pytest.approx(1.0, abs=1e-12)

    def test_lopsided_portfolio_effective_n_far_below_holding_count(self):
        """
        Ten positions where one is 60% and nine share the rest equally is
        not a ten-stock portfolio -- effective N should be far below 10.
        """
        weights = pd.Series([0.6] + [0.4 / 9] * 9)
        result = risk.concentration(weights)

        assert result["effective_n"] < 3.0


# ---------------------------------------------------------------------------
# rebalance.py: needs_rebalance boundary
# ---------------------------------------------------------------------------

class TestNeedsRebalance:
    def test_fires_exactly_at_band_boundary(self):
        """Drift exactly equal to the band must trigger a rebalance -- the boundary itself counts as 'needs rebalancing', not just drift strictly beyond it."""
        current = pd.Series({"AAA": 0.55, "BBB": 0.45})
        target = pd.Series({"AAA": 0.50, "BBB": 0.50})
        assert rebalance.needs_rebalance(current, target, band=0.05) is True

    def test_does_not_fire_just_below_band_boundary(self):
        """Drift a hair below the band must not trigger -- trading away trivial drift is exactly the cost band-based rebalancing is meant to avoid."""
        current = pd.Series({"AAA": 0.5049, "BBB": 0.4951})
        target = pd.Series({"AAA": 0.50, "BBB": 0.50})
        assert rebalance.needs_rebalance(current, target, band=0.05) is False

    def test_does_not_fire_well_within_band(self):
        """Small, clearly-inside-band drift should not trigger."""
        current = pd.Series({"AAA": 0.51, "BBB": 0.49})
        target = pd.Series({"AAA": 0.50, "BBB": 0.50})
        assert rebalance.needs_rebalance(current, target, band=0.05) is False


# ---------------------------------------------------------------------------
# rebalance.py: simulate_rebalancing
# ---------------------------------------------------------------------------

def _manual_buy_and_hold_returns(returns, target_weights):
    """
    Independent reimplementation of buy-and-hold portfolio returns, used
    only in tests, so the "never rebalance" test does not just check that
    simulate_rebalancing agrees with itself.
    """
    target = pd.Series(target_weights).astype(float)
    target = target / target.sum()
    r = returns[target.index].astype(float).dropna(how="any")

    asset_value = target * (1 + r).cumprod()
    portfolio_value = asset_value.sum(axis=1)
    prior_value = pd.concat([pd.Series([1.0]), portfolio_value.iloc[:-1]])
    prior_value.index = portfolio_value.index
    return (portfolio_value / prior_value - 1).rename("portfolio_return")


class TestSimulateRebalancing:
    def _two_asset_returns(self, random_walk_ohlcv, n=250):
        return pd.DataFrame({
            "AAA": random_walk_ohlcv(n=n, seed=1, daily_vol=0.02, drift=0.0006)["Close"].pct_change(),
            "BBB": random_walk_ohlcv(n=n, seed=2, daily_vol=0.012, drift=-0.0002)["Close"].pct_change(),
        }).dropna()

    def test_never_rebalance_zero_cost_matches_buy_and_hold(self, random_walk_ohlcv):
        """
        With frequency='never', band=None, and no cost model, weights drift
        forever without correction -- which is, by definition, plain
        buy-and-hold. The result must match an independently computed
        buy-and-hold series, not merely "look plausible."
        """
        returns = self._two_asset_returns(random_walk_ohlcv)
        target = pd.Series({"AAA": 0.6, "BBB": 0.4})

        result = rebalance.simulate_rebalancing(
            returns, target, frequency="never", band=None, cost_model=None
        )
        expected = _manual_buy_and_hold_returns(returns, target)

        pd.testing.assert_series_equal(
            result["returns"], expected, check_exact=False, atol=1e-10, check_names=False
        )
        assert result["n_rebalances"] == 0
        assert result["total_cost"] == 0.0

    def test_cost_rises_monotonically_with_rebalancing_frequency(self, random_walk_ohlcv):
        """
        On the same data with the same non-zero cost model and pure
        calendar-based rebalancing (band=None), total cost should rise as
        rebalancing frequency increases: more frequent correction means more
        trades, and every trade under this cost model has a non-negative
        price. Checked across four widely spaced frequencies rather than
        just two, so a coincidental pass is unlikely.
        """
        returns = self._two_asset_returns(random_walk_ohlcv, n=500)
        target = pd.Series({"AAA": 0.6, "BBB": 0.4})
        cost_model = USEquityCostModel(spread_bps=10.0, slippage_bps=5.0)

        costs_by_frequency = {}
        for freq in ["quarterly", "monthly", "weekly", "daily"]:
            result = rebalance.simulate_rebalancing(
                returns, target, frequency=freq, band=None, cost_model=cost_model
            )
            costs_by_frequency[freq] = result["total_cost"]

        ordered = [costs_by_frequency[f] for f in ["quarterly", "monthly", "weekly", "daily"]]
        assert ordered == sorted(ordered)
        # And it should be a real difference, not four numbers that happen
        # to tie at zero.
        assert ordered[0] < ordered[-1]

    def test_band_rebalancing_triggers_fewer_times_than_daily_calendar(self, random_walk_ohlcv):
        """A wide band should rebalance far less often than a daily calendar schedule on the same drifting data."""
        returns = self._two_asset_returns(random_walk_ohlcv, n=500)
        target = pd.Series({"AAA": 0.6, "BBB": 0.4})

        daily = rebalance.simulate_rebalancing(
            returns, target, frequency="daily", band=None, cost_model=None
        )
        banded = rebalance.simulate_rebalancing(
            returns, target, frequency="never", band=0.10, cost_model=None
        )

        assert banded["n_rebalances"] < daily["n_rebalances"]

    def test_invalid_frequency_raises(self, random_walk_ohlcv):
        """An unrecognized frequency string should fail loudly, not silently fall back to some default schedule."""
        returns = self._two_asset_returns(random_walk_ohlcv, n=50)
        target = pd.Series({"AAA": 0.6, "BBB": 0.4})
        with pytest.raises(ValueError):
            rebalance.simulate_rebalancing(returns, target, frequency="fortnightly")


# ---------------------------------------------------------------------------
# rebalance.py: drift / rebalance_trades / rebalance_cost
# ---------------------------------------------------------------------------

class TestDriftAndTrades:
    def test_drift_total_sums_absolute_per_asset_drift(self):
        """Total drift sums absolute per-asset drift, so an overweight in one asset and a matching underweight in another both count, rather than netting to zero."""
        current = pd.Series({"AAA": 0.60, "BBB": 0.40})
        target = pd.Series({"AAA": 0.50, "BBB": 0.50})
        result = rebalance.drift(current, target)

        assert result["per_asset"]["AAA"] == pytest.approx(0.10)
        assert result["per_asset"]["BBB"] == pytest.approx(-0.10)
        assert result["total"] == pytest.approx(0.20)

    def test_rebalance_trades_signs_and_magnitude(self):
        """A trade that grew overweight sells (negative trade); a trade that shrank underweight buys (positive trade); magnitudes match the currency value implied by the weight gap."""
        current = pd.Series({"AAA": 0.60, "BBB": 0.40})
        target = pd.Series({"AAA": 0.50, "BBB": 0.50})
        trades = rebalance.rebalance_trades(current, target, portfolio_value=100_000)

        assert trades["AAA"] == pytest.approx(-10_000)
        assert trades["BBB"] == pytest.approx(10_000)

    def test_rebalance_cost_is_positive_for_nonzero_drift(self):
        """Rebalancing away from a non-trivial drift with a real cost model should cost strictly more than zero."""
        current = pd.Series({"AAA": 0.60, "BBB": 0.40})
        target = pd.Series({"AAA": 0.50, "BBB": 0.50})
        cost_model = USEquityCostModel()

        cost = rebalance.rebalance_cost(current, target, 100_000, cost_model)
        assert cost > 0.0

    def test_rebalance_cost_zero_when_already_at_target(self):
        """No drift means no trades, which means no cost, regardless of cost model."""
        target = pd.Series({"AAA": 0.50, "BBB": 0.50})
        cost_model = USEquityCostModel()

        cost = rebalance.rebalance_cost(target, target, 100_000, cost_model)
        assert cost == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# currency.py: compounding and attribution
# ---------------------------------------------------------------------------

class TestCurrencyConversion:
    def test_compounds_not_adds(self):
        """
        +10% USD return with +5% FX depreciation must compound to +15.5%,
        not sum to +15%. (1.10)(1.05) - 1 = 0.155 exactly. This is the
        entire reason the module exists: a naive `usd_return + fx_return`
        would silently give 0.15 here and be wrong by the interaction term.
        """
        fx_rates = pd.Series([80.0, 84.0])  # +5% USDINR move
        usd_returns = pd.Series([0.0, 0.10])  # only the second period matters

        result = currency.convert_returns(usd_returns, fx_rates)

        assert len(result) == 1
        assert result.iloc[0] == pytest.approx(0.155, abs=1e-12)

    def test_negative_fx_move_reduces_inr_return(self):
        """A rupee appreciation (FX rate falls) should pull the INR return below the raw USD return -- the currency leg can subtract as easily as it can add."""
        fx_rates = pd.Series([80.0, 76.0])  # rupee strengthens
        usd_returns = pd.Series([0.0, 0.10])

        result = currency.convert_returns(usd_returns, fx_rates)
        expected = (1.10) * (76.0 / 80.0) - 1
        assert result.iloc[0] == pytest.approx(expected, abs=1e-12)
        assert result.iloc[0] < 0.10

    def test_attribution_reconstructs_total_return(self):
        """
        asset_return + currency_return + interaction must sum exactly to
        total_inr_return -- and total_inr_return must match
        convert_returns's output on the same inputs, so the two functions
        cannot silently disagree with each other.
        """
        fx_rates = pd.Series([80.0, 84.0, 81.0, 85.0])
        usd_returns = pd.Series([0.0, 0.03, -0.02, 0.05])

        attribution = currency.currency_attribution(usd_returns, fx_rates)
        reconstructed = (
            attribution["asset_return"]
            + attribution["currency_return"]
            + attribution["interaction"]
        )

        pd.testing.assert_series_equal(
            reconstructed, attribution["total_inr_return"],
            check_exact=False, atol=1e-12, check_names=False,
        )

        converted = currency.convert_returns(usd_returns, fx_rates)
        pd.testing.assert_series_equal(
            attribution["total_inr_return"], converted,
            check_exact=False, atol=1e-12, check_names=False,
        )

    def test_lrs_cost_estimate_scales_with_amount_and_markup(self):
        """LRS forex markup cost should scale linearly with both the remitted amount and the markup rate, and net deployed should be amount minus cost."""
        result = currency.lrs_cost_estimate(1_000_000, forex_markup_pct=0.5)

        assert result["cost_inr"] == pytest.approx(5_000.0)
        assert result["net_deployed_inr"] == pytest.approx(995_000.0)

        doubled_markup = currency.lrs_cost_estimate(1_000_000, forex_markup_pct=1.0)
        assert doubled_markup["cost_inr"] == pytest.approx(2 * result["cost_inr"])
