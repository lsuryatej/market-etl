"""
Tests for backtest.py -- the backtesting engine itself.

What these tests protect
-------------------------
The module docstring names four things a naive backtest gets wrong: no
one-period execution lag, no costs, in-sample parameter fitting reported
as if it were out-of-sample, and no correction for how many strategies
were tried. Most of this file checks the mechanical plumbing (shift
timing, cost arithmetic, sweep/walk-forward bookkeeping) directly.

The two tests at the bottom -- the no-edge suite and the look-ahead
detector -- are the ones that actually validate the engine end to end,
by construction rather than by re-deriving intermediate numbers:

- NO-EDGE: every strategy in STRATEGIES, run on data that is proven by
  construction to have no exploitable structure (a driftless random
  walk), should show a mean Sharpe indistinguishable from zero across
  many seeds. A strategy that reliably beats ~0.35 mean Sharpe on pure
  noise is finding something that isn't there -- almost always
  look-ahead bias.
- LOOK-AHEAD: a signal that is deliberately given tomorrow's close
  should produce an absurd Sharpe (we require > 5). If it doesn't, the
  one-period shift the engine relies on to prevent look-ahead has
  silently broken, and every other result in this file is suspect.
"""

import numpy as np
import pandas as pd
import pytest

import backtest as B
from costs import USEquityCostModel
from metrics import sharpe_ratio


COST_MODEL = USEquityCostModel()


# ---------------------------------------------------------------------------
# generate_positions / STRATEGIES / PARAM_GRIDS registry consistency
# ---------------------------------------------------------------------------

class TestStrategyRegistry:
    def test_every_strategy_has_a_param_grid_entry(self):
        """sweep_parameters and walk_forward_optimize both default their grid to PARAM_GRIDS[strategy]; a strategy missing from PARAM_GRIDS would KeyError the moment someone sweeps it, so the two registries must stay in sync."""
        assert set(B.STRATEGIES) == set(B.PARAM_GRIDS)

    def test_unknown_strategy_raises(self, random_walk_ohlcv):
        """Requesting a strategy name that was never registered is a caller error (typo, stale reference) and should fail loudly rather than silently returning something."""
        df = random_walk_ohlcv(n=50)
        with pytest.raises(ValueError):
            B.generate_positions(df, "not_a_real_strategy")

    def test_zero_cost_model_charges_nothing(self):
        """ZERO_COST exists specifically to demonstrate what real costs hide; its cost_bps_per_side must be exactly 0, or every 'cost-impact' comparison built on it would be lying about the size of the gap."""
        assert B.ZERO_COST.cost_bps_per_side() == 0.0


# ---------------------------------------------------------------------------
# Execution timing: the one-period shift
# ---------------------------------------------------------------------------

class TestPositionShift:
    def test_position_at_t_reflects_signal_from_t_minus_1(self, random_walk_ohlcv):
        """
        buy_and_hold's raw signal is constant 1.0 at every period,
        including the first. Because a signal formed at the close of day
        t can only be traded from day t+1, the position actually held on
        day 0 must be 0 (nothing to shift in from before the data
        starts), and only from day 1 onward should it read 1.0. This is
        the single most common bug this engine is designed to prevent --
        trading on a signal the same day it was computed.
        """
        df = random_walk_ohlcv(n=20)
        result = B.backtest(df, "buy_and_hold", cost_model=B.ZERO_COST)
        assert result["position"].iloc[0] == 0.0
        assert (result["position"].iloc[1:] == 1.0).all()

    def test_raw_signal_matches_shifted_position_generically(self, random_walk_ohlcv):
        """More generally, for any strategy, position(t) must equal raw_signal(t-1) with the leading NaN filled to 0 -- checked directly against generate_positions' own output rather than re-deriving the signal by hand."""
        df = random_walk_ohlcv(n=300)
        raw = B.generate_positions(df, "sma_ema")
        result = B.backtest(df, "sma_ema", cost_model=B.ZERO_COST)
        expected = raw.shift(1).fillna(0.0)
        pd.testing.assert_series_equal(
            result["position"], expected, check_names=False
        )


# ---------------------------------------------------------------------------
# Return and cost arithmetic
# ---------------------------------------------------------------------------

class TestBacktestArithmetic:
    def test_net_return_equals_gross_return_plus_cost(self, random_walk_ohlcv):
        """net_return is defined as gross_return + cost (cost is a negative drag); this is a direct algebraic identity the engine must hold exactly, not approximately, for every period."""
        df = random_walk_ohlcv(n=300)
        result = B.backtest(df, "macd", cost_model=COST_MODEL)
        pd.testing.assert_series_equal(
            result["net_return"],
            result["gross_return"] + result["cost"],
            check_names=False,
        )

    def test_zero_cost_run_has_cost_identically_zero(self, random_walk_ohlcv):
        """Passing ZERO_COST should produce a cost column that is exactly 0.0 for every period -- not merely small -- so that gross_return and net_return are then also identical, which is what makes ZERO_COST useful as a 'fantasy version' baseline."""
        df = random_walk_ohlcv(n=300)
        result = B.backtest(df, "macd", cost_model=B.ZERO_COST)
        assert (result["cost"] == 0.0).all()
        pd.testing.assert_series_equal(
            result["net_return"], result["gross_return"], check_names=False
        )

    def test_real_cost_model_produces_nonzero_drag_on_active_strategy(self, random_walk_ohlcv):
        """As a sanity check on the opposite direction: a strategy that actually changes position over time, run under a real cost model, should show some negative cost drag somewhere -- if costs were always zero even with a real model, apply_costs_to_positions has stopped being called."""
        df = random_walk_ohlcv(n=500)
        result = B.backtest(df, "macd", cost_model=COST_MODEL)
        assert (result["cost"] < 0).any()

    def test_equity_curve_compounds_from_initial_capital(self, random_walk_ohlcv):
        """The equity column should be initial_capital compounded by (1 + net_return) -- checked directly against a manual cumprod rather than trusting the implementation's own formula restated."""
        df = random_walk_ohlcv(n=100)
        result = B.backtest(df, "macd", cost_model=B.ZERO_COST, initial_capital=50_000.0)
        expected = 50_000.0 * (1 + result["net_return"]).cumprod()
        pd.testing.assert_series_equal(result["equity"], expected, check_names=False)


# ---------------------------------------------------------------------------
# sweep_parameters
# ---------------------------------------------------------------------------

class TestSweepParameters:
    def test_evaluates_every_grid_combination(self, random_walk_ohlcv):
        """sweep_parameters exists to make overfitting visible by evaluating the *entire* grid; a missing combination would understate how much search actually happened, which quietly breaks the deflated Sharpe correction that depends on an honest trial count."""
        df = random_walk_ohlcv(n=400)
        grid = {"sma_window": [5, 10], "ema_window": [5, 10]}
        table = B.sweep_parameters(df, "sma_ema", grid=grid, cost_model=B.ZERO_COST)
        assert len(table) == 4  # 2 x 2 combinations

    def test_sorted_by_sharpe_descending(self, random_walk_ohlcv):
        """The function's docstring promises a table 'sorted by Sharpe descending' so callers can read off the best combination from row 0 -- verify the ordering directly rather than assuming pandas sort_values was configured correctly."""
        df = random_walk_ohlcv(n=400)
        grid = {"sma_window": [5, 10, 20], "ema_window": [5, 10, 20]}
        table = B.sweep_parameters(df, "sma_ema", grid=grid, cost_model=B.ZERO_COST)
        sharpes = table["sharpe_ratio"].dropna().tolist()
        assert sharpes == sorted(sharpes, reverse=True)


# ---------------------------------------------------------------------------
# walk_forward_optimize
# ---------------------------------------------------------------------------

class TestWalkForwardOptimize:
    def test_trial_count_matches_grid_size_times_folds(self, random_walk_ohlcv):
        """n_trials is what feeds the deflated Sharpe ratio's honesty check; it must equal exactly (combinations tried per fold) x (folds actually evaluated), or downstream DSR calculations understate the search that was performed."""
        df = random_walk_ohlcv(n=600)
        grid = {"sma_window": [5, 10], "ema_window": [5, 10]}
        result = B.walk_forward_optimize(
            df, "sma_ema", grid=grid, n_splits=2, cost_model=B.ZERO_COST, purge=1
        )
        n_folds_evaluated = len(result["folds"])
        assert result["n_trials"] == n_folds_evaluated * 4

    def test_oos_returns_length_matches_sum_of_fold_test_sizes(self, random_walk_ohlcv):
        """The stitched out-of-sample series is supposed to be exactly the concatenation of each fold's test-window returns -- its total length should match the sum of n_test recorded per fold, not include any warmup rows that were only used to seed indicators."""
        df = random_walk_ohlcv(n=600)
        grid = {"sma_window": [5, 10], "ema_window": [5, 10]}
        result = B.walk_forward_optimize(
            df, "sma_ema", grid=grid, n_splits=2, cost_model=B.ZERO_COST, purge=1
        )
        assert len(result["oos_returns"]) == sum(f["n_test"] for f in result["folds"])

    def test_folds_record_chosen_params_and_both_sharpes(self, random_walk_ohlcv):
        """Each fold record needs 'params', 'in_sample_sharpe', and 'out_of_sample_sharpe' -- these are what let a caller compute the overfitting gap (IS - OOS), which is the entire point of running walk-forward instead of a single in-sample sweep."""
        df = random_walk_ohlcv(n=600)
        grid = {"sma_window": [5, 10], "ema_window": [5, 10]}
        result = B.walk_forward_optimize(
            df, "sma_ema", grid=grid, n_splits=2, cost_model=B.ZERO_COST, purge=1
        )
        assert len(result["folds"]) > 0
        for fold in result["folds"]:
            assert "params" in fold
            assert "in_sample_sharpe" in fold
            assert "out_of_sample_sharpe" in fold


# ---------------------------------------------------------------------------
# compare_strategies
# ---------------------------------------------------------------------------

class TestCompareStrategies:
    def test_returns_one_row_per_strategy_sorted_by_sharpe(self, random_walk_ohlcv):
        """compare_strategies should evaluate every requested strategy exactly once and rank them by Sharpe descending, matching sweep_parameters' contract -- this is the table the CLI's 'compare' mode prints directly."""
        df = random_walk_ohlcv(n=400)
        table = B.compare_strategies(df, cost_model=B.ZERO_COST)
        assert set(table.index) == set(B.STRATEGIES)
        sharpes = table["sharpe_ratio"].dropna().tolist()
        assert sharpes == sorted(sharpes, reverse=True)

    def test_includes_alpha_beta_when_benchmark_provided(self, random_walk_ohlcv):
        """Passing a benchmark return series should propagate alpha/beta/information_ratio into the comparison table, mirroring summarize()'s own benchmark behavior."""
        df = random_walk_ohlcv(n=400)
        bench = df["Close"].pct_change().fillna(0.0)
        table = B.compare_strategies(df, benchmark_returns=bench, cost_model=B.ZERO_COST)
        assert "alpha" in table.columns and "beta" in table.columns


# ---------------------------------------------------------------------------
# THE NO-EDGE TEST -- the most important test in this suite
# ---------------------------------------------------------------------------
#
# A driftless random walk contains, by construction, no information a
# strategy could legitimately trade on. If any strategy in STRATEGIES
# reliably shows a positive Sharpe here, the engine is manufacturing
# returns -- most commonly via look-ahead bias -- rather than the
# strategy having found a real edge.

@pytest.mark.no_edge
class TestNoEdgeOnRandomWalk:
    N_SEEDS = 10
    N_ROWS = 1500
    MEAN_SHARPE_CEILING = 0.35

    def test_no_strategy_beats_noise_across_seeds(self, random_walk_ohlcv):
        """
        Run every registered strategy on ~10 independently seeded
        driftless random walks and average the Sharpe each strategy
        achieves. None should exceed a mean Sharpe of 0.35 -- a threshold
        chosen to be well below what a genuine (if modest) edge would
        show, but well above what pure sampling noise across only 10
        seeds should produce for a correctly time-shifted engine. This
        is the test that would have caught the exact kind of look-ahead
        bug the next test (TestLookAheadDetector) manufactures on purpose.
        """
        results = {name: [] for name in B.STRATEGIES}
        for seed in range(self.N_SEEDS):
            df = random_walk_ohlcv(n=self.N_ROWS, seed=seed)
            for name in B.STRATEGIES:
                result = B.backtest(df, name, cost_model=COST_MODEL)
                results[name].append(sharpe_ratio(result["net_return"]))

        offenders = {
            name: float(np.nanmean(sharpes))
            for name, sharpes in results.items()
            if np.nanmean(sharpes) > self.MEAN_SHARPE_CEILING
        }
        assert not offenders, (
            f"strategies found edge in pure noise (mean Sharpe > "
            f"{self.MEAN_SHARPE_CEILING}): {offenders}"
        )


# ---------------------------------------------------------------------------
# THE LOOK-AHEAD DETECTOR TEST
# ---------------------------------------------------------------------------
#
# Deliberately register a cheating strategy that sees tomorrow's close.
# If the engine's one-period shift is working, this should produce an
# absurd Sharpe -- proving the engine is sensitive to look-ahead rather
# than silently tolerating it. Registered via a fixture with teardown so
# the mutation to the shared STRATEGIES dict never leaks into other tests,
# even if this one fails partway through.

@pytest.fixture
def cheating_strategy():
    """
    Temporarily register a strategy with perfect foresight (long whenever
    tomorrow's close is higher) under a private key, and guarantee it is
    removed from the shared STRATEGIES registry afterward -- including on
    test failure -- so no other test (especially the no-edge suite, which
    iterates over all of STRATEGIES) can accidentally pick it up.
    """
    def signal_cheating(df):
        return (df["Close"].shift(-1) > df["Close"]).astype(float)

    name = "_test_cheat_lookahead"
    B.STRATEGIES[name] = signal_cheating
    try:
        yield name
    finally:
        del B.STRATEGIES[name]


class TestLookAheadDetector:
    def test_perfect_foresight_produces_absurd_sharpe(self, random_walk_ohlcv, cheating_strategy):
        """
        A signal built from `Close.shift(-1)` sees the future by
        construction. If the engine's execution-timing shift is doing its
        job, this should still be caught and traded one period late in
        theory -- but because the *signal itself* already encodes tomorrow's
        outcome, shifting it by one period just aligns "today's cheat
        signal" with "today's return", which is exactly the win. The
        resulting Sharpe should be absurd (we require > 5), which is the
        proof that the engine is sensitive to look-ahead: a correct
        backtest exposed to a cheating signal produces a nonsensical
        result, rather than quietly absorbing it into a plausible-looking
        number.
        """
        df = random_walk_ohlcv(n=1500, seed=99)
        cheat_result = B.backtest(df, cheating_strategy, cost_model=COST_MODEL)
        cheat_sharpe = sharpe_ratio(cheat_result["net_return"])
        assert cheat_sharpe > 5

    def test_honest_strategy_stays_near_zero_on_same_data(self, random_walk_ohlcv, cheating_strategy):
        """On the same random-walk data where the cheat produces an absurd Sharpe, an honest strategy (macd) should not -- confirming the absurd result above is specific to the cheat, not an artifact of this particular seed's data."""
        df = random_walk_ohlcv(n=1500, seed=99)
        honest_result = B.backtest(df, "macd", cost_model=COST_MODEL)
        honest_sharpe = sharpe_ratio(honest_result["net_return"])
        assert abs(honest_sharpe) < 5

    def test_teardown_removes_cheat_strategy_from_registry(self, random_walk_ohlcv, cheating_strategy):
        """Sanity check on the fixture itself: while the fixture is active the cheat strategy must be visible in STRATEGIES (this test doesn't outlive the fixture, but the next test class implicitly checks the teardown ran by relying on a clean STRATEGIES)."""
        assert cheating_strategy in B.STRATEGIES

    def test_registry_is_clean_after_cheat_fixture_teardown(self):
        """Runs after the cheating_strategy fixture-using tests above (pytest executes test functions within a class in definition order); confirms the private key was actually removed and STRATEGIES matches PARAM_GRIDS again."""
        assert "_test_cheat_lookahead" not in B.STRATEGIES
        assert set(B.STRATEGIES) == set(B.PARAM_GRIDS)
