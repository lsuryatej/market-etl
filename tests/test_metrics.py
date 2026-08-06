"""
Tests for metrics.py -- performance and risk metrics.

What these tests protect
-------------------------
This module's whole purpose is to correct three specific ways Sharpe
misleads (see the module docstring: normality assumption, hidden
multiple-testing, ignoring sample size). The tests below are organized
around those same three corrections, plus the more basic arithmetic
(compounding, drawdown, alpha/beta) that everything else is built on.

Two traps this suite deliberately avoids:
- Relying on a random draw's *realized* sign for a "PSR should rise/fall"
  test. A small sample from `rng.normal(positive_mean, ...)` can still
  land negative by chance. Every PSR/DSR test here uses the `rescale`
  fixture to force an exact mean/std, so the test's premise cannot be
  invalidated by an unlucky seed.
- Checking DSR monotonicity between only two trial counts. A single
  n_trials=1 vs n_trials=20 comparison can pass by coincidence; using
  three widely spaced counts (1, 20, 500) makes a coincidental pass much
  less likely.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import metrics as M


# ---------------------------------------------------------------------------
# Core return arithmetic: Sharpe, compounding, drawdown
# ---------------------------------------------------------------------------

class TestSharpeRatio:
    def test_matches_hand_calculation(self, known_returns):
        """
        Sharpe must equal the textbook formula -- mean excess return over
        stdev, annualized by sqrt(252) -- to numerical precision. This is
        the anchor test for the whole module: if this drifts, everything
        downstream (PSR, DSR, MinTRL, all built from the same per-period
        Sharpe) is compromised too.
        """
        r = known_returns["hand_sharpe"]
        expected = r.mean() / r.std(ddof=1) * np.sqrt(252)
        assert M.sharpe_ratio(r) == pytest.approx(expected, abs=1e-9)

    def test_risk_free_rate_shifts_excess_return(self):
        """A positive risk-free rate should lower Sharpe for the same return stream, since it raises the bar excess return is measured against."""
        rng = np.random.default_rng(1)
        noisy = pd.Series(rng.normal(0.001, 0.005, 100))
        sr_no_rf = M.sharpe_ratio(noisy, risk_free_rate=0.0)
        sr_with_rf = M.sharpe_ratio(noisy, risk_free_rate=0.10)
        assert sr_with_rf < sr_no_rf


class TestCompounding:
    def test_geometric_not_arithmetic(self, known_returns):
        """
        +50% followed by -50% must compound to -25%, not 0%. Returns
        compound multiplicatively -- this is the single most common
        beginner bug in return math, and it is silent: an arithmetic mean
        of [0.5, -0.5] is exactly 0, which looks like a perfectly
        reasonable (if boring) answer instead of the wrong one.
        """
        r = known_returns["geometric_pair"]
        total_return = float((1 + r).prod() - 1)
        assert total_return == pytest.approx(-0.25, abs=1e-12)

    def test_annualized_return_uses_compound_growth(self):
        """annualized_return should be the compound growth rate, not the arithmetic mean of the returns -- verified against a hand-computed geometric mean over a small series."""
        r = pd.Series([0.1, 0.1, 0.1, 0.1])  # 4 periods, +10% each
        years = 4 / M.TRADING_DAYS_PER_YEAR
        growth = (1.1) ** 4
        expected = growth ** (1 / years) - 1
        assert M.annualized_return(r) == pytest.approx(expected, rel=1e-9)

    def test_total_loss_returns_nan(self):
        """If a strategy returns -100% at any point, cumulative growth hits (or crosses) zero and a geometric annualization is not a meaningful number -- must be NaN, not a huge negative or a crash from a negative base raised to a fractional power."""
        r = pd.Series([-1.0, 0.5])
        assert np.isnan(M.annualized_return(r))


class TestMaxDrawdown:
    def test_known_path(self, known_returns):
        """
        Equity path 1.0 -> 1.2 -> 0.6 -> 0.9. Peak is 1.2, trough after
        the peak is 0.6, so drawdown is (0.6 - 1.2) / 1.2 = -0.5 exactly.
        This is the number that governs whether a human keeps following
        a strategy, so it needs to be exactly right, not approximately
        right.
        """
        r = known_returns["known_drawdown_path"]
        assert M.max_drawdown(r) == pytest.approx(-0.5, abs=1e-12)

    def test_monotonic_gains_have_zero_drawdown(self):
        """A strategy that only ever goes up never falls below its own running peak, so max drawdown must be exactly 0, not a small negative number from floating point noise."""
        r = pd.Series([0.01] * 50)
        assert M.max_drawdown(r) == pytest.approx(0.0, abs=1e-12)

    def test_drawdown_is_never_positive(self):
        """By definition a drawdown is a decline from a peak; it should never be reported as a positive number regardless of the input series."""
        rng = np.random.default_rng(7)
        r = pd.Series(rng.normal(0.0005, 0.02, 500))
        assert M.max_drawdown(r) <= 0


class TestCalmarRatio:
    def test_zero_drawdown_returns_nan(self):
        """Calmar divides by max drawdown; a strategy with no drawdown at all has no denominator, so the ratio must be NaN rather than a divide-by-zero error or an infinite value."""
        r = pd.Series([0.001] * 100)
        assert np.isnan(M.calmar_ratio(r))


# ---------------------------------------------------------------------------
# Alpha / beta
# ---------------------------------------------------------------------------

class TestAlphaBeta:
    @pytest.fixture
    def benchmark(self):
        rng = np.random.default_rng(42)
        return pd.Series(rng.normal(0.0004, 0.01, 500))

    def test_beta_against_self_is_one(self, benchmark):
        """
        A series regressed against itself must have beta exactly 1.0 and
        alpha exactly 0.0 -- this is the sanity anchor for the whole
        regression: if a strategy IS the benchmark, it should show zero
        skill and full market exposure, not some numerical artifact.
        """
        ab = M.alpha_beta(benchmark, benchmark)
        assert ab["beta"] == pytest.approx(1.0, abs=1e-9)
        assert ab["alpha"] == pytest.approx(0.0, abs=1e-9)
        assert ab["r_squared"] == pytest.approx(1.0, abs=1e-9)

    def test_beta_of_leveraged_series_scales_linearly(self, benchmark):
        """A strategy that is literally 2x the benchmark has beta 2.0 -- this is what beta is supposed to measure: leverage/exposure to the same risk factor, not skill."""
        ab = M.alpha_beta(benchmark * 2, benchmark)
        assert ab["beta"] == pytest.approx(2.0, abs=1e-9)

    def test_injected_constant_alpha_is_recovered_exactly(self, benchmark):
        """
        Add a fixed daily alpha on top of the benchmark; the regression
        should recover it exactly (alpha_daily * 252 annualized) and
        leave beta at 1.0. This is the core claim of the whole function:
        genuine, constant outperformance must show up as alpha, not get
        smeared into beta or lost in noise.
        """
        alpha_daily = 0.0002
        ab = M.alpha_beta(benchmark + alpha_daily, benchmark)
        assert ab["beta"] == pytest.approx(1.0, abs=1e-9)
        assert ab["alpha"] == pytest.approx(alpha_daily * 252, abs=1e-9)

    def test_too_few_observations_returns_nan(self):
        """With fewer than 3 overlapping observations a regression is not meaningful; the function should return an all-NaN dict rather than fit a line through 1-2 points."""
        ab = M.alpha_beta(pd.Series([0.01, 0.02]), pd.Series([0.01, 0.02]))
        assert np.isnan(ab["beta"])
        assert np.isnan(ab["alpha"])

    def test_zero_variance_benchmark_returns_nan(self):
        """A benchmark with zero variance (e.g. constant returns) makes beta undefined (division by zero variance) -- must come back NaN, not inf or a crash."""
        strat = pd.Series([0.01, -0.01, 0.02, 0.0, 0.01])
        flat_benchmark = pd.Series([0.0] * 5)
        ab = M.alpha_beta(strat, flat_benchmark)
        assert np.isnan(ab["beta"])


# ---------------------------------------------------------------------------
# Probabilistic Sharpe Ratio: corrects for skew, kurtosis, and sample size
# ---------------------------------------------------------------------------

class TestProbabilisticSharpeRatio:
    def test_rises_with_sample_size_when_edge_is_positive(self, rescale):
        """
        More data confirming the same positive edge should raise
        confidence (PSR), not lower it. Uses `rescale` to force an exact
        positive mean/std rather than trusting a random draw's realized
        sign -- the failure mode this guards against is a flaky test that
        passes or fails depending on the RNG seed.
        """
        rng = np.random.default_rng(42)
        base = rescale(rng.normal(0, 1, 250), target_mean=0.0008, target_std=0.01)
        long = rescale(np.tile(base.values, 8), target_mean=0.0008, target_std=0.01)

        p_short = M.probabilistic_sharpe_ratio(base)
        p_long = M.probabilistic_sharpe_ratio(long)

        assert 0 <= p_short <= 1
        assert 0 <= p_long <= 1
        assert p_long > p_short

    def test_falls_with_sample_size_when_edge_is_negative(self, rescale):
        """The mirror image: more data confirming a *negative* edge should make you more confident it's real (i.e. more confident the strategy is NOT good), which pushes PSR (probability of beating the zero-Sharpe benchmark) down, not up."""
        rng = np.random.default_rng(42)
        neg = rescale(rng.normal(0, 1, 250), target_mean=-0.0005, target_std=0.01)
        neg_long = rescale(np.tile(neg.values, 8), target_mean=-0.0005, target_std=0.01)

        assert M.probabilistic_sharpe_ratio(neg_long) < M.probabilistic_sharpe_ratio(neg)

    def test_negative_skew_reduces_psr_at_matched_sharpe(self, rescale):
        """
        Two series forced to the identical mean/std (and therefore near-
        identical Sharpe) but different skew: the negatively-skewed one
        should score a lower PSR. This is the entire point of the
        correction -- Sharpe alone cannot tell these two apart, but PSR
        must, because the skewed one has a fatter downside tail.
        """
        rng = np.random.default_rng(11)
        sym = rescale(rng.normal(0, 1, 1000), 0.0005, 0.01)
        skewed = rescale(-rng.gamma(1.5, 1.0, 1000), 0.0005, 0.01)

        assert M.probabilistic_sharpe_ratio(skewed) < M.probabilistic_sharpe_ratio(sym)

    def test_too_few_observations_returns_nan(self):
        """PSR needs enough data to estimate skew and kurtosis (n >= 3 in _sharpe_moments); anything smaller must return NaN rather than a garbage estimate."""
        assert np.isnan(M.probabilistic_sharpe_ratio(pd.Series([0.01, 0.02])))


# ---------------------------------------------------------------------------
# Deflated Sharpe Ratio: corrects for the number of trials searched
# ---------------------------------------------------------------------------

class TestDeflatedSharpeRatio:
    def test_monotonically_non_increasing_in_n_trials(self, rescale):
        """
        The central claim of DSR: reporting the same result after
        searching more trials must never look *more* trustworthy. Checked
        across three widely spaced trial counts (1, 20, 500) on the same
        underlying series, so a coincidental two-point pass can't hide a
        non-monotonic relationship in between.
        """
        rng = np.random.default_rng(42)
        base = rescale(rng.normal(0, 1, 250), target_mean=0.0008, target_std=0.01)

        d1 = M.deflated_sharpe_ratio(base, n_trials=1)
        d20 = M.deflated_sharpe_ratio(base, n_trials=20)
        d500 = M.deflated_sharpe_ratio(base, n_trials=500)

        assert d1 >= d20 >= d500

    def test_single_trial_equals_plain_psr(self, rescale):
        """With n_trials=1 there was no search to correct for, so DSR should reduce to (approximately) the plain PSR against a zero benchmark."""
        rng = np.random.default_rng(3)
        r = rescale(rng.normal(0, 1, 300), 0.0006, 0.01)
        dsr = M.deflated_sharpe_ratio(r, n_trials=1)
        psr = M.probabilistic_sharpe_ratio(r)
        # n_trials=1 still applies expected_max_sharpe's n_trials<2 guard,
        # which returns a 0.0 threshold identical to the plain PSR benchmark.
        assert dsr == pytest.approx(psr, abs=1e-9)


class TestExpectedMaxSharpe:
    def test_grows_with_number_of_trials(self):
        """
        The expected best-of-N Sharpe under a strategy with genuinely no
        edge must increase (or at worst plateau) as N grows -- searching
        harder over noise finds better-looking noise. If this were flat
        or decreasing, DSR's correction would be working backwards.
        """
        prev = -1.0
        for n in [1, 2, 10, 100, 1000]:
            v = M.expected_max_sharpe(n, trial_sharpe_variance=0.0025)
            assert v >= prev
            prev = v

    def test_single_trial_is_zero(self):
        """With fewer than 2 trials there is nothing to search over, so the expected maximum under the null should be exactly 0."""
        assert M.expected_max_sharpe(1, trial_sharpe_variance=0.0025) == 0.0

    def test_zero_variance_is_zero(self):
        """If every trial has literally zero variance in its Sharpe, there is no spread to exploit by searching -- expected max should be 0."""
        assert M.expected_max_sharpe(100, trial_sharpe_variance=0.0) == 0.0


# ---------------------------------------------------------------------------
# Minimum track record length
# ---------------------------------------------------------------------------

class TestMinimumTrackRecordLength:
    def test_losing_strategy_returns_nan(self, rescale):
        """
        If the observed Sharpe does not even exceed the benchmark, no
        amount of additional data will ever confirm an edge that isn't
        there -- must return NaN rather than a (meaningless) finite
        number of periods.
        """
        rng = np.random.default_rng(42)
        losing = rescale(rng.normal(0, 1, 300), -0.001, 0.01)
        assert np.isnan(M.minimum_track_record_length(losing))

    def test_positive_edge_returns_finite_positive_periods(self, rescale):
        """A strategy with a real positive edge should require a finite, positive number of periods to confirm -- and that number should be well above zero, since one data point never proves anything."""
        rng = np.random.default_rng(42)
        base = rescale(rng.normal(0, 1, 250), target_mean=0.0008, target_std=0.01)
        mtrl = M.minimum_track_record_length(base)
        assert mtrl > 0
        assert np.isfinite(mtrl)


# ---------------------------------------------------------------------------
# Value at Risk / Conditional VaR
# ---------------------------------------------------------------------------

class TestValueAtRisk:
    def test_cvar_at_least_as_severe_as_var(self):
        """
        CVaR is the average loss *beyond* the VaR threshold, so it should
        always represent an equal-or-worse loss than VaR itself -- the
        tail average cannot be milder than the cutoff that defines it.
        """
        rng = np.random.default_rng(5)
        r = pd.Series(rng.normal(0.0002, 0.02, 1000))
        var = M.value_at_risk(r, confidence=0.95)
        cvar = M.conditional_value_at_risk(r, confidence=0.95)
        assert cvar >= var

    def test_var_is_a_positive_loss_fraction(self):
        """VaR is reported as a positive number representing a loss magnitude, even though it's derived from a lower-tail (negative) quantile of returns."""
        rng = np.random.default_rng(5)
        r = pd.Series(rng.normal(0.0002, 0.02, 1000))
        assert M.value_at_risk(r, confidence=0.95) > 0


# ---------------------------------------------------------------------------
# Edge cases shared across the module: must degrade to NaN, never crash
# ---------------------------------------------------------------------------

class TestEdgeCases:
    @pytest.mark.parametrize("func", [
        M.sharpe_ratio, M.sortino_ratio, M.max_drawdown, M.calmar_ratio,
        M.value_at_risk, M.conditional_value_at_risk,
    ])
    def test_empty_series_returns_nan(self, func):
        """Every metric here must handle a completely empty return series by returning NaN, not raising (e.g. from an empty-array reduction or division by zero)."""
        result = func(pd.Series([], dtype=float))
        assert np.isnan(result)

    @pytest.mark.parametrize("func", [
        M.sharpe_ratio, M.sortino_ratio, M.calmar_ratio,
    ])
    def test_single_observation_returns_nan(self, func):
        """A single observation has no variance to compute a ratio against, so these must return NaN rather than dividing by a zero (or undefined) standard deviation."""
        result = func(pd.Series([0.05]))
        assert np.isnan(result)

    def test_single_observation_max_drawdown_is_zero(self):
        """Unlike the ratio metrics, max_drawdown is well-defined for a single observation: with only one point on the equity curve, it IS the peak, so drawdown is exactly 0."""
        assert M.max_drawdown(pd.Series([0.05])) == pytest.approx(0.0, abs=1e-12)

    def test_constant_returns_give_nan_sharpe(self):
        """Constant (zero-volatility) returns make Sharpe's denominator zero; must return NaN rather than +inf or a divide-by-zero error, since a strategy with literally no variance to divide by has no meaningful risk-adjusted ratio."""
        assert np.isnan(M.sharpe_ratio(pd.Series([0.01] * 50)))

    def test_all_zero_returns_give_nan_sharpe(self):
        """All-zero returns are the degenerate case of constant returns; same reasoning as above -- zero volatility, zero mean, NaN not 0/0-as-zero."""
        assert np.isnan(M.sharpe_ratio(pd.Series([0.0] * 50)))

    def test_nans_in_input_are_dropped_not_propagated(self):
        """Metrics receive returns that may contain NaN (e.g. from a pct_change() on the first row); NaNs should be dropped from the computation, not silently propagate to make every downstream metric NaN too."""
        r = pd.Series([np.nan, 0.01, -0.005, 0.02, 0.0, 0.015, -0.01, 0.008])
        assert not np.isnan(M.sharpe_ratio(r))


# ---------------------------------------------------------------------------
# summarize() / format_summary(): the aggregate report
# ---------------------------------------------------------------------------

class TestSummarize:
    def test_contains_expected_keys(self):
        """summarize() is the single entry point most callers use; a missing key here silently breaks every downstream report (CLI output, sweep tables) that reads from this dict."""
        rng = np.random.default_rng(9)
        r = pd.Series(rng.normal(0.0003, 0.01, 300))
        summary = M.summarize(r)
        for key in ["sharpe_ratio", "sortino_ratio", "max_drawdown", "calmar_ratio",
                    "var_95", "cvar_95", "probabilistic_sharpe", "deflated_sharpe",
                    "min_track_record_periods"]:
            assert key in summary

    def test_includes_alpha_beta_when_benchmark_given(self):
        """Passing a benchmark should add the CAPM and information-ratio fields -- omitting a benchmark should not raise, and providing one should not silently skip them."""
        rng = np.random.default_rng(9)
        r = pd.Series(rng.normal(0.0003, 0.01, 300))
        bench = pd.Series(rng.normal(0.0002, 0.009, 300))
        summary = M.summarize(r, benchmark_returns=bench)
        assert "alpha" in summary and "beta" in summary and "information_ratio" in summary

    def test_omits_alpha_beta_without_benchmark(self):
        """Without a benchmark, alpha/beta/information_ratio should not appear at all rather than showing up as NaN placeholders -- their absence is meaningful (no comparison was requested)."""
        rng = np.random.default_rng(9)
        r = pd.Series(rng.normal(0.0003, 0.01, 300))
        summary = M.summarize(r)
        assert "alpha" not in summary


class TestFormatSummary:
    def test_produces_nonempty_readable_text(self):
        """format_summary() just needs to render every summary into readable text without crashing on NaN values -- this is a smoke test against a formatting regression (e.g. a bad f-string spec on a NaN)."""
        rng = np.random.default_rng(9)
        r = pd.Series(rng.normal(0.0003, 0.01, 300))
        summary = M.summarize(r)
        text = M.format_summary(summary)
        assert "Sharpe ratio" in text
        assert len(text.splitlines()) > 5

    def test_nan_values_render_as_na_not_crash(self):
        """A metric dict containing NaN (e.g. from a too-short or constant series) must render as 'n/a' text, not raise trying to format NaN with a percentage or float spec."""
        summary = M.summarize(pd.Series([0.01] * 5))  # constant -> many NaNs
        text = M.format_summary(summary)
        assert "n/a" in text
