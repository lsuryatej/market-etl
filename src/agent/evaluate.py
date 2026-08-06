"""
Evaluation Statistics
======================

Everything in this module answers one question, from a different angle:
did this analyst demonstrate any real skill, or does its track record look
exactly like what you would expect from an analyst with none?

The angles matter because each one alone can mislead.

**Accuracy alone rewards overclaiming.** An analyst that is right 55% of
the time but always states 95% confidence is not well-calibrated, and
accuracy will not tell you that. `brier_score` and `calibration_table`
exist specifically because a forecaster's confidence is itself a claim that
can be checked, separately from whether the direction call was right.

**A single point estimate hides sampling noise.** "Analyst A was right 58%
of the time, Analyst B was right 54%" sounds like A is better, but with a
few dozen predictions that gap is easily noise. The significance tests
(`binomial_test_vs_baseline`, `mcnemar_test`, `bootstrap_brier_difference`)
exist to ask "how surprised should I be by this gap, given the sample
size?" rather than just reporting the gap.

**Pairing is not optional here.** Two analysts evaluated on the same
tickers on the same as-of dates are not independent samples of "how good
is this analyst at markets in general" -- they are two opinions about the
literal same market days. If both analysts get fooled by the same March
2020 crash, that is one shared event, not two independent failures. A test
that treats their records as independent (an unpaired two-sample test)
overstates how much evidence separates them, because it double-counts the
shared market history both predictions were actually reacting to.
McNemar's test and the bootstrap here are both built around pairing by
(ticker, as_of) for exactly this reason.

**Being right about direction and making money are different claims.**
`economic_value` is the module's answer to "so what" -- it is entirely
possible for an analyst to beat a baseline on accuracy while still losing
money net of costs, if its correct calls are small and its wrong calls are
large, or if it trades too often for what it earns per trade.

Every function below accepts theses as plain dicts (typically rows from
store.get_theses()), not schema.Thesis objects, because a resolved
thesis carries fields (realized_return, correct) that live in the store,
not in the Thesis dataclass itself. Passing dicts keeps this module
independent of the store's own "correct" bookkeeping -- see `_correct`
below, which recomputes it directly from direction and realized_return
rather than trusting a stored column, so evaluate.py's notion of
correctness can never silently drift from what actually happened.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from costs import USEquityCostModel, apply_costs_to_positions
from metrics import TRADING_DAYS_PER_YEAR, summarize

from .schema import MAX_CONFIDENCE, MIN_CONFIDENCE
from .scorer import _to_date

__all__ = [
    "directional_accuracy",
    "brier_score",
    "calibration_table",
    "calibration_error",
    "information_coefficient",
    "compare_analysts",
    "binomial_test_vs_baseline",
    "mcnemar_test",
    "bootstrap_brier_difference",
    "economic_value",
]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _prob_up(row) -> float:
    """Probability of "up" implied by a row's direction and confidence.

    Recomputed here rather than read from a stored column because plain
    dicts (synthetic test fixtures, hand-built rows) do not necessarily
    carry a prob_up field -- this mirrors schema.Thesis.prob_up exactly, so
    the two never disagree.
    """
    confidence = float(row["confidence"])
    return confidence if row["direction"] == "up" else 1.0 - confidence


def _actual_up(row) -> bool:
    """Realized direction, derived from realized_return.

    Uses the same strict ">0" threshold as scorer.RealizedOutcome.up, so a
    row read back from the store and a row built by hand in a test always
    agree on what "up" means.
    """
    return bool(float(row["realized_return"]) > 0)


def _correct(row) -> bool:
    """Whether a row's direction call matched its realized outcome."""
    predicted_up = row["direction"] == "up"
    return predicted_up == _actual_up(row)


def _resolved(theses):
    """Filter to rows that have a realized_return to score against."""
    return [t for t in theses if t.get("realized_return") is not None]


def _pair_key(row):
    """(ticker, as_of) key used to match the same prediction across two
    analysts for paired tests. as_of is normalized to its ISO string form
    so a date object and the string a SQLite round-trip produces compare
    equal."""
    as_of = row["as_of"]
    as_of_key = as_of.isoformat() if hasattr(as_of, "isoformat") else str(as_of)
    return (row["ticker"], as_of_key)


# ---------------------------------------------------------------------------
# Point estimates
# ---------------------------------------------------------------------------

def directional_accuracy(theses) -> float:
    """
    Fraction of resolved theses whose direction call matched reality.

    Args:
        theses: Iterable of thesis rows (dicts) with at least 'direction'
            and 'realized_return' set on the resolved ones.

    Returns:
        Accuracy in [0, 1], or NaN if there are no resolved theses.
    """
    resolved = _resolved(theses)
    if not resolved:
        return float("nan")
    return float(sum(_correct(t) for t in resolved) / len(resolved))


def brier_score(theses) -> float:
    """
    Mean squared error between stated prob_up and the realized outcome.

    Lower is better; 0.0 is a perfect, fully-confident forecaster and 1.0
    is a perfect, fully-confident forecaster who is always wrong. Report
    this alongside accuracy, not instead of it: accuracy only checks
    whether the stated direction was right, while Brier also checks whether
    the stated confidence was justified. An analyst that states 95%
    confidence and is right 60% of the time can have the same accuracy as
    one that states 60% confidence and is right 60% of the time, but a
    materially worse Brier score, because the first one is badly
    miscalibrated and the second is honest about its own uncertainty.

    Args:
        theses: Iterable of thesis rows.

    Returns:
        Mean Brier component in [0, 1], or NaN if there are no resolved
        theses.
    """
    resolved = _resolved(theses)
    if not resolved:
        return float("nan")
    components = [(_prob_up(t) - float(_actual_up(t))) ** 2 for t in resolved]
    return float(np.mean(components))


def calibration_table(theses, n_bins: int = 5) -> pd.DataFrame:
    """
    Bin resolved theses by stated confidence and compare to realized
    accuracy per bin -- the reliability curve in table form.

    A well-calibrated analyst's realized_accuracy column should track its
    stated_confidence column closely in every bin: predictions it called
    "70% confident" should come true roughly 70% of the time. Systematic
    gaps (stated_confidence consistently above realized_accuracy) mean the
    analyst is overconfident; the reverse means underconfident.

    Args:
        theses: Iterable of thesis rows.
        n_bins: Number of equal-width bins spanning [0.5, 1.0], the valid
            confidence range enforced by schema.Thesis.

    Returns:
        DataFrame with one row per bin: bin_low, bin_high, n (count of
        predictions in the bin), stated_confidence (mean confidence in the
        bin), realized_accuracy (fraction correct in the bin). Empty bins
        keep their n=0 row with NaN accuracy columns, so the table always
        has exactly n_bins rows regardless of how the sample happens to
        fall.
    """
    columns = ["bin_low", "bin_high", "n", "stated_confidence", "realized_accuracy"]
    resolved = _resolved(theses)
    if not resolved:
        return pd.DataFrame(columns=columns)

    confidences = np.array([float(t["confidence"]) for t in resolved])
    correct = np.array([_correct(t) for t in resolved])

    edges = np.linspace(MIN_CONFIDENCE, MAX_CONFIDENCE, n_bins + 1)
    # right=True groups a value equal to an interior edge into the bin
    # below it, so a stated confidence of exactly 0.7 (a common, deliberate
    # value, not a random float) lands predictably rather than depending on
    # floating-point comparison direction.
    bin_idx = np.clip(np.digitize(confidences, edges[1:-1], right=True), 0, n_bins - 1)

    rows = []
    for b in range(n_bins):
        mask = bin_idx == b
        n = int(mask.sum())
        rows.append({
            "bin_low": float(edges[b]),
            "bin_high": float(edges[b + 1]),
            "n": n,
            "stated_confidence": float(confidences[mask].mean()) if n else float("nan"),
            "realized_accuracy": float(correct[mask].mean()) if n else float("nan"),
        })
    return pd.DataFrame(rows, columns=columns)


def calibration_error(theses, n_bins: int = 5) -> float:
    """
    Expected calibration error: the weighted mean absolute gap between
    stated confidence and realized accuracy across confidence bins.

    This is a single number summarizing calibration_table -- weighted by
    bin count so a bin with 200 predictions counts for more than a bin with
    2, exactly the way a plain (unweighted) average of per-bin gaps should
    not.

    Args:
        theses: Iterable of thesis rows.
        n_bins: Passed through to calibration_table.

    Returns:
        Weighted mean absolute gap in [0, 0.5], or NaN if there are no
        resolved theses.
    """
    table = calibration_table(theses, n_bins=n_bins)
    valid = table[table["n"] > 0]
    if valid.empty:
        return float("nan")
    total = valid["n"].sum()
    weighted_gap = (valid["n"] * (valid["stated_confidence"] - valid["realized_accuracy"]).abs()).sum()
    return float(weighted_gap / total)


def information_coefficient(theses) -> dict:
    """
    Spearman rank correlation between predicted expected_move_pct and
    realized_return -- the standard cross-sectional skill measure in
    quantitative equity research.

    Spearman (rank), not Pearson (linear), because the claim being tested
    is "did the analyst rank its calls correctly by expected magnitude,"
    not "is the relationship between predicted and realized magnitude
    exactly linear." An analyst whose biggest predicted moves reliably
    produced the biggest realized moves has skill worth using even if the
    exact magnitudes are systematically off.

    Args:
        theses: Iterable of thesis rows.

    Returns:
        Dict with "ic" (Spearman correlation in [-1, 1]), "p_value", and
        "n" (resolved sample size). ic and p_value are NaN when fewer than
        3 resolved theses are available, since a rank correlation on 1-2
        points is not meaningful.
    """
    resolved = _resolved(theses)
    if len(resolved) < 3:
        return {"ic": float("nan"), "p_value": float("nan"), "n": len(resolved)}

    predicted = [float(t["expected_move_pct"]) for t in resolved]
    realized = [float(t["realized_return"]) for t in resolved]
    corr, p_value = scipy_stats.spearmanr(predicted, realized)
    return {"ic": float(corr), "p_value": float(p_value), "n": len(resolved)}


def compare_analysts(results_by_analyst: dict) -> pd.DataFrame:
    """
    Rank a set of analysts side by side on every point-estimate metric.

    Args:
        results_by_analyst: Dict of analyst name -> iterable of thesis
            rows for that analyst.

    Returns:
        DataFrame indexed by analyst name, sorted by directional_accuracy
        descending, with columns n_resolved, directional_accuracy,
        brier_score, calibration_error, information_coefficient, and
        ic_p_value. This ranking alone does not establish that any gap is
        real -- pair it with binomial_test_vs_baseline and mcnemar_test
        before concluding one analyst actually beats another.
    """
    rows = []
    for name, theses in results_by_analyst.items():
        theses = list(theses)
        ic = information_coefficient(theses)
        rows.append({
            "analyst": name,
            "n_resolved": len(_resolved(theses)),
            "directional_accuracy": directional_accuracy(theses),
            "brier_score": brier_score(theses),
            "calibration_error": calibration_error(theses),
            "information_coefficient": ic["ic"],
            "ic_p_value": ic["p_value"],
        })
    table = pd.DataFrame(rows).set_index("analyst")
    return table.sort_values("directional_accuracy", ascending=False)


# ---------------------------------------------------------------------------
# Significance
# ---------------------------------------------------------------------------

def binomial_test_vs_baseline(theses, baseline_rate: float) -> dict:
    """
    Exact binomial test of whether an analyst's directional accuracy
    differs from a fixed baseline rate.

    Use this against the *measured* up-day base rate (e.g. from
    AlwaysUpAnalyst's own accuracy on the identical prediction set), not
    against 50%. Equities drift upward, so 50% is not the honest null
    hypothesis for a directional call on equities; the base rate is.

    A caveat worth stating rather than hiding: this test treats each
    resolved thesis as an independent Bernoulli trial. That is an
    approximation. Predictions sampled weekly with a 5-trading-day horizon
    on the same ticker have adjacent horizons that barely overlap, but
    predictions across *different tickers on the same as-of date* are
    reacting to correlated market-wide moves (a market-wide selloff moves
    every ticker's realized return in the same direction), so the trials
    are not fully independent draws. The reported p-value is a reasonable
    first-pass significance check, not a rigorous one; mcnemar_test below
    is the more defensible way to compare two analysts on the same
    prediction set.

    Args:
        theses: Iterable of thesis rows for one analyst.
        baseline_rate: Accuracy rate to test against, in [0, 1].

    Returns:
        Dict with n, k_correct, observed_rate, baseline_rate, and
        p_value (two-sided).
    """
    resolved = _resolved(theses)
    n = len(resolved)
    if n == 0:
        return {
            "n": 0, "k_correct": 0, "observed_rate": float("nan"),
            "baseline_rate": baseline_rate, "p_value": float("nan"),
        }

    k = int(sum(_correct(t) for t in resolved))
    result = scipy_stats.binomtest(k, n, baseline_rate, alternative="two-sided")
    return {
        "n": n,
        "k_correct": k,
        "observed_rate": k / n,
        "baseline_rate": baseline_rate,
        "p_value": float(result.pvalue),
    }


def mcnemar_test(theses_a, theses_b) -> dict:
    """
    Paired significance test comparing two analysts' correctness on the
    exact same (ticker, as_of) predictions.

    Why paired, and why not just compare accuracy_a vs accuracy_b with an
    independent two-sample test: two analysts scored on the same market
    days are not independent samples. If a surprise Fed announcement moves
    every ticker the same way on the same day, that one event affects both
    analysts' correctness simultaneously -- it is one piece of evidence
    about market conditions that day, not two independent pieces of
    evidence about each analyst's skill. An unpaired test (e.g. a
    two-proportion z-test on accuracy_a vs accuracy_b) implicitly assumes
    the two accuracy estimates are statistically independent, which
    overstates the effective sample size and can call a difference
    "significant" that is really just both analysts reacting to the same
    handful of market events.

    McNemar's test sidesteps this by only looking at the predictions where
    the two analysts *disagreed on being right* -- cases where A was
    correct and B was not, or vice versa. Cases where they agreed (both
    right or both wrong) carry no information about which one is better
    and are excluded from the test statistic, though their counts are
    still reported.

    Args:
        theses_a: Resolved thesis rows for analyst A.
        theses_b: Resolved thesis rows for analyst B.

    Returns:
        Dict with n_paired (shared (ticker, as_of) predictions found in
        both), a_correct_b_incorrect, a_incorrect_b_correct, both_correct,
        both_incorrect, and p_value (exact two-sided binomial test on the
        discordant pairs, which is McNemar's exact form and more reliable
        than the chi-square approximation when the discordant count is
        small).

    Raises:
        ValueError: If the two thesis sets share no (ticker, as_of) keys
            to pair on.
    """
    map_a = {_pair_key(t): _correct(t) for t in _resolved(theses_a)}
    map_b = {_pair_key(t): _correct(t) for t in _resolved(theses_b)}
    shared_keys = sorted(set(map_a) & set(map_b))
    if not shared_keys:
        raise ValueError(
            "no shared (ticker, as_of) predictions between the two analysts "
            "to pair on -- mcnemar_test requires both analysts to have been "
            "run on the identical set of tickers and as-of dates"
        )

    b = c = both_correct = both_incorrect = 0
    for key in shared_keys:
        a_correct, b_correct = map_a[key], map_b[key]
        if a_correct and not b_correct:
            b += 1
        elif not a_correct and b_correct:
            c += 1
        elif a_correct and b_correct:
            both_correct += 1
        else:
            both_incorrect += 1

    n_discordant = b + c
    if n_discordant == 0:
        # Nothing to compare: A and B never differed on a single call, so
        # there is zero evidence either one is better on this sample.
        p_value = 1.0
    else:
        p_value = float(
            scipy_stats.binomtest(min(b, c), n_discordant, 0.5, alternative="two-sided").pvalue
        )

    return {
        "n_paired": len(shared_keys),
        "a_correct_b_incorrect": b,
        "a_incorrect_b_correct": c,
        "both_correct": both_correct,
        "both_incorrect": both_incorrect,
        "p_value": p_value,
    }


def bootstrap_brier_difference(
    theses_a, theses_b, n_boot: int = 10000, confidence: float = 0.95, seed: int = 0
) -> dict:
    """
    Bootstrap confidence interval on the difference in Brier score
    (brier_a - brier_b), paired by (ticker, as_of).

    Paired for the same reason mcnemar_test is paired: A and B evaluated on
    the same market days are not independent, so the bootstrap has to
    resample *matched pairs* of (A's Brier component, B's Brier component)
    together, not resample each analyst's Brier components separately.
    Resampling independently would let a bootstrap draw pull in a
    different, uncorrelated mix of market days for each side, manufacturing
    variance that has nothing to do with the actual paired comparison and
    would make the interval too wide, hiding a real difference, or too
    narrow, depending on the draw.

    Args:
        theses_a: Resolved thesis rows for analyst A.
        theses_b: Resolved thesis rows for analyst B.
        n_boot: Number of bootstrap resamples.
        confidence: Confidence level for the interval, e.g. 0.95.
        seed: RNG seed, for a reproducible interval across runs.

    Returns:
        Dict with n_paired, brier_diff (point estimate of brier_a -
        brier_b; negative means A is better calibrated), ci_low, ci_high,
        and confidence. If the interval excludes zero, the difference is
        significant at the given confidence level.

    Raises:
        ValueError: If fewer than 2 shared (ticker, as_of) predictions
            exist to pair on.
    """
    map_a = {_pair_key(t): t for t in _resolved(theses_a)}
    map_b = {_pair_key(t): t for t in _resolved(theses_b)}
    shared_keys = sorted(set(map_a) & set(map_b))
    if len(shared_keys) < 2:
        raise ValueError(
            "need at least 2 shared (ticker, as_of) predictions to bootstrap "
            f"a confidence interval, found {len(shared_keys)}"
        )

    diffs = np.array([
        (_prob_up(map_a[k]) - float(_actual_up(map_a[k]))) ** 2
        - (_prob_up(map_b[k]) - float(_actual_up(map_b[k]))) ** 2
        for k in shared_keys
    ])

    rng = np.random.default_rng(seed)
    n = len(diffs)
    resample_idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[resample_idx].mean(axis=1)

    alpha = 1.0 - confidence
    ci_low, ci_high = np.percentile(boot_means, [100 * alpha / 2, 100 * (1 - alpha / 2)])

    return {
        "n_paired": n,
        "brier_diff": float(diffs.mean()),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "confidence": confidence,
    }


# ---------------------------------------------------------------------------
# Economic value
# ---------------------------------------------------------------------------

def economic_value(theses, df: pd.DataFrame, cost_model=None,
                    periods_per_year: int = TRADING_DAYS_PER_YEAR) -> dict:
    """
    Convert a ticker's theses into a position series and run it through the
    existing backtest cost/return machinery.

    Predicting direction correctly and making money are different claims.
    An analyst can beat a baseline on directional_accuracy while still
    losing money net of costs, if its correct calls are small moves and its
    wrong calls are large ones, or if it re-issues a call so often that
    turnover eats the edge. This function is the check on the second claim:
    it does not ask "was the analyst usually right," it asks "would
    following this analyst's calls, one horizon at a time, at realistic
    trading costs, have made money."

    Position construction: long (position = 1.0) whenever the most recent
    thesis's prob_up > 0.5, flat (0.0) otherwise, held from that thesis's
    as_of date through as_of + horizon_days. If a new thesis for the same
    ticker arrives before the previous one's horizon has elapsed, the new
    thesis's target position overwrites the remaining days, exactly as it
    would if a real trader dropped an old call the moment a new one for the
    same name came in. The position is shifted one trading day forward
    before being applied to returns, and cost is charged on turnover -- the
    identical timing and cost discipline backtest.backtest() uses, applied
    here to a signal built from theses instead of an indicator rule.

    Args:
        theses: Iterable of thesis rows for a single ticker (mixing
            tickers here would build a position series that means nothing,
            since one ticker's target position would silently overwrite
            another's on the same calendar days).
        df: OHLCV DataFrame for that same ticker, with a DatetimeIndex.
        cost_model: Cost model exposing cost_bps_per_side(). Defaults to
            costs.USEquityCostModel().
        periods_per_year: Trading periods per year, passed to
            metrics.summarize. 252 (daily) is correct here regardless of
            how often theses are sampled, because the returned Sharpe is
            computed on df's daily bars, not on the thesis sampling
            frequency.

    Returns:
        Dict with sharpe_ratio, annualized_return, max_drawdown,
        total_cost_drag (fraction of capital lost to costs, summed), and
        n_theses (count of theses that contributed to the position
        series). Also includes "net_return", the full daily net return
        Series, so a caller building a multi-ticker portfolio can combine
        several tickers' series before computing a portfolio-level Sharpe
        rather than being limited to one ticker at a time.
    """
    if cost_model is None:
        cost_model = USEquityCostModel()

    theses = sorted(theses, key=lambda t: t["as_of"])
    idx = df.index
    target_position = pd.Series(0.0, index=idx)

    n_contributed = 0
    for t in theses:
        as_of_date = _to_date(t["as_of"])
        cutoff = pd.Timestamp(as_of_date)
        pos = idx.searchsorted(cutoff, side="right") - 1
        if pos < 0 or pos >= len(idx):
            continue
        exit_pos = min(pos + int(t["horizon_days"]), len(idx) - 1)
        value = 1.0 if _prob_up(t) > 0.5 else 0.0
        target_position.iloc[pos:exit_pos + 1] = value
        n_contributed += 1

    # A thesis formed at as_of's close cannot be traded until the next bar
    # -- the same one-period shift backtest.backtest() applies to every
    # signal, so a thesis-based position series is held to the identical
    # no-lookahead discipline as an indicator-based one.
    position = target_position.shift(1).fillna(0.0)
    asset_return = df["Close"].pct_change().fillna(0.0)
    gross_return = position * asset_return

    cost_bps = cost_model.cost_bps_per_side()
    cost = apply_costs_to_positions(position, cost_bps)
    net_return = gross_return + cost

    stats = summarize(net_return, periods_per_year=periods_per_year)
    return {
        "sharpe_ratio": stats["sharpe_ratio"],
        "annualized_return": stats["annualized_return"],
        "max_drawdown": stats["max_drawdown"],
        "total_cost_drag": float(cost.sum()),
        "n_theses": n_contributed,
        "net_return": net_return,
    }
