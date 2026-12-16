"""
Tests for validation.py -- leakage-safe cross-validation for time series.

What these tests protect
-------------------------
The module docstring makes the stakes explicit: leakage doesn't produce a
slightly-too-good number, it can turn a strategy with no edge into one
that looks like it has 60-70% accuracy. These tests exist to make that
failure an assertion instead of a discovery in a brokerage statement.

The suite is built around three claims the module makes about itself:
1. Walk-forward splits always respect time order (train precedes test).
2. Purging actually removes the label-leak rows it claims to remove --
   and doing nothing (purge=0) actually leaves some in, so the test is
   exercising a real effect rather than a scenario where there was never
   anything to purge.
3. The detector is a real detector: naive shuffled K-fold (the thing this
   whole module exists to replace) must fail the same check that
   walk-forward and purged K-fold pass.
"""

import numpy as np
import pytest
from sklearn.model_selection import KFold

import validation as V

N = 1000
HORIZON = 5


# ---------------------------------------------------------------------------
# walk_forward_splits
# ---------------------------------------------------------------------------

class TestWalkForwardSplits:
    def test_all_folds_respect_time_order(self):
        """Every fold's test set must come entirely after its train set (no overlap, no future_train) -- this is the baseline guarantee walk-forward exists to provide."""
        splits = list(V.walk_forward_splits(N, n_splits=5))
        assert len(splits) > 0
        for train_idx, test_idx in splits:
            assert V.detect_leakage(train_idx, test_idx)["is_clean"]

    def test_expanding_window_grows_across_folds(self):
        """With expanding=True, training data accumulates: each fold should see a training window at least as large as the previous fold's, and strictly larger by the final fold."""
        splits = list(V.walk_forward_splits(N, n_splits=5, expanding=True, purge=HORIZON))
        sizes = [len(tr) for tr, _ in splits]
        assert sizes == sorted(sizes)
        assert sizes[0] < sizes[-1]

    def test_rolling_window_holds_length_constant(self):
        """With expanding=False, the training window should stay a fixed length across folds -- this is the entire point of a rolling window (deliberately forgetting old regimes), so a growing or shrinking window would defeat its purpose."""
        splits = list(V.walk_forward_splits(N, n_splits=5, expanding=False, purge=HORIZON))
        sizes = [len(tr) for tr, _ in splits]
        assert len(set(sizes)) == 1

    def test_purge_zero_leaks_five_period_horizon(self):
        """
        With purge=0, a training row whose label looks 5 periods forward
        can have its label window reach into the test set. This test
        establishes the baseline failure the next test's purge=5 is
        supposed to fix -- without a positive leak count here, the
        purge=5 test proving zero leakage would be vacuous (there was
        never anything to purge).
        """
        leaky = 0
        for train_idx, test_idx in V.walk_forward_splits(N, n_splits=5, purge=0):
            result = V.detect_leakage(train_idx, test_idx, label_horizon=HORIZON)
            leaky += len(result["label_leak"])
        assert leaky > 0

    def test_purge_equal_to_horizon_eliminates_leakage(self):
        """Setting purge equal to the label horizon (5) should remove every leaking training row across every fold -- exactly zero, not "fewer"."""
        leaky = 0
        for train_idx, test_idx in V.walk_forward_splits(N, n_splits=5, purge=HORIZON):
            result = V.detect_leakage(train_idx, test_idx, label_horizon=HORIZON)
            leaky += len(result["label_leak"])
        assert leaky == 0

    @pytest.mark.parametrize("bad_kwargs", [
        dict(n_samples=0),
        dict(n_samples=100, n_splits=0),
        dict(n_samples=100, purge=-1),
        dict(n_samples=3, n_splits=50),  # test_size resolves to 0 -- not enough rows at all
    ])
    def test_invalid_parameters_raise(self, bad_kwargs):
        """Non-positive n_samples/n_splits, negative purge, or a data size too small to produce even a single non-empty test fold are programming/usage errors that should fail loudly (ValueError) rather than silently produce zero or nonsensical splits."""
        with pytest.raises(ValueError):
            list(V.walk_forward_splits(**bad_kwargs))

    def test_purge_too_large_for_data_yields_nothing_not_an_error(self):
        """
        Unlike a data size too small to even form a test fold (which
        raises), a purge window that consumes the entire training window
        is a fold-by-fold sizing issue, not a parameter validity issue --
        each fold is silently skipped via `continue` when its post-purge
        training window falls below min_train_size. The generator should
        simply yield fewer (possibly zero) folds, not raise.
        """
        splits = list(V.walk_forward_splits(n_samples=20, n_splits=5, purge=15))
        assert len(splits) == 0


# ---------------------------------------------------------------------------
# purged_kfold_splits
# ---------------------------------------------------------------------------

class TestPurgedKFoldSplits:
    def test_no_train_test_overlap(self):
        """A row cannot simultaneously be training and test data -- basic sanity check before verifying the more subtle purge/embargo windows."""
        for train_idx, test_idx in V.purged_kfold_splits(N, n_splits=5, purge=HORIZON, embargo=10):
            assert len(np.intersect1d(train_idx, test_idx)) == 0

    def test_purge_window_before_test_fold_is_empty_of_training_rows(self):
        """No training row should fall within `purge` periods immediately before a test fold's start -- those are exactly the rows whose labels could overlap into the test period."""
        for train_idx, test_idx in V.purged_kfold_splits(N, n_splits=5, purge=HORIZON, embargo=10):
            lo = test_idx.min()
            in_purge_window = train_idx[(train_idx < lo) & (train_idx >= lo - HORIZON)]
            assert len(in_purge_window) == 0

    def test_embargo_window_after_test_fold_is_empty_of_training_rows(self):
        """No training row should fall within `embargo` periods immediately after a test fold's end -- those are the rows most likely to leak through serial correlation with the test period."""
        for train_idx, test_idx in V.purged_kfold_splits(N, n_splits=5, purge=HORIZON, embargo=10):
            hi = test_idx.max()
            in_embargo_window = train_idx[(train_idx > hi) & (train_idx <= hi + 10)]
            assert len(in_embargo_window) == 0

    def test_requires_at_least_two_splits(self):
        """A single fold can't hold out any data for testing while training on the rest in a K-fold sense -- n_splits < 2 should raise rather than silently degrade."""
        with pytest.raises(ValueError):
            list(V.purged_kfold_splits(N, n_splits=1))

    @pytest.mark.parametrize("bad_kwargs", [
        dict(n_samples=N, purge=-1),
        dict(n_samples=N, embargo=-1),
    ])
    def test_negative_purge_or_embargo_raises(self, bad_kwargs):
        """Negative window sizes are meaningless and should fail loudly rather than being silently clamped to zero."""
        with pytest.raises(ValueError):
            list(V.purged_kfold_splits(**bad_kwargs))


# ---------------------------------------------------------------------------
# detect_leakage as a detector: it must catch the thing it's meant to catch
# ---------------------------------------------------------------------------

class TestDetectLeakageIsARealDetector:
    def test_shuffled_sklearn_kfold_fails_the_check(self):
        """
        The whole reason this module exists: plain `sklearn.KFold(shuffle=
        True)` on time-ordered data trains on rows drawn from inside the
        test period (it doesn't know about time at all). If detect_leakage
        did not flag this, it would prove nothing -- a detector that
        passes everything is not a detector. This is the negative control
        for every other "is_clean" assertion in this suite.
        """
        naive_bad = 0
        for train_idx, test_idx in KFold(n_splits=5, shuffle=True, random_state=0).split(np.arange(N)):
            result = V.detect_leakage(train_idx, test_idx, label_horizon=HORIZON)
            naive_bad += len(result["future_train"])
        assert naive_bad > 0

    def test_unshuffled_sklearn_kfold_still_trains_on_rows_after_the_test_block(self):
        """
        Even without shuffling, plain KFold's contiguous blocks don't
        respect "train must precede test": every fold except the very
        last one trains on rows that come chronologically after its test
        block, which walk_forward_splits never does by construction.
        (detect_leakage's `future_train` field only flags training
        indices numerically inside [test_start, test_end], so it doesn't
        catch this ordering issue for contiguous, non-shuffled folds --
        this test checks the ordering directly instead.)
        """
        any_train_after_test = False
        for train_idx, test_idx in KFold(n_splits=5, shuffle=False).split(np.arange(N)):
            if np.any(train_idx > test_idx.max()):
                any_train_after_test = True
        assert any_train_after_test

    def test_overlapping_indices_are_flagged(self):
        """If the same index appears in both train and test (a bookkeeping bug elsewhere), detect_leakage must catch it via the overlap field, independent of ordering or label horizon."""
        result = V.detect_leakage(train_idx=np.array([0, 1, 2, 50]), test_idx=np.array([50, 51, 52]))
        assert 50 in result["overlap"]
        assert not result["is_clean"]

    def test_empty_test_set_is_trivially_clean_unless_overlap(self):
        """An empty test set can't have future-train or label-leak rows by definition; is_clean should depend only on overlap (which is also necessarily empty here)."""
        result = V.detect_leakage(train_idx=np.array([0, 1, 2]), test_idx=np.array([], dtype=int))
        assert result["is_clean"]


class TestDescribeSplits:
    def test_reports_expected_fields_per_fold(self):
        """describe_splits is the inspection/logging helper; a missing field here breaks any downstream reporting script that reads it, so check the full expected shape rather than just "doesn't crash"."""
        splits = list(V.walk_forward_splits(N, n_splits=3))
        rows = V.describe_splits(splits)
        assert len(rows) == len(splits)
        for row in rows:
            for key in ["fold", "n_train", "n_test", "train_start", "train_end",
                        "test_start", "test_end"]:
                assert key in row
