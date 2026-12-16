"""
Time-Series Cross-Validation
============================

Why ordinary cross-validation is wrong for markets
--------------------------------------------------
Standard K-fold shuffles rows into folds. On time-series data that is
catastrophic: it trains on Thursday and Friday to predict Wednesday. The
model gets to see the future, scores brilliantly, and fails the moment it
meets live data. Any `sklearn.model_selection.KFold` on price data is
producing a fantasy number.

The fix has three parts, and most people only implement the first.

**1. Respect the arrow of time.** Test data must come after training data.
This is what `walk_forward_splits` does -- train on the past, test on the
next slice, roll forward, repeat. It also mirrors how you would actually
deploy: refit periodically, trade the period ahead.

**2. Purge overlapping labels.** This is the subtle one. If your label at
time *t* is "the return from t to t+5", then a training row at t = 99 has a
label built from prices through t = 104. If your test set starts at t = 100,
that training label *contains test-period information*. The model sees the
future through the back door. Purging deletes training rows whose label
windows reach into the test set.

**3. Embargo the boundary.** Financial returns are serially correlated, and
features are often built from rolling windows that smear information across
adjacent days. A training row immediately after the test set can still leak
through that correlation. An embargo drops a small buffer of rows following
each test fold.

Purging and embargo come from Marcos Lopez de Prado's *Advances in Financial
Machine Learning* (2018), chapter 7. They are the difference between a
cross-validation number you can trust and one you cannot.

What "leakage" costs you
------------------------
Leakage does not produce a slightly optimistic number. It routinely turns a
strategy with no edge into one showing 60-70% accuracy, which is more than
enough to convince you to trade it. The failure is silent until it costs
money. The `detect_leakage` helper in this module exists so leakage is an
assertion in your test suite rather than a discovery in your brokerage
statement.
"""

import numpy as np


def walk_forward_splits(n_samples, n_splits=5, test_size=None, expanding=True,
                        purge=0, min_train_size=None, train_size=None):
    """
    Generate walk-forward train/test index pairs.

    Training always precedes testing. With `expanding=True` the training
    window grows with each fold (you keep all history); with `expanding=False`
    it slides at fixed length (you deliberately forget old regimes, which can
    help when market behavior shifts).

    Args:
        n_samples: Total number of observations
        n_splits: Number of train/test folds to generate
        test_size: Observations per test fold. Defaults to an even division
            of the data into n_splits + 1 blocks.
        expanding: If True, training data accumulates across folds. If False,
            training uses a fixed-length trailing window.
        purge: Observations to drop from the end of each training window, to
            remove labels whose horizon reaches into the test fold. Set this
            to your label horizon.
        min_train_size: Skip folds whose training window would be shorter
            than this. Defaults to test_size.
        train_size: Length of the trailing training window when
            `expanding=False`. Defaults to the span the first fold would have
            had under an expanding window, so the two modes stay comparable.
            Ignored when `expanding=True`.

    Yields:
        Tuples of (train_indices, test_indices) as numpy integer arrays

    Raises:
        ValueError: If parameters are non-positive or too large for the data
    """
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}")
    if n_splits <= 0:
        raise ValueError(f"n_splits must be positive, got {n_splits}")
    if purge < 0:
        raise ValueError(f"purge must be non-negative, got {purge}")

    if test_size is None:
        test_size = n_samples // (n_splits + 1)
    if test_size <= 0:
        raise ValueError(
            f"test_size resolved to {test_size}; not enough data "
            f"({n_samples} rows) for {n_splits} splits"
        )

    if min_train_size is None:
        min_train_size = test_size

    if train_size is None:
        # The span the first fold gets under an expanding window.
        train_size = max(min_train_size, n_samples - n_splits * test_size)

    indices = np.arange(n_samples)

    for fold in range(n_splits):
        test_start = n_samples - (n_splits - fold) * test_size
        test_end = test_start + test_size

        if test_start <= 0:
            continue

        train_end = test_start - purge
        train_start = 0 if expanding else max(0, train_end - train_size)

        if train_end - train_start < min_train_size:
            continue

        yield indices[train_start:train_end], indices[test_start:test_end]


def purged_kfold_splits(n_samples, n_splits=5, purge=0, embargo=0):
    """
    Generate purged K-fold train/test index pairs with an embargo.

    Unlike walk-forward, test folds here can sit in the middle of the sample,
    so training data exists on both sides. Rows within `purge` before a test
    fold are dropped (their labels overlap the test period) and rows within
    `embargo` after it are dropped (serial correlation).

    Use this when you want to use all the data efficiently and are willing to
    train on data that postdates some test data. Use `walk_forward_splits`
    when you want the evaluation to mirror live deployment exactly.

    Args:
        n_samples: Total number of observations
        n_splits: Number of folds
        purge: Observations to drop immediately before each test fold
        embargo: Observations to drop immediately after each test fold

    Yields:
        Tuples of (train_indices, test_indices) as numpy integer arrays

    Raises:
        ValueError: If parameters are invalid
    """
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}")
    if n_splits < 2:
        raise ValueError(f"n_splits must be at least 2, got {n_splits}")
    if purge < 0 or embargo < 0:
        raise ValueError("purge and embargo must be non-negative")

    indices = np.arange(n_samples)
    fold_bounds = np.linspace(0, n_samples, n_splits + 1).astype(int)

    for fold in range(n_splits):
        test_start, test_end = fold_bounds[fold], fold_bounds[fold + 1]
        test_idx = indices[test_start:test_end]

        # Everything outside the test fold is a training candidate...
        train_mask = np.ones(n_samples, dtype=bool)
        train_mask[test_start:test_end] = False

        # ...minus the purge window before the fold...
        purge_start = max(0, test_start - purge)
        train_mask[purge_start:test_start] = False

        # ...minus the embargo window after it.
        embargo_end = min(n_samples, test_end + embargo)
        train_mask[test_end:embargo_end] = False

        train_idx = indices[train_mask]
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue

        yield train_idx, test_idx


def detect_leakage(train_idx, test_idx, label_horizon=0, strict_ordering=False):
    """
    Check a single train/test split for time-ordering violations.

    Written to be called from tests. A cross-validation scheme that passes
    this on every fold is not automatically correct, but one that fails it
    is definitely broken.

    Args:
        train_idx: Training indices
        test_idx: Test indices
        label_horizon: How many periods forward each label looks. A training
            index t is considered leaky if t + label_horizon reaches the
            test set.
        strict_ordering: If True, also flag training rows that sit entirely
            after the test block. Those are legitimate under purged K-fold,
            which deliberately trains on both sides of a test fold, but they
            are a violation under walk-forward, where training must precede
            testing. Leave False when checking K-fold, set True when checking
            walk-forward.

    Returns:
        Dict with:
            overlap: indices present in both sets
            future_train: training indices falling inside the test block
            train_after_test: training indices entirely after the test block
                (always reported, but only counted against is_clean when
                strict_ordering is True)
            label_leak: training indices whose label window reaches the test set
            is_clean: True if no applicable violation was found
    """
    train_idx = np.asarray(train_idx)
    test_idx = np.asarray(test_idx)

    overlap = np.intersect1d(train_idx, test_idx)
    empty = np.array([], dtype=int)

    if len(test_idx) == 0:
        return {"overlap": overlap, "future_train": empty,
                "train_after_test": empty, "label_leak": empty,
                "is_clean": len(overlap) == 0}

    test_start = test_idx.min()
    test_end = test_idx.max()

    # Training rows interleaved with the test block. Always a violation:
    # no valid scheme trains on rows sitting inside its own test window.
    future_train = train_idx[(train_idx >= test_start) & (train_idx <= test_end)]

    # Training rows wholly after the test block. Fine for K-fold, fatal for
    # walk-forward, so the caller decides whether it counts.
    train_after_test = train_idx[train_idx > test_end]

    if label_horizon > 0:
        reaches = train_idx + label_horizon
        label_leak = train_idx[
            (train_idx < test_start) & (reaches >= test_start)
        ]
    else:
        label_leak = empty

    is_clean = (
        len(overlap) == 0
        and len(future_train) == 0
        and len(label_leak) == 0
        and (not strict_ordering or len(train_after_test) == 0)
    )

    return {
        "overlap": overlap,
        "future_train": future_train,
        "train_after_test": train_after_test,
        "label_leak": label_leak,
        "is_clean": is_clean,
    }


def describe_splits(splits, index=None):
    """
    Summarize a set of splits for inspection or logging.

    Args:
        splits: Iterable of (train_idx, test_idx) pairs
        index: Optional pandas index for reporting dates instead of positions

    Returns:
        List of dicts, one per fold, with sizes and boundaries
    """
    rows = []
    for fold, (train_idx, test_idx) in enumerate(splits):
        row = {
            "fold": fold,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "train_start": int(train_idx.min()) if len(train_idx) else None,
            "train_end": int(train_idx.max()) if len(train_idx) else None,
            "test_start": int(test_idx.min()) if len(test_idx) else None,
            "test_end": int(test_idx.max()) if len(test_idx) else None,
        }
        if index is not None and len(train_idx) and len(test_idx):
            row["train_start_date"] = index[train_idx.min()]
            row["train_end_date"] = index[train_idx.max()]
            row["test_start_date"] = index[test_idx.min()]
            row["test_end_date"] = index[test_idx.max()]
        rows.append(row)
    return rows
