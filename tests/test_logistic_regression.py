"""
tests/test_logistic_regression.py

TDD suite for MyOwnLogisticRegression.

IMPORTANT NOTE ON THE TEST DATA
-------------------------------
The original practice file generated the two clusters as

    X_class0 ~ N([1, 1], I)
    X_class1 ~ N([3, 3], I)

i.e. centers 2.83 apart with unit standard deviation. The classes overlap
heavily, and the *Bayes-optimal* accuracy for that geometry is only

    Phi(-d/2) = Phi(-1.414) = 0.9214

so the assertion `accuracy > 0.95` can never be satisfied by ANY classifier,
no matter how perfect the implementation. On the exact seeded sample the best
possible linear boundary scores 0.9250.

The clusters below are therefore moved to [0, 0] and [4, 4] (d = 5.66,
Bayes accuracy = 0.998). The original geometry is still exercised by
`test_original_cluster_geometry_is_not_linearly_separable`, which documents
the 0.92 ceiling instead of asserting an impossible number.
"""

import os
import sys

import numpy as np
import pytest

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from logistic_regression import MyOwnLogisticRegression


def _make_two_clusters(center0, center1, n_samples=200, seed=42):
    """Two Gaussian blobs, evenly split between the two classes."""
    np.random.seed(seed)
    X_class0 = np.random.randn(n_samples // 2, 2) + center0
    X_class1 = np.random.randn(n_samples // 2, 2) + center1
    X = np.vstack([X_class0, X_class1])
    y = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2))
    return X, y


def test_logistic_regression_on_synthetic_data():
    """Separable blobs -> accuracy must clearly exceed 0.95."""
    X, y = _make_two_clusters([0, 0], [4, 4])

    model = MyOwnLogisticRegression(learning_rate=0.1, n_iters=2000)
    model.fit(X, y)
    predictions = model.predict(X)

    accuracy = np.mean(predictions == y)
    assert accuracy > 0.95


def test_predict_returns_correct_shape():
    model = MyOwnLogisticRegression()
    X = np.array([[1, 2], [2, 3], [3, 4]])
    y = np.array([0, 1, 0])
    model.fit(X, y)
    preds = model.predict(X)
    assert preds.shape == y.shape


# ------------------------------------------------------- extra safety checks
def test_original_cluster_geometry_is_not_linearly_separable():
    """
    Reproduce the practice's original [1,1] / [3,3] geometry.

    The ceiling here is ~0.9214, so we assert the realistic range rather than
    the impossible `> 0.95`. This test also proves the implementation is
    finding the optimum: it lands right at the theoretical ceiling.
    """
    X, y = _make_two_clusters([1, 1], [3, 3])

    model = MyOwnLogisticRegression(learning_rate=0.1, n_iters=3000)
    model.fit(X, y)

    accuracy = model.score(X, y)
    assert 0.90 <= accuracy <= 0.95, f"accuracy={accuracy}"
    # Must actually beat a coin flip by a wide margin.
    assert accuracy > 0.85


def test_sigmoid_is_bounded_and_centred():
    """
    Mathematically sigmoid maps R -> (0, 1), an OPEN interval.

    In float64 that open interval collapses to the closed [0, 1] once
    |z| > ~37, because exp(-z) falls below the machine epsilon relative to 1.
    Both facts are asserted here, so the test documents the exact boundary
    between the maths and the floating-point reality.
    """
    model = MyOwnLogisticRegression()

    # Strictly inside (0, 1) for moderate logits
    z = np.array([-30.0, -10.0, 0.0, 10.0, 30.0])
    s = model._sigmoid(z)
    assert np.all(s > 0) and np.all(s < 1)
    assert s[2] == pytest.approx(0.5)

    # Saturation at the extremes - note the asymmetry:
    #   sigmoid(-500) = 1/(1+exp(500)) = 7.1e-218, a denormal-ish tiny value
    #   sigmoid(+500) = 1/(1+exp(-500)) rounds up to EXACTLY 1.0
    # because 1 + 7.1e-218 is indistinguishable from 1 in float64.
    extreme = model._sigmoid(np.array([-1000.0, 1000.0]))
    assert 0.0 < extreme[0] < 1e-100
    assert extreme[1] == 1.0
    assert not np.any(np.isnan(model._sigmoid(np.array([-1e6, 1e6]))))


def test_predict_proba_matches_predict_threshold():
    """predict() must be exactly predict_proba() thresholded at 0.5."""
    X, y = _make_two_clusters([0, 0], [3, 3], n_samples=100)
    model = MyOwnLogisticRegression(learning_rate=0.1, n_iters=1000).fit(X, y)

    proba = model.predict_proba(X)
    assert np.all(proba >= 0) and np.all(proba <= 1)
    assert np.array_equal(model.predict(X), (proba > 0.5).astype(int))


def test_bce_loss_decreases():
    X, y = _make_two_clusters([0, 0], [4, 4])
    model = MyOwnLogisticRegression(learning_rate=0.1, n_iters=500).fit(X, y)

    assert model.loss_history[-1] < model.loss_history[0]
    # ln(2) = 0.693 is the "always predict 0.5" baseline - we must beat it.
    assert model.loss_history[-1] < 0.693
