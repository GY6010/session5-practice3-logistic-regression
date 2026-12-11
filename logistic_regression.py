"""
logistic_regression.py

Session 5 - Practice 3: Logistic regression from scratch (TDD + PyTest).

Model
-----
    z     = X @ w + b            (linear / logit)
    p     = sigmoid(z)           (probability of class 1, in (0, 1))
    y_hat = 1 if p > 0.5 else 0  (hard decision at the 0.5 threshold)

Loss (binary cross-entropy / log loss)
--------------------------------------
    L = -(1/n) * sum_i [ y_i*log(p_i) + (1-y_i)*log(1-p_i) ]

Gradients
---------
Because dL/dz = p - y, the sigmoid derivative cancels out and the weight
gradients keep the same clean shape as linear regression - just notice there
is **no factor 2**, which is the only difference from the MSE case:

    dL/dw = (1/n) * X^T @ (p - y)
    dL/db = (1/n) * sum_i (p_i - y_i)
"""

import numpy as np


class MyOwnLogisticRegression:
    """Binary logistic regression trained by batch gradient descent."""

    def __init__(self, learning_rate=0.001, n_iters=1000):
        self.lr = learning_rate
        self.n_iters = n_iters
        self.weights = None
        self.bias = None
        self.loss_history = []

    # --------------------------------------------------------------- sigmoid
    def _sigmoid(self, z):
        """
        Numerically stable sigmoid.

        A naive `1 / (1 + exp(-z))` overflows for very negative z because
        exp(-z) becomes huge. Clipping the logit keeps the computation finite
        without changing the result anywhere that matters: once |z| > 500 the
        sigmoid is already 0 or 1 to double precision.
        """
        z = np.clip(z, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-z))

    # ------------------------------------------------------------------- fit
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        n_samples, n_features = X.shape

        self.weights = np.zeros(n_features)
        self.bias = 0.0

        for _ in range(self.n_iters):
            # Linear combination, then squash into a probability
            linear_model = np.dot(X, self.weights) + self.bias
            y_predicted = self._sigmoid(linear_model)

            # BCE gradients - note: no factor 2 here
            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
            db = (1 / n_samples) * np.sum(y_predicted - y)

            self.weights = self.weights - self.lr * dw
            self.bias = self.bias - self.lr * db

            self.loss_history.append(
                float(-np.mean(y * np.log(y_predicted + 1e-15)
                               + (1 - y) * np.log(1 - y_predicted + 1e-15)))
            )

        return self

    # --------------------------------------------------------------- predict
    def predict_proba(self, X):
        """Return the probability of class 1 for each row."""
        X = np.asarray(X, dtype=float)
        return self._sigmoid(np.dot(X, self.weights) + self.bias)

    def predict(self, X):
        """Return hard class labels using the 0.5 threshold."""
        y_predicted = self.predict_proba(X)
        return np.array([1 if p > 0.5 else 0 for p in y_predicted])

    # ------------------------------------------------------------- utilities
    def score(self, X, y):
        """Classification accuracy."""
        y = np.asarray(y, dtype=float).ravel()
        return float(np.mean(self.predict(X) == y))
