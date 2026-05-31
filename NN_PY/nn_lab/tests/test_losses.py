"""Tests for loss functions.

Verifies:
1. Loss is non-negative (where applicable)
2. Loss is zero when y_hat == y (where applicable)
3. Derivative correctness via numerical gradient checking
"""
import numpy as np
import pytest
from nn_lab.core.losses import MSE, CrossEntropy, ExponentialCost, HellingerDistance, KLDivergence, ItakuraSaito


def numerical_loss_derivative(loss_fn, y_hat, y, eps=1e-7):
    """Compute numerical derivative of loss w.r.t. y_hat."""
    grad = np.zeros_like(y_hat)
    for i in range(len(y_hat)):
        y_hat_plus = y_hat.copy()
        y_hat_minus = y_hat.copy()
        y_hat_plus[i] += eps
        y_hat_minus[i] -= eps
        grad[i] = (loss_fn.forward(y_hat_plus, y) - loss_fn.forward(y_hat_minus, y)) / (2 * eps)
    return grad


class TestMSE:
    def setup_method(self):
        self.loss = MSE()

    def test_zero_when_equal(self):
        y = np.array([1.0, 2.0, 3.0])
        assert self.loss.forward(y, y) == 0.0

    def test_non_negative(self):
        y_hat = np.array([1.0, 2.0, 3.0])
        y = np.array([1.5, 2.5, 3.5])
        assert self.loss.forward(y_hat, y) >= 0

    def test_derivative_matches_numerical(self):
        np.random.seed(42)
        y_hat = np.random.rand(5)
        y = np.random.rand(5)
        analytical = self.loss.derivative(y_hat, y)
        numerical = numerical_loss_derivative(self.loss, y_hat, y)
        np.testing.assert_allclose(analytical, numerical, atol=1e-5)


class TestCrossEntropy:
    def setup_method(self):
        self.loss = CrossEntropy()

    def test_non_negative(self):
        y_hat = np.array([0.9, 0.1, 0.8])
        y = np.array([1.0, 0.0, 1.0])
        assert self.loss.forward(y_hat, y) >= 0

    def test_derivative_matches_numerical(self):
        np.random.seed(42)
        y_hat = np.random.uniform(0.1, 0.9, size=5)
        y = np.random.randint(0, 2, size=5).astype(float)
        analytical = self.loss.derivative(y_hat, y)
        numerical = numerical_loss_derivative(self.loss, y_hat, y)
        np.testing.assert_allclose(analytical, numerical, atol=1e-4)


class TestExponentialCost:
    def setup_method(self):
        self.loss = ExponentialCost(tau=1.0)

    def test_minimum_at_equal(self):
        y = np.array([1.0, 2.0, 3.0])
        loss_equal = self.loss.forward(y, y)
        loss_diff = self.loss.forward(y + 0.1, y)
        assert loss_equal < loss_diff

    def test_derivative_matches_numerical(self):
        np.random.seed(42)
        y_hat = np.random.rand(4) * 2
        y = np.random.rand(4) * 2
        analytical = self.loss.derivative(y_hat, y)
        numerical = numerical_loss_derivative(self.loss, y_hat, y)
        np.testing.assert_allclose(analytical, numerical, rtol=1e-4)


class TestKLDivergence:
    def setup_method(self):
        self.loss = KLDivergence(generalized=True)

    def test_non_negative_generalized(self):
        y_hat = np.array([0.5, 0.3, 0.2]) + 0.01
        y = np.array([0.5, 0.3, 0.2]) + 0.01
        # KL(p||q) >= 0, and == 0 when p == q
        loss_val = self.loss.forward(y_hat, y)
        assert loss_val >= -1e-10  # allow small numerical error

    def test_derivative_matches_numerical(self):
        np.random.seed(42)
        y_hat = np.random.uniform(0.1, 2.0, size=5)
        y = np.random.uniform(0.1, 2.0, size=5)
        analytical = self.loss.derivative(y_hat, y)
        numerical = numerical_loss_derivative(self.loss, y_hat, y)
        np.testing.assert_allclose(analytical, numerical, atol=1e-4)
