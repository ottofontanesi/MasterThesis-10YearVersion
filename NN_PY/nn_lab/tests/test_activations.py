"""Tests for activation functions.

Verifies:
1. Output range correctness
2. Derivative correctness via numerical gradient checking
3. Edge cases (large/small inputs)
"""
import numpy as np
import pytest
from nn_lab.core.activations import Sigmoid, Tanh, ReLU, LeakyReLU, Linear, get_activation


def numerical_derivative(activation, x, eps=1e-7):
    """Compute numerical derivative for gradient checking."""
    f_plus = activation.forward(x + eps)
    f_minus = activation.forward(x - eps)
    return (f_plus - f_minus) / (2 * eps)


class TestSigmoid:
    def setup_method(self):
        self.act = Sigmoid()

    def test_output_range(self):
        x = np.linspace(-10, 10, 100)
        out = self.act.forward(x)
        assert np.all(out >= 0) and np.all(out <= 1)

    def test_symmetry(self):
        x = np.array([0.0])
        assert np.isclose(self.act.forward(x), 0.5)

    def test_derivative_matches_numerical(self):
        x = np.linspace(-5, 5, 50)
        output = self.act.forward(x)
        analytical = self.act.derivative(output)
        numerical = numerical_derivative(self.act, x)
        np.testing.assert_allclose(analytical, numerical, atol=1e-5)


class TestTanh:
    def setup_method(self):
        self.act = Tanh()

    def test_output_range(self):
        x = np.linspace(-10, 10, 100)
        out = self.act.forward(x)
        assert np.all(out >= -1) and np.all(out <= 1)

    def test_zero_at_origin(self):
        assert np.isclose(self.act.forward(np.array([0.0])), 0.0)

    def test_derivative_matches_numerical(self):
        x = np.linspace(-3, 3, 50)
        output = self.act.forward(x)
        analytical = self.act.derivative(output)
        numerical = numerical_derivative(self.act, x)
        np.testing.assert_allclose(analytical, numerical, atol=1e-5)


class TestReLU:
    def setup_method(self):
        self.act = ReLU()

    def test_positive_passthrough(self):
        x = np.array([1.0, 2.0, 3.0])
        np.testing.assert_array_equal(self.act.forward(x), x)

    def test_negative_zeroed(self):
        x = np.array([-1.0, -2.0, -3.0])
        np.testing.assert_array_equal(self.act.forward(x), np.zeros(3))

    def test_derivative_positive(self):
        output = np.array([1.0, 2.0, 0.5])
        np.testing.assert_array_equal(self.act.derivative(output), np.ones(3))

    def test_derivative_zero(self):
        output = np.array([0.0, 0.0])
        np.testing.assert_array_equal(self.act.derivative(output), np.zeros(2))


class TestLeakyReLU:
    def setup_method(self):
        self.act = LeakyReLU(alpha=0.1)

    def test_positive_passthrough(self):
        x = np.array([1.0, 2.0])
        np.testing.assert_array_equal(self.act.forward(x), x)

    def test_negative_scaled(self):
        x = np.array([-1.0, -2.0])
        expected = np.array([-0.1, -0.2])
        np.testing.assert_allclose(self.act.forward(x), expected)


class TestLinear:
    def setup_method(self):
        self.act = Linear()

    def test_identity(self):
        x = np.array([1.0, -2.0, 3.5])
        np.testing.assert_array_equal(self.act.forward(x), x)

    def test_derivative_ones(self):
        output = np.array([1.0, -2.0, 3.5])
        np.testing.assert_array_equal(self.act.derivative(output), np.ones(3))


class TestFactory:
    def test_get_activation_valid(self):
        act = get_activation('relu')
        assert isinstance(act, ReLU)

    def test_get_activation_invalid(self):
        with pytest.raises(ValueError):
            get_activation('nonexistent')
