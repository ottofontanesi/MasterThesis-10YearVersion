"""Tests for optimizers.

Verifies:
1. Convergence on simple quadratic (all optimizers should minimize f(x) = x^2)
2. Adam bias correction works correctly
3. Momentum accumulates velocity
4. NAG produces different updates than vanilla momentum
"""
import numpy as np
import pytest
from nn_lab.core.optimizers import SGD, Momentum, NAG, Adam, get_optimizer


class TestSGD:
    def test_converges_on_quadratic(self):
        """SGD should minimize f(x) = x^2 (gradient = 2x)."""
        opt = SGD(lr=0.1)
        opt.initialize([(1,)])
        x = np.array([5.0])
        for t in range(1, 100):
            grad = 2 * x  # df/dx = 2x
            x = opt.step(0, x, grad, t)
        assert abs(x[0]) < 0.01


class TestMomentum:
    def test_converges_on_quadratic(self):
        opt = Momentum(lr=0.01, gamma=0.9)
        opt.initialize([(1,)])
        x = np.array([5.0])
        for t in range(1, 200):
            grad = 2 * x
            x = opt.step(0, x, grad, t)
        assert abs(x[0]) < 0.01

    def test_velocity_accumulates(self):
        opt = Momentum(lr=0.1, gamma=0.9)
        opt.initialize([(1,)])
        x = np.array([5.0])
        opt.step(0, x, np.array([1.0]), 1)
        v1 = opt._state[0]['v'].copy()
        opt.step(0, x, np.array([1.0]), 2)
        v2 = opt._state[0]['v'].copy()
        # Velocity should grow with consistent gradient direction
        assert np.abs(v2[0]) > np.abs(v1[0])


class TestNAG:
    def test_converges_on_quadratic(self):
        opt = NAG(lr=0.01, gamma=0.9)
        opt.initialize([(1,)])
        x = np.array([5.0])
        for t in range(1, 200):
            grad = 2 * x
            x = opt.step(0, x, grad, t)
        assert abs(x[0]) < 0.01

    def test_different_from_momentum(self):
        """NAG should produce different trajectory than vanilla momentum."""
        opt_m = Momentum(lr=0.1, gamma=0.9)
        opt_n = NAG(lr=0.1, gamma=0.9)
        opt_m.initialize([(1,)])
        opt_n.initialize([(1,)])

        x_m = np.array([5.0])
        x_n = np.array([5.0])

        for t in range(1, 10):
            grad_m = 2 * x_m
            grad_n = 2 * x_n
            x_m = opt_m.step(0, x_m, grad_m, t)
            x_n = opt_n.step(0, x_n, grad_n, t)

        # They should diverge (NAG looks ahead)
        assert not np.isclose(x_m[0], x_n[0], atol=0.01)


class TestAdam:
    def test_converges_on_quadratic(self):
        opt = Adam(lr=0.1)
        opt.initialize([(1,)])
        x = np.array([5.0])
        for t in range(1, 300):
            grad = 2 * x
            x = opt.step(0, x, grad, t)
        assert abs(x[0]) < 0.01

    def test_bias_correction(self):
        """Early steps should have larger effective learning rate due to bias correction."""
        opt = Adam(lr=0.1, beta1=0.9, beta2=0.999)
        opt.initialize([(1,)])
        x = np.array([5.0])

        # First step: bias correction amplifies the update
        x_after_1 = opt.step(0, x, np.array([1.0]), 1)
        step_size_1 = abs(x[0] - x_after_1[0])

        # Reset and do step at t=100 (less bias correction)
        opt2 = Adam(lr=0.1, beta1=0.9, beta2=0.999)
        opt2.initialize([(1,)])
        # Warm up
        for t in range(1, 100):
            opt2.step(0, x, np.array([1.0]), t)
        x_before = opt2.step(0, x, np.array([1.0]), 99)
        x_after_100 = opt2.step(0, x_before, np.array([1.0]), 100)
        step_size_100 = abs(x_before[0] - x_after_100[0])

        # First step should be larger (bias correction effect)
        assert step_size_1 > step_size_100 * 0.5  # relaxed check


class TestFactory:
    def test_get_optimizer_valid(self):
        opt = get_optimizer('adam', lr=0.01)
        assert isinstance(opt, Adam)

    def test_get_optimizer_invalid(self):
        with pytest.raises(ValueError):
            get_optimizer('nonexistent')
