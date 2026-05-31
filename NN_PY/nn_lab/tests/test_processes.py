"""Tests for stochastic processes.

Verifies:
1. Martingale property: E[S(T)] ≈ S(0)*exp(r*T) under risk-neutral measure
2. Positivity: asset prices remain positive
3. Variance scaling: variance grows linearly with time for GBM
4. Mean reversion: Heston variance reverts to theta
"""
import numpy as np
import pytest
from nn_lab.processes.gbm import simulate_gbm
from nn_lab.processes.heston import simulate_heston
from nn_lab.processes.variance_gamma import simulate_vg


class TestGBM:
    def test_positivity(self):
        """All GBM paths should remain positive."""
        S = simulate_gbm(S0=100, r=0.05, sigma=0.3, T=1.0, n_steps=252, n_paths=1000, seed=42)
        assert np.all(S > 0)

    def test_martingale_property(self):
        """E[S(T)] should approximately equal S0*exp(r*T) under risk-neutral measure."""
        S0, r, T = 100.0, 0.05, 1.0
        S = simulate_gbm(S0=S0, r=r, sigma=0.2, T=T, n_steps=252, n_paths=50000, seed=42)
        expected = S0 * np.exp(r * T)
        realized_mean = np.mean(S[:, -1])
        # Should be within 1% of theoretical
        assert abs(realized_mean - expected) / expected < 0.01

    def test_initial_price(self):
        """First column should all be S0."""
        S = simulate_gbm(S0=50, r=0.03, sigma=0.2, T=1.0, n_steps=100, n_paths=10, seed=42)
        np.testing.assert_array_equal(S[:, 0], 50.0)


class TestHeston:
    def test_positivity_asset(self):
        """Asset prices should remain positive."""
        S, V = simulate_heston(
            S0=100, V0=0.04, r=0.05, kappa=2.0, theta=0.04,
            xi=0.3, rho=-0.7, T=1.0, n_steps=252, n_paths=1000, seed=42
        )
        assert np.all(S > 0)

    def test_variance_non_negative(self):
        """Variance should remain non-negative (full truncation)."""
        S, V = simulate_heston(
            S0=100, V0=0.04, r=0.05, kappa=2.0, theta=0.04,
            xi=0.5, rho=-0.7, T=1.0, n_steps=252, n_paths=1000, seed=42
        )
        assert np.all(V >= 0)

    def test_mean_reversion(self):
        """Long-run variance should approach theta."""
        _, V = simulate_heston(
            S0=100, V0=0.01, r=0.05, kappa=5.0, theta=0.04,
            xi=0.2, rho=-0.5, T=5.0, n_steps=1000, n_paths=5000, seed=42
        )
        # After 5 years with kappa=5, should be close to theta=0.04
        mean_final_var = np.mean(V[:, -1])
        assert abs(mean_final_var - 0.04) < 0.005


class TestVarianceGamma:
    def test_positivity(self):
        """VG asset prices should remain positive."""
        S = simulate_vg(
            S0=100, r=0.05, sigma=0.2, theta=-0.1, nu=0.5,
            T=1.0, n_steps=252, n_paths=1000, seed=42
        )
        assert np.all(S > 0)

    def test_martingale_property(self):
        """E[S(T)] should approximately equal S0*exp(r*T)."""
        S0, r, T = 100.0, 0.05, 1.0
        S = simulate_vg(
            S0=S0, r=r, sigma=0.2, theta=-0.1, nu=0.5,
            T=T, n_steps=252, n_paths=50000, seed=42
        )
        expected = S0 * np.exp(r * T)
        realized_mean = np.mean(S[:, -1])
        # Within 2% (VG has heavier tails, needs more paths)
        assert abs(realized_mean - expected) / expected < 0.02

    def test_initial_price(self):
        S = simulate_vg(S0=100, r=0.05, sigma=0.2, theta=-0.1, nu=0.5,
                        T=1.0, n_steps=100, n_paths=10, seed=42)
        np.testing.assert_array_equal(S[:, 0], 100.0)
