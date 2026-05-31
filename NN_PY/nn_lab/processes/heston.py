"""Heston Stochastic Volatility Model.

dS = r*S*dt + sqrt(V)*S*dW_S
dV = kappa*(theta - V)*dt + xi*sqrt(V)*dW_V
corr(dW_S, dW_V) = rho

Uses full truncation scheme for the CIR variance process.
"""
import numpy as np
from typing import Tuple


def simulate_heston(
    S0: float, V0: float, r: float,
    kappa: float, theta: float, xi: float, rho: float,
    T: float, n_steps: int, n_paths: int, seed: int = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate Heston model paths.
    
    Args:
        S0: Initial asset price
        V0: Initial variance
        r: Risk-free rate
        kappa: Mean reversion speed
        theta: Long-run variance
        xi: Vol of vol
        rho: Correlation between asset and variance Brownian motions
        T: Time to maturity
        n_steps: Number of time steps
        n_paths: Number of simulation paths
        seed: Random seed
        
    Returns:
        Tuple of (S, V) arrays, each of shape (n_paths, n_steps+1)
    """
    if seed is not None:
        np.random.seed(seed)

    dt = T / n_steps
    S = np.zeros((n_paths, n_steps + 1))
    V = np.zeros((n_paths, n_steps + 1))
    S[:, 0] = S0
    V[:, 0] = V0

    for i in range(1, n_steps + 1):
        # Correlated Brownian increments
        Z1 = np.random.randn(n_paths)
        Z2 = np.random.randn(n_paths)
        W_V = Z1 * np.sqrt(dt)
        W_S = (rho * Z1 + np.sqrt(1 - rho**2) * Z2) * np.sqrt(dt)

        # Variance process (CIR with full truncation)
        V_pos = np.maximum(V[:, i-1], 0)
        V[:, i] = V[:, i-1] + kappa * (theta - V_pos) * dt + xi * np.sqrt(V_pos) * W_V
        V[:, i] = np.maximum(V[:, i], 0)  # full truncation

        # Asset price process
        S[:, i] = S[:, i-1] * np.exp(
            (r - 0.5 * V_pos) * dt + np.sqrt(V_pos) * W_S
        )

    return S, V
