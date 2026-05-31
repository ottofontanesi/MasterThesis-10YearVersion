"""Geometric Brownian Motion simulation.

dS = r*S*dt + sigma*S*dW

Exact solution: S(t) = S(0) * exp((r - 0.5*sigma^2)*t + sigma*W(t))
"""
import numpy as np


def simulate_gbm(S0: float, r: float, sigma: float, T: float,
                 n_steps: int, n_paths: int, seed: int = None) -> np.ndarray:
    """Simulate GBM asset price paths.
    
    Args:
        S0: Initial price
        r: Risk-free rate
        sigma: Volatility
        T: Time to maturity
        n_steps: Number of time steps
        n_paths: Number of simulation paths
        seed: Random seed
        
    Returns:
        Array of shape (n_paths, n_steps+1) with price paths
    """
    if seed is not None:
        np.random.seed(seed)

    dt = T / n_steps
    S = np.zeros((n_paths, n_steps + 1))
    S[:, 0] = S0

    for i in range(1, n_steps + 1):
        eps = np.random.randn(n_paths)
        S[:, i] = S[:, i-1] * np.exp((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * eps)

    return S
