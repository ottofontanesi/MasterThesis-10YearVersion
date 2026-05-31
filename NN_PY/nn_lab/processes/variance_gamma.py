"""Variance Gamma Process.

The VG process is a Brownian motion with drift, time-changed by a Gamma process:
X(t) = theta*G(t) + sigma*W(G(t))

where G(t) is a Gamma process with shape dt/nu and scale nu.

For asset pricing: S(t) = S(0) * exp((r + w)*t + X(t))
where w = (1/nu)*log(1 - theta*nu - sigma^2*nu/2) is the convexity correction.
"""
import numpy as np


def simulate_vg(
    S0: float, r: float, sigma: float, theta: float, nu: float,
    T: float, n_steps: int, n_paths: int, seed: int = None
) -> np.ndarray:
    """Simulate Variance Gamma asset price paths.
    
    Args:
        S0: Initial price
        r: Risk-free rate
        sigma: Volatility of the Brownian component
        theta: Drift of the Brownian component (controls skewness)
        nu: Variance rate of the Gamma subordinator (controls kurtosis)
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

    # Convexity correction (martingale condition)
    w = (1.0 / nu) * np.log(1 - theta * nu - 0.5 * sigma**2 * nu)

    for i in range(1, n_steps + 1):
        # Gamma subordinator increment: G ~ Gamma(shape=dt/nu, scale=nu)
        g = np.random.gamma(shape=dt / nu, scale=nu, size=n_paths)

        # VG increment: X = theta*G + sigma*sqrt(G)*Z
        z = np.random.randn(n_paths)
        vg_increment = theta * g + sigma * np.sqrt(g) * z

        # Asset price
        S[:, i] = S[:, i-1] * np.exp((r + w) * dt + vg_increment)

    return S


def simulate_vg_time_changed_bm(
    theta: float, sigma: float, nu: float,
    T: float, n_steps: int, n_paths: int, seed: int = None
) -> np.ndarray:
    """Simulate the pure VG process (without asset price dynamics).
    
    Returns the VG process X(t) = theta*G(t) + sigma*W(G(t)).
    
    Returns:
        Array of shape (n_paths, n_steps+1) with VG process paths
    """
    if seed is not None:
        np.random.seed(seed)

    dt = T / n_steps
    X = np.zeros((n_paths, n_steps + 1))

    for i in range(1, n_steps + 1):
        g = np.random.gamma(shape=dt / nu, scale=nu, size=n_paths)
        z = np.random.randn(n_paths)
        X[:, i] = X[:, i-1] + theta * g + sigma * np.sqrt(g) * z

    return X
