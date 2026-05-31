"""Loss functions and their derivatives.

Each loss is a class with forward() and derivative() methods.
Supports: MSE, CrossEntropy, ExponentialCost, Hellinger, KL-Divergence, Itakura-Saito.
"""
import numpy as np
from abc import ABC, abstractmethod


class Loss(ABC):
    """Base class for loss functions."""

    @abstractmethod
    def forward(self, y_hat: np.ndarray, y: np.ndarray) -> float:
        pass

    @abstractmethod
    def derivative(self, y_hat: np.ndarray, y: np.ndarray) -> np.ndarray:
        pass


class MSE(Loss):
    """Mean Squared Error: 1/N * sum((y - y_hat)^2)"""

    def forward(self, y_hat: np.ndarray, y: np.ndarray) -> float:
        return np.mean((y - y_hat) ** 2)

    def derivative(self, y_hat: np.ndarray, y: np.ndarray) -> np.ndarray:
        n = len(y)
        return -2.0 / n * (y - y_hat)


class CrossEntropy(Loss):
    """Binary Cross-Entropy: -1/N * sum(y*log(y_hat) + (1-y)*log(1-y_hat))"""

    def forward(self, y_hat: np.ndarray, y: np.ndarray) -> float:
        eps = 1e-14
        y_hat = np.clip(y_hat, eps, 1 - eps)
        n = len(y)
        return -1.0 / n * np.sum(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))

    def derivative(self, y_hat: np.ndarray, y: np.ndarray) -> np.ndarray:
        eps = 1e-14
        y_hat = np.clip(y_hat, eps, 1 - eps)
        n = len(y)
        return -1.0 / n * (y / y_hat - (1 - y) / (1 - y_hat))


class ExponentialCost(Loss):
    """Exponential Cost: tau * exp(1/tau * sum((y - y_hat)^2))"""

    def __init__(self, tau: float = 1.0):
        self.tau = tau

    def forward(self, y_hat: np.ndarray, y: np.ndarray) -> float:
        return self.tau * np.exp(1.0 / self.tau * np.sum((y - y_hat) ** 2))

    def derivative(self, y_hat: np.ndarray, y: np.ndarray) -> np.ndarray:
        cost = self.forward(y_hat, y)
        return 2.0 / self.tau * (y_hat - y) * cost


class HellingerDistance(Loss):
    """Hellinger Distance: 1/(N*sqrt(2)) * sum((sqrt(y) - sqrt(y_hat))^2)"""

    def forward(self, y_hat: np.ndarray, y: np.ndarray) -> float:
        eps = 1e-14
        n = len(y)
        return 1.0 / (n * np.sqrt(2)) * np.sum((np.sqrt(np.maximum(y, eps)) - np.sqrt(np.maximum(y_hat, eps))) ** 2)

    def derivative(self, y_hat: np.ndarray, y: np.ndarray) -> np.ndarray:
        eps = 1e-14
        n = len(y)
        y_hat_safe = np.maximum(y_hat, eps)
        y_safe = np.maximum(y, eps)
        return 1.0 / n * (np.sqrt(y_hat_safe) - np.sqrt(y_safe)) / (np.sqrt(2) * np.sqrt(y_hat_safe))


class KLDivergence(Loss):
    """Kullback-Leibler Divergence (generalized form).
    
    Standard: 1/N * sum(y * log(y/y_hat))
    Generalized: 1/N * (sum(y * log(y/y_hat)) - sum(y) + sum(y_hat))
    """

    def __init__(self, generalized: bool = True):
        self.generalized = generalized

    def forward(self, y_hat: np.ndarray, y: np.ndarray) -> float:
        eps = 1e-14
        n = len(y)
        kl = np.sum(y * np.log(y / (y_hat + eps) + eps))
        if self.generalized:
            kl = kl - np.sum(y) + np.sum(y_hat)
        return kl / n

    def derivative(self, y_hat: np.ndarray, y: np.ndarray) -> np.ndarray:
        eps = 1e-14
        n = len(y)
        y_hat_safe = np.maximum(y_hat, eps)
        if self.generalized:
            return 1.0 / n * (-y + y_hat_safe) / y_hat_safe
        else:
            return 1.0 / n * (-y / y_hat_safe)


class ItakuraSaito(Loss):
    """Itakura-Saito Distance: 1/N * sum(y/y_hat - log(y/y_hat) - 1)"""

    def forward(self, y_hat: np.ndarray, y: np.ndarray) -> float:
        eps = 1e-14
        n = len(y)
        ratio = y / (y_hat + eps)
        return 1.0 / n * np.sum(ratio - np.log(ratio + eps) - 1)

    def derivative(self, y_hat: np.ndarray, y: np.ndarray) -> np.ndarray:
        eps = 1e-14
        n = len(y)
        y_hat_safe = np.maximum(y_hat, eps)
        return 1.0 / n * (y_hat_safe + y) / (y_hat_safe ** 2)


def get_loss(name: str, **kwargs) -> Loss:
    """Factory function to get loss by name."""
    registry = {
        'mse': MSE,
        'cross_entropy': CrossEntropy,
        'exponential_cost': ExponentialCost,
        'hellinger': HellingerDistance,
        'kl_divergence': KLDivergence,
        'itakura_saito': ItakuraSaito,
    }
    name_lower = name.lower().replace(' ', '_')
    if name_lower not in registry:
        raise ValueError(f"Unknown loss: {name}. Available: {list(registry.keys())}")
    return registry[name_lower](**kwargs)
