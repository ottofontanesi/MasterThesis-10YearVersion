"""Activation functions and their derivatives.

Each activation is a class with forward() and derivative() methods,
enabling clean composition in the forward/backward pass.
"""
import numpy as np
from abc import ABC, abstractmethod


class Activation(ABC):
    """Base class for activation functions."""

    @abstractmethod
    def forward(self, x: np.ndarray) -> np.ndarray:
        pass

    @abstractmethod
    def derivative(self, output: np.ndarray) -> np.ndarray:
        """Derivative computed from the activation output (not the input)."""
        pass


class Sigmoid(Activation):
    def forward(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

    def derivative(self, output: np.ndarray) -> np.ndarray:
        return output * (1.0 - output)


class Tanh(Activation):
    def forward(self, x: np.ndarray) -> np.ndarray:
        return np.tanh(x)

    def derivative(self, output: np.ndarray) -> np.ndarray:
        return 1.0 - output ** 2


class ReLU(Activation):
    def forward(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(x, 0)

    def derivative(self, output: np.ndarray) -> np.ndarray:
        return (output > 0).astype(float)


class LeakyReLU(Activation):
    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha

    def forward(self, x: np.ndarray) -> np.ndarray:
        return np.where(x >= 0, x, self.alpha * x)

    def derivative(self, output: np.ndarray) -> np.ndarray:
        return np.where(output >= 0, 1.0, self.alpha)


class Linear(Activation):
    def forward(self, x: np.ndarray) -> np.ndarray:
        return x

    def derivative(self, output: np.ndarray) -> np.ndarray:
        return np.ones_like(output)


def get_activation(name: str) -> Activation:
    """Factory function to get activation by name."""
    registry = {
        'sigmoid': Sigmoid,
        'logistic': Sigmoid,
        'tanh': Tanh,
        'relu': ReLU,
        'leaky_relu': LeakyReLU,
        'linear': Linear,
    }
    name_lower = name.lower().replace(' ', '_')
    if name_lower not in registry:
        raise ValueError(f"Unknown activation: {name}. Available: {list(registry.keys())}")
    return registry[name_lower]()
