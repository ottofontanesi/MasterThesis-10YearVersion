"""Regularizers: L1, L2, ElasticNet.

Each regularizer computes a penalty term and its gradient contribution.
"""
import numpy as np
from abc import ABC, abstractmethod
from typing import List


class Regularizer(ABC):
    """Base class for regularizers."""

    def __init__(self, reg: float = 1e-4):
        self.reg = reg

    @abstractmethod
    def penalty(self, weights_list: List[np.ndarray]) -> float:
        """Compute regularization penalty across all weight matrices."""
        pass

    @abstractmethod
    def gradient(self, weights: np.ndarray) -> np.ndarray:
        """Compute gradient of regularization term for a single weight matrix."""
        pass


class L2(Regularizer):
    """L2 regularization: 0.5 * reg * sum(W^2) across all layers."""

    def penalty(self, weights_list: List[np.ndarray]) -> float:
        total = 0.0
        for w in weights_list:
            total += np.sum(w ** 2)
        return 0.5 * self.reg * total

    def gradient(self, weights: np.ndarray) -> np.ndarray:
        return self.reg * weights


class L1(Regularizer):
    """L1 regularization: reg * sum(|W|) across all layers."""

    def penalty(self, weights_list: List[np.ndarray]) -> float:
        total = 0.0
        for w in weights_list:
            total += np.sum(np.abs(w))
        return self.reg * total

    def gradient(self, weights: np.ndarray) -> np.ndarray:
        return self.reg * np.sign(weights)


class ElasticNet(Regularizer):
    """Elastic Net: alpha * L1 + (1-alpha) * L2."""

    def __init__(self, reg: float = 1e-4, alpha: float = 0.5):
        super().__init__(reg)
        self.alpha = alpha
        self._l1 = L1(reg * alpha)
        self._l2 = L2(reg * (1 - alpha))

    def penalty(self, weights_list: List[np.ndarray]) -> float:
        return self._l1.penalty(weights_list) + self._l2.penalty(weights_list)

    def gradient(self, weights: np.ndarray) -> np.ndarray:
        return self._l1.gradient(weights) + self._l2.gradient(weights)


class NoRegularization(Regularizer):
    """No regularization (identity)."""

    def __init__(self):
        super().__init__(0.0)

    def penalty(self, weights_list: List[np.ndarray]) -> float:
        return 0.0

    def gradient(self, weights: np.ndarray) -> np.ndarray:
        return np.zeros_like(weights)
