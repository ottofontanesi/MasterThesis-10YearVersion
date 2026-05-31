"""Optimizers: SGD, Momentum, NAG, Adam.

Each optimizer maintains per-parameter state and implements a step() method.
"""
import numpy as np
from abc import ABC, abstractmethod
from typing import List


class Optimizer(ABC):
    """Base class for optimizers."""

    def __init__(self, lr: float = 1e-3):
        self.lr = lr
        self._state: List[dict] = []

    def initialize(self, param_shapes: List[tuple]):
        """Initialize optimizer state for each parameter."""
        self._state = [self._init_param_state(shape) for shape in param_shapes]

    @abstractmethod
    def _init_param_state(self, shape: tuple) -> dict:
        pass

    @abstractmethod
    def step(self, param_idx: int, weights: np.ndarray, gradient: np.ndarray, t: int) -> np.ndarray:
        """Compute updated weights given current weights and gradient."""
        pass


class SGD(Optimizer):
    """Vanilla Stochastic Gradient Descent."""

    def _init_param_state(self, shape: tuple) -> dict:
        return {}

    def step(self, param_idx: int, weights: np.ndarray, gradient: np.ndarray, t: int) -> np.ndarray:
        return weights - self.lr * gradient


class Momentum(Optimizer):
    """SGD with Momentum.
    
    v_t = gamma * v_{t-1} + lr * gradient
    theta_t = theta_{t-1} - v_t
    """

    def __init__(self, lr: float = 1e-3, gamma: float = 0.9):
        super().__init__(lr)
        self.gamma = gamma

    def _init_param_state(self, shape: tuple) -> dict:
        return {'v': np.zeros(shape)}

    def step(self, param_idx: int, weights: np.ndarray, gradient: np.ndarray, t: int) -> np.ndarray:
        state = self._state[param_idx]
        state['v'] = self.gamma * state['v'] + self.lr * gradient
        return weights - state['v']


class NAG(Optimizer):
    """Nesterov Accelerated Gradient (Sutskever et al. reformulation).
    
    v_t = gamma * v_{t-1} + lr * gradient(theta_{t-1})
    theta_t = theta_{t-1} - (1 + gamma) * v_t + gamma * v_{t-1}
    
    This is equivalent to evaluating the gradient at the look-ahead point
    but uses the standard gradient computation (no look-ahead needed in code).
    """

    def __init__(self, lr: float = 1e-3, gamma: float = 0.9):
        super().__init__(lr)
        self.gamma = gamma

    def _init_param_state(self, shape: tuple) -> dict:
        return {'v': np.zeros(shape)}

    def step(self, param_idx: int, weights: np.ndarray, gradient: np.ndarray, t: int) -> np.ndarray:
        state = self._state[param_idx]
        v_old = state['v'].copy()
        state['v'] = self.gamma * state['v'] + self.lr * gradient
        return weights - (1 + self.gamma) * state['v'] + self.gamma * v_old


class Adam(Optimizer):
    """Adam optimizer (Kingma & Ba, 2014).
    
    m_t = beta1 * m_{t-1} + (1 - beta1) * gradient
    v_t = beta2 * v_{t-1} + (1 - beta2) * gradient^2
    m_hat = m_t / (1 - beta1^t)
    v_hat = v_t / (1 - beta2^t)
    theta_t = theta_{t-1} - lr * m_hat / (sqrt(v_hat) + epsilon)
    """

    def __init__(self, lr: float = 1e-3, beta1: float = 0.9, beta2: float = 0.999, epsilon: float = 1e-8):
        super().__init__(lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon

    def _init_param_state(self, shape: tuple) -> dict:
        return {
            'm': np.zeros(shape),
            'v': np.zeros(shape),
        }

    def step(self, param_idx: int, weights: np.ndarray, gradient: np.ndarray, t: int) -> np.ndarray:
        state = self._state[param_idx]

        state['m'] = self.beta1 * state['m'] + (1 - self.beta1) * gradient
        state['v'] = self.beta2 * state['v'] + (1 - self.beta2) * (gradient ** 2)

        m_hat = state['m'] / (1 - self.beta1 ** t)
        v_hat = state['v'] / (1 - self.beta2 ** t)

        return weights - self.lr * m_hat / (np.sqrt(v_hat) + self.epsilon)


def get_optimizer(name: str, **kwargs) -> Optimizer:
    """Factory function to get optimizer by name."""
    registry = {
        'sgd': SGD,
        'momentum': Momentum,
        'nag': NAG,
        'adam': Adam,
    }
    name_lower = name.lower()
    if name_lower not in registry:
        raise ValueError(f"Unknown optimizer: {name}. Available: {list(registry.keys())}")
    return registry[name_lower](**kwargs)
