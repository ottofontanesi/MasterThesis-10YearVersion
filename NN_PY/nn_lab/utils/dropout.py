"""Dropout implementation with inverted dropout scaling."""
import numpy as np


class Dropout:
    """Inverted dropout: scales activations by 1/p during training so no scaling needed at inference."""

    def __init__(self, rate: float = 0.5):
        """
        Args:
            rate: probability of KEEPING a neuron (not dropping). 
                  rate=1.0 means no dropout, rate=0.5 means drop 50%.
        """
        self.rate = rate
        self.mask = None

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        if not training or self.rate >= 1.0:
            return x
        self.mask = (np.random.rand(*x.shape) < self.rate).astype(float)
        return (x * self.mask) / self.rate  # inverted dropout scaling

    def backward(self, grad: np.ndarray) -> np.ndarray:
        if self.mask is None or self.rate >= 1.0:
            return grad
        return (grad * self.mask) / self.rate
