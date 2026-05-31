"""Data utilities: mini-batch sampling, train/test splitting."""
import numpy as np
from typing import Tuple, Iterator


def sample_minibatch(X: np.ndarray, y: np.ndarray, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
    """Sample a random mini-batch from the dataset."""
    indices = np.random.choice(X.shape[0], size=batch_size, replace=False)
    return X[indices], y[indices]


def batch_iterator(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool = True) -> Iterator:
    """Iterate over the dataset in mini-batches."""
    n_samples = X.shape[0]
    indices = np.arange(n_samples)
    if shuffle:
        np.random.shuffle(indices)

    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        batch_idx = indices[start:end]
        yield X[batch_idx], y[batch_idx]
