"""Weight initialization strategies."""
import numpy as np


def uniform_init(fan_in: int, fan_out: int) -> np.ndarray:
    """Uniform initialization: U(-1/sqrt(fan_in), 1/sqrt(fan_in))."""
    bound = 1.0 / np.sqrt(fan_in)
    return np.random.uniform(-bound, bound, size=(fan_in, fan_out))


def xavier_init(fan_in: int, fan_out: int) -> np.ndarray:
    """Xavier/Glorot initialization: U(-sqrt(6/(fan_in+fan_out)), sqrt(6/(fan_in+fan_out)))."""
    bound = np.sqrt(6.0 / (fan_in + fan_out))
    return np.random.uniform(-bound, bound, size=(fan_in, fan_out))


def he_init(fan_in: int, fan_out: int) -> np.ndarray:
    """He initialization: N(0, sqrt(2/fan_in)). Best for ReLU."""
    std = np.sqrt(2.0 / fan_in)
    return np.random.randn(fan_in, fan_out) * std


def zeros_init(fan_in: int, fan_out: int) -> np.ndarray:
    """Zero initialization (typically for biases)."""
    return np.zeros((1, fan_out))


def get_initializer(name: str):
    """Factory function for weight initializers."""
    registry = {
        'uniform': uniform_init,
        'xavier': xavier_init,
        'he': he_init,
        'zeros': zeros_init,
    }
    if name not in registry:
        raise ValueError(f"Unknown initializer: {name}. Available: {list(registry.keys())}")
    return registry[name]
