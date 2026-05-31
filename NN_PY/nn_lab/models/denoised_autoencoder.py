"""Denoised Autoencoder — from-scratch implementation.

Port of DenoisedAutoencoder.R + initWeightsAE.R.
Supports greedy layer-wise pre-training for deep networks.
"""
import numpy as np
from typing import List, Optional, Tuple

from nn_lab.core.activations import get_activation
from nn_lab.core.losses import get_loss, Loss
from nn_lab.core.optimizers import Optimizer, get_optimizer
from nn_lab.core.regularizers import Regularizer, L2, NoRegularization
from nn_lab.utils.initialization import uniform_init
from nn_lab.utils.data import sample_minibatch


class DenoisedAutoencoder:
    """Single-layer denoised autoencoder with tied weights.
    
    Architecture: input → hidden → reconstruction
    Noise is added to the input; the network learns to reconstruct the clean input.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        activation: str = 'sigmoid',
        output_activation: str = 'sigmoid',
        noise_type: str = 'gaussian',
        noise_level: float = 0.1,
        optimizer: Optional[Optimizer] = None,
        loss: Optional[Loss] = None,
        regularizer: Optional[Regularizer] = None,
        seed: Optional[int] = None,
    ):
        if seed is not None:
            np.random.seed(seed)

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.activation = get_activation(activation)
        self.output_activation = get_activation(output_activation)
        self.noise_type = noise_type
        self.noise_level = noise_level
        self.optimizer = optimizer or get_optimizer('adam', lr=1e-3)
        self.loss_fn = loss or get_loss('mse')
        self.regularizer = regularizer or NoRegularization()

        # Weights: encoder W1 (input_dim, hidden_dim), decoder W2 = W1.T (tied)
        self.W1 = uniform_init(input_dim, hidden_dim)
        self.b1 = np.zeros((1, hidden_dim))
        self.W2 = self.W1.T.copy()  # tied weights (initialized as transpose)
        self.b2 = np.zeros((1, input_dim))

        # Optimizer state for augmented weight matrices
        self.optimizer.initialize([
            (input_dim + 1, hidden_dim),
            (hidden_dim + 1, input_dim),
        ])

        self.loss_history: List[float] = []

    def _add_noise(self, X: np.ndarray) -> np.ndarray:
        """Add corruption noise to input."""
        if self.noise_type == 'gaussian':
            noise = np.random.randn(*X.shape) * self.noise_level
        elif self.noise_type == 'uniform':
            noise = np.random.uniform(-self.noise_level, self.noise_level, size=X.shape)
        else:
            noise = np.zeros_like(X)
        return X + noise

    def _forward(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Forward pass: input → hidden → reconstruction."""
        z1 = X @ self.W1 + self.b1
        h = self.activation.forward(z1)
        z2 = h @ self.W2 + self.b2
        reconstruction = self.output_activation.forward(z2)
        return z1, h, reconstruction

    def _backward(self, X_noisy: np.ndarray, X_clean: np.ndarray, z1: np.ndarray,
                  h: np.ndarray, reconstruction: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Backward pass: compute gradients for W1, b1, W2, b2."""
        n = X_noisy.shape[0]

        # Output layer gradient
        loss_grad = self.loss_fn.derivative(reconstruction, X_clean)
        output_deriv = self.output_activation.derivative(reconstruction)
        delta2 = loss_grad * output_deriv

        # Gradients for decoder
        dW2 = h.T @ delta2 / n
        db2 = np.mean(delta2, axis=0, keepdims=True)

        # Hidden layer gradient
        delta1 = (delta2 @ self.W2.T) * self.activation.derivative(h)

        # Gradients for encoder
        dW1 = X_noisy.T @ delta1 / n
        db1 = np.mean(delta1, axis=0, keepdims=True)

        # Add regularization
        dW1 += self.regularizer.gradient(self.W1)
        dW2 += self.regularizer.gradient(self.W2)

        return (np.vstack([dW1, db1]), np.vstack([dW2, db2]))

    def fit(self, X: np.ndarray, epochs: int = 500, batch_size: Optional[int] = None,
            abstol: float = 1e-4, display_every: int = 100) -> 'DenoisedAutoencoder':
        """Train the autoencoder."""
        for epoch in range(1, epochs + 1):
            # Get batch
            if batch_size is not None and batch_size < X.shape[0]:
                X_batch, _ = sample_minibatch(X, X, batch_size)
            else:
                X_batch = X

            # Add noise
            X_noisy = self._add_noise(X_batch)

            # Forward
            z1, h, reconstruction = self._forward(X_noisy)

            # Loss
            data_loss = self.loss_fn.forward(reconstruction, X_batch)
            reg_loss = self.regularizer.penalty([self.W1, self.W2])
            total_loss = data_loss + reg_loss
            self.loss_history.append(total_loss)

            # Backward
            grad1, grad2 = self._backward(X_noisy, X_batch, z1, h, reconstruction)

            # Update weights
            aug1 = np.vstack([self.W1, self.b1])
            aug2 = np.vstack([self.W2, self.b2])

            aug1_new = self.optimizer.step(0, aug1, grad1, epoch)
            aug2_new = self.optimizer.step(1, aug2, grad2, epoch)

            self.W1 = aug1_new[:-1, :]
            self.b1 = aug1_new[-1:, :]
            self.W2 = aug2_new[:-1, :]
            self.b2 = aug2_new[-1:, :]

            if display_every and epoch % display_every == 0:
                print(f"  AE Epoch {epoch}: loss={total_loss:.6f}")

            if total_loss < abstol:
                if display_every:
                    print(f"  AE converged at epoch {epoch}. Loss: {total_loss:.6f}")
                break

        return self

    def encode(self, X: np.ndarray) -> np.ndarray:
        """Get hidden representation."""
        z = X @ self.W1 + self.b1
        return self.activation.forward(z)

    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        """Full forward pass (encode + decode)."""
        _, _, reconstruction = self._forward(X)
        return reconstruction


def pretrain_with_autoencoders(
    X: np.ndarray,
    architecture: List[int],
    activation: str = 'sigmoid',
    output_activation: str = 'sigmoid',
    noise_type: str = 'gaussian',
    noise_level: float = 0.1,
    epochs: int = 500,
    batch_size: Optional[int] = None,
    lr: float = 1e-3,
) -> List[dict]:
    """Greedy layer-wise pre-training using stacked denoised autoencoders.
    
    Returns list of {W, b} dicts for initializing a deep network.
    """
    pretrained_params = []
    input_data = X.copy()

    for i in range(len(architecture) - 1):
        input_dim = architecture[i]
        hidden_dim = architecture[i + 1]

        print(f"Pre-training layer {i+1}: {input_dim} → {hidden_dim}")

        ae = DenoisedAutoencoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            activation=activation,
            output_activation=output_activation if i == len(architecture) - 2 else activation,
            noise_type=noise_type,
            noise_level=noise_level,
            optimizer=get_optimizer('adam', lr=lr),
        )
        ae.fit(input_data, epochs=epochs, batch_size=batch_size, display_every=epochs // 5)

        pretrained_params.append({'W': ae.W1.copy(), 'b': ae.b1.copy()})

        # Transform input for next layer
        input_data = ae.encode(input_data)

    return pretrained_params
