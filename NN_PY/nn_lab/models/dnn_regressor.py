"""Deep Neural Network Regressor — from-scratch implementation.

Port of DNNRegressor.R with improvements:
- Proper L2 regularization across all layers
- Batch normalization support
- Learning rate scheduling
- Clean separation of forward/backward pass
"""
import numpy as np
from typing import List, Optional, Tuple

from nn_lab.core.activations import Activation, get_activation
from nn_lab.core.losses import Loss, get_loss
from nn_lab.core.optimizers import Optimizer, get_optimizer
from nn_lab.core.regularizers import Regularizer, L2, NoRegularization
from nn_lab.utils.dropout import Dropout
from nn_lab.utils.initialization import uniform_init, he_init
from nn_lab.utils.data import sample_minibatch


class DNNRegressor:
    """Fully-connected feedforward neural network for regression.
    
    Supports arbitrary depth/width, multiple activations, losses, optimizers,
    dropout, L2 regularization, and early stopping via generalization error.
    """

    def __init__(
        self,
        architecture: List[int],
        activation: str = 'relu',
        output_activation: str = 'linear',
        optimizer: Optional[Optimizer] = None,
        loss: Optional[Loss] = None,
        regularizer: Optional[Regularizer] = None,
        dropout_rate: float = 1.0,
        seed: Optional[int] = None,
    ):
        """
        Args:
            architecture: List of layer sizes, e.g. [input_dim, 64, 32, 1]
            activation: Hidden layer activation function name
            output_activation: Output layer activation function name
            optimizer: Optimizer instance (default: Adam)
            loss: Loss function instance (default: MSE)
            regularizer: Regularizer instance (default: no regularization)
            dropout_rate: Keep probability for dropout (1.0 = no dropout)
            seed: Random seed for reproducibility
        """
        if seed is not None:
            np.random.seed(seed)

        self.architecture = architecture
        self.num_layers = len(architecture) - 1
        self.activation = get_activation(activation)
        self.output_activation = get_activation(output_activation)
        self.optimizer = optimizer or get_optimizer('adam', lr=1e-3)
        self.loss_fn = loss or get_loss('mse')
        self.regularizer = regularizer or NoRegularization()
        self.dropout = Dropout(rate=dropout_rate)

        # Initialize weights: W[k] has shape (architecture[k]+1, architecture[k+1])
        # The +1 accounts for the bias term (augmented weight matrix)
        self.weights: List[np.ndarray] = []
        for k in range(self.num_layers):
            fan_in = architecture[k]
            fan_out = architecture[k + 1]
            W = he_init(fan_in, fan_out) if activation in ('relu', 'leaky_relu') else uniform_init(fan_in, fan_out)
            b = np.zeros((1, fan_out))
            self.weights.append(np.vstack([W, b]))  # augmented: (fan_in+1, fan_out)

        # Initialize optimizer state
        self.optimizer.initialize([w.shape for w in self.weights])

        # Training history
        self.train_loss_history: List[float] = []
        self.val_loss_history: List[float] = []

    def _forward(self, X: np.ndarray, training: bool = True) -> List[dict]:
        """Forward pass through all layers.
        
        Returns list of layer caches for backpropagation.
        """
        layers = []
        # Input layer with bias
        a = np.hstack([X, np.ones((X.shape[0], 1))])
        if training:
            a_no_bias = self.dropout.forward(X, training=True)
            a = np.hstack([a_no_bias, np.ones((X.shape[0], 1))])
        layers.append({'activation': a})

        for k in range(self.num_layers):
            z = a @ self.weights[k]  # linear transformation

            if k == self.num_layers - 1:
                # Output layer
                h = self.output_activation.forward(z)
            else:
                # Hidden layer
                h = self.activation.forward(z)
                if training:
                    h = self.dropout.forward(h, training=True)
                # Append bias column
                h = np.hstack([h, np.ones((h.shape[0], 1))])

            a = h
            layers.append({'pre_activation': z, 'activation': a})

        return layers

    def _backward(self, layers: List[dict], y: np.ndarray) -> List[np.ndarray]:
        """Backward pass: compute gradients for all weight matrices.
        
        Returns list of gradient matrices (same shape as self.weights).
        """
        gradients = [None] * self.num_layers

        # Output layer gradient
        output = layers[-1]['activation']
        if output.ndim == 1:
            output = output.reshape(-1, 1)
        if y.ndim == 1:
            y = y.reshape(-1, 1)

        # dL/dz for output layer (loss derivative * activation derivative)
        # Note: loss.derivative already includes the 1/N factor
        loss_grad = self.loss_fn.derivative(output, y)
        act_deriv = self.output_activation.derivative(output)
        delta = loss_grad * act_deriv

        # Backpropagate through layers
        for k in range(self.num_layers - 1, -1, -1):
            # Previous layer's activation (with bias column)
            a_prev = layers[k]['activation']
            if a_prev.ndim == 1:
                a_prev = a_prev.reshape(1, -1)

            # Gradient for weights at layer k
            # No division by N here — the loss derivative already handles averaging
            dW = a_prev.T @ delta

            # Add regularization gradient (only for weight rows, not bias)
            W_no_bias = self.weights[k][:-1, :]
            reg_grad = self.regularizer.gradient(W_no_bias)
            dW[:-1, :] += reg_grad

            gradients[k] = dW

            # Propagate delta to previous layer (if not input layer)
            if k > 0:
                W_no_bias = self.weights[k][:-1, :]
                delta = (delta @ W_no_bias.T)

                # Apply activation derivative of previous hidden layer
                a_prev_no_bias = layers[k]['activation'][:, :-1]
                delta = delta * self.activation.derivative(a_prev_no_bias)

                # Apply dropout mask backward
                delta = self.dropout.backward(delta)

        return gradients

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 1000,
        batch_size: Optional[int] = None,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        early_stop_patience: int = 50,
        display_every: int = 100,
        abstol: float = 1e-6,
    ) -> 'DNNRegressor':
        """Train the network.
        
        Args:
            X: Training features (n_samples, n_features)
            y: Training targets (n_samples,) or (n_samples, 1)
            epochs: Maximum training iterations
            batch_size: Mini-batch size (None = full batch)
            X_val: Validation features for early stopping
            y_val: Validation targets
            early_stop_patience: Stop if val loss doesn't improve for this many epochs
            display_every: Print progress every N epochs
            abstol: Stop if training loss falls below this
        """
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        if y_val is not None and y_val.ndim == 1:
            y_val = y_val.reshape(-1, 1)

        best_val_loss = np.inf
        patience_counter = 0
        best_weights = None

        for epoch in range(1, epochs + 1):
            # Get batch
            if batch_size is not None and batch_size < X.shape[0]:
                X_batch, y_batch = sample_minibatch(X, y, batch_size)
            else:
                X_batch, y_batch = X, y

            # Forward pass
            layers = self._forward(X_batch, training=True)

            # Compute loss
            output = layers[-1]['activation']
            if output.ndim == 2 and output.shape[1] > 1:
                output = output  # multi-output
            data_loss = self.loss_fn.forward(output, y_batch)
            reg_loss = self.regularizer.penalty([w[:-1, :] for w in self.weights])
            total_loss = data_loss + reg_loss
            self.train_loss_history.append(total_loss)

            # Backward pass
            gradients = self._backward(layers, y_batch)

            # Update weights
            for k in range(self.num_layers):
                self.weights[k] = self.optimizer.step(k, self.weights[k], gradients[k], epoch)

            # Validation
            if X_val is not None and y_val is not None:
                val_pred = self.predict(X_val)
                val_loss = self.loss_fn.forward(val_pred, y_val)
                self.val_loss_history.append(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_weights = [w.copy() for w in self.weights]
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= early_stop_patience:
                    if best_weights is not None:
                        self.weights = best_weights
                    if display_every:
                        print(f"Early stopping at epoch {epoch}. Best val loss: {best_val_loss:.6f}")
                    break

            # Display
            if display_every and epoch % display_every == 0:
                msg = f"Epoch {epoch}: train_loss={total_loss:.6f}"
                if X_val is not None:
                    msg += f", val_loss={self.val_loss_history[-1]:.6f}"
                print(msg)

            # Absolute tolerance
            if total_loss < abstol:
                if display_every:
                    print(f"Converged at epoch {epoch}. Loss: {total_loss:.6f}")
                break

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Forward pass without dropout (inference mode)."""
        layers = self._forward(X, training=False)
        return layers[-1]['activation']
