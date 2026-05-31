"""Tests for backpropagation correctness.

The gold standard: compare analytical gradients against numerical gradients.
If they match, the backprop implementation is correct.
"""
import numpy as np
import pytest
from nn_lab.models.dnn_regressor import DNNRegressor
from nn_lab.core.optimizers import SGD
from nn_lab.core.losses import MSE
from nn_lab.core.regularizers import NoRegularization


def numerical_gradient(model, X, y, param_idx, eps=1e-5):
    """Compute numerical gradient for a specific weight matrix via finite differences."""
    grad = np.zeros_like(model.weights[param_idx])

    for i in range(grad.shape[0]):
        for j in range(grad.shape[1]):
            # f(w + eps)
            model.weights[param_idx][i, j] += eps
            layers_plus = model._forward(X, training=False)
            output_plus = layers_plus[-1]['activation']
            loss_plus = model.loss_fn.forward(output_plus, y.reshape(-1, 1))

            # f(w - eps)
            model.weights[param_idx][i, j] -= 2 * eps
            layers_minus = model._forward(X, training=False)
            output_minus = layers_minus[-1]['activation']
            loss_minus = model.loss_fn.forward(output_minus, y.reshape(-1, 1))

            # Restore
            model.weights[param_idx][i, j] += eps

            grad[i, j] = (loss_plus - loss_minus) / (2 * eps)

    return grad


class TestBackpropGradients:
    """Verify analytical gradients match numerical gradients."""

    def test_single_layer_linear(self):
        """Single layer, linear activation, MSE loss."""
        np.random.seed(42)
        model = DNNRegressor(
            architecture=[3, 1],
            activation='linear',
            output_activation='linear',
            optimizer=SGD(lr=0.01),
            loss=MSE(),
            regularizer=NoRegularization(),
            dropout_rate=1.0,
            seed=42,
        )

        X = np.random.randn(5, 3)
        y = np.random.randn(5)

        # Analytical gradient
        layers = model._forward(X, training=False)
        analytical_grads = model._backward(layers, y.reshape(-1, 1))

        # Numerical gradient
        numerical_grad = numerical_gradient(model, X, y, param_idx=0)

        np.testing.assert_allclose(analytical_grads[0], numerical_grad, atol=1e-4)

    def test_two_layer_sigmoid(self):
        """Two layers with sigmoid activation."""
        np.random.seed(42)
        model = DNNRegressor(
            architecture=[3, 4, 1],
            activation='sigmoid',
            output_activation='linear',
            optimizer=SGD(lr=0.01),
            loss=MSE(),
            regularizer=NoRegularization(),
            dropout_rate=1.0,
            seed=42,
        )

        X = np.random.randn(5, 3)
        y = np.random.randn(5)

        layers = model._forward(X, training=False)
        analytical_grads = model._backward(layers, y.reshape(-1, 1))

        for k in range(model.num_layers):
            numerical_grad = numerical_gradient(model, X, y, param_idx=k)
            np.testing.assert_allclose(
                analytical_grads[k], numerical_grad, atol=1e-4,
                err_msg=f"Gradient mismatch at layer {k}"
            )

    def test_three_layer_relu(self):
        """Three layers with ReLU activation."""
        np.random.seed(42)
        model = DNNRegressor(
            architecture=[4, 8, 4, 1],
            activation='relu',
            output_activation='linear',
            optimizer=SGD(lr=0.01),
            loss=MSE(),
            regularizer=NoRegularization(),
            dropout_rate=1.0,
            seed=42,
        )

        X = np.random.randn(10, 4) * 0.5  # small inputs to avoid dead ReLUs
        y = np.random.randn(10)

        layers = model._forward(X, training=False)
        analytical_grads = model._backward(layers, y.reshape(-1, 1))

        for k in range(model.num_layers):
            numerical_grad = numerical_gradient(model, X, y, param_idx=k)
            np.testing.assert_allclose(
                analytical_grads[k], numerical_grad, atol=1e-4,
                err_msg=f"Gradient mismatch at layer {k}"
            )


class TestTrainingConvergence:
    """Verify the model can learn simple functions."""

    def test_learns_linear_function(self):
        """Model should perfectly learn y = 2*x1 + 3*x2."""
        np.random.seed(42)
        X = np.random.randn(100, 2)
        y = 2 * X[:, 0] + 3 * X[:, 1]

        model = DNNRegressor(
            architecture=[2, 16, 1],
            activation='relu',
            output_activation='linear',
            optimizer=SGD(lr=0.01),
            loss=MSE(),
            dropout_rate=1.0,
            seed=42,
        )
        model.fit(X, y, epochs=2000, display_every=0)

        predictions = model.predict(X).flatten()
        mse = np.mean((predictions - y) ** 2)
        assert mse < 0.1, f"MSE too high: {mse}"

    def test_learns_xor(self):
        """Model should learn XOR with enough capacity."""
        np.random.seed(42)
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
        y = np.array([0, 1, 1, 0], dtype=float)

        model = DNNRegressor(
            architecture=[2, 8, 1],
            activation='tanh',
            output_activation='sigmoid',
            optimizer=SGD(lr=0.5),
            loss=MSE(),
            dropout_rate=1.0,
            seed=42,
        )
        model.fit(X, y, epochs=5000, display_every=0)

        predictions = model.predict(X).flatten()
        # Should be close to [0, 1, 1, 0]
        assert np.all(np.abs(predictions - y) < 0.3), f"XOR not learned: {predictions}"
