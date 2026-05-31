# NN_PY — From-Scratch Deep Learning Lab

A modular, from-scratch deep learning library in Python. No PyTorch, no TensorFlow — just NumPy.

Originally a port of a 2015 R implementation (see `NN_R/`), now extended into a generalized lab
for experimenting with deep models, optimizers, loss functions, and stochastic processes.

## Architecture

```
nn_lab/
├── core/           # Fundamental building blocks
│   ├── activations.py
│   ├── losses.py
│   ├── optimizers.py
│   ├── layers.py
│   └── regularizers.py
├── models/         # Composable model architectures
│   ├── dnn_regressor.py
│   └── denoised_autoencoder.py
├── processes/      # Stochastic process generators
│   ├── gbm.py
│   ├── heston.py
│   └── variance_gamma.py
├── utils/          # Dropout, mini-batch, initialization
│   ├── dropout.py
│   ├── data.py
│   └── initialization.py
└── tests/          # Property-based + unit tests
    ├── test_activations.py
    ├── test_losses.py
    ├── test_optimizers.py
    ├── test_backprop.py
    └── test_processes.py
```

## Design Principles

1. **NumPy only** — No framework dependencies. Understand every gradient.
2. **Composable** — Mix any activation, loss, optimizer, regularizer.
3. **Verified** — Gradients checked against numerical differentiation.
4. **Benchmarkable** — Compare against PyTorch on identical tasks.

## Quick Start

```python
from nn_lab.models.dnn_regressor import DNNRegressor
from nn_lab.core.optimizers import Adam
from nn_lab.core.losses import MSE

model = DNNRegressor(
    architecture=[4, 64, 32, 1],
    activation='relu',
    output_activation='linear',
    optimizer=Adam(lr=1e-3),
    loss=MSE(),
    regularizer=L2(reg=1e-4),
    dropout_rate=0.5
)

model.fit(X_train, y_train, epochs=1000, batch_size=32, X_val=X_val, y_val=y_val)
predictions = model.predict(X_test)
```

## R Scripts (reference)

The `NN/` folder contains the original R implementation for reference.
Each Python module maps to its R counterpart:

| Python | R Source |
|--------|----------|
| `core/activations.py` | `FunctionsNew_NN.R` (activation section) |
| `core/losses.py` | `FunctionsNew_NN.R` (loss section) |
| `core/optimizers.py` | `WeightsUpdate.R` |
| `models/dnn_regressor.py` | `DNNRegressor.R` |
| `models/denoised_autoencoder.py` | `DenoisedAutoencoder.R` + `initWeightsAE.R` |
| `utils/dropout.py` | `FunctionsNew_NN.R` (dropout section) |
