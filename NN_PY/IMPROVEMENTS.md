# Neural Network — Functional Improvements

Architecture-level improvements for the NN library (applicable to both R and Python versions).

---

## 9. Batch Normalization

### Current problem
Deep networks suffer from internal covariate shift — the distribution of each layer's inputs changes during training as preceding layers update. This slows convergence and requires careful learning rate tuning.

### Solution
Add batch normalization between linear transformation and activation:

```
z = W*x + b          (linear)
z_norm = (z - μ) / σ  (normalize to zero mean, unit variance)
z_scaled = γ*z_norm + β  (learnable scale and shift)
h = activation(z_scaled)
```

During training: μ and σ are batch statistics.
During inference: use running exponential moving averages.

### Interface
```python
class BatchNorm:
    def __init__(self, num_features: int, momentum: float = 0.1, eps: float = 1e-5):
        self.gamma = np.ones(num_features)   # learnable scale
        self.beta = np.zeros(num_features)   # learnable shift
        self.running_mean = np.zeros(num_features)
        self.running_var = np.ones(num_features)
        self.momentum = momentum
        self.eps = eps
    
    def forward(self, x, training=True):
        if training:
            mu = x.mean(axis=0)
            var = x.var(axis=0)
            self.running_mean = (1-self.momentum)*self.running_mean + self.momentum*mu
            self.running_var = (1-self.momentum)*self.running_var + self.momentum*var
            x_norm = (x - mu) / np.sqrt(var + self.eps)
        else:
            x_norm = (x - self.running_mean) / np.sqrt(self.running_var + self.eps)
        return self.gamma * x_norm + self.beta
    
    def backward(self, grad_output):
        # Gradient through batch norm (non-trivial but well-documented)
        ...
```

### Impact
- Allows higher learning rates (2-5x)
- Reduces sensitivity to weight initialization
- Acts as mild regularizer (reduces need for dropout in some cases)
- Enables training of much deeper networks (50+ layers)

### Integration with existing code
- Add as optional layer between `z = W*x + b` and `h = activation(z)` in FeedForward
- Requires storing batch statistics during forward pass for backward pass
- The Python `ThinkerPPE` already uses it (from Keras) — now we implement it from scratch

---

## 10. Learning Rate Scheduling

### Current problem
Fixed learning rate throughout training is suboptimal:
- Too high early → overshooting, oscillation
- Too low late → slow convergence, stuck in local minima
- The R implementation uses constant `lr` for all epochs

### Solution
Implement multiple scheduling strategies:

#### a) Step Decay
```python
lr(t) = lr_0 * decay_rate ^ floor(t / step_size)
```
Drop LR by factor every N epochs.

#### b) Cosine Annealing (recommended)
```python
lr(t) = lr_min + 0.5 * (lr_max - lr_min) * (1 + cos(π * t / T_max))
```
Smooth decay from lr_max to lr_min following cosine curve. Allows warm restarts.

#### c) Linear Warmup + Decay
```python
if t < warmup_steps:
    lr(t) = lr_max * t / warmup_steps
else:
    lr(t) = cosine_decay(t - warmup_steps)
```
Used in transformer training. Prevents early instability.

### Interface
```python
class LRScheduler(ABC):
    def __init__(self, optimizer: Optimizer):
        self.optimizer = optimizer
        self.base_lr = optimizer.lr
    
    @abstractmethod
    def step(self, epoch: int):
        """Update optimizer.lr based on current epoch."""
        pass

class CosineAnnealing(LRScheduler):
    def __init__(self, optimizer, T_max: int, lr_min: float = 1e-6):
        super().__init__(optimizer)
        self.T_max = T_max
        self.lr_min = lr_min
    
    def step(self, epoch: int):
        self.optimizer.lr = self.lr_min + 0.5 * (self.base_lr - self.lr_min) * \
                           (1 + np.cos(np.pi * epoch / self.T_max))
```

### Impact
- 10-30% better final loss compared to fixed LR
- Faster convergence in early epochs (higher initial LR)
- Better generalization (lower LR in later epochs acts as regularizer)
- Cosine annealing is the standard in modern deep learning (used in GPT, ResNet, etc.)

---

## Summary

| # | Improvement | Where | Effort | Impact |
|---|-------------|-------|--------|--------|
| 9 | Batch Normalization | NN forward/backward | Medium | High |
| 10 | LR Scheduling | Training loop | Low | Medium |

Both improvements are implemented in the Python version (`nn_lab/`) and can be backported to R if desired.
