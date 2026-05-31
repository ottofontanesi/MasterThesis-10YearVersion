# Bug Tracker & Fix Log

This document tracks all bugs identified in the codebase, their severity, root cause, and fix status.

---

## Critical Bugs

### BUG-01: `SimBM_AssetPrice` — Wrong volatility scaling
- **File:** `Stochastic Processes.R`
- **Severity:** Critical
- **Description:** The GBM discretization uses `sqrt(sd)*dt*eps` instead of the correct `sd*sqrt(dt)*eps`. This produces incorrect asset price paths with wrong variance scaling.
- **Root cause:** Confusion between `sqrt(dt)` (Brownian scaling) and `sqrt(sd)` (no financial meaning here).
- **Fix:** Change `sqrt(sd)*dt*eps` → `sd*sqrt(dt)*eps`
- **Status:** ✅ Fixed

### BUG-02: `VGprocess.faster.qgamma` — Accumulating time instead of increments
- **File:** `Stochastic Processes.R`
- **Severity:** Critical
- **Description:** The gamma subordinator uses cumulative time `counter/nu` as the shape parameter, generating the total subordinator at each step rather than the increment. Combined with `S[,i] = S[,i-1]*exp(...)`, this double-counts previous increments.
- **Root cause:** Conceptual error — should use incremental gamma draws with shape `dt/nu`.
- **Fix:** Use `shape = dt/nu` for incremental gamma draws; adjust drift term to use `dt` instead of `counter`.
- **Status:** ✅ Fixed

### BUG-03: `VGprocess.faster.rgamma` — Undefined variables `t` and `delta.t`
- **File:** `Stochastic Processes.R`
- **Severity:** Critical (runtime crash)
- **Description:** The function references `t` (should be `T.t`) and `delta.t` (should be `dt`) which are not defined in scope.
- **Root cause:** Copy-paste from `VGprocess` without updating variable names.
- **Fix:** Replace `t` → `T.t`, `delta.t[i]` → `dt`, and use incremental shape `dt/nu`.
- **Status:** ✅ Fixed

### BUG-04: `VGprocess` — Uses undefined `param.optim` instead of `param`
- **File:** `Stochastic Processes.R`
- **Severity:** Critical (relies on global variable)
- **Description:** Function parameter is `param` but body references `param.optim`.
- **Root cause:** Global variable leakage from interactive session.
- **Fix:** Replace `param.optim` → `param`.
- **Status:** ✅ Fixed

### BUG-05: `PHI` kernel — Incorrect log-normal transition kernel
- **File:** `RL.R`
- **Severity:** Critical
- **Description:** `z <- log(U.prime/U-(r-0.5*sigma^2)*tau)` can produce NaN when the argument is ≤ 0. The intended kernel should compute the standardized log-return.
- **Root cause:** Missing parentheses / wrong formula for the log-normal kernel argument.
- **Fix:** Rewrite as `z <- (log(U.prime/U) - (r-0.5*sigma^2)*tau) / (sigma*sqrt(tau))` and use proper Gaussian kernel form.
- **Status:** ✅ Fixed

### BUG-06: `NAG` — Incorrect Nesterov Accelerated Gradient update
- **File:** `NN/WeightsUpdate.R`
- **Severity:** Critical
- **Description:** The update formula `Theta - gammaParam*v_lag + (1 + gammaParam)*v` doesn't match any standard NAG formulation. The gradient should be evaluated at the look-ahead point, and the parameter update should be `θ - v_new`.
- **Root cause:** Incorrect transcription of the NAG algorithm.
- **Fix:** Implement standard NAG: `v_new = γ*v_old + α*∇f(θ)`, `θ_new = θ - (1+γ)*v_new + γ*v_old` (Sutskever et al. reformulation for use with standard gradients).
- **Status:** ✅ Fixed

---

## Moderate Bugs

### BUG-07: `L2Reg` — Only regularizes the last layer
- **File:** `NN/FunctionsNew_NN.R`
- **Severity:** Moderate
- **Description:** `sum(Weights[[NumWeights]] * Weights[[NumWeights]])` only penalizes output layer weights. All layers should be regularized.
- **Root cause:** Indexing error — should loop over all weight matrices.
- **Fix:** Sum the squared Frobenius norm across all layers.
- **Status:** ✅ Fixed

### BUG-08: `DenoisedAutoencoder` — Noise condition logic error
- **File:** `NN/DenoisedAutoencoder.R`
- **Severity:** Moderate
- **Description:** `if(RandomSamplingDist != 'runif' & RandomSamplingDist != 'runif')` checks the same condition twice. The second should be `'rnorm'`.
- **Root cause:** Typo / copy-paste error.
- **Fix:** Change second `'runif'` → `'rnorm'`.
- **Status:** ✅ Fixed

### BUG-09: `DenoisedAutoencoder` — `tau` undefined in scope
- **File:** `NN/DenoisedAutoencoder.R`
- **Severity:** Moderate (crash for Exponential Cost loss)
- **Description:** `ComputeLoss` is called with `tau` but it's never defined or passed as a parameter.
- **Root cause:** Missing function parameter.
- **Fix:** Add `tau = NULL` as a default parameter to `DenoisedAutoencoder`.
- **Status:** ✅ Fixed

### BUG-10: `BackwardPhaseAE` — Weights format mismatch
- **File:** `NN/functions_AE.R`
- **Severity:** Moderate
- **Description:** `ComputeDerivativeOutpuLayer` expects `Weights` as a list (accesses `Weights[[length(Weights)]]`), but `BackwardPhaseAE` passes `rbind(Weights$W[[2]], Weights$b[[2]])` which is a matrix.
- **Root cause:** Interface mismatch between AE and main NN backprop functions.
- **Fix:** Wrap the matrix in a list: `Weights = list(rbind(Weights$W[[2]], Weights$b[[2]]))`.
- **Status:** ✅ Fixed

### BUG-11: `ornstein_uhlenbeck` (CIR) — Can produce negative values
- **File:** `Stochastic Processes.R`
- **Severity:** Moderate
- **Description:** Euler-Maruyama discretization of CIR can drive `X` negative, causing `sqrt(X)` → NaN.
- **Root cause:** Known limitation of Euler scheme for CIR; needs truncation or reflection.
- **Fix:** Apply `pmax(X[,i], 0)` truncation (full-truncation scheme).
- **Status:** ✅ Fixed

### BUG-12: `Assetpaths` / `HestonSim_SDE` — Incorrect Brownian correlation scaling
- **File:** `Stochastic Processes.R`
- **Severity:** Moderate
- **Description:** Uses `sqrt(1-rho^2)*dt*eps` instead of `sqrt(1-rho^2)*sqrt(dt)*eps`. The independent Brownian increment must scale with `sqrt(dt)`.
- **Root cause:** Missing square root on `dt`.
- **Fix:** Change `sqrt((1-rho^2))*dt*eps` → `sqrt(1-rho^2)*sqrt(dt)*eps`.
- **Status:** ✅ Fixed

---

## Minor Bugs

### BUG-13: `VGprocess.TimeChangedBM` — Deterministic gamma increments
- **File:** `Stochastic Processes.R`
- **Severity:** Minor
- **Description:** Uses fixed quantile `p = 0.9` instead of random `runif(1)` for gamma draws, producing deterministic (non-stochastic) subordinator paths.
- **Root cause:** Hardcoded quantile, likely leftover from testing.
- **Fix:** Replace `p = 0.9` with `p = runif(1)`.
- **Status:** ✅ Fixed

### BUG-14: `Value.iteration` — Never evaluates exercise for non-terminal states
- **File:** `RL.R`
- **Severity:** Minor (affects optimality of American option pricing)
- **Description:** For states with `T-t > 0`, only the hold value is computed. The exercise action is never compared, so the algorithm cannot find early exercise opportunities.
- **Root cause:** Missing comparison of exercise vs. continuation value.
- **Fix:** Add exercise value computation and compare against hold value.
- **Status:** ✅ Fixed

### BUG-15: `reward` — Forward-discounting instead of intrinsic value
- **File:** `RL.R`
- **Severity:** Minor
- **Description:** `exp(r*state.tau)*max(S/K-1, 0)` grows the payoff forward. In value iteration the Bellman equation already handles discounting via the transition probabilities, so the reward should just be the intrinsic value.
- **Root cause:** Conceptual — discounting applied in wrong direction.
- **Fix:** Remove the `exp(r*state.tau)` factor; return raw intrinsic value `max(S/K - 1, 0)`.
- **Status:** ✅ Fixed

---

## Summary

| Severity | Count | Fixed |
|----------|-------|-------|
| Critical | 6     | 6     |
| Moderate | 6     | 6     |
| Minor    | 3     | 3     |
| **Total**| **15**| **15**|
