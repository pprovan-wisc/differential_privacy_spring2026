"""
Experiment 3: Budget Split for AdaClip
Sweeps eps1/epsilon (fraction used for quantile estimation)
and records the estimated C and final excess error.

Output: results_budget_split.csv
"""

import numpy as np
import pandas as pd

SEED     = 42
EPSILON  = 1.0
DELTA    = 1e-5
N_EPOCHS = 200
LR_INIT  = 0.01
N_TRIALS = 20

# Fixed setting
D = 50
N = 5000


def generate_data(n, d, rng):
    X      = rng.standard_normal((n, d))
    w_star = np.ones(d) / np.sqrt(d)
    y      = X @ w_star + 0.1 * rng.standard_normal(n)
    return X, y, w_star


def compute_sigma(epsilon, delta, n, batch_size, n_epochs):
    T     = (n // batch_size) * n_epochs
    q     = batch_size / n
    sigma = np.sqrt(2 * T * q**2 * np.log(1.25 / delta)) / epsilon
    return max(sigma, 0.1)


def clip_gradients(grads, C):
    norms = np.linalg.norm(grads, axis=1, keepdims=True)
    return grads * np.minimum(1.0, C / (norms + 1e-10))


def dp_sgd(X, y, C, epsilon, delta, n_epochs=N_EPOCHS, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    n, d       = X.shape
    batch_size = max(1, n // 100)
    sigma      = compute_sigma(epsilon, delta, n, batch_size, n_epochs)
    w          = np.zeros(d)
    n_steps    = (n // batch_size) * n_epochs

    for step in range(n_steps):
        lr      = LR_INIT * 0.5 * (1 + np.cos(np.pi * step / n_steps))
        idx     = rng.choice(n, batch_size, replace=False)
        grads   = (X[idx] @ w - y[idx])[:, None] * X[idx]
        clipped = clip_gradients(grads, C)
        agg     = clipped.sum(axis=0)
        noise   = rng.standard_normal(d) * sigma * C
        w       = w - lr * (agg + noise) / batch_size
    return w


def adaclip_with_split(X, y, epsilon, delta, budget_fraction, rng=None):
    """AdaClip with an explicit budget split parameter."""
    if rng is None:
        rng = np.random.default_rng()
    n, d              = X.shape
    eps1              = epsilon * budget_fraction
    eps2              = epsilon * (1 - budget_fraction)
    batch_size_warmup = max(1, n // 10)
    idx               = rng.choice(n, batch_size_warmup, replace=False)
    grads_warmup      = (X[idx] @ np.zeros(d) - y[idx])[:, None] * X[idx]
    grad_norms        = np.linalg.norm(grads_warmup, axis=1)
    true_median       = np.median(grad_norms)
    sensitivity       = np.max(grad_norms) / batch_size_warmup
    C_est             = true_median + rng.laplace(0, sensitivity / eps1)
    C_est             = float(np.clip(C_est, 0.01, 100.0))
    w                 = dp_sgd(X, y, C_est, eps2, delta, n_epochs=N_EPOCHS, rng=rng)
    return w, C_est


# ── Budget fraction sweep ─────────────────────────────────────────────────────

BUDGET_FRACTIONS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]

rows = []

print(f"Budget split experiment: d={D}, n={N}, {N_TRIALS} trials each\n")

for frac in BUDGET_FRACTIONS:
    errors   = []
    c_ests   = []

    for trial in range(N_TRIALS):
        trial_rng    = np.random.default_rng(SEED + trial * 777)
        X, y, w_star = generate_data(N, D, trial_rng)
        w, C_est     = adaclip_with_split(X, y, EPSILON, DELTA, frac, rng=trial_rng)
        errors.append(np.linalg.norm(w - w_star))
        c_ests.append(C_est)

    mean_e = np.mean(errors)
    std_e  = np.std(errors)
    mean_c = np.mean(c_ests)
    std_c  = np.std(c_ests)

    rows.append({
        "budget_fraction": frac,
        "mean_C":          mean_c,
        "std_C":           std_c,
        "mean_error":      mean_e,
        "std_error":       std_e,
    })

    print(f"  eps1/eps={frac:.2f} → C={mean_c:.3f}±{std_c:.3f}  "
          f"error={mean_e:.4f}±{std_e:.4f}")

df = pd.DataFrame(rows)
df.to_csv("results_budget_split.csv", index=False)
print("\n✓ Saved results_budget_split.csv")
