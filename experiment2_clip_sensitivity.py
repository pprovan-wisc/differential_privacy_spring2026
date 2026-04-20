"""
Experiment 2: Clipping Threshold Sensitivity
Sweeps C over a log grid and records excess error for DP-SGD.
Also marks where AdaClip's estimate lands.

Output: results_clip_sensitivity.csv  +  figure clip_sensitivity.png
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # headless rendering

SEED    = 42
EPSILON = 1.0
DELTA   = 1e-5
N_EPOCHS = 200
LR_INIT  = 0.01
N_TRIALS = 20

# Fixed setting for this experiment
D = 50
N = 5000

rng_global = np.random.default_rng(SEED)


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
        lr     = LR_INIT * 0.5 * (1 + np.cos(np.pi * step / n_steps))
        idx    = rng.choice(n, batch_size, replace=False)
        grads  = (X[idx] @ w - y[idx])[:, None] * X[idx]
        clipped = clip_gradients(grads, C)
        agg     = clipped.sum(axis=0)
        noise   = rng.standard_normal(d) * sigma * C
        w       = w - lr * (agg + noise) / batch_size
    return w


def estimate_C_adaclip(X, y, epsilon, delta, budget_fraction=0.15, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    n, d             = X.shape
    eps1             = epsilon * budget_fraction
    batch_size_warmup = max(1, n // 10)
    idx              = rng.choice(n, batch_size_warmup, replace=False)
    grads_warmup     = (X[idx] @ np.zeros(d) - y[idx])[:, None] * X[idx]
    grad_norms       = np.linalg.norm(grads_warmup, axis=1)
    true_median      = np.median(grad_norms)
    sensitivity      = np.max(grad_norms) / batch_size_warmup
    C_est            = true_median + rng.laplace(0, sensitivity / eps1)
    return float(np.clip(C_est, 0.01, 100.0))


# ── C sweep ──────────────────────────────────────────────────────────────────

C_GRID = np.logspace(-2, 2, 25)   # 0.01 → 100

mean_errors = []
std_errors  = []
adaclip_C_estimates = []

print(f"Sweeping C over {len(C_GRID)} values, {N_TRIALS} trials each …\n")

for C in C_GRID:
    errors = []
    for trial in range(N_TRIALS):
        trial_rng      = np.random.default_rng(SEED + trial * 999)
        X, y, w_star   = generate_data(N, D, trial_rng)
        w              = dp_sgd(X, y, C, EPSILON, DELTA, rng=trial_rng)
        errors.append(np.linalg.norm(w - w_star))
    mean_errors.append(np.mean(errors))
    std_errors.append(np.std(errors))
    print(f"  C={C:7.3f} → error {np.mean(errors):.4f} ± {np.std(errors):.4f}")

# Collect AdaClip C estimates (over 20 trials)
print("\nEstimating C via AdaClip …")
for trial in range(N_TRIALS):
    trial_rng    = np.random.default_rng(SEED + trial * 999)
    X, y, w_star = generate_data(N, D, trial_rng)
    adaclip_C_estimates.append(estimate_C_adaclip(X, y, EPSILON, DELTA, rng=trial_rng))

median_adaclip_C = float(np.median(adaclip_C_estimates))
print(f"  AdaClip median C estimate: {median_adaclip_C:.4f}")

# ── Save CSV ──────────────────────────────────────────────────────────────────

df = pd.DataFrame({
    "C":          C_GRID,
    "mean_error": mean_errors,
    "std_error":  std_errors,
})
df.to_csv("results_clip_sensitivity.csv", index=False)
print("\n✓ Saved results_clip_sensitivity.csv")

# ── Plot ──────────────────────────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(6, 4))

ax.plot(C_GRID, mean_errors, color="steelblue", linewidth=2, label="DP-SGD")
ax.fill_between(
    C_GRID,
    np.array(mean_errors) - np.array(std_errors),
    np.array(mean_errors) + np.array(std_errors),
    alpha=0.25, color="steelblue",
)
ax.axvline(median_adaclip_C, color="darkorange", linestyle="--", linewidth=1.8,
           label=f"AdaClip estimate (C={median_adaclip_C:.2f})")

ax.set_xscale("log")
ax.set_xlabel("Clipping threshold $C$", fontsize=12)
ax.set_ylabel(r"Excess $\ell_2$ error $\|\hat{w} - w^*\|_2$", fontsize=12)
ax.set_title(rf"Sensitivity to $C$: $d={D}$, $n={N}$, $\varepsilon={EPSILON}$", fontsize=12)
ax.legend(fontsize=10)
ax.grid(True, which="both", linestyle=":", alpha=0.5)
fig.tight_layout()
fig.savefig("clip_sensitivity.png", dpi=150)
print("✓ Saved clip_sensitivity.png")
