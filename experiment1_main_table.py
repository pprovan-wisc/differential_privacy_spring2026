"""
Experiment 1: Main Results Table
Compares DP-SGD (various C), SSP, AdaClip, and BSGS
across different sample sizes and dimensions.

Output: results_main_table.csv
"""

import numpy as np
import pandas as pd
from scipy.linalg import solve

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
rng = np.random.default_rng(SEED)

# ── Privacy parameters ───────────────────────────────────────────────────────
EPSILON = 1.0
DELTA   = 1e-5

# ── Training parameters ──────────────────────────────────────────────────────
N_EPOCHS     = 200
LR_INIT      = 0.01
N_TRIALS     = 20

# ─────────────────────────────────────────────────────────────────────────────
# Utility helpers
# ─────────────────────────────────────────────────────────────────────────────

def generate_data(n, d, rng):
    """Generate synthetic linear regression data."""
    X = rng.standard_normal((n, d))
    w_star = np.ones(d) / np.sqrt(d)
    y = X @ w_star + 0.1 * rng.standard_normal(n)
    return X, y, w_star


def compute_sigma(epsilon, delta, n, batch_size, n_epochs):
    """
    Compute the Gaussian noise multiplier sigma for DP-SGD using
    the simplified strong composition bound.
    This is a conservative approximation; a tighter accountant
    (e.g. Opacus) would give a smaller sigma in practice.
    """
    T = (n // batch_size) * n_epochs  # total number of steps
    q = batch_size / n               # sampling rate
    # Tight accountant approximation (Mironov 2017 / Abadi et al. 2016)
    # sigma^2 = 2 * T * q^2 * log(1/delta) / epsilon^2
    sigma = np.sqrt(2 * T * q**2 * np.log(1.25 / delta)) / epsilon
    return max(sigma, 0.1)           # floor to avoid sigma→0 edge cases


def clip_gradients(grads, C):
    """Per-sample gradient clipping to norm C."""
    norms = np.linalg.norm(grads, axis=1, keepdims=True)
    scale = np.minimum(1.0, C / (norms + 1e-10))
    return grads * scale


# ─────────────────────────────────────────────────────────────────────────────
# Algorithm 1 – DP-SGD with fixed clipping threshold C
# ─────────────────────────────────────────────────────────────────────────────

def dp_sgd(X, y, C, epsilon, delta, n_epochs=N_EPOCHS, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    n, d = X.shape
    batch_size = max(1, n // 100)          # 1% of data per step
    sigma = compute_sigma(epsilon, delta, n, batch_size, n_epochs)

    w = np.zeros(d)
    n_steps = (n // batch_size) * n_epochs

    for step in range(n_steps):
        # cosine-annealing learning rate
        lr = LR_INIT * 0.5 * (1 + np.cos(np.pi * step / n_steps))

        idx = rng.choice(n, batch_size, replace=False)
        Xb, yb = X[idx], y[idx]

        # per-sample gradients for MSE loss: grad_i = (w·x_i - y_i) * x_i
        residuals = Xb @ w - yb          # (batch,)
        grads = residuals[:, None] * Xb  # (batch, d)

        clipped = clip_gradients(grads, C)
        agg     = clipped.sum(axis=0)
        noise   = rng.standard_normal(d) * sigma * C
        w       = w - lr * (agg + noise) / batch_size

    return w


# ─────────────────────────────────────────────────────────────────────────────
# Algorithm 2 – Sufficient Statistics Perturbation (Sheffet 2017)
# ─────────────────────────────────────────────────────────────────────────────

def ssp(X, y, epsilon, delta, feature_bound=None, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    n, d = X.shape

    # If feature bound unknown, clip features to empirical 95th percentile norm
    if feature_bound is None:
        feature_bound = np.percentile(np.linalg.norm(X, axis=1), 95)

    # Clip rows of X to have norm ≤ feature_bound
    norms  = np.linalg.norm(X, axis=1, keepdims=True)
    Xc     = X * np.minimum(1.0, feature_bound / (norms + 1e-10))
    # Also clip y
    y_bound = np.percentile(np.abs(y), 95)
    yc = np.clip(y, -y_bound, y_bound)

    # Sensitivity of A = X^T X and b = X^T y
    # Each row contributes at most feature_bound^2 to A and feature_bound*y_bound to b
    sens_A = feature_bound ** 2
    sens_b = feature_bound * y_bound

    # Split epsilon equally between A and b
    eps_A = epsilon / 2
    eps_b = epsilon / 2
    sigma_A = sens_A * np.sqrt(2 * np.log(1.25 / delta)) / eps_A
    sigma_b = sens_b * np.sqrt(2 * np.log(1.25 / delta)) / eps_b

    A_noisy = Xc.T @ Xc + rng.standard_normal((d, d)) * sigma_A
    b_noisy = Xc.T @ yc  + rng.standard_normal(d)     * sigma_b

    # Symmetrise A (noise breaks symmetry)
    A_noisy = (A_noisy + A_noisy.T) / 2

    # Regularise for numerical stability
    A_noisy += np.eye(d) * 1e-6
    try:
        w = np.linalg.solve(A_noisy, b_noisy)
    except np.linalg.LinAlgError:
        w = np.zeros(d)
    return w


# ─────────────────────────────────────────────────────────────────────────────
# Algorithm 3 – AdaClip (one-shot quantile estimation)
# ─────────────────────────────────────────────────────────────────────────────

def adaclip(X, y, epsilon, delta, budget_fraction=0.15, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    n, d = X.shape

    eps1 = epsilon * budget_fraction       # budget for estimating C
    eps2 = epsilon * (1 - budget_fraction) # budget for training

    # Warm-up: estimate gradient norms at w=0 with a random mini-batch
    batch_size_warmup = max(1, n // 10)
    idx = rng.choice(n, batch_size_warmup, replace=False)
    Xw, yw = X[idx], y[idx]
    grads_warmup = (Xw @ np.zeros(d) - yw)[:, None] * Xw  # grads at w=0
    grad_norms   = np.linalg.norm(grads_warmup, axis=1)

    # Private median via Laplace mechanism applied to the sorted quantile
    true_median = np.median(grad_norms)
    # Sensitivity of median of norms is bounded by max norm / n (approx)
    sensitivity = np.max(grad_norms) / batch_size_warmup
    C_est = true_median + rng.laplace(0, sensitivity / eps1)
    C_est = np.clip(C_est, 0.01, 100.0)   # sanity bounds

    # Main training with estimated C
    return dp_sgd(X, y, C_est, eps2, delta, n_epochs=N_EPOCHS, rng=rng), C_est


# ─────────────────────────────────────────────────────────────────────────────
# Algorithm 4 – Budget-Split Grid Search
# ─────────────────────────────────────────────────────────────────────────────

def bsgs(X, y, epsilon, delta, rng=None,
         c_grid=(0.1, 0.5, 1.0, 5.0, 10.0)):
    if rng is None:
        rng = np.random.default_rng()
    n, d = X.shape

    k          = len(c_grid)
    eps_val    = epsilon / 3          # budget for validation
    eps_train  = 2 * epsilon / 3      # budget for final training
    eps_per_c  = eps_val / k

    best_c   = c_grid[0]
    best_mse = np.inf

    # Hold out 20% for validation (privately)
    n_val  = n // 5
    n_train = n - n_val
    idx_val   = rng.choice(n, n_val,   replace=False)
    idx_train = np.setdiff1d(np.arange(n), idx_val)
    Xv, yv = X[idx_val], y[idx_val]
    Xt, yt = X[idx_train], y[idx_train]

    for c in c_grid:
        w_cand = dp_sgd(Xt, yt, c, eps_per_c, delta, n_epochs=50, rng=rng)
        mse    = np.mean((Xv @ w_cand - yv) ** 2)
        # Add Laplace noise to the MSE to protect the validation set
        sensitivity = (np.max(np.abs(yv)) ** 2)   # rough bound
        priv_mse    = mse + rng.laplace(0, sensitivity / eps_per_c)
        if priv_mse < best_mse:
            best_mse = priv_mse
            best_c   = c

    # Re-train on full data with the best C
    w_final = dp_sgd(X, y, best_c, eps_train, delta, n_epochs=N_EPOCHS, rng=rng)
    return w_final, best_c


# ─────────────────────────────────────────────────────────────────────────────
# Optimal C oracle (uses true gradient norms – NOT private, upper-bound only)
# ─────────────────────────────────────────────────────────────────────────────

def optimal_C(X, y):
    n, d = X.shape
    grads = (X @ np.zeros(d) - y)[:, None] * X
    return float(np.percentile(np.linalg.norm(grads, axis=1), 75))


# ─────────────────────────────────────────────────────────────────────────────
# Main experiment loop
# ─────────────────────────────────────────────────────────────────────────────

settings = [
    # (d, n_list, label)
    (10,  [500,  1000,  2000],  "low-dim"),
    (50,  [2000, 5000,  10000], "med-dim"),
    (100, [5000, 10000, 20000], "high-dim"),
]

fixed_c_values = [0.1, 1.0, 10.0]

rows = []

for d, n_list, label in settings:
    for n in n_list:
        print(f"\n{'='*60}")
        print(f"  d={d}, n={n}, regime={label}")
        print(f"{'='*60}")

        trial_results = {
            "dpsgd_opt": [], "dpsgd_0.1": [], "dpsgd_1.0": [], "dpsgd_10": [],
            "ssp": [], "adaclip": [], "bsgs": [],
        }

        for trial in range(N_TRIALS):
            trial_rng = np.random.default_rng(SEED + trial * 1000 + d * 100 + n)
            X, y, w_star = generate_data(n, d, trial_rng)

            C_opt = optimal_C(X, y)

            # DP-SGD optimal C
            w = dp_sgd(X, y, C_opt, EPSILON, DELTA, rng=trial_rng)
            trial_results["dpsgd_opt"].append(np.linalg.norm(w - w_star))

            # DP-SGD fixed C values
            for c_val, key in zip(fixed_c_values, ["dpsgd_0.1", "dpsgd_1.0", "dpsgd_10"]):
                w = dp_sgd(X, y, c_val, EPSILON, DELTA, rng=trial_rng)
                trial_results[key].append(np.linalg.norm(w - w_star))

            # SSP
            w = ssp(X, y, EPSILON, DELTA, rng=trial_rng)
            trial_results["ssp"].append(np.linalg.norm(w - w_star))

            # AdaClip
            w, _ = adaclip(X, y, EPSILON, DELTA, rng=trial_rng)
            trial_results["adaclip"].append(np.linalg.norm(w - w_star))

            # BSGS
            w, _ = bsgs(X, y, EPSILON, DELTA, rng=trial_rng)
            trial_results["bsgs"].append(np.linalg.norm(w - w_star))

            if (trial + 1) % 5 == 0:
                print(f"  Trial {trial+1}/{N_TRIALS} done")

        for method, errors in trial_results.items():
            rows.append({
                "regime": label, "d": d, "n": n, "method": method,
                "mean_error": np.mean(errors),
                "std_error":  np.std(errors),
            })
            print(f"  {method:15s}: {np.mean(errors):.4f} ± {np.std(errors):.4f}")

df = pd.DataFrame(rows)
df.to_csv("results_main_table.csv", index=False)
print("\n✓ Saved results_main_table.csv")
