"""Projection and estimation shared by the simulation and request corpora."""

import numpy as np


def unit(v):
    v = np.asarray(v, dtype=float)
    length = np.linalg.norm(v)
    if not np.isfinite(length) or length == 0:
        raise ValueError("The mean shift must be finite and nonzero")
    return v / length


def coordinates(h, basis):
    """Least-squares coordinates and orthogonal residual for any full-rank basis."""
    u = np.asarray(basis, dtype=float)
    if u.ndim == 1:
        u = u[:, None]
    z, _, rank, _ = np.linalg.lstsq(u, np.asarray(h, dtype=float).T, rcond=None)
    if rank != u.shape[1]:
        raise ValueError("Concept directions must be linearly independent")
    return z.T, h - z.T @ u.T


def ols_unadjusted(y, z):
    z_c = z - z.mean()
    y_c = y - y.mean()
    if not np.any(z_c):
        raise ValueError("The treatment has no variation")
    beta = float(np.dot(z_c, y_c) / np.dot(z_c, z_c))
    resid = y_c - beta * z_c
    se = float(np.sqrt(np.sum((z_c * resid) ** 2)) / np.dot(z_c, z_c))
    return beta, se


def dml_partially_linear(y, z, r_mat, alpha_ridge=1e-4, n_folds=5, seed=None):
    """Cross-fit centered ridge regressions with a fixed or training-fold penalty."""
    n = len(y)
    if z.ndim == 1:
        z = z[:, None]
    if n_folds < 2 or n_folds > n:
        raise ValueError("Need at least two nonempty folds")
    r = r_mat - r_mat.mean(axis=0)
    # Drop only numerical null columns. Rotations preserve the ridge penalty.
    q, s, _ = np.linalg.svd(r, full_matrices=False)
    keep = s > max(r.shape) * np.finfo(s.dtype).eps * s[0]
    q = q[:, keep]
    r_low = q * s[keep]
    p = r_low.shape[1]
    centered = z - z.mean(axis=0)
    if (
        n <= p + z.shape[1]
        or np.linalg.matrix_rank(
            centered - q @ (q.T @ centered),
            tol=max(r.shape) * np.finfo(float).eps * np.linalg.norm(centered),
        )
        < z.shape[1]
    ):
        raise ValueError("No independent variation in one or more coordinates")
    order = np.arange(n) if seed is None else np.random.RandomState(seed).permutation(n)
    targets = np.column_stack((y, z))
    errors = np.empty_like(targets, dtype=float)
    for val in np.array_split(order, n_folds):
        train = np.ones(n, dtype=bool)
        train[val] = False
        x, t = r_low[train], targets[train]
        if p == 0:
            predicted = t.mean(axis=0)
        elif alpha_ridge is None:
            from sklearn.linear_model import RidgeCV

            # Leave-one-out penalty selection is confined to each training fold.
            model = RidgeCV(alphas=np.logspace(-2, 4, 13), alpha_per_target=True)
            predicted = model.fit(x, t).predict(r_low[val])
        else:
            xc = x - x.mean(axis=0)
            gram = xc.T @ xc + alpha_ridge * np.eye(p)
            weights = np.linalg.solve(gram, xc.T @ (t - t.mean(axis=0)))
            predicted = t.mean(axis=0) + (r_low[val] - x.mean(axis=0)) @ weights
        errors[val] = targets[val] - predicted
    y_tilde, z_tilde = errors[:, 0], errors[:, 1:]
    gram = z_tilde.T @ z_tilde
    theta = np.linalg.solve(gram, z_tilde.T @ y_tilde)
    residual = y_tilde - z_tilde @ theta
    scores = z_tilde * residual[:, None]
    influence = np.linalg.solve(gram, scores.T)
    # Preserve the paper's simulation degrees-of-freedom factor and empirical HC0.
    scale = 1 if alpha_ridge is None else n / (n - p - z.shape[1])
    se = np.sqrt(scale * np.sum(influence**2, axis=1))
    r2 = 1 - np.var(z_tilde, axis=0) / np.var(z, axis=0)
    return theta, se, r2


def shift_gradient(edits, h, y):
    """Estimate the linear outcome gradient and the sampling covariance of the mean."""
    m = edits.shape[1]
    if m < 2:
        raise ValueError("Pair variance requires at least two independent edits")
    mu = edits.mean(axis=1)
    # The derivative needs the entire outcome gradient, including the nuisance
    # directions. The simulated population coefficients are never inputs.
    beta, _, rank, _ = np.linalg.lstsq(h - h.mean(0), y - y.mean(), rcond=None)
    if rank < h.shape[1]:
        raise ValueError("The full linear outcome gradient is unidentified")
    return mu, np.cov(edits) / m, beta


def pair_variance(means, cov, beta):
    """Delta variance for one or more normalized edit means."""
    lengths = np.linalg.norm(means, axis=-1, keepdims=True)
    if not np.all(lengths > 0):
        raise ValueError("Undefined direction at zero mean")
    u = means / lengths
    derivative = (beta - u * (u @ beta)[..., None]) / lengths
    return np.maximum(0, np.sum((derivative @ cov) * derivative, axis=-1))


def mean_intervals(edits, h, y, estimate, se, rng, draws=1999):
    """Approximate fixed-concept intervals under Gaussian edits and a linear outcome."""
    mu, cov, beta = shift_gradient(edits, h, y)
    pair_se = np.sqrt(pair_variance(mu, cov, beta))
    # The covariance can be singular when there are fewer pairs than features.
    sampled = rng.multivariate_normal(mu, cov, size=draws, method="eigh")
    directions = sampled / np.linalg.norm(sampled, axis=1, keepdims=True)
    shift = (directions - unit(mu)) @ beta
    errors = shift + rng.normal(scale=se, size=draws)
    pivots = errors / np.sqrt(se**2 + pair_variance(sampled, cov, beta))
    quantiles = np.quantile(pivots, [0.975, 0.025])
    low, high = estimate - quantiles * np.hypot(pair_se, se)
    return pair_se, low, high
