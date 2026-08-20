"""Synthetic two-view S-curve data used in Section 4.1.

The generator follows the manuscript appendix:
- N=500 samples on a two-dimensional S-curve latent manifold.
- View 1 is generated from an RBF-kernel GP.
- View 2 is generated from an SM + Gibbs nonstationary-kernel GP.
- Each view has 100 observed coordinates by default.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import make_s_curve


@dataclass
class SyntheticDataset:
    Y: list
    X: np.ndarray
    labels: np.ndarray
    kernels: tuple


def _rbf_kernel(X, lengthscale=1.0, variance=1.0):
    sq_norm = np.sum(X * X, axis=1, keepdims=True)
    sq_dist = sq_norm + sq_norm.T - 2.0 * X @ X.T
    sq_dist = np.maximum(sq_dist, 0.0)
    return variance * np.exp(-0.5 * sq_dist / (lengthscale ** 2))


def _gibbs_kernel(X):
    norms = np.linalg.norm(X, axis=1)
    ell = np.exp(-0.5 * norms)
    ell_i = ell[:, None]
    ell_j = ell[None, :]
    denom = ell_i ** 2 + ell_j ** 2
    sq_norm = np.sum(X * X, axis=1, keepdims=True)
    sq_dist = np.maximum(sq_norm + sq_norm.T - 2.0 * X @ X.T, 0.0)
    scale = np.sqrt((2.0 * ell_i * ell_j) / denom)
    return scale * np.exp(-sq_dist / denom)


def _sm_kernel(X, n_components=5, seed=42):
    rng = np.random.RandomState(seed)
    weights = np.abs(rng.randn(n_components, 1))
    means = rng.randn(n_components, X.shape[1])
    stds = np.abs(rng.rand(n_components, X.shape[1])) + 0.05

    diff = X[:, None, :] - X[None, :, :]
    K = np.zeros((X.shape[0], X.shape[0]))
    for q in range(n_components):
        exp_term = np.exp(-2.0 * (np.pi ** 2) * np.sum((diff ** 2) * (stds[q] ** 2), axis=-1))
        cos_term = np.cos(2.0 * np.pi * np.sum(diff * means[q], axis=-1))
        K += float(weights[q]) * exp_term * cos_term
    return K


def make_two_view_s_curve(
    n_samples=500,
    n_observed_dims=100,
    latent_dim=2,
    noise_mean=5.0,
    noise_std=0.5,
    seed=8,
    sm_components=5,
    normalize=True,
):
    if latent_dim != 2:
        raise ValueError("The Section 4.1 synthetic S-curve uses latent_dim=2.")

    rng = np.random.RandomState(seed)
    X, labels = make_s_curve(n_samples, random_state=rng)
    X = np.delete(X, obj=1, axis=1)
    X = X / np.std(X, axis=0)
    order = labels.argsort()
    X = X[order]
    labels = labels[order]

    K1 = _rbf_kernel(X, lengthscale=1.0)
    K2 = _sm_kernel(X, n_components=sm_components, seed=42) + _gibbs_kernel(X)

    F1 = rng.multivariate_normal(np.zeros(n_samples), K1, size=n_observed_dims).T
    F2 = rng.multivariate_normal(np.zeros(n_samples), K2, size=n_observed_dims).T
    Y1 = F1 + rng.normal(noise_mean, noise_std, size=F1.shape)
    Y2 = F2 + rng.normal(noise_mean, noise_std, size=F2.shape)

    if normalize:
        Y1 = Y1 / np.linalg.norm(Y1)
        Y2 = Y2 / np.linalg.norm(Y2)

    return SyntheticDataset(Y=[Y1, Y2], X=X, labels=labels, kernels=(K1, K2))

