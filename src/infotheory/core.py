"""Entropy, KL divergence and mutual information for discrete distributions.

All logarithms are base 2 by default, so results are in *bits*.
Use base=np.e for nats.
"""
from __future__ import annotations
import numpy as np


def _log(x, base):
    return np.log(x) / np.log(base)


def _check_dist(p, name="p"):
    p = np.asarray(p, dtype=float)
    if np.any(p < -1e-12):
        raise ValueError(f"{name} has negative entries")
    if not np.isclose(p.sum(), 1.0, atol=1e-8):
        raise ValueError(f"{name} must sum to 1 (got {p.sum():.6f})")
    return np.clip(p, 0.0, 1.0)


def self_information(p: float, base: float = 2) -> float:
    """Surprise of an event with probability p:  I(p) = -log p."""
    if p <= 0 or p > 1:
        raise ValueError("p must be in (0, 1]")
    return float(-_log(p, base))


def entropy(p, base: float = 2) -> float:
    """Shannon entropy H(X) = -sum p log p   (0 log 0 := 0)."""
    p = _check_dist(p).ravel()
    nz = p[p > 0]
    return float(-(nz * _log(nz, base)).sum())


def binary_entropy(p: float, base: float = 2) -> float:
    """H_b(p) = -p log p - (1-p) log(1-p)."""
    return entropy([p, 1 - p], base)


def marginals(pxy):
    """Return (p_x, p_y) from a joint distribution matrix (rows = X, cols = Y)."""
    pxy = _check_dist(pxy, "pxy")
    return pxy.sum(axis=1), pxy.sum(axis=0)


def joint_entropy(pxy, base: float = 2) -> float:
    """H(X, Y) = -sum p(x,y) log p(x,y)."""
    return entropy(np.asarray(pxy).ravel(), base)


def conditional_entropy(pxy, base: float = 2) -> float:
    """H(Y | X) = H(X, Y) - H(X)   (chain rule). Rows of pxy are X."""
    px, _ = marginals(pxy)
    return joint_entropy(pxy, base) - entropy(px, base)


def kl_divergence(p, q, base: float = 2) -> float:
    """D(p || q) = sum p log(p/q). Infinite if q=0 where p>0."""
    p = _check_dist(p, "p").ravel()
    q = _check_dist(q, "q").ravel()
    mask = p > 0
    if np.any(q[mask] == 0):
        return float("inf")
    return float((p[mask] * _log(p[mask] / q[mask], base)).sum())


def cross_entropy(p, q, base: float = 2) -> float:
    """H(p, q) = H(p) + D(p || q): expected code length when coding p with a code built for q."""
    return entropy(p, base) + kl_divergence(p, q, base)


def mutual_information(pxy, base: float = 2) -> float:
    """I(X;Y) = D( p(x,y) || p(x)p(y) ) = H(X) + H(Y) - H(X,Y)."""
    pxy = _check_dist(pxy, "pxy")
    px, py = marginals(pxy)
    indep = np.outer(px, py)
    return kl_divergence(pxy.ravel(), indep.ravel(), base)
