"""Discrete memoryless channels and channel capacity.

A channel is a matrix W with W[x, y] = P(Y=y | X=x); every row sums to 1.
"""
from __future__ import annotations
import numpy as np
from .core import binary_entropy, mutual_information


def bsc_matrix(p: float) -> np.ndarray:
    """Binary symmetric channel: flips a bit with probability p."""
    return np.array([[1 - p, p], [p, 1 - p]])


def bec_matrix(eps: float) -> np.ndarray:
    """Binary erasure channel: outputs {0, e, 1}; erases with probability eps."""
    return np.array([[1 - eps, eps, 0.0], [0.0, eps, 1 - eps]])


def z_matrix(p: float) -> np.ndarray:
    """Z-channel: a 0 is always received correctly, a 1 flips to 0 with probability p."""
    return np.array([[1.0, 0.0], [p, 1 - p]])


def bsc_capacity(p: float) -> float:
    """C = 1 - H_b(p)  bits per channel use."""
    return 1.0 - binary_entropy(p)


def bec_capacity(eps: float) -> float:
    """C = 1 - eps  bits per channel use."""
    return 1.0 - eps


def gaussian_capacity(snr: float, bandwidth: float = 1.0) -> float:
    """Shannon-Hartley: C = B log2(1 + SNR).  snr is a linear ratio (not dB)."""
    return bandwidth * np.log2(1.0 + snr)


def channel_mutual_information(px, W, base: float = 2) -> float:
    """I(X;Y) when the input has distribution px and the channel is W."""
    px = np.asarray(px, dtype=float)
    return mutual_information(px[:, None] * np.asarray(W), base)


def blahut_arimoto(W, tol: float = 1e-12, max_iter: int = 100_000):
    """Capacity of any discrete memoryless channel.

    Alternately re-estimates the input distribution q(x):
        q(x) <- q(x) * exp( D(W[x,:] || p_out) )  / normaliser
    Returns (capacity_in_bits, optimal_input_distribution).
    """
    W = np.asarray(W, dtype=float)
    n = W.shape[0]
    q = np.full(n, 1.0 / n)
    cap = 0.0
    for _ in range(max_iter):
        p_out = q @ W
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(W > 0, W / p_out[None, :], 1.0)
            d = np.where(W > 0, W * np.log(ratio), 0.0).sum(axis=1)  # nats
        new_cap = np.log(q @ np.exp(d))
        q = q * np.exp(d)
        q /= q.sum()
        if abs(new_cap - cap) < tol:
            cap = new_cap
            break
        cap = new_cap
    return float(cap / np.log(2)), q
