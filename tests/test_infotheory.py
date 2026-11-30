import numpy as np
from infotheory import *


def close(a, b, tol=1e-6):
    assert abs(a - b) < tol, (a, b)


def test_entropy_basics():
    close(entropy([0.5, 0.5]), 1.0)
    close(entropy([1.0, 0.0]), 0.0)
    close(entropy(np.full(8, 1 / 8)), 3.0)
    close(binary_entropy(0.11), 0.4999, 1e-3)


def test_chain_rule_and_mi_identities():
    pxy = np.array([[0.4, 0.1], [0.1, 0.4]])
    px, py = marginals(pxy)
    close(joint_entropy(pxy), entropy(px) + conditional_entropy(pxy))
    close(mutual_information(pxy), entropy(px) + entropy(py) - joint_entropy(pxy))
    close(mutual_information(pxy), entropy(py) - conditional_entropy(pxy.T))


def test_independent_has_zero_mi():
    pxy = np.outer([0.3, 0.7], [0.6, 0.4])
    close(mutual_information(pxy), 0.0)


def test_kl_and_cross_entropy():
    p, q = [0.5, 0.5], [0.9, 0.1]
    assert kl_divergence(p, q) > 0
    close(kl_divergence(p, p), 0.0)
    close(cross_entropy(p, q), entropy(p) + kl_divergence(p, q))


def test_capacities():
    close(bsc_capacity(0.0), 1.0)
    close(bsc_capacity(0.5), 0.0)
    close(bec_capacity(0.25), 0.75)
    close(gaussian_capacity(1.0), 1.0)
    for p in (0.05, 0.11, 0.3):
        c, q = blahut_arimoto(bsc_matrix(p))
        close(c, bsc_capacity(p), 1e-6)
        close(q[0], 0.5, 1e-4)
    for e in (0.1, 0.5):
        c, _ = blahut_arimoto(bec_matrix(e))
        close(c, 1 - e, 1e-6)


def test_z_channel_prefers_zeros():
    c, q = blahut_arimoto(z_matrix(0.5))
    assert q[0] > 0.5            # optimal input uses the reliable symbol more
    close(c, 0.3219, 1e-3)       # known value: log2(5/4)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
