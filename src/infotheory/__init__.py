"""infotheory: a small, readable library that accompanies the tutorial."""
from .core import (
    self_information, entropy, binary_entropy, joint_entropy,
    conditional_entropy, kl_divergence, cross_entropy,
    mutual_information, marginals,
)
from .channels import (
    bsc_matrix, bec_matrix, z_matrix, bsc_capacity, bec_capacity,
    blahut_arimoto, gaussian_capacity, channel_mutual_information,
)

__all__ = [n for n in dir() if not n.startswith("_")]
