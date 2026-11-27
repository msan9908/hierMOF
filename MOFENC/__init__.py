"""Report-selected latent-utility HierAE kept separate from legacy Encoder.

The existing :mod:`Encoder` package remains the default for old checkpoints.
This package contains the opt-in architecture from the leo-experiments branch.
"""

from .HierAE import HierAE

__all__ = ["HierAE"]
