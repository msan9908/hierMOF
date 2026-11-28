"""Current hierMOF linker encoder, with lazy imports for CPU data preparation.

The separate :mod:`Encoder` model remains available for historical checkpoints.
"""

__all__ = ["HierAE"]


def __getattr__(name):
    if name != "HierAE":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from .HierAE import HierAE
    globals()[name] = HierAE
    return HierAE
