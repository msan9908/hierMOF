#!/usr/bin/env python3
"""Train one MOFENC linker encoder.

This is the canonical command-line entry point for the MOFENC linker model.
The implementation lives in ``MOFENC.train``. Use
``run_mofenc_experiments.py`` to prepare and train the three standard data
combinations and compare their latent spaces.
"""

from __future__ import annotations

from MOFENC.train import main


if __name__ == "__main__":
    raise SystemExit(main())
