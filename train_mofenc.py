#!/usr/bin/env python3
"""Train one MOFENC linker encoder.

This is the canonical command-line entry point for the hierMOF linker model.
The implementation lives in ``MOFENC.train``. Use
``python -m MOFENC.prepare_corpus`` to combine source linker catalogs.
"""

from __future__ import annotations

from MOFENC.train import main


if __name__ == "__main__":
    raise SystemExit(main())
