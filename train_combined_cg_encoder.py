#!/usr/bin/env python3
"""Compatibility entry point for ``python -m MOFENC.prepare_corpus``."""

import sys

from MOFENC import prepare_corpus


if __name__ == "__main__":
    raise SystemExit(prepare_corpus.main())

# Keep legacy imports bound to the same implementation and module globals.
sys.modules[__name__] = prepare_corpus
