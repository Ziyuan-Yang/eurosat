"""Backward-compatible import path; new code should use :mod:`model`."""

try:
    from .model import *  # noqa: F401,F403
except ImportError:  # Support ``python src/train.py``.
    from model import *  # noqa: F401,F403
