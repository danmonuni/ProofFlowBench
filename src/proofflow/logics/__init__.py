"""Logic backends.  Importing this package registers all of them."""

from __future__ import annotations

from . import datalog, el, horn  # noqa: F401

__all__ = ["datalog", "el", "horn"]
