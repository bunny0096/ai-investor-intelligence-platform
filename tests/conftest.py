"""Shared pytest setup: make ``backend/`` importable as top-level packages.

Backend modules use top-level package imports (``from chunking... import
...``) because the service runs with ``backend/`` as the working directory.
Tests import them as ``backend.<pkg>.<module>`` (namespace packages from the
repo root), so both layouts must be resolvable at the same time.
"""

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND_DIR = str(Path(__file__).resolve().parents[1] / "backend")
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)
