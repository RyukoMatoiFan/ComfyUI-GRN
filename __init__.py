"""ComfyUI-GRN custom node package."""

from __future__ import annotations

import sys

from . import grn as _vendored_grn

# The upstream inference modules use their original absolute package imports.
sys.modules.setdefault("grn", _vendored_grn)

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
