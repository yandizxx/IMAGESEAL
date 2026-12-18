"""Package version metadata."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

try:
    __version__ = _pkg_version("imageseal")
except PackageNotFoundError:
    __version__ = "1.7.2"
