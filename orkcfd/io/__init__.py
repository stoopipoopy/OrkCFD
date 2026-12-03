"""OpenRocket .ork input: `load_ork(path)` parses geometry and simulations into an OrkDocument.

The optional OpenRocket bridge (`orkcfd.io.openrocket_bridge`) is deliberately not imported here.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from orkcfd.io.ork_archive import OrkFormatError, parse_ork_root, read_ork_xml
from orkcfd.io.ork_rocket import parse_rocket
from orkcfd.io.ork_simulations import parse_simulations
from orkcfd.model.flight import OrkDocument

__all__ = ["OrkFormatError", "load_ork"]

logger = logging.getLogger(__name__)


def load_ork(path: str | Path) -> OrkDocument:
    """Load an .ork file (zip, gzip or plain XML); raises OrkFormatError for unreadable or non-ork files."""
    path = Path(path)
    root = parse_ork_root(read_ork_xml(path), path)
    rocket, rocket_warnings = parse_rocket(root)
    simulations, simulation_warnings = parse_simulations(root)
    warnings = rocket_warnings + simulation_warnings
    for warning in warnings:
        logger.warning("%s: %s", path.name, warning)
    return OrkDocument(path=path, rocket=rocket, simulations=simulations, warnings=warnings,
                       content_sha256=_file_sha256(path))


def _file_sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise OrkFormatError(f"cannot read {path.name}: {error}") from error
