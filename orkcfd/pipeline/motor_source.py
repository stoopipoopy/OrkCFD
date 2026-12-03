"""Thrust curves for a motor configuration: bundled/user `.eng` files, else auto-exported from OpenRocket.

A missing curve never raises: it becomes an ERROR finding `MOTOR_CURVE_MISSING` naming the motor and the user motor
directory, so the analysis can continue (mass then falls back to the flight's Mass column when available).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from pathlib import Path

from orkcfd.io.openrocket_bridge import BridgeError, find_openrocket, run_bridge
from orkcfd.model import CancelCheck, Finding, MotorRef, OrkDocument, Severity
from orkcfd.physics import motors
from orkcfd.physics.motors import MotorNotFoundError, ThrustCurve, find_motor

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[float, str], None]
EXPORT_MESSAGE = "Exporting motor curves from OpenRocket…"


def curves_for(document: OrkDocument, config_id: str | None, cancel: CancelCheck | None = None,
               progress: ProgressCallback | None = None,
               motor_dir: Path | None = None) -> tuple[dict[str, ThrustCurve], list[Finding]]:
    """Thrust curves keyed by `MotorRef.designation` for one configuration, plus findings for missing curves.

    `motor_dir` (default `physics.motors.USER_MOTOR_DIR`) receives curves auto-exported by the OpenRocket bridge.
    Raises AnalysisCancelled if `cancel()` becomes true during the export (the subprocess is killed).
    """
    refs = _unique_motors(document.rocket.motors.get(config_id, ()) if config_id else ())
    motor_dir = Path(motor_dir) if motor_dir is not None else motors.USER_MOTOR_DIR
    curves, missing = _lookup(refs, motor_dir)
    export_error = None
    if missing and find_openrocket() is not None:
        export_error = _export_from_openrocket(document.path, motor_dir, cancel, progress)
        found, missing = _lookup(missing, motor_dir)
        curves.update(found)
    return curves, [_missing_finding(ref, motor_dir, export_error) for ref in missing]


def _unique_motors(refs: Sequence[MotorRef]) -> list[MotorRef]:
    """One reference per designation (curves are keyed by designation)."""
    unique: dict[str, MotorRef] = {}
    for ref in refs:
        unique.setdefault(ref.designation, ref)
    return list(unique.values())


def _lookup(refs: Sequence[MotorRef], motor_dir: Path) -> tuple[dict[str, ThrustCurve], list[MotorRef]]:
    """Split motors into found curves and still-missing references."""
    curves: dict[str, ThrustCurve] = {}
    missing: list[MotorRef] = []
    extra_dirs = () if motor_dir == motors.USER_MOTOR_DIR else (motor_dir,)   # user dir is always searched
    for ref in refs:
        try:
            curves[ref.designation] = find_motor(ref, extra_dirs=extra_dirs)
        except MotorNotFoundError:
            missing.append(ref)
    return curves, missing


def _export_from_openrocket(source: Path, motor_dir: Path, cancel: CancelCheck | None,
                            progress: ProgressCallback | None) -> str | None:
    """Run the bridge `motors` command into `motor_dir`; returns the error text on failure, None on success."""
    if progress is not None:
        progress(0.0, EXPORT_MESSAGE)
    try:
        motor_dir.mkdir(parents=True, exist_ok=True)
        run_bridge(["motors", str(source), str(motor_dir)], cancel)
    except (BridgeError, OSError) as error:
        logger.warning("OpenRocket motor export failed: %s", error)
        return str(error)
    if progress is not None:
        progress(1.0, "Motor curves exported")
    return None


def _missing_finding(ref: MotorRef, motor_dir: Path, export_error: str | None) -> Finding:
    detail = (f"No thrust curve found for {ref.manufacturer} {ref.designation}. Place a RASP .eng file for it in "
              f"{motor_dir} (or install OpenRocket 24.12+ to export it automatically).")
    if export_error:
        detail += f" OpenRocket export failed: {export_error}"
    return Finding("MOTOR_CURVE_MISSING", Severity.ERROR, f"Motor curve missing: {ref.designation}", detail)
