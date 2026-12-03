"""Rocket motor thrust curves: RASP .eng parsing, motor lookup and propellant mass loss.

Propellant consumption follows OpenRocket's model: mass burned is proportional to the impulse delivered so far.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from orkcfd.model.geometry import MotorRef

logger = logging.getLogger(__name__)

BUNDLED_MOTOR_DIR = Path(__file__).resolve().parent.parent / "data" / "motors"
USER_MOTOR_DIR = Path.home() / ".orkcfd" / "motors"

MILLIMETRES_PER_METRE = 1000.0
_RASP_HEADER_FIELDS = 7          # designation dia_mm len_mm delays prop_kg total_kg manufacturer
_DESIGNATION_PREFIXES = ("HP-",)  # AeroTech "high power" prefix that thrust-curve files often omit

# Common RASP manufacturer abbreviations -> canonical (upper-case) names.
_MANUFACTURER_ALIASES = {
    "A": "AEROTECH", "AT": "AEROTECH", "AEROTECH": "AEROTECH", "RCS": "AEROTECH",
    "C": "CESARONI", "CTI": "CESARONI", "CESARONI": "CESARONI", "CESARONITECHNOLOGY": "CESARONI",
    "ES": "ESTES", "ESTES": "ESTES", "LOKI": "LOKI", "LOKIRESEARCH": "LOKI",
}


class MotorFileError(ValueError):
    """A RASP .eng file is malformed."""


class MotorNotFoundError(LookupError):
    """No thrust curve matches a motor reference."""


@dataclass(frozen=True, eq=False)
class ThrustCurve:
    """Thrust curve of one motor; ``time`` is measured from ignition (s), thrust in N, masses in kg."""

    designation: str
    manufacturer: str
    diameter: float
    length: float
    time: np.ndarray
    thrust: np.ndarray
    propellant_mass: float
    total_mass: float

    def __post_init__(self) -> None:
        time = np.asarray(self.time, dtype=np.float64)
        thrust = np.asarray(self.thrust, dtype=np.float64)
        if time.ndim != 1 or time.shape != thrust.shape or time.size < 2:
            raise MotorFileError(f"{self.designation}: thrust curve needs >= 2 matching (t, F) points")
        if np.any(np.diff(time) < 0.0):
            raise MotorFileError(f"{self.designation}: thrust curve times must not decrease")
        object.__setattr__(self, "time", time)
        object.__setattr__(self, "thrust", thrust)
        object.__setattr__(self, "_cumulative", _cumulative_trapezoid(time, thrust))

    @property
    def burnout_mass(self) -> float:
        return self.total_mass - self.propellant_mass

    @property
    def burn_time(self) -> float:
        return float(self.time[-1])

    @property
    def total_impulse(self) -> float:
        return float(self._cumulative[-1])

    @property
    def average_thrust(self) -> float:
        return self.total_impulse / self.burn_time if self.burn_time > 0.0 else 0.0

    def thrust_at(self, t: float | np.ndarray) -> float | np.ndarray:
        """Thrust (N) at time ``t`` after ignition; zero before ignition and after burnout."""
        return _scalar_or_array(np.interp(t, self.time, self.thrust, left=0.0, right=0.0), t)

    def cumulative_impulse(self, t: float | np.ndarray) -> float | np.ndarray:
        """Impulse (N·s) delivered from ignition up to ``t`` (exact for the piecewise-linear curve)."""
        t_arr = np.clip(np.asarray(t, dtype=np.float64), self.time[0], self.time[-1])
        index = np.clip(np.searchsorted(self.time, t_arr, side="right") - 1, 0, self.time.size - 2)
        t0, t1 = self.time[index], self.time[index + 1]
        f0, f1 = self.thrust[index], self.thrust[index + 1]
        span = np.where(t1 > t0, t1 - t0, 1.0)
        dt = t_arr - t0
        f_at = f0 + (f1 - f0) * dt / span
        impulse = self._cumulative[index] + 0.5 * (f0 + f_at) * dt
        return _scalar_or_array(impulse, t)

    def propellant_remaining(self, t: float | np.ndarray) -> float | np.ndarray:
        """Propellant mass (kg) left at ``t`` after ignition: ``m_prop · (1 − I(t)/I_total)`` (OpenRocket)."""
        if self.total_impulse <= 0.0:
            fraction_used = np.where(np.asarray(t, dtype=np.float64) >= self.burn_time, 1.0, 0.0)
        else:
            fraction_used = np.asarray(self.cumulative_impulse(t)) / self.total_impulse
        return _scalar_or_array(self.propellant_mass * (1.0 - fraction_used), t)

    def motor_mass_at(self, t: float | np.ndarray) -> float | np.ndarray:
        """Total motor mass (kg) at ``t`` after ignition (casing + remaining propellant)."""
        return _scalar_or_array(self.burnout_mass + np.asarray(self.propellant_remaining(t)), t)


def _cumulative_trapezoid(time: np.ndarray, thrust: np.ndarray) -> np.ndarray:
    steps = 0.5 * (thrust[1:] + thrust[:-1]) * np.diff(time)
    return np.concatenate(([0.0], np.cumsum(steps)))


def _scalar_or_array(values: np.ndarray, like: float | np.ndarray) -> float | np.ndarray:
    return float(values) if np.ndim(like) == 0 else np.asarray(values, dtype=np.float64)


# --------------------------------------------------------------------------------------------------- RASP parsing

def parse_eng(text: str, source: str = "<text>") -> list[ThrustCurve]:
    """Parse every motor in RASP .eng text (``;`` comments, header line, then ``t F`` pairs per motor)."""
    curves: list[ThrustCurve] = []
    header: list[str] | None = None
    points: list[tuple[float, float]] = []
    for line_number, line in _content_lines(text):
        fields = line.split()
        if _is_header(fields):
            if header is not None:
                curves.append(_build_curve(header, points, source))
            header, points = fields, []
        elif header is None:
            raise MotorFileError(f"{source}:{line_number}: data before RASP header line")
        else:
            points.append(_parse_point(fields, source, line_number))
    if header is not None:
        curves.append(_build_curve(header, points, source))
    if not curves:
        raise MotorFileError(f"{source}: no motor found in RASP file")
    return curves


def load_eng(path: str | Path) -> ThrustCurve:
    """Load the (first) motor of a RASP .eng file."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as error:
        raise MotorFileError(f"cannot read motor file {path}: {error}") from error
    return parse_eng(text, source=str(path))[0]


def _content_lines(text: str) -> Iterator[tuple[int, str]]:
    for line_number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split(";", 1)[0].strip()
        if line:
            yield line_number, line


def _is_header(fields: list[str]) -> bool:
    if len(fields) < _RASP_HEADER_FIELDS:
        return False
    try:
        float(fields[0])
    except ValueError:
        return True
    return False


def _parse_point(fields: list[str], source: str, line_number: int) -> tuple[float, float]:
    try:
        return float(fields[0]), float(fields[1])
    except (ValueError, IndexError) as error:
        raise MotorFileError(f"{source}:{line_number}: expected 't F' pair, got {' '.join(fields)!r}") from error


def _build_curve(header: list[str], points: list[tuple[float, float]], source: str) -> ThrustCurve:
    designation = header[0]
    try:
        diameter_mm, length_mm = float(header[1]), float(header[2])
        propellant_mass, total_mass = float(header[4]), float(header[5])
    except ValueError as error:
        raise MotorFileError(f"{source}: bad RASP header for {designation}: {' '.join(header)!r}") from error
    if not points:
        raise MotorFileError(f"{source}: motor {designation} has no thrust points")
    time, thrust = _complete_curve(points)
    return ThrustCurve(designation=designation, manufacturer=" ".join(header[6:]),
                       diameter=diameter_mm / MILLIMETRES_PER_METRE, length=length_mm / MILLIMETRES_PER_METRE,
                       time=time, thrust=thrust, propellant_mass=propellant_mass, total_mass=total_mass)


def _complete_curve(points: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Add the implicit (0, 0) start and (t_end, 0) end points that RASP files may omit (as OpenRocket does)."""
    time = [t for t, _ in points]
    thrust = [f for _, f in points]
    if time[0] > 0.0:
        time.insert(0, 0.0)
        thrust.insert(0, 0.0)
    if thrust[-1] != 0.0:
        time.append(time[-1])
        thrust.append(0.0)
    return np.array(time), np.array(thrust)


# --------------------------------------------------------------------------------------------------- motor lookup

def normalize_designation(designation: str) -> str:
    """Upper-case designation without whitespace (exact-match key)."""
    return "".join(designation.upper().split())


def relaxed_designation(designation: str) -> str:
    """Designation with the ``HP-`` prefix and any ``_XXX`` suffix removed (fallback match key)."""
    name = normalize_designation(designation)
    for prefix in _DESIGNATION_PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name.split("_", 1)[0]


def normalize_manufacturer(manufacturer: str) -> str:
    key = "".join(ch for ch in manufacturer.upper() if ch.isalnum())
    return _MANUFACTURER_ALIASES.get(key, key)


def motor_search_dirs(extra_dirs: Sequence[Path] = ()) -> list[Path]:
    """Directories searched for .eng files, in priority order: bundled, user, extra."""
    return [BUNDLED_MOTOR_DIR, USER_MOTOR_DIR, *(Path(d) for d in extra_dirs)]


def iter_available_curves(extra_dirs: Sequence[Path] = ()) -> Iterator[ThrustCurve]:
    """Yield every motor in every readable .eng file of the search directories (bad files are logged, skipped)."""
    for directory in motor_search_dirs(extra_dirs):
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.eng"), key=lambda p: p.name.lower()):
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
                yield from parse_eng(text, source=str(path))
            except (OSError, MotorFileError) as error:
                logger.warning("skipping motor file %s: %s", path, error)


def find_motor(ref: MotorRef, extra_dirs: Sequence[Path] = ()) -> ThrustCurve:
    """Thrust curve for ``ref``: exact designation match first, then relaxed; raises MotorNotFoundError."""
    manufacturer = normalize_manufacturer(ref.manufacturer)
    candidates = [c for c in iter_available_curves(extra_dirs)
                  if not manufacturer or normalize_manufacturer(c.manufacturer) == manufacturer]
    for key in (normalize_designation, relaxed_designation):
        wanted = key(ref.designation)
        for curve in candidates:
            if key(curve.designation) == wanted:
                logger.debug("motor %s %s matched %s", ref.manufacturer, ref.designation, curve.designation)
                return curve
    raise MotorNotFoundError(
        f"No thrust curve found for {ref.manufacturer} {ref.designation}. "
        f"Drop a RASP .eng file here: {USER_MOTOR_DIR}")
