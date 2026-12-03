"""Display preparation for flow fields: rescale a keyframe to the slider time, mirror/crop slices, zoom presets."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from orkcfd.model.flow import FieldSlice, FlowCondition, FlowResult, WakeRegion

ZOOM_PRESETS = ("full", "nose", "fins_base")


@dataclass(frozen=True)
class FieldView:
    """Slices of one keyframe as they should be displayed at the requested time."""

    slices: tuple[FieldSlice, ...]
    condition: FlowCondition        # freestream used for display (slider time, or the keyframe itself)
    title: str
    greyed: bool                    # True outside the simulated window (pad / recovery)
    steady: bool

    def slice(self, plane: str) -> FieldSlice | None:
        return next((s for s in self.slices if s.plane == plane), None)


def is_steady_result(result: FlowResult) -> bool:
    """Steady CFD results sit at t = 0; flight keyframes lie inside the ascent window (V ≥ 5 m/s, so t > 0)."""
    return result.condition.time <= 0.0


def rescaled_view(result: FlowResult, display: FlowCondition | None) -> FieldView:
    """Rescale the keyframe to `display` (velocities × V(t)/V_kf, p = p∞(t) + q(t)·Cp).

    `display=None` means: steady result → shown as is; flight keyframe → caller is outside the simulated window
    (pad/recovery), so the keyframe is shown greyed.
    """
    keyframe = result.condition
    steady = is_steady_result(result)
    if display is None:
        greyed = not steady
        return FieldView(result.fields, keyframe, _title(result, None, steady, greyed), greyed, steady)
    slices = tuple(_rescale_slice(s, keyframe, display) for s in result.fields)
    return FieldView(slices, display, _title(result, display, steady, False), False, steady)


def _rescale_slice(field: FieldSlice, keyframe: FlowCondition, display: FlowCondition) -> FieldSlice:
    """Similarity rescaling at constant Cp (the keyframe's Mach bin is kept)."""
    scale = display.velocity / keyframe.velocity if keyframe.velocity > 0 else 1.0
    speed = field.speed * scale
    return dataclasses.replace(
        field, u1=field.u1 * scale, u2=field.u2 * scale, speed=speed,
        pressure=display.pressure + display.dynamic_pressure * field.cp,
        local_mach=speed / display.speed_of_sound)


def _title(result: FlowResult, display: FlowCondition | None, steady: bool, greyed: bool) -> str:
    keyframe = result.condition
    if steady:
        return f"steady CFD at V = {keyframe.velocity:.1f} m/s (M = {keyframe.mach:.2f})"
    keyframe_text = f"keyframe t = {keyframe.time:.2f} s, M = {keyframe.mach:.2f}"
    if greyed or display is None:
        return f"outside simulated window ({keyframe_text})"
    return f"t = {display.time:.2f} s · V = {display.velocity:.0f} m/s · M = {display.mach:.2f} ({keyframe_text})"


# ---------------------------------------------------------------------------------------------- slice geometry
def is_half_plane(field: FieldSlice) -> bool:
    """Meridional slices computed for r ≥ 0 only (axisymmetric) need mirroring for display."""
    return field.plane == "meridional" and field.coord2[0] >= -1e-12


def mirror_half_plane(field: FieldSlice) -> FieldSlice:
    """Mirror an r ≥ 0 slice to ±r; outlines[0] becomes the closed body polygon, fin outlines are duplicated."""
    if not is_half_plane(field):
        return field
    spacing = field.coord2[1] - field.coord2[0] if len(field.coord2) > 1 else 1.0
    skip = 1 if abs(field.coord2[0]) < 1e-9 * max(abs(spacing), 1e-12) else 0
    def stack(values, flip_sign=False):
        mirrored = values[skip:][::-1]
        return np.concatenate([-mirrored if flip_sign else mirrored, values], axis=0)
    return dataclasses.replace(
        field, coord2=stack(field.coord2, True), u1=stack(field.u1), u2=stack(field.u2, True),
        speed=stack(field.speed), cp=stack(field.cp), pressure=stack(field.pressure),
        local_mach=stack(field.local_mach), solid=stack(field.solid), wake=stack(field.wake),
        outlines=_mirror_outlines(field.outlines))


def _mirror_outlines(outlines: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
    if not outlines:
        return ()
    flip = np.array([1.0, -1.0])
    body = np.asarray(outlines[0], dtype=float)
    closed_body = np.vstack([body, (body * flip)[::-1]])
    fins = [np.asarray(fin, dtype=float) for fin in outlines[1:]]
    return (closed_body, *fins, *(fin * flip for fin in fins))


def crop_slice(field: FieldSlice, xlim: tuple[float, float], ylim: tuple[float, float]) -> FieldSlice:
    """Sub-grid covering the limits (plus one cell); stays uniform so streamplot still works."""
    keep1 = _index_window(field.coord1, xlim)
    keep2 = _index_window(field.coord2, ylim)
    if keep1.stop - keep1.start < 2 or keep2.stop - keep2.start < 2:
        return field
    def sub(values):
        return values[keep2, keep1]
    return dataclasses.replace(
        field, coord1=field.coord1[keep1], coord2=field.coord2[keep2], u1=sub(field.u1), u2=sub(field.u2),
        speed=sub(field.speed), cp=sub(field.cp), pressure=sub(field.pressure),
        local_mach=sub(field.local_mach), solid=sub(field.solid), wake=sub(field.wake))


def _index_window(coord: np.ndarray, limits: tuple[float, float]) -> slice:
    low = max(int(np.searchsorted(coord, limits[0])) - 1, 0)
    high = min(int(np.searchsorted(coord, limits[1])) + 1, len(coord))
    return slice(low, high)


def body_extent(field: FieldSlice) -> tuple[float, float, float]:
    """(x_nose, x_base, max_radius) from the body outline, else from the solid mask, else the grid."""
    if field.outlines:
        body = np.asarray(field.outlines[0], dtype=float)
        return float(body[:, 0].min()), float(body[:, 0].max()), float(np.abs(body[:, 1]).max())
    if field.solid.any():
        rows, cols = np.nonzero(field.solid)
        return (float(field.coord1[cols].min()), float(field.coord1[cols].max()),
                float(np.abs(field.coord2[rows]).max()))
    span = field.coord1[-1] - field.coord1[0]
    return float(field.coord1[0] + 0.2 * span), float(field.coord1[-1] - 0.2 * span), 0.05 * span


def zoom_limits(field: FieldSlice, wake: WakeRegion, zoom: str) -> tuple[tuple[float, float], tuple[float, float]]:
    """Axis limits for a zoom preset on a (mirrored) meridional slice; close-ups are meant for equal aspect."""
    if zoom not in ZOOM_PRESETS:
        raise ValueError(f"unknown zoom preset {zoom!r}; expected one of {ZOOM_PRESETS}")
    full_x = (float(field.coord1[0]), float(field.coord1[-1]))
    full_y = (float(field.coord2[0]), float(field.coord2[-1]))
    if zoom == "full":
        return full_x, full_y
    x_nose, x_base, radius = body_extent(field)
    length = x_base - x_nose
    if zoom == "nose":
        xlim = (x_nose - 0.08 * length, x_nose + 0.35 * length)
    else:
        xlim = (x_base - 0.38 * length, x_base + max(wake.length, 0.0) + 0.12 * length)
    half_height = 0.22 * (xlim[1] - xlim[0])
    return _clip(xlim, full_x), _clip((-half_height, half_height), full_y)


def _clip(limits: tuple[float, float], bounds: tuple[float, float]) -> tuple[float, float]:
    return max(limits[0], bounds[0]), min(limits[1], bounds[1])


def field_values(field: FieldSlice, attr: str, offset: float = 0.0) -> np.ma.MaskedArray:
    """Scalar values (minus `offset`, e.g. p∞ for gauge pressure) with solid cells and non-finite values masked."""
    values = np.asarray(getattr(field, attr), dtype=float) - offset
    return np.ma.masked_where(field.solid | ~np.isfinite(values), values)
