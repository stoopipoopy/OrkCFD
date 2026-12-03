"""Rocket -> CFD body profile: geometry-dependent base-wake region, cosine-clustered meridian nodes, fin chords.

Shared by both solvers (SPEC §5.3a.1). Shape formulas come only from `model.geometry`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from orkcfd.cfd import empirical
from orkcfd.model.flow import SolverSettings, WakeRegion
from orkcfd.model.geometry import BodySection, FinSet, Rocket

WAKE_OUTLINE_POINTS = 41        # points of the stored WakeRegion closure outline
_FINE_SAMPLES = 400             # dense samples per curved segment before arc-length re-spacing
_MIN_SEGMENT_PANELS = 2


# ---------------------------------------------------------------------------------------------------------------
# Wake region
# ---------------------------------------------------------------------------------------------------------------

def _is_steep_boattail(section: BodySection) -> bool:
    """True for a converging transition whose mean half-angle exceeds the boattail separation angle."""
    if section.kind != "transition" or section.r_aft >= section.r_fore or section.length <= 0.0:
        return False
    half_angle = np.degrees(np.arctan((section.r_fore - section.r_aft) / section.length))
    return bool(half_angle > empirical.BOATTAIL_SEPARATION_ANGLE_DEG)


def body_slope_at(rocket: Rocket, x: float, side: str = "fore") -> float:
    """dr/dx of the body just upstream ("fore") or downstream ("aft") of absolute x."""
    step = 1e-5 * max(rocket.length, 1e-6)
    lo, hi = (x - step, x) if side == "fore" else (x, x + step)
    lo, hi = max(lo, rocket.x_start), min(hi, rocket.x_start + rocket.length)
    if hi <= lo:
        return 0.0
    section = _section_containing(rocket, 0.5 * (lo + hi))
    return float((section.radius_at(hi) - section.radius_at(lo)) / (hi - lo))


def _section_containing(rocket: Rocket, x: float) -> BodySection:
    for section in rocket.sections:
        if section.x_start <= x <= section.x_end:
            return section
    return rocket.sections[-1]


def _no_wake(x_end: float) -> WakeRegion:
    return WakeRegion(x_start=x_end, r_start=0.0, length=0.0, x=np.array([x_end]), r=np.array([0.0]),
                      separated_from="none")


def wake_closure(x_start: float, r_start: float, slope: float, length: float,
                 n: int = WAKE_OUTLINE_POINTS) -> tuple[np.ndarray, np.ndarray]:
    """Tangent-ogive closure from (x_start, r_start) with initial slope `slope` (<= 0) to (x_start + length, 0)."""
    angle = np.arctan(min(slope, 0.0))
    normal = np.array([np.sin(angle), -np.cos(angle)])     # points away from the arc's convex side
    chord = np.array([length, -r_start])
    projection = float(normal @ chord)
    xs = x_start + length * (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n)))
    if projection <= 1e-12:                                 # slope too steep for a tangent arc: straight cone
        return xs, r_start * (1.0 - (xs - x_start) / length)
    radius = float(chord @ chord) / (2.0 * projection)
    centre_x, centre_r = x_start + radius * normal[0], r_start + radius * normal[1]
    rs = centre_r + np.sqrt(np.maximum(radius**2 - (xs - centre_x) ** 2, 0.0))
    rs[-1] = 0.0
    return xs, np.maximum(rs, 0.0)


def wake_region(rocket: Rocket, settings: SolverSettings) -> WakeRegion:
    """Modelled separated base wake: none for a closed tail, from a steep boattail's start, else from the base."""
    x_end = rocket.x_start + rocket.length
    aft = rocket.sections[-1]
    if aft.r_aft < empirical.CLOSED_TAIL_RADIUS_FRACTION * rocket.max_radius:
        return _no_wake(x_end)
    if _is_steep_boattail(aft):
        x_start, r_start, origin = aft.x_start, aft.r_fore, "boattail"
    else:
        x_start, r_start, origin = x_end, aft.r_aft, "base"
    slope = body_slope_at(rocket, x_start, "fore")
    length = settings.wake_length_diameters * 2.0 * r_start
    x, r = wake_closure(x_start, r_start, slope, length)
    return WakeRegion(x_start=x_start, r_start=r_start, length=length, x=x, r=r, separated_from=origin)


# ---------------------------------------------------------------------------------------------------------------
# Meridian nodes
# ---------------------------------------------------------------------------------------------------------------

def _cosine_fractions(n: int) -> np.ndarray:
    """n + 1 fractions in [0, 1] clustered at both ends."""
    return 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n + 1))


def _section_polyline(section: BodySection, x_stop: float) -> np.ndarray:
    """Dense (x, r) samples of one section, truncated at x_stop; straight sections get just their end points."""
    x_end = min(section.x_end, x_stop)
    straight = section.r_fore == section.r_aft or section.shape.value == "conical"
    count = 2 if straight else _FINE_SAMPLES
    xs = section.x_start + (x_end - section.x_start) * _cosine_fractions(count - 1)
    return np.column_stack([xs, section.radius_at(xs)])


def _body_segments(rocket: Rocket, x_stop: float) -> list[np.ndarray]:
    """Polylines of the body up to x_stop: one per section plus radial faces at diameter steps and tips."""
    segments: list[np.ndarray] = []
    last_point = np.array([rocket.x_start, 0.0])
    for section in rocket.sections:
        if section.x_start >= x_stop - 1e-12:
            break
        line = _section_polyline(section, x_stop)
        if np.linalg.norm(line[0] - last_point) > 1e-9:
            segments.append(np.vstack([last_point, line[0]]))
        segments.append(line)
        last_point = line[-1]
    return segments


def radial_faces(rocket: Rocket, x_stop: float = np.inf) -> list[tuple[float, float, float]]:
    """(x, r_fore, r_aft) of every radial face of the body up to x_stop: a flat nose (body starting at r > 0) or a
    diameter step between sections. r_aft > r_fore is a forward-facing face, r_aft < r_fore a backward-facing
    step. Either way the face ends in (or starts at) a sharp convex corner where the flow separates."""
    faces = []
    for segment in _body_segments(rocket, x_stop):
        (x0, r0), (x1, r1) = segment[0], segment[-1]
        if len(segment) == 2 and abs(x1 - x0) <= 1e-12 and abs(r1 - r0) > 1e-12:
            faces.append((float(x0), float(r0), float(r1)))
    return faces


@dataclass(frozen=True)
class SharpCorner:
    """A sharp convex corner of the body outline where the flow always separates.

    `forward` corners end a forward-facing surface (flat face, blunt-cone shoulder, top of a forward step); the
    others start a backward-facing one (backward step, steep reducer). `height` is the radial extent of that
    surface, `length` the separation-bubble length behind the corner, and `x_upstream` (forward steps only) where
    the layer already separates ahead of the step.
    """

    x: float
    r: float
    height: float
    forward: bool
    length: float
    x_upstream: float | None


def _outline(rocket: Rocket) -> np.ndarray:
    """Body outline vertices (nose tip to base, no wake), without repeated points."""
    points = np.vstack(_body_segments(rocket, np.inf))
    keep = np.concatenate(([True], np.hypot(*np.diff(points, axis=0).T) > 1e-12))
    return points[keep]


def _corner_at(points: np.ndarray, k: int, forward: bool) -> SharpCorner:
    """SharpCorner at outline vertex k: the height is the monotone radial run ending (forward) or starting there."""
    j, step = k, (-1 if forward else 1)              # walk away from the corner while the radius keeps falling
    while 0 <= j + step < len(points) and points[j + step, 1] < points[j, 1] - 1e-12:
        j += step
    height = abs(float(points[k, 1] - points[j, 1]))
    if forward:
        x_up = float(points[j, 0]) - empirical.FORWARD_STEP_UPSTREAM_HEIGHTS * height if points[j, 1] > 1e-12 else None
        return SharpCorner(float(points[k, 0]), float(points[k, 1]), height, True,
                           empirical.FACE_REATTACHMENT_HEIGHTS * height, x_up)
    return SharpCorner(float(points[k, 0]), float(points[k, 1]), height, False,
                       empirical.STEP_REATTACHMENT_HEIGHTS * height, None)


def _outline_turns(rocket: Rocket) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(outline vertices, segment angles in deg, turn at each interior vertex in deg; > 0 = convex)."""
    points = _outline(rocket)
    delta = np.diff(points, axis=0)
    angle = np.degrees(np.arctan2(delta[:, 1], delta[:, 0]))
    return points, angle, angle[:-1] - angle[1:]


def sharp_corners(rocket: Rocket) -> tuple[SharpCorner, ...]:
    """Outline vertices where the surface turns away from the flow by more than `SHARP_CORNER_TURN_DEG`."""
    points, angle, turn = _outline_turns(rocket)
    forward = angle[:-1] + angle[1:] >= 0.0                # the forward-facing side makes most of the turn
    return tuple(_corner_at(points, k + 1, bool(forward[k]))
                 for k in np.flatnonzero(turn > empirical.SHARP_CORNER_TURN_DEG))


def rounded_corners(rocket: Rocket) -> tuple[tuple[float, float, bool], ...]:
    """(x, r, convex) of the boundary-layer-rounded corners: convex turns between `ATTACHED_CORNER_MIN_TURN_DEG`
    and the sharp-corner turn, and concave turns above `ATTACHED_CORNER_MIN_TURN_DEG`."""
    points, _, turn = _outline_turns(rocket)
    attached = (np.abs(turn) > empirical.ATTACHED_CORNER_MIN_TURN_DEG) & (turn <= empirical.SHARP_CORNER_TURN_DEG)
    return tuple((float(points[k + 1, 0]), float(points[k + 1, 1]), bool(turn[k] > 0.0))
                 for k in np.flatnonzero(attached))


def _first_station_after(x: np.ndarray, r: np.ndarray, corner: SharpCorner) -> int:
    """Index of the first station downstream of the corner (the nearest station decides by the local direction)."""
    nearest = int(np.argmin(np.hypot(x - corner.x, r - corner.r)))
    direction = np.array([np.gradient(x)[nearest], np.gradient(r)[nearest]]) if len(x) > 1 else np.array([1.0, 0.0])
    ahead = float(direction @ np.array([corner.x - x[nearest], corner.r - r[nearest]])) > 0.0
    return nearest + 1 if ahead else nearest


def corner_bubble(x: np.ndarray, r: np.ndarray, corner: SharpCorner) -> tuple[int, int, int | None] | None:
    """(bubble start, first station behind the corner, reattachment station or None) on a meridian of stations
    (x, r); None when the corner lies beyond the meridian. The start precedes the corner for a forward step."""
    x, r = np.asarray(x, dtype=float), np.asarray(r, dtype=float)
    after = _first_station_after(x, r, corner)
    if after >= len(x):
        return None
    start = after
    if corner.x_upstream is not None:
        ahead = np.flatnonzero(x[:after] >= corner.x_upstream)
        start = int(ahead[0]) if ahead.size else after
    beyond = np.flatnonzero(x[after:] >= corner.x + corner.length)
    reattach = max(after + int(beyond[0]), after + 1) if beyond.size else None
    return start, after, (reattach if reattach is None or reattach < len(x) else None)


def _closing_segment(last_point: np.ndarray) -> list[np.ndarray]:
    """Radial face down to the axis when a 'closed' tail still has a small non-zero radius."""
    if last_point[1] <= 1e-12:
        return []
    return [np.vstack([last_point, [last_point[0], 0.0]])]


def _arc_lengths(line: np.ndarray) -> np.ndarray:
    return np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))))


def _allocate_panels(lengths: np.ndarray, n_panels: int) -> np.ndarray:
    """Panels per segment proportional to length (largest remainder), at least _MIN_SEGMENT_PANELS each."""
    minimum = np.full(len(lengths), _MIN_SEGMENT_PANELS)
    spare = max(n_panels - int(minimum.sum()), 0)
    share = spare * lengths / max(lengths.sum(), 1e-300)
    counts = minimum + np.floor(share).astype(int)
    remainder_order = np.argsort(-(share - np.floor(share)))
    counts[remainder_order[: max(n_panels - int(counts.sum()), 0)]] += 1
    return counts


def _respace(line: np.ndarray, panels: int) -> np.ndarray:
    """panels + 1 cosine-clustered points along a polyline by arc length."""
    s = _arc_lengths(line)
    targets = s[-1] * _cosine_fractions(panels)
    return np.column_stack([np.interp(targets, s, line[:, 0]), np.interp(targets, s, line[:, 1])])


def meridian_nodes(rocket: Rocket, wake: WakeRegion, n_panels: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(x, r, is_wake_node) of n_panels + 1 nodes from the nose tip (r = 0) to the tail or the wake-closure tip.

    Nodes are cosine clustered within each section, radial face and the wake closure, so they concentrate at the
    nose, at diameter changes and at the base corner. Nodes after the wake start are flagged as wake nodes.
    """
    segments = _body_segments(rocket, wake.x_start)
    if wake.length > 0.0:
        wake_line = np.column_stack(wake_closure(wake.x_start, wake.r_start, body_slope_at(rocket, wake.x_start),
                                                 wake.length, _FINE_SAMPLES))
        segments.append(wake_line)
    else:
        segments += _closing_segment(segments[-1][-1])
    counts = _allocate_panels(np.array([_arc_lengths(seg)[-1] for seg in segments]), n_panels)
    pieces = [_respace(seg, count)[(0 if i == 0 else 1):] for i, (seg, count) in enumerate(zip(segments, counts))]
    nodes = np.vstack(pieces)
    n_wake = int(counts[-1]) if wake.length > 0.0 else 0
    is_wake = np.zeros(len(nodes), dtype=bool)
    if n_wake:
        is_wake[-n_wake:] = True
    return nodes[:, 0], np.maximum(nodes[:, 1], 0.0), is_wake


# ---------------------------------------------------------------------------------------------------------------
# Fin planform helpers
# ---------------------------------------------------------------------------------------------------------------

def fin_chord_extent(fin_set: FinSet, span_y: float) -> tuple[float, float]:
    """(x_lead, x_trail) fin-local chordwise extent of the planform at height span_y (0 above the tip)."""
    points = np.asarray(fin_set.points, dtype=float)
    crossings = []
    for (x0, y0), (x1, y1) in zip(points, np.roll(points, -1, axis=0)):
        if min(y0, y1) <= span_y <= max(y0, y1) and y0 != y1:
            crossings.append(x0 + (span_y - y0) * (x1 - x0) / (y1 - y0))
    if len(crossings) < 2:
        return 0.0, 0.0
    return float(min(crossings)), float(max(crossings))


def fin_chord_at(fin_set: FinSet, span_y: float) -> float:
    """Chord length of the fin planform at height span_y above the root."""
    lead, trail = fin_chord_extent(fin_set, span_y)
    return trail - lead


def fin_leading_edge_sweep(fin_set: FinSet) -> float:
    """Mean leading-edge sweep angle (rad) from the root leading edge to just below the tip."""
    if fin_set.span <= 0.0:
        return 0.0
    near_tip = 0.98 * fin_set.span
    root_lead, _ = fin_chord_extent(fin_set, 0.0)
    tip_lead, _ = fin_chord_extent(fin_set, near_tip)
    return float(np.arctan2(tip_lead - root_lead, near_tip))
