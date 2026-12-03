"""Integral boundary layer along a body meridian: Thwaites (Mangler) laminar, Head/Ludwieg–Tillmann turbulent.

Also provides the mean flat-plate skin friction used for fin strips. Constants follow White, *Viscous Fluid Flow*
(3rd ed., §4.6 Thwaites, §6.8 Head's entrainment method) and Cebeci & Bradshaw (Head-shape inverse).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from orkcfd.cfd import empirical, profile
from orkcfd.model.flow import FlowCondition, MeridianVelocity, SolverSettings

THWAITES_COEFFICIENT = 0.45            # theta^2 Ue^6 r^2 / nu = 0.45 * int r^2 Ue^5 ds (Mangler-transformed)
LAMINAR_SEPARATION_LAMBDA = -0.09      # Thwaites separation criterion
TURBULENT_SEPARATION_SHAPE = 2.4       # Head's method: H above this means turbulent separation
TURBULENT_INITIAL_SHAPE = 1.4          # shape factor just after transition (and after reattachment)
# A separated layer can reattach once the edge flow decelerates by less than 2 % per maximum body radius
# (i.e. the adverse pressure gradient that caused separation has ended).
ADVERSE_GRADIENT_PER_RADIUS = 0.02
MIN_TURBULENT_H1 = 3.32                # Head's mass-flow shape factor H1 is > 3.3 by construction
_RADIUS_FLOOR_FRACTION = 1e-3          # avoids r -> 0 singularities at the nose tip
_VELOCITY_FLOOR_FRACTION = 1e-3        # avoids Ue -> 0 singularities at the stagnation point
_STAGNATION_REGION_VELOCITY_FRACTION = 0.5  # laminar separation ignored until Ue first reaches this share of its peak
_STEP_IN_THETAS = 20.0                 # turbulent marching sub-step <= this many momentum thicknesses
_MAX_SUBSTEPS = 40


@dataclass(frozen=True, eq=False)
class BoundaryLayerResult:
    """Boundary layer along a meridian (arrays per station); cf is based on the local edge dynamic pressure."""

    cf: np.ndarray
    theta: np.ndarray
    delta_star: np.ndarray
    separated: np.ndarray            # bool, True where the layer is separated (forced corner bubbles and
                                     # Head/Thwaites separations); a run ends where the layer reattaches
    x_transition: float | None       # None when the layer stays laminar


# ---------------------------------------------------------------------------------------------------------------
# Correlations
# ---------------------------------------------------------------------------------------------------------------

def compressibility_factor(mach: float) -> float:
    """Turbulent skin-friction compressibility factor (1 + 0.144 M^2)^-0.65."""
    return (1.0 + empirical.FRICTION_COMPRESSIBILITY_COEFFICIENT * mach**2) ** empirical.FRICTION_COMPRESSIBILITY_EXPONENT


def roughness_cf(roughness_height: float, length: float) -> float:
    """Roughness-limited skin friction 0.032 (eps/L)^0.2 (0 for a perfectly smooth surface)."""
    if roughness_height <= 0.0 or length <= 0.0:
        return 0.0
    return empirical.ROUGHNESS_CF_COEFFICIENT * (roughness_height / length) ** empirical.ROUGHNESS_CF_EXPONENT


def thwaites_shape_and_shear(lam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Thwaites H(lambda) and shear function l(lambda) (White's curve fits)."""
    lam = np.clip(lam, LAMINAR_SEPARATION_LAMBDA, 0.25)
    shape = np.where(lam >= 0.0, 2.61 - 3.75 * lam + 5.24 * lam**2, 2.088 + 0.0731 / (lam + 0.14))
    shear = (lam - LAMINAR_SEPARATION_LAMBDA) ** 0.62
    return shape, shear


def head_h1(shape: float) -> float:
    """Head's mass-flow shape factor H1(H)."""
    if shape <= 1.6:
        return 3.3 + 0.8234 * (shape - 1.1) ** -1.287
    return 3.3 + 1.5501 * (shape - 0.6778) ** -3.064


def head_shape(h1: float) -> float:
    """Inverse of `head_h1`: H(H1) (Cebeci & Bradshaw). H1 >= 5.3 corresponds to H <= 1.6."""
    h1 = max(h1, MIN_TURBULENT_H1)
    if h1 >= 5.3:
        return 1.1 + 0.86 * (h1 - 3.3) ** -0.777
    return 0.6778 + 1.1536 * (h1 - 3.3) ** -0.326


def ludwieg_tillmann_cf(shape: float, reynolds_theta: float) -> float:
    """Ludwieg–Tillmann turbulent skin friction."""
    return 0.246 * 10.0 ** (-0.678 * shape) * max(reynolds_theta, 1.0) ** -0.268


def mean_flat_plate_cf(reynolds_length: float, mach: float, transition_reynolds: float,
                       relative_roughness: float) -> float:
    """Mean skin friction of one face of a flat plate (Blasius laminar, Prandtl–Schlichting turbulent with a
    laminar run up to `transition_reynolds`), compressibility-corrected and roughness-limited."""
    re = max(reynolds_length, 1.0)
    if re <= transition_reynolds:
        smooth = 1.328 / math.sqrt(re)
    else:
        laminar_correction = transition_reynolds * (0.074 * transition_reynolds ** -0.2
                                                    - 1.328 / math.sqrt(transition_reynolds))
        smooth = (0.074 * re ** -0.2 - laminar_correction / re) * compressibility_factor(mach)
    return max(smooth, roughness_cf(relative_roughness, 1.0))


# ---------------------------------------------------------------------------------------------------------------
# Laminar part (vectorized Thwaites)
# ---------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class _Edge:
    """Edge-flow arrays along the meridian with singularity floors applied."""

    s: np.ndarray
    x: np.ndarray
    r: np.ndarray
    ue: np.ndarray
    nu: float
    mach: float
    cf_rough: float


def _edge_flow(meridian: MeridianVelocity, condition: FlowCondition, roughness_height: float) -> _Edge:
    s = np.asarray(meridian.s, dtype=float)
    r = np.maximum(np.asarray(meridian.r, dtype=float), _RADIUS_FLOOR_FRACTION * max(float(np.max(meridian.r)), 1e-9))
    ue = condition.velocity * np.maximum(np.asarray(meridian.velocity_ratio, dtype=float), _VELOCITY_FLOOR_FRACTION)
    length = float(s[-1] - s[0]) if len(s) else 0.0
    return _Edge(s=s, x=np.asarray(meridian.x, dtype=float), r=r, ue=ue,
                 nu=condition.dynamic_viscosity / condition.density, mach=condition.mach,
                 cf_rough=roughness_cf(roughness_height, length))


def _laminar(edge: _Edge) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Thwaites theta, H, cf and lambda at every station (as if the layer stayed laminar)."""
    integrand = edge.r**2 * edge.ue**5
    integral = np.concatenate(([0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(edge.s))))
    theta = np.sqrt(THWAITES_COEFFICIENT * edge.nu * integral / (edge.r**2 * edge.ue**6))
    if len(theta) > 1:
        theta[0] = theta[1]                    # finite stagnation-point limit
    ds = np.maximum(np.gradient(edge.s), 1e-12) if len(edge.s) > 1 else np.ones(1)
    due = np.gradient(edge.ue) / ds if len(edge.s) > 1 else np.zeros(1)
    lam = theta**2 * due / edge.nu
    shape, shear = thwaites_shape_and_shear(lam)
    cf = np.maximum(2.0 * edge.nu * shear / (edge.ue * np.maximum(theta, 1e-12)), edge.cf_rough)
    return theta, shape, cf, lam


def _transition_index(edge: _Edge, lam: np.ndarray, transition_reynolds: float) -> int | None:
    """First station where Re_s exceeds the transition Reynolds number or laminar separation occurs.

    Laminar separation is not tested inside the stagnation region (before Ue first reaches
    `_STAGNATION_REGION_VELOCITY_FRACTION` of its peak): there theta and dUe/ds are finite-difference noise
    around Ue -> 0, the layer is strongly accelerated, and Thwaites' lambda is meaningless.
    """
    reynolds_s = edge.ue * edge.s / edge.nu
    past_stagnation = np.maximum.accumulate(edge.ue) >= _STAGNATION_REGION_VELOCITY_FRACTION * float(np.max(edge.ue))
    trigger = (reynolds_s > transition_reynolds) | (past_stagnation & (lam < LAMINAR_SEPARATION_LAMBDA))
    trigger[0] = False
    hits = np.flatnonzero(trigger)
    return int(hits[0]) if hits.size else None


# ---------------------------------------------------------------------------------------------------------------
# Turbulent part (Head's entrainment method, RK2 marching)
# ---------------------------------------------------------------------------------------------------------------

def _turbulent_cf(edge: _Edge, shape: float, theta: float, ue: float) -> float:
    smooth = ludwieg_tillmann_cf(shape, ue * theta / edge.nu) * compressibility_factor(edge.mach)
    return max(smooth, edge.cf_rough)


def _turbulent_rates(edge: _Edge, state: tuple[float, float], ue: float, due: float, r: float,
                     dr: float) -> tuple[float, float]:
    """(dtheta/ds, dH1/ds) of the axisymmetric momentum integral and Head's entrainment equation.

    The transverse-curvature terms use the mean radius of the layer, r + delta*, rather than the wall radius:
    on a closing tail (r -> 0) the layer is no longer thin compared with r and the wall-radius form diverges.
    """
    theta, h1 = state
    shape = head_shape(h1)
    cf = _turbulent_cf(edge, shape, theta, ue)
    layer_radius = r + shape * theta
    dtheta = 0.5 * cf - (shape + 2.0) * theta * due / ue - theta * dr / layer_radius
    entrainment = 0.0306 * max(h1 - 3.0, 1e-6) ** -0.6169
    dh1 = entrainment / theta - h1 * (dr / layer_radius + due / ue + dtheta / theta)
    return dtheta, dh1


def _march_interval(edge: _Edge, state: tuple[float, float], i: int) -> tuple[float, float]:
    """Advance (theta, H1) from station i to i + 1 with RK2 sub-steps (edge data linear within the interval)."""
    h = float(edge.s[i + 1] - edge.s[i])
    if h <= 0.0:
        return state
    due, dr = (edge.ue[i + 1] - edge.ue[i]) / h, (edge.r[i + 1] - edge.r[i]) / h
    substeps = int(min(max(math.ceil(h / (_STEP_IN_THETAS * state[0])), 1), _MAX_SUBSTEPS))
    step = h / substeps
    theta, h1 = state
    for k in range(substeps):
        local = k * step
        ue0, r0 = edge.ue[i] + due * local, edge.r[i] + dr * local
        k1 = _turbulent_rates(edge, (theta, h1), ue0, due, r0, dr)
        mid = (theta + 0.5 * step * k1[0], h1 + 0.5 * step * k1[1])
        k2 = _turbulent_rates(edge, mid, ue0 + 0.5 * step * due, due, r0 + 0.5 * step * dr, dr)
        theta, h1 = max(theta + step * k2[0], 1e-9), max(h1 + step * k2[1], MIN_TURBULENT_H1)
    return theta, h1


Bubbles = dict[int, "int | None"]     # forced separation bubbles: first separated station -> reattachment station


def _march_attached(edge: _Edge, start: int, theta0: float, arrays: dict[str, np.ndarray],
                    bubbles: Bubbles) -> tuple[int, float] | None:
    """March an attached turbulent layer from `start`, filling cf/theta/delta_star in place.

    Returns (separation station, momentum thickness there) at Head separation or at the start of a forced bubble,
    or None when the layer stays attached to the end.
    """
    state = (theta0, head_h1(TURBULENT_INITIAL_SHAPE))
    for i in range(start, len(edge.s)):
        if i > start:
            state = _march_interval(edge, state, i - 1)
        shape = head_shape(state[1])
        if shape > TURBULENT_SEPARATION_SHAPE or (i > start and i in bubbles):
            return i, state[0]
        arrays["cf"][i] = _turbulent_cf(edge, shape, state[0], edge.ue[i])
        arrays["theta"][i] = state[0]
        arrays["delta_star"][i] = shape * state[0]
    return None


def _reattachment_index(edge: _Edge, separation: int) -> int | None:
    """Station where a separated layer reattaches, or None when it stays separated to the end of the body.

    The separated shear layer reattaches once the adverse pressure gradient has ended (fractional deceleration per
    maximum body radius below `ADVERSE_GRADIENT_PER_RADIUS`) and it has bridged `STEP_REATTACHMENT_HEIGHTS` times
    the radius lost since separation (backward-facing-step analogy). A boattail decelerating into the base never
    reattaches.
    """
    ds = np.maximum(np.diff(edge.s), 1e-12)
    deceleration = -np.diff(edge.ue) / ds * float(np.max(edge.r)) / edge.ue[:-1]
    eased = np.flatnonzero(deceleration[separation:] < ADVERSE_GRADIENT_PER_RADIUS)
    if not eased.size:
        return None
    end = separation + int(eased[0])
    step_height = max(float(edge.r[separation] - np.min(edge.r[separation:end + 1])), 0.0)
    bubble_end = edge.x[end] + empirical.STEP_REATTACHMENT_HEIGHTS * step_height
    beyond = np.flatnonzero(edge.x[end:] >= bubble_end)
    return max(end + int(beyond[0]), separation + 1) if beyond.size else None


def _forced_bubbles(meridian: MeridianVelocity, corners: Sequence[profile.SharpCorner]) -> Bubbles:
    """Separation bubbles of the sharp corners on this meridian as {first separated station: reattachment station}
    (None = separated to the end); overlapping bubbles are merged."""
    spans = sorted(span for span in (profile.corner_bubble(meridian.x, meridian.r, corner) for corner in corners)
                   if span is not None)
    merged: list[list[float]] = []
    for start, _, reattach in spans:
        stop = math.inf if reattach is None else reattach
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], stop)
        else:
            merged.append([start, stop])
    return {int(start): (None if stop == math.inf else int(stop)) for start, stop in merged}


def _mark_separated(arrays: dict[str, np.ndarray], first: int, stop: int, theta: float) -> None:
    arrays["separated"][first:stop] = True
    arrays["cf"][first:stop] = 0.0
    arrays["theta"][first:stop] = theta
    arrays["delta_star"][first:stop] = TURBULENT_SEPARATION_SHAPE * theta


def _extend_through_bubbles(bubbles: Bubbles, first: int, stop: int | None) -> int | None:
    """End of a separated run first..stop, extended to the reattachment of every forced bubble starting inside it
    (a layer that already separated ahead of a sharp corner stays separated until that corner's bubble closes)."""
    extended = True
    while extended and stop is not None:
        extended = False
        for bubble_start, bubble_stop in bubbles.items():
            if first <= bubble_start < stop and (bubble_stop is None or bubble_stop > stop):
                stop, extended = bubble_stop, True
                break
    return stop


def _turbulent(edge: _Edge, start: int | None, theta0: float, arrays: dict[str, np.ndarray],
               bubbles: Bubbles) -> None:
    """Turbulent layer from `start`: attached marches separated by separation bubbles (cf = 0, flagged). Each
    attached march restarts at reattachment from the momentum thickness at separation."""
    while start is not None and start < len(edge.s):
        if start in bubbles:
            first = start
        else:
            separation = _march_attached(edge, start, theta0, arrays, bubbles)
            if separation is None:
                return
            first, theta0 = separation
        start = bubbles[first] if first in bubbles else _reattachment_index(edge, first)
        start = _extend_through_bubbles(bubbles, first, start)
        _mark_separated(arrays, first, len(edge.s) if start is None else start, theta0)


def solve_boundary_layer(meridian: MeridianVelocity, condition: FlowCondition, roughness_height: float,
                         settings: SolverSettings,
                         sharp_corners: Sequence[profile.SharpCorner] = ()) -> BoundaryLayerResult:
    """Boundary layer along `meridian` (edge velocity V_inf * velocity_ratio, already at the condition's Mach).

    `sharp_corners` (see `profile.sharp_corners`) always separate the flow, independent of the (singular)
    potential-flow corner velocity; the layer reattaches turbulent one bubble length behind the corner and restarts
    from the momentum thickness at the bubble start (so theta and delta* stay bounded across the bubble).
    """
    edge = _edge_flow(meridian, condition, roughness_height)
    theta, shape, cf, lam = _laminar(edge)
    arrays = {"cf": cf.copy(), "theta": theta.copy(), "delta_star": shape * theta,
              "separated": np.zeros(len(edge.s), dtype=bool)}
    bubbles = _forced_bubbles(meridian, sharp_corners)
    start = _transition_index(edge, lam, settings.transition_reynolds)
    if bubbles and (start is None or min(bubbles) < start):
        start = min(bubbles)                   # a laminar layer separating at a corner reattaches turbulent
    if start is not None:
        _turbulent(edge, start, float(theta[start]), arrays, bubbles)
    x_transition = float(edge.x[start]) if start is not None else None
    return BoundaryLayerResult(cf=arrays["cf"], theta=arrays["theta"], delta_star=arrays["delta_star"],
                               separated=arrays["separated"], x_transition=x_transition)
