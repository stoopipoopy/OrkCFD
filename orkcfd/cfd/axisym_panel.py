"""Ring-source panel kernels for axisymmetric potential flow: conical-frustum panels, influence matrices, solve
and induced velocity at arbitrary meridional points (all in the incompressible, beta-scaled frame).

Each panel carries a constant source strength sigma per unit area; it is integrated as a stack of ring sources
(complete elliptic integrals K, E) with Gauss–Legendre quadrature along the panel.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ellipe, ellipk

from orkcfd.model import AnalysisCancelled, CancelCheck

GAUSS_ORDER = 4
_GAUSS_NODES, _GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(GAUSS_ORDER)
MAX_PAIRS_PER_CHUNK = 2_000_000       # point-panel pairs evaluated per vectorized chunk (SPEC §5.3b)
NEAR_FIELD_PANEL_LENGTHS = 4.0        # field points closer than this (in panel lengths) get full Gauss quadrature
_AXIS_EPS = 1e-12                     # radius below which a field point is treated as on the axis
_MAX_PARAMETER = 1.0 - 1e-14          # elliptic parameter cap (field point on a ring)


@dataclass(frozen=True, eq=False)
class PanelGeometry:
    """Straight meridional panels (conical frusta) between consecutive (x, r) nodes."""

    x0: np.ndarray
    r0: np.ndarray
    x1: np.ndarray
    r1: np.ndarray

    @property
    def count(self) -> int:
        return len(self.x0)

    @property
    def length(self) -> np.ndarray:
        return np.hypot(self.x1 - self.x0, self.r1 - self.r0)

    @property
    def tangent(self) -> tuple[np.ndarray, np.ndarray]:
        length = self.length
        return (self.x1 - self.x0) / length, (self.r1 - self.r0) / length

    @property
    def normal(self) -> tuple[np.ndarray, np.ndarray]:
        """Outward normal for nodes ordered nose -> tail along the upper meridian."""
        tx, tr = self.tangent
        return -tr, tx

    @property
    def midpoint(self) -> tuple[np.ndarray, np.ndarray]:
        return 0.5 * (self.x0 + self.x1), 0.5 * (self.r0 + self.r1)

    def quadrature(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Gauss points (x, r) and weights (incl. panel length), each shaped (count, GAUSS_ORDER)."""
        fraction = 0.5 * (1.0 + _GAUSS_NODES)
        gx = self.x0[:, None] + fraction[None, :] * (self.x1 - self.x0)[:, None]
        gr = self.r0[:, None] + fraction[None, :] * (self.r1 - self.r0)[:, None]
        weights = 0.5 * self.length[:, None] * _GAUSS_WEIGHTS[None, :]
        return gx, gr, weights


def valid_panel_mask(x: np.ndarray, r: np.ndarray) -> np.ndarray:
    """True for node intervals of non-zero length (the panels kept by `panels_from_nodes`)."""
    return np.hypot(np.diff(x), np.diff(r)) > 0.0


def panels_from_nodes(x: np.ndarray, r: np.ndarray) -> PanelGeometry:
    """Panels between consecutive nodes, dropping zero-length ones."""
    x, r = np.asarray(x, dtype=float), np.asarray(r, dtype=float)
    keep = valid_panel_mask(x, r)
    return PanelGeometry(x0=x[:-1][keep], r0=r[:-1][keep], x1=x[1:][keep], r1=r[1:][keep])


def _ring_kernel(dx: np.ndarray, r: np.ndarray, ring_radius: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Broadcastable ring terms (axial, radial) with u = R/pi * axial and v = R/(2 pi r) * radial.

    axial = dx E(m) / (rho1 rho2^2);  radial = [K(m) + (r^2 - R^2 - dx^2) E(m) / rho2^2] / rho1,
    rho1^2 = dx^2 + (r + R)^2, rho2^2 = dx^2 + (r - R)^2, m = 4 r R / rho1^2. Written with in-place operations
    because this is the hot loop of the field evaluation.
    """
    dx_sq = dx * dx
    rho1_sq = dx_sq + (r + ring_radius) ** 2
    rho2_sq = dx_sq + (r - ring_radius) ** 2
    np.maximum(rho2_sq, 1e-30, out=rho2_sq)
    parameter = (4.0 * r * ring_radius) / rho1_sq
    np.minimum(parameter, _MAX_PARAMETER, out=parameter)
    inv_rho1 = np.sqrt(rho1_sq, out=rho1_sq)
    np.divide(1.0, inv_rho1, out=inv_rho1)
    e_over_rho2_sq = ellipe(parameter)
    np.divide(e_over_rho2_sq, rho2_sq, out=e_over_rho2_sq)
    axial = dx * e_over_rho2_sq
    axial *= inv_rho1
    np.subtract(r * r - ring_radius * ring_radius, dx_sq, out=dx_sq)
    dx_sq *= e_over_rho2_sq
    radial = ellipk(parameter, out=parameter)
    radial += dx_sq
    radial *= inv_rho1
    return axial, radial


def _radial_from_terms(radial_sum: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Divide summed radial terms by r, with zero radial velocity on the axis."""
    on_axis = r < _AXIS_EPS
    return np.where(on_axis, 0.0, radial_sum / np.where(on_axis, 1.0, r))


def ring_source_velocity(dx: np.ndarray, r: np.ndarray, ring_radius: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Velocity (u, v) at axial offset dx and radius r induced by a source ring of unit line density
    (equal-shaped arrays)."""
    axial, radial = _ring_kernel(dx, r, ring_radius)
    return ring_radius * axial / np.pi, _radial_from_terms(ring_radius * radial / (2.0 * np.pi), r)


def _panel_influence(points_x: np.ndarray, points_r: np.ndarray, panels: PanelGeometry) -> tuple[np.ndarray, np.ndarray]:
    """Velocity per unit sigma of every panel at every point: two arrays shaped (points, panels)."""
    gx, gr, weights = panels.quadrature()
    dx = points_x[:, None, None] - gx[None, :, :]
    r = np.broadcast_to(points_r[:, None, None], dx.shape)
    u, v = ring_source_velocity(dx, r, np.broadcast_to(gr[None, :, :], dx.shape))
    return np.sum(u * weights[None], axis=2), np.sum(v * weights[None], axis=2)


def influence_matrices(panels: PanelGeometry) -> tuple[np.ndarray, np.ndarray]:
    """Normal and tangential velocity at each control point per unit sigma of each panel.

    The self term adds sigma/2 to the normal velocity (outer side of the sheet); the tangential self term is the
    symmetric-quadrature value, whose 2D principal-value part cancels (SPEC §5.3b).
    """
    mid_x, mid_r = panels.midpoint
    u, v = _panel_influence(mid_x, mid_r, panels)
    nx, nr = panels.normal
    tx, tr = panels.tangent
    normal = u * nx[:, None] + v * nr[:, None]
    tangential = u * tx[:, None] + v * tr[:, None]
    normal[np.diag_indices(panels.count)] += 0.5
    return normal, tangential


def solve_source_strengths(panels: PanelGeometry) -> np.ndarray:
    """Source strengths per unit freestream giving zero normal flow for a unit axial freestream."""
    normal_matrix, _ = influence_matrices(panels)
    nx, _ = panels.normal
    return np.linalg.solve(normal_matrix, -nx)


def surface_perturbation(panels: PanelGeometry, sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Perturbation velocity (u, v) just outside each panel's control point (unit freestream)."""
    mid_x, mid_r = panels.midpoint
    u, v = _panel_influence(mid_x, mid_r, panels)
    nx, nr = panels.normal
    u_surface = u @ sigma + 0.5 * sigma * nx
    v_surface = v @ sigma + 0.5 * sigma * nr
    return u_surface, v_surface


def _near_field_correction(points_x: np.ndarray, points_r: np.ndarray, panels: PanelGeometry,
                           sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(Gauss - midpoint) velocity for point/panel pairs closer than NEAR_FIELD_PANEL_LENGTHS panel lengths."""
    mid_x, mid_r = panels.midpoint
    distance = np.hypot(points_x[:, None] - mid_x[None, :], points_r[:, None] - mid_r[None, :])
    point_index, panel_index = np.nonzero(distance < NEAR_FIELD_PANEL_LENGTHS * panels.length[None, :])
    du, dv = np.zeros_like(points_x), np.zeros_like(points_x)
    if point_index.size == 0:
        return du, dv
    gx, gr, weights = panels.quadrature()
    px, pr = points_x[point_index, None], points_r[point_index, None]
    u_gauss, v_gauss = ring_source_velocity(px - gx[panel_index], np.broadcast_to(pr, gr[panel_index].shape),
                                            gr[panel_index])
    u_mid, v_mid = ring_source_velocity(px[:, 0] - mid_x[panel_index], pr[:, 0], mid_r[panel_index])
    strength = sigma[panel_index]
    np.add.at(du, point_index, strength * (np.sum(u_gauss * weights[panel_index], axis=1)
                                           - u_mid * panels.length[panel_index]))
    np.add.at(dv, point_index, strength * (np.sum(v_gauss * weights[panel_index], axis=1)
                                           - v_mid * panels.length[panel_index]))
    return du, dv


def _chunk_velocity(points_x: np.ndarray, points_r: np.ndarray, panels: PanelGeometry,
                    sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Midpoint-ring velocity of every panel, corrected with Gauss quadrature for nearby panels."""
    mid_x, mid_r = panels.midpoint
    axial, radial = _ring_kernel(points_x[:, None] - mid_x[None, :], points_r[:, None], mid_r[None, :])
    ring_strength = sigma * panels.length * mid_r
    du, dv = _near_field_correction(points_x, points_r, panels, sigma)
    u = axial @ (ring_strength / np.pi)
    v = _radial_from_terms(radial @ (ring_strength / (2.0 * np.pi)), points_r)
    return u + du, v + dv


def induced_velocity(panels: PanelGeometry, sigma: np.ndarray, points_x: np.ndarray, points_r: np.ndarray,
                     cancel: CancelCheck | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Perturbation velocity at arbitrary points (1-D arrays), evaluated in chunks; cancel polled per chunk.

    Far panels use a single ring at the panel midpoint; panels within NEAR_FIELD_PANEL_LENGTHS use Gauss quadrature.
    """
    points_x, points_r = np.asarray(points_x, dtype=float), np.asarray(points_r, dtype=float)
    u_out, v_out = np.zeros_like(points_x), np.zeros_like(points_x)
    chunk = max(1, MAX_PAIRS_PER_CHUNK // panels.count)
    for start in range(0, len(points_x), chunk):
        if cancel is not None and cancel():
            raise AnalysisCancelled("flow field computation cancelled")
        part = slice(start, start + chunk)
        u_out[part], v_out[part] = _chunk_velocity(points_x[part], points_r[part], panels, sigma)
    return u_out, v_out
