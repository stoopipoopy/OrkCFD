"""Constant-source flat-quad panel kernels (Hess–Smith): influence coefficients, dense solve, induced velocity.

Exact source-quad velocity (edge logarithms + solid angle) near a panel, 2x2 Gauss quadrature further out and a
point source at the area centroid in the far field. Adjacent kernels are blended with a C1 smoothstep over a band
of panel diameters, so the field has no seams where the kernels hand over (otherwise every similar-sized body
panel would switch at the same stand-off and the small jumps would add up into a visible ring); work is done in
row blocks with cooperative cancel (SPEC §5.3c).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from orkcfd.model.analysis import AnalysisCancelled
from orkcfd.model.flow import CancelCheck

logger = logging.getLogger(__name__)

NEAR_BLEND_START_DIAMETERS = 2.0    # exact kernel only, closer than this many panel diameters
NEAR_FIELD_DIAMETERS = 2.5          # exact -> 2x2 Gauss blend ends here
QUADRATURE_BLEND_START_DIAMETERS = 4.0   # Gauss -> area-centroid point source blend starts here
QUADRATURE_FIELD_DIAMETERS = 5.0    # single area-centroid point source only, beyond this
MAX_PAIRS_PER_BLOCK = 1_000_000     # point-panel pairs evaluated per vectorized block (bounds memory)
COLLOCATION_OFFSET = 1e-6           # collocation points sit this fraction of a panel diameter outside the panel
_LOG_GUARD = 1e-12                  # relative floor of the edge-log denominator (point on an edge line)
_DISTANCE_SQ_FLOOR = 1e-60          # m^2; keeps r^-3 finite (such pairs are always near-field and replaced)
_FOUR_PI = 4.0 * np.pi
_GAUSS_ABSCISSAE = 0.5 + np.array([-0.5, 0.5]) / np.sqrt(3.0)   # 2-point Gauss-Legendre on [0, 1]


@dataclass(frozen=True, eq=False)
class PanelSet:
    """Geometry of N flat quads (degenerate triangles allowed) needed by the kernels."""

    corners: np.ndarray       # (N, 4, 3)
    centroid: np.ndarray      # (N, 3) area centroid
    normal: np.ndarray        # (N, 3) unit, from the vertex order (outward for the mesh convention)
    area: np.ndarray          # (N,)
    diameter: np.ndarray      # (N,) largest diagonal
    edge_length: np.ndarray   # (N, 4) edge k runs from corner k to corner k+1
    edge_normal: np.ndarray   # (N, 4, 3) in-plane outward unit normal of each edge
    gauss_points: np.ndarray  # (N, 4, 3) 2x2 Gauss points of the bilinear panel map
    gauss_weights: np.ndarray  # (N, 4) area weights of the Gauss points (sum = area)

    def __len__(self) -> int:
        return len(self.area)

    def collocation_points(self) -> np.ndarray:
        """Centroids moved a tiny distance along the outward normal (the outer side of each panel)."""
        return self.centroid + (COLLOCATION_OFFSET * self.diameter)[:, None] * self.normal


def panel_set(vertices: np.ndarray, quads: np.ndarray) -> PanelSet:
    """PanelSet of the quads (vertex order counter-clockwise seen from the outside)."""
    corners = vertices[quads]
    cross = np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
    double_area = np.linalg.norm(cross, axis=1)
    normal = cross / double_area[:, None]
    edges = np.roll(corners, -1, axis=1) - corners
    edge_length = np.linalg.norm(edges, axis=2)
    tangent = edges / np.maximum(edge_length, 1e-300)[..., None]
    edge_normal = np.cross(tangent, normal[:, None, :])
    diameter = np.maximum(np.linalg.norm(corners[:, 2] - corners[:, 0], axis=1),
                          np.linalg.norm(corners[:, 3] - corners[:, 1], axis=1))
    gauss_points, gauss_weights = _gauss_rule(corners)
    area = 0.5 * double_area
    centroid = (np.einsum("nk,nki->ni", gauss_weights, gauss_points)
                / np.maximum(gauss_weights.sum(axis=1), 1e-300)[:, None])   # exact centroid of the bilinear map
    return PanelSet(corners=corners, centroid=centroid, normal=normal, area=area, diameter=diameter,
                    edge_length=edge_length, edge_normal=edge_normal, gauss_points=gauss_points,
                    gauss_weights=gauss_weights)


def _gauss_rule(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2x2 Gauss points (N, 4, 3) and area weights (N, 4) of the bilinear map of each quad."""
    s, t = (grid.ravel() for grid in np.meshgrid(_GAUSS_ABSCISSAE, _GAUSS_ABSCISSAE))
    c0, c1, c2, c3 = (corners[:, k, None, :] for k in range(4))
    s, t = s[None, :, None], t[None, :, None]
    points = (1 - s) * (1 - t) * c0 + s * (1 - t) * c1 + s * t * c2 + (1 - s) * t * c3
    d_ds = (1 - t) * (c1 - c0) + t * (c2 - c3)
    d_dt = (1 - s) * (c3 - c0) + s * (c2 - c1)
    weights = 0.25 * np.linalg.norm(np.cross(d_ds, d_dt), axis=2)
    return points, weights


def check_cancel(cancel: CancelCheck | None) -> None:
    """Raise AnalysisCancelled when the cooperative cancel check fires."""
    if cancel is not None and cancel():
        raise AnalysisCancelled("3D panel solve cancelled")


# ---------------------------------------------------------------------------------------------------------------
# Kernels (velocity per unit source strength)
# ---------------------------------------------------------------------------------------------------------------

def _triangle_solid_angle(r1, r2, r3, d1, d2, d3) -> np.ndarray:
    """Signed solid angle (van Oosterom & Strackee 1983), positive when the point is on the normal side."""
    triple = np.einsum("mi,mi->m", r1, np.cross(r2, r3))
    denominator = (d1 * d2 * d3 + np.einsum("mi,mi->m", r1, r2) * d3 + np.einsum("mi,mi->m", r1, r3) * d2
                   + np.einsum("mi,mi->m", r2, r3) * d1)
    return -2.0 * np.arctan2(triple, denominator)


def exact_quad_velocity(points: np.ndarray, panels: PanelSet, index: np.ndarray) -> np.ndarray:
    """Exact velocity (M, 3) induced at points (M, 3) by unit-strength source quads panels[index].

    In-plane part: sum over edges of the outward edge normal times the edge log integral of 1/R;
    normal part: the solid angle subtended by the panel. Both divided by 4 pi.
    """
    rel = panels.corners[index] - points[:, None, :]
    dist = np.linalg.norm(rel, axis=2)
    dist_next = np.roll(dist, -1, axis=1)
    length = panels.edge_length[index]
    total = dist + dist_next
    guard = _LOG_GUARD * panels.diameter[index][:, None]
    edge_log = np.log((total + length) / np.maximum(total - length, guard))
    in_plane = np.einsum("mk,mki->mi", edge_log, panels.edge_normal[index])
    solid = (_triangle_solid_angle(rel[:, 0], rel[:, 1], rel[:, 2], dist[:, 0], dist[:, 1], dist[:, 2])
             + _triangle_solid_angle(rel[:, 0], rel[:, 2], rel[:, 3], dist[:, 0], dist[:, 2], dist[:, 3]))
    return (in_plane + solid[:, None] * panels.normal[index]) / _FOUR_PI


def gauss_quad_velocity(points: np.ndarray, panels: PanelSet, index: np.ndarray) -> np.ndarray:
    """Velocity (M, 3) at points (M, 3) from unit-strength source quads panels[index] by 2x2 Gauss quadrature."""
    offset = points[:, None, :] - panels.gauss_points[index]
    distance_sq = np.maximum(np.einsum("mki,mki->mk", offset, offset), _DISTANCE_SQ_FLOOR)
    weight = panels.gauss_weights[index] / (distance_sq * np.sqrt(distance_sq))
    return np.einsum("mk,mki->mi", weight, offset) / _FOUR_PI


def _ramp(rho: np.ndarray, start: float, end: float) -> np.ndarray:
    """C1 smoothstep rising from 0 at rho = start to 1 at rho = end."""
    t = np.clip((rho - start) / (end - start), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _select(pairs: tuple, factor: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The (point, panel, factor) subset of the candidate pairs with a non-zero blend factor."""
    keep = factor > 0.0
    return pairs[0][keep], pairs[1][keep], factor[keep]


def _kernel_split(points: np.ndarray, panels: PanelSet) -> tuple[np.ndarray, tuple, tuple]:
    """Blended point-source weights area / (4 pi r^3) (P, N) plus the exact and Gauss (point, panel, factor) pairs.

    Distances come from |p|^2 + |c|^2 - 2 p.c (one matrix product) so no (P, N, 3) offset array is formed;
    the far field then reduces to p * sum_j w_j - sum_j w_j c_j. One dense test picks the candidate pairs
    closer than QUADRATURE_FIELD_DIAMETERS; the blend factors (summing to one per pair, smooth across the
    blend bands so the field has no switch-over seams) are evaluated on those candidates only.
    """
    distance_sq = points @ (-2.0 * panels.centroid.T)
    distance_sq += np.einsum("pi,pi->p", points, points)[:, None]
    distance_sq += np.einsum("ni,ni->n", panels.centroid, panels.centroid)[None, :]
    np.maximum(distance_sq, _DISTANCE_SQ_FLOOR, out=distance_sq)
    candidates = np.nonzero(distance_sq < (QUADRATURE_FIELD_DIAMETERS * panels.diameter[None, :]) ** 2)
    rho = np.sqrt(distance_sq[candidates]) / panels.diameter[candidates[1]]
    exact_factor = 1.0 - _ramp(rho, NEAR_BLEND_START_DIAMETERS, NEAR_FIELD_DIAMETERS)
    point_factor = _ramp(rho, QUADRATURE_BLEND_START_DIAMETERS, QUADRATURE_FIELD_DIAMETERS)
    weight = np.sqrt(distance_sq)
    weight *= distance_sq
    np.divide((panels.area / _FOUR_PI)[None, :], weight, out=weight)
    weight[candidates] *= point_factor
    return weight, _select(candidates, exact_factor), _select(candidates, 1.0 - exact_factor - point_factor)


def _pair_velocities(points: np.ndarray, panels: PanelSet, exact: tuple,
                     gauss: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(point index, panel index, blended unit-strength velocity) of the exact and Gauss pairs (may repeat)."""
    exact_point, exact_panel, exact_factor = exact
    gauss_point, gauss_panel, gauss_factor = gauss
    velocity = np.concatenate([exact_quad_velocity(points[exact_point], panels, exact_panel) * exact_factor[:, None],
                               gauss_quad_velocity(points[gauss_point], panels, gauss_panel) * gauss_factor[:, None]])
    return np.concatenate([exact_point, gauss_point]), np.concatenate([exact_panel, gauss_panel]), velocity


def _row_blocks(n_points: int, n_panels: int):
    """Slices of point rows so that each block has at most MAX_PAIRS_PER_BLOCK point-panel pairs."""
    rows = max(1, MAX_PAIRS_PER_BLOCK // max(n_panels, 1))
    for start in range(0, n_points, rows):
        yield slice(start, min(start + rows, n_points))


# ---------------------------------------------------------------------------------------------------------------
# Solve and induced velocity
# ---------------------------------------------------------------------------------------------------------------

def normal_influence_matrix(panels: PanelSet, cancel: CancelCheck | None = None) -> np.ndarray:
    """A[i, j] = normal velocity at collocation point i induced by unit source on panel j (self term = 1/2)."""
    points = panels.collocation_points()
    matrix = np.empty((len(panels), len(panels)))
    for block in _row_blocks(len(points), len(panels)):
        check_cancel(cancel)
        block_points, block_normals = points[block], panels.normal[block]
        weight, exact, gauss = _kernel_split(block_points, panels)
        normal_offset = np.einsum("pi,pi->p", block_normals, block_points)[:, None] - block_normals @ panels.centroid.T
        rows = weight * normal_offset
        pair_point, pair_panel, velocity = _pair_velocities(block_points, panels, exact, gauss)
        flat = pair_point * len(panels) + pair_panel
        rows += np.bincount(flat, weights=np.einsum("mi,mi->m", velocity, block_normals[pair_point]),
                            minlength=rows.size).reshape(rows.shape)
        matrix[block] = rows
    return matrix


def solve_source_strengths(panels: PanelSet, freestream: np.ndarray = np.array([1.0, 0.0, 0.0]),
                           cancel: CancelCheck | None = None) -> np.ndarray:
    """Source strengths giving zero normal flow on every panel for the given (unit) freestream."""
    matrix = normal_influence_matrix(panels, cancel)
    check_cancel(cancel)
    return np.linalg.solve(matrix, -panels.normal @ freestream)


def induced_velocity(points: np.ndarray, panels: PanelSet, sigma: np.ndarray,
                     cancel: CancelCheck | None = None) -> np.ndarray:
    """Perturbation velocity (P, 3) per unit freestream at points (P, 3) from source strengths sigma."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    velocity = np.zeros_like(points)
    for block in _row_blocks(len(points), len(panels)):
        check_cancel(cancel)
        velocity[block] = _induced_block(points[block], panels, sigma)
    return velocity


def _induced_block(points: np.ndarray, panels: PanelSet, sigma: np.ndarray) -> np.ndarray:
    """Velocity (P, 3) at points from all panels: matrix-form point sources plus near/band pair corrections."""
    weight, exact, gauss = _kernel_split(points, panels)
    weight *= sigma[None, :]
    velocity = points * weight.sum(axis=1)[:, None] - weight @ panels.centroid
    pair_point, pair_panel, pair_velocity = _pair_velocities(points, panels, exact, gauss)
    pair_velocity *= sigma[pair_panel, None]
    for axis in range(3):
        velocity[:, axis] += np.bincount(pair_point, weights=pair_velocity[:, axis], minlength=len(points))
    return velocity
