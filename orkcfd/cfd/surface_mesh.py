"""3D quad surface mesh of the rocket (body + wake closure, fins as closed thick plates) and fin placement helpers.

The single home of 3D fin placement: mesh generation, solid masks and fin section outlines all use it (SPEC §5.3c).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from orkcfd.cfd import profile
from orkcfd.model.flow import SolverSettings, WakeRegion
from orkcfd.model.geometry import FinSet, Rocket

FIN_EDGE_ROUND_PANELS = 3      # facets around each half-round leading/trailing edge (square edges -> radius t/2)
FIN_TIP_ROUND_STATIONS = 3     # extra spanwise stations rounding the fin tip with radius t/2
MIN_SECTION_CHORD_THICKNESSES = 2.0  # fin sections are at least this many thicknesses long (pointed tips)
_MIN_QUAD_AREA_FRACTION = 1e-12  # quads smaller than this fraction of length^2 are degenerate and dropped
_TIP_SPAN_FRACTION = 1.0 - 1e-6  # chord extents are sampled just below the tip so pointed tips stay defined


@dataclass(frozen=True)
class FinStripGeometry:
    """One spanwise strip of a fin (the strip index of `RocketMesh.fin_strip`)."""

    fin_set_index: int
    span_y: float
    chord: float
    width: float


@dataclass(frozen=True, eq=False)
class RocketMesh:
    """Physical (unscaled) quad mesh with per-quad bookkeeping; quads are ordered so normals point outward."""

    vertices: np.ndarray            # (V, 3) x, y, z
    quads: np.ndarray               # (N, 4) vertex indices
    is_fin: np.ndarray              # (N,) bool
    is_wake: np.ndarray             # (N,) bool, wake-closure body panels
    fin_set: np.ndarray             # (N,) fin-set index, -1 on the body
    fin_number: np.ndarray          # (N,) fin number within its set, -1 on the body
    fin_strip: np.ndarray           # (N,) index into `strips`, -1 on the body
    body_row: np.ndarray            # (N,) axial panel index along the meridian, -1 on fins
    body_column: np.ndarray         # (N,) circumferential column index, -1 on fins
    node_x: np.ndarray              # meridian node x (body rows are between node i and i + 1)
    node_r: np.ndarray
    row_is_wake: np.ndarray         # (n_rows,) bool
    n_circumferential: int
    phase: float                    # angle of the first circumferential mesh line (aligned with fin 0)
    strips: tuple[FinStripGeometry, ...]

    def scaled_vertices(self, beta: float) -> np.ndarray:
        """Göthert affine body: lateral coordinates (y, z) multiplied by beta, x unchanged."""
        return self.vertices * np.array([1.0, beta, beta])


# ---------------------------------------------------------------------------------------------------------------
# Fin placement helpers
# ---------------------------------------------------------------------------------------------------------------

def fin_angles(fin_set: FinSet) -> np.ndarray:
    """Roll angle (about +x, measured from +y towards +z) of every fin of the set."""
    return fin_set.base_angle + 2.0 * np.pi * np.arange(fin_set.count) / max(fin_set.count, 1)


def fin_root_radius(rocket: Rocket, fin_set: FinSet) -> float:
    """Radius of the body surface at the fin root (the file's parent radius, else the body radius at mid-root)."""
    if fin_set.body_radius > 0.0:
        return float(fin_set.body_radius)
    return float(rocket.radius_at(fin_set.x_root_le + 0.5 * fin_set.root_chord))


def radial_frame(angle: float) -> tuple[np.ndarray, np.ndarray]:
    """(e_radial, e_tangential) unit vectors of the meridian plane at roll angle `angle`."""
    return (np.array([0.0, np.cos(angle), np.sin(angle)]), np.array([0.0, -np.sin(angle), np.cos(angle)]))


def _inside_polygon(px: np.ndarray, py: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Even-odd point-in-polygon test, vectorized over points."""
    inside = np.zeros(np.shape(px), dtype=bool)
    for (x0, y0), (x1, y1) in zip(polygon, np.roll(polygon, -1, axis=0)):
        if y0 == y1:
            continue
        straddles = (y0 > py) != (y1 > py)
        x_cross = x0 + (py - y0) * (x1 - x0) / (y1 - y0)
        inside ^= straddles & (px < x_cross)
    return inside


def fin_solid_mask(rocket: Rocket, points: np.ndarray, tolerance: float = 0.0) -> np.ndarray:
    """True where physical points (..., 3) lie inside any fin (half-thickness at least `tolerance`)."""
    solid = np.zeros(points.shape[:-1], dtype=bool)
    for fin_set in rocket.fin_sets:
        polygon = np.asarray(fin_set.points, dtype=float)
        root_radius = fin_root_radius(rocket, fin_set)
        half_thickness = max(0.5 * fin_set.thickness, tolerance)
        for angle in fin_angles(fin_set):
            e_radial, e_tangential = radial_frame(angle)
            span = points @ e_radial - root_radius
            across = points @ e_tangential
            chordwise = points[..., 0] - fin_set.x_root_le
            solid |= (np.abs(across) <= half_thickness) & _inside_polygon(chordwise, span, polygon)
    return solid


def fin_planform_polygon(rocket: Rocket, fin_set: FinSet, angle: float) -> np.ndarray:
    """Closed (n + 1, 3) mid-thickness planform polygon of the fin at roll angle `angle`."""
    polygon = np.asarray(fin_set.points, dtype=float)
    e_radial, _ = radial_frame(angle)
    radius = fin_root_radius(rocket, fin_set) + polygon[:, 1]
    points = np.outer(radius, e_radial)
    points[:, 0] = fin_set.x_root_le + polygon[:, 0]
    return np.vstack([points, points[:1]])


def fin_span_extent(fin_set: FinSet, x_local: float) -> tuple[float, float] | None:
    """(y_low, y_high) of the planform cut by the chordwise station x_local (fin-local), None if outside."""
    polygon = np.asarray(fin_set.points, dtype=float)
    crossings = []
    for (x0, y0), (x1, y1) in zip(polygon, np.roll(polygon, -1, axis=0)):
        if min(x0, x1) <= x_local <= max(x0, x1) and x0 != x1:
            crossings.append(y0 + (x_local - x0) * (y1 - y0) / (x1 - x0))
    if len(crossings) < 2:
        return None
    return float(min(crossings)), float(max(crossings))


def fin_cross_section(rocket: Rocket, fin_set: FinSet, angle: float, x: float) -> np.ndarray | None:
    """Closed (5, 2) rectangle (y, z) of the fin section at absolute station x, or None if x misses the fin."""
    extent = fin_span_extent(fin_set, x - fin_set.x_root_le)
    if extent is None:
        return None
    root_radius = fin_root_radius(rocket, fin_set)
    e_radial, e_tangential = radial_frame(angle)
    half = 0.5 * fin_set.thickness
    corners = [(extent[0], -half), (extent[1], -half), (extent[1], half), (extent[0], half), (extent[0], -half)]
    return np.array([(root_radius + y) * e_radial[1:] + z * e_tangential[1:] for y, z in corners])


# ---------------------------------------------------------------------------------------------------------------
# Body mesh
# ---------------------------------------------------------------------------------------------------------------

def circumferential_layout(rocket: Rocket, settings: SolverSettings) -> tuple[int, float]:
    """(column count, phase): count rounded up to a multiple of the first fin count so fin roots lie on mesh lines."""
    if not rocket.fin_sets:
        return max(settings.mesh_circumferential, 4), 0.0
    fins = max(rocket.fin_sets[0].count, 1)
    count = int(np.ceil(max(settings.mesh_circumferential, 4) / fins) * fins)
    return count, float(rocket.fin_sets[0].base_angle)


def _body_grid(node_x: np.ndarray, node_r: np.ndarray, n_circ: int, phase: float) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (rings of n_circ points per node) and outward-ordered quads (row-major: row, column)."""
    angles = phase + 2.0 * np.pi * np.arange(n_circ) / n_circ
    vertices = np.stack([np.repeat(node_x, n_circ), np.outer(node_r, np.cos(angles)).ravel(),
                         np.outer(node_r, np.sin(angles)).ravel()], axis=1)
    rows, cols = np.meshgrid(np.arange(len(node_x) - 1), np.arange(n_circ), indexing="ij")
    nxt = (cols + 1) % n_circ
    quads = np.stack([rows * n_circ + cols, rows * n_circ + nxt, (rows + 1) * n_circ + nxt,
                      (rows + 1) * n_circ + cols], axis=-1).reshape(-1, 4)
    return vertices, quads


# ---------------------------------------------------------------------------------------------------------------
# Fin mesh
# ---------------------------------------------------------------------------------------------------------------

def _cosine_spacing(n: int) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n + 1))


def _section_contour(lead: float, trail: float, half_thickness: float, n_face: int) -> np.ndarray:
    """Closed (x, z) contour of a flat plate with half-round edges: upper face LE->TE, TE round, lower, LE round."""
    radius = min(half_thickness, 0.5 * max(trail - lead, 0.0))
    face_x = lead + radius + (trail - lead - 2.0 * radius) * _cosine_spacing(n_face)
    round_angles = np.pi * np.arange(1, FIN_EDGE_ROUND_PANELS) / FIN_EDGE_ROUND_PANELS
    te_angles, le_angles = 0.5 * np.pi - round_angles, -0.5 * np.pi - round_angles
    parts = [
        np.column_stack([face_x, np.full_like(face_x, half_thickness)]),
        np.column_stack([trail - radius + radius * np.cos(te_angles), half_thickness * np.sin(te_angles)]),
        np.column_stack([face_x[::-1], np.full_like(face_x, -half_thickness)]),
        np.column_stack([lead + radius + radius * np.cos(le_angles), half_thickness * np.sin(le_angles)]),
    ]
    return np.vstack(parts)


def _fin_stations(fin_set: FinSet, n_span: int) -> tuple[np.ndarray, np.ndarray]:
    """Spanwise station heights and half-thickness per station (main stations, then the rounded tip)."""
    span = fin_set.span
    tip_round = min(0.5 * fin_set.thickness, 0.5 * span)
    main = (span - tip_round) * np.arange(n_span + 1) / n_span
    theta = 0.5 * np.pi * np.arange(1, FIN_TIP_ROUND_STATIONS + 1) / FIN_TIP_ROUND_STATIONS
    heights = np.concatenate([main, main[-1] + tip_round * np.sin(theta)])
    half = 0.5 * fin_set.thickness * np.concatenate([np.ones(n_span + 1), np.cos(theta)])
    return heights, np.maximum(half, 0.0)


def _fin_strips(fin_set: FinSet, set_index: int, heights: np.ndarray, n_span: int) -> list[FinStripGeometry]:
    """Spanwise strips over the main stations; the rounded tip is merged into the outermost strip."""
    edges = heights[: n_span + 1].copy()
    edges[-1] = fin_set.span
    strips = []
    for low, high in zip(edges[:-1], edges[1:]):
        mid = 0.5 * (low + high)
        strips.append(FinStripGeometry(set_index, mid, profile.fin_chord_at(fin_set, mid), high - low))
    return strips


def _widened_chord(lead: float, trail: float, minimum: float) -> tuple[float, float]:
    """Chord extent widened symmetrically to at least `minimum` (pointed tips would give sliver face panels)."""
    deficit = 0.5 * max(minimum - (trail - lead), 0.0)
    return lead - deficit, trail + deficit


def _fin_local_grid(fin_set: FinSet, heights: np.ndarray, half: np.ndarray, n_face: int) -> np.ndarray:
    """(stations, contour, 3) fin-local points: (x from root LE, height above root, across-thickness offset)."""
    sample = np.minimum(heights, fin_set.span * _TIP_SPAN_FRACTION)
    min_chord = MIN_SECTION_CHORD_THICKNESSES * fin_set.thickness
    grid = []
    for height, sample_y, half_thickness in zip(heights, sample, half):
        lead, trail = _widened_chord(*profile.fin_chord_extent(fin_set, sample_y), min_chord)
        contour = _section_contour(lead, trail, half_thickness, n_face)
        grid.append(np.column_stack([contour[:, 0], np.full(len(contour), height), contour[:, 1]]))
    return np.array(grid)


def _structured_quads(n_stations: int, n_contour: int, offset: int) -> tuple[np.ndarray, np.ndarray]:
    """Quads of a (station x closed contour) grid, ordered (j,c),(j,c+1),(j+1,c+1),(j+1,c); also station index."""
    stations, contour = np.meshgrid(np.arange(n_stations - 1), np.arange(n_contour), indexing="ij")
    nxt = (contour + 1) % n_contour
    quads = np.stack([stations * n_contour + contour, stations * n_contour + nxt,
                      (stations + 1) * n_contour + nxt, (stations + 1) * n_contour + contour], axis=-1)
    return quads.reshape(-1, 4) + offset, stations.ravel()


def _place_fin(local: np.ndarray, rocket: Rocket, fin_set: FinSet, angle: float) -> np.ndarray:
    """Map fin-local grid points to physical (x, y, z) for the fin at roll angle `angle`."""
    e_radial, e_tangential = radial_frame(angle)
    flat = local.reshape(-1, 3)
    radius = fin_root_radius(rocket, fin_set) + flat[:, 1]
    points = np.outer(radius, e_radial) + np.outer(flat[:, 2], e_tangential)
    points[:, 0] = fin_set.x_root_le + flat[:, 0]
    return points


# ---------------------------------------------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------------------------------------------

class _MeshBuilder:
    """Accumulates vertex/quad blocks with per-quad tags."""

    def __init__(self) -> None:
        self.vertices: list[np.ndarray] = []
        self.quads: list[np.ndarray] = []
        self.tags: dict[str, list[np.ndarray]] = {key: [] for key in
                                                   ("is_wake", "fin_set", "fin_number", "fin_strip", "row", "column")}
        self.vertex_count = 0

    def add(self, vertices: np.ndarray, quads: np.ndarray, **tags: np.ndarray) -> None:
        self.vertices.append(vertices)
        self.quads.append(quads + self.vertex_count)
        self.vertex_count += len(vertices)
        for key, values in self.tags.items():
            values.append(np.broadcast_to(tags[key], (len(quads),)))

    def arrays(self) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        return (np.vstack(self.vertices), np.vstack(self.quads),
                {key: np.concatenate(values) for key, values in self.tags.items()})


def _add_body(builder: _MeshBuilder, node_x, node_r, row_is_wake, n_circ: int, phase: float) -> None:
    vertices, quads = _body_grid(node_x, node_r, n_circ, phase)
    rows = np.repeat(np.arange(len(node_x) - 1), n_circ)
    columns = np.tile(np.arange(n_circ), len(node_x) - 1)
    builder.add(vertices, quads, is_wake=row_is_wake[rows], fin_set=-1, fin_number=-1, fin_strip=-1,
                row=rows, column=columns)


def _add_fins(builder: _MeshBuilder, rocket: Rocket, settings: SolverSettings) -> list[FinStripGeometry]:
    strips: list[FinStripGeometry] = []
    for set_index, fin_set in enumerate(rocket.fin_sets):
        if fin_set.span <= 0.0 or fin_set.count <= 0:
            continue
        n_span = max(settings.fin_spanwise, 1)
        heights, half = _fin_stations(fin_set, n_span)
        local = _fin_local_grid(fin_set, heights, half, max(settings.fin_chordwise, 1))
        quads, stations = _structured_quads(local.shape[0], local.shape[1], 0)
        strip_index = len(strips) + np.minimum(stations, n_span - 1)
        strips += _fin_strips(fin_set, set_index, heights, n_span)
        for number, angle in enumerate(fin_angles(fin_set)):
            builder.add(_place_fin(local, rocket, fin_set, angle), quads, is_wake=False, fin_set=set_index,
                        fin_number=number, fin_strip=strip_index, row=-1, column=-1)
    return strips


def _quad_area(vertices: np.ndarray, quads: np.ndarray) -> np.ndarray:
    corners = vertices[quads]
    return 0.5 * np.linalg.norm(np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1]), axis=1)


def build_rocket_mesh(rocket: Rocket, wake: WakeRegion, settings: SolverSettings) -> RocketMesh:
    """Body (`mesh_axial` meridian panels incl. wake closure x circumferential columns) plus every fin."""
    node_x, node_r, is_wake_node = profile.meridian_nodes(rocket, wake, settings.mesh_axial)
    row_is_wake = is_wake_node[1:]
    n_circ, phase = circumferential_layout(rocket, settings)
    builder = _MeshBuilder()
    _add_body(builder, node_x, node_r, row_is_wake, n_circ, phase)
    strips = _add_fins(builder, rocket, settings)
    vertices, quads, tags = builder.arrays()
    keep = _quad_area(vertices, quads) > _MIN_QUAD_AREA_FRACTION * max(rocket.length, 1e-3) ** 2
    tags = {key: values[keep] for key, values in tags.items()}
    return RocketMesh(vertices=vertices, quads=quads[keep], is_fin=tags["fin_set"] >= 0,
                      is_wake=tags["is_wake"].astype(bool), fin_set=tags["fin_set"], fin_number=tags["fin_number"],
                      fin_strip=tags["fin_strip"], body_row=tags["row"], body_column=tags["column"],
                      node_x=node_x, node_r=node_r, row_is_wake=row_is_wake, n_circumferential=n_circ,
                      phase=phase, strips=tuple(strips))
