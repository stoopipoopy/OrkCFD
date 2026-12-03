"""Draw a 3D panel result: body + fin surface coloured by Cp with the meridional slice through a fin, and the
cross-flow slice at fin mid-chord (fins as obstacles)."""

from __future__ import annotations

import numpy as np
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import MaxNLocator, ScalarFormatter
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

from orkcfd.model.flow import FieldSlice, FlowCondition, FlowResult, SurfaceMesh
from orkcfd.viz import style
from orkcfd.viz.field_2d import (
    Colouring, add_colorbar, draw_greyed_overlay, draw_scalar, draw_solids, draw_streamlines, field_note,
    make_colouring,
)
from orkcfd.viz.field_common import crop_slice, field_values, mirror_half_plane, rescaled_view
from orkcfd.viz.flight_scale import ColourScale

MAX_SLICE_CELLS = (110, 44)          # (axial, radial) cells of the meridional slice drawn in 3D
FEATURE_EDGE_COS = np.cos(np.radians(60.0))   # fin edges sharper than 60° are outlined
SLICE_REACH = 1.5                    # meridional slice drawn out to this multiple of the fin tip radius
TARGET_BOX_RATIO = 1.6               # radial stretch until the 3D box is at most this long/wide ...
MAX_RADIAL_STRETCH = 4.0             # ... but never stretched more than this
VIEW_ELEVATION, VIEW_AZIMUTH = 36.0, -52.0    # camera relative to the fin plane
SCENE_FILL = 0.96                    # fraction of the 3D drawing area the scene fills
LIGHT_DIRECTION = np.array([-0.3, 0.55, 0.78]) / np.linalg.norm([-0.3, 0.55, 0.78])   # fixed world light
SHADE_DEPTH = 0.45                   # darkest surface shading = 1 − SHADE_DEPTH of the Cp colour
BODY_TITLE = "surface Cp + slice through a fin"
CROSS_TITLE = "cross-flow slice at fins (looking forward)"


def draw_field_3d(fig, result: FlowResult, quantity: str, display: FlowCondition | None = None,
                  scale: ColourScale | None = None) -> None:
    """Left: 3D surface (Cp) + meridional slice (quantity); right: cross-flow slice (quantity).
    `scale` locks the slice and surface colour limits (e.g. to the whole flight); None fits them to this frame."""
    quantity_style = style.get_quantity(quantity)
    fig.clear()
    fig.set_facecolor(style.FIGURE_FACE)
    fig.set_layout_engine("constrained")
    view = rescaled_view(result, display)
    grid = fig.add_gridspec(1, 2, width_ratios=(1.4, 1.0))
    ax3d = fig.add_subplot(grid[0, 0], projection="3d")
    ax_cross = fig.add_subplot(grid[0, 1])
    meridional = view.slice("meridional")
    meridional = mirror_half_plane(meridional) if meridional is not None else None
    cross = view.slice("cross")
    slices = [s for s in (meridional, cross) if s is not None]
    colouring = make_colouring(quantity_style, slices, view.condition, view.greyed, scale)
    surface_norm = scale.surface_cp_norm() if scale is not None else None
    _draw_body_view(fig, ax3d, result, meridional, colouring, surface_norm)
    _draw_cross_view(ax_cross, cross, colouring, view.greyed)
    if slices:
        add_colorbar(fig, ScalarMappable(norm=colouring.norm, cmap=colouring.cmap), ax_cross, colouring)
    fig.suptitle(view.title, fontsize=10, x=0.01, ha="left")
    if view.greyed:
        draw_greyed_overlay(ax_cross)
    style.figure_note(fig, field_note(quantity_style, scale))


# ---------------------------------------------------------------------------------------------- 3D body view
def _draw_body_view(fig, ax, result: FlowResult, meridional: FieldSlice | None, colouring: Colouring,
                    surface_norm=None) -> None:
    ax.set_axis_off()
    ax.set_title(BODY_TITLE, fontsize=9)
    mesh = result.surface_mesh
    if mesh is None or len(mesh.quads) == 0:
        ax.text2D(0.5, 0.5, "3D surface not available", transform=ax.transAxes, ha="center", color="#5f6368")
        return
    fin_direction = fin_plane_direction(mesh)
    if meridional is not None:
        meridional = _crop_around_body(meridional, mesh, result.wake.length)
    cp_norm = surface_norm or style.surface_cp_norm(mesh.cp)
    ax.add_collection3d(_scene_collection(mesh, cp_norm, meridional, colouring, fin_direction))
    fin_segments = fin_outline_segments(mesh)
    if len(fin_segments):
        ax.add_collection3d(Line3DCollection(fin_segments, colors=style.FIN_EDGE, linewidths=1.1,
                                             gid="fin-outline"))
    stretch = _frame_3d(ax, mesh, meridional, fin_direction)
    if stretch > 1.05:
        ax.set_title(f"{BODY_TITLE}\nradial scale ×{stretch:.1f}", fontsize=9)
    _inset_colorbar(fig, ax, ScalarMappable(norm=cp_norm, cmap=style.SURFACE_CP_CMAP), "surface Cp (shaded)",
                    (0.03, 0.08, 0.42, 0.025), ticks=_surface_ticks(cp_norm))
    if meridional is not None:
        _inset_colorbar(fig, ax, ScalarMappable(norm=colouring.norm, cmap=colouring.cmap),
                        f"slice: {colouring.quantity.colorbar_label}", (0.55, 0.08, 0.42, 0.025))


def _inset_colorbar(fig, ax, mappable, label: str, bounds, ticks=None) -> None:
    """Horizontal colorbar inset in the 3D axes (keeps the 3D drawing area large under any layout)."""
    colorbar = fig.colorbar(mappable, cax=ax.inset_axes(bounds), orientation="horizontal", extend="both")
    colorbar.set_label(label, fontsize=7.5)
    colorbar.ax.tick_params(labelsize=7)
    if ticks is None:
        colorbar.locator = MaxNLocator(nbins=4)
        colorbar.formatter = ScalarFormatter(useOffset=False)
        colorbar.update_ticks()
    else:
        colorbar.set_ticks(ticks, labels=[style.format_sig(t, 2) for t in ticks])


def _surface_ticks(norm) -> list[float]:
    """Cp ticks at both ends and the centre of the two-slope surface colour scale (evenly spaced on the bar)."""
    return [norm.vmin, 0.0, norm.vmax]


def _crop_around_body(field: FieldSlice, mesh: SurfaceMesh, wake_length: float) -> FieldSlice:
    """Keep the slice close to the rocket so the body stays large in the 3D view."""
    vertices = np.asarray(mesh.vertices, dtype=float)
    x_nose, x_base = vertices[:, 0].min(), vertices[:, 0].max()
    length, reach = x_base - x_nose, float(np.hypot(vertices[:, 1], vertices[:, 2]).max())
    xlim = (x_nose - 0.12 * length, x_base + max(wake_length, 0.0) + 0.15 * length)
    return crop_slice(field, xlim, (-SLICE_REACH * reach, SLICE_REACH * reach))


def _scene_collection(mesh: SurfaceMesh, cp_norm, meridional: FieldSlice | None, colouring: Colouring,
                      fin_direction: np.ndarray) -> Poly3DCollection:
    """One collection for surface + slice so mplot3d depth-sorts all polygons together."""
    polygons, colours, edges, widths = _mesh_polygons(mesh, cp_norm)
    if meridional is not None:
        slice_polys, slice_colours = _slice_polygons(meridional, colouring, fin_direction)
        polygons, colours = polygons + slice_polys, np.vstack([colours, slice_colours])
        edges = np.vstack([edges, np.zeros((len(slice_polys), 4))])
        widths = np.concatenate([widths, np.zeros(len(slice_polys))])
    return Poly3DCollection(polygons, facecolors=colours, edgecolors=edges, linewidths=widths, gid="surface")


def _mesh_polygons(mesh: SurfaceMesh, cp_norm):
    quads = np.asarray(mesh.quads, dtype=int)
    vertices = np.asarray(mesh.vertices, dtype=float)
    polygons = list(vertices[quads])
    colours = colormaps[style.SURFACE_CP_CMAP](cp_norm(np.asarray(mesh.cp, dtype=float)))
    colours[:, :3] *= _lambert_shade(_quad_normals(vertices, quads))[:, None]
    is_fin = np.asarray(mesh.is_fin, dtype=bool)
    edges = np.where(is_fin[:, None], np.array([0.07, 0.07, 0.09, 0.6]), np.array([0.2, 0.2, 0.2, 0.08]))
    widths = np.where(is_fin, 0.35, 0.15)
    return polygons, colours, edges, widths


def _lambert_shade(normals: np.ndarray) -> np.ndarray:
    """Two-sided diffuse shading factor in [1 − SHADE_DEPTH, 1] so the pale Cp ≈ 0 tube still reads as a solid."""
    return 1.0 - SHADE_DEPTH * (1.0 - np.abs(normals @ LIGHT_DIRECTION))


def _slice_polygons(field: FieldSlice, colouring: Colouring, direction: np.ndarray):
    """Fluid cells of the (downsampled) meridional slice as 3D quads in the plane spanned by x and `direction`."""
    step1 = max(1, len(field.coord1) // MAX_SLICE_CELLS[0])
    step2 = max(1, len(field.coord2) // MAX_SLICE_CELLS[1])
    c1, c2 = field.coord1[::step1], field.coord2[::step2]
    values = field_values(field, colouring.quantity.field_attr, colouring.offset)[::step2, ::step1]
    solid = field.solid[::step2, ::step1]
    blocked = solid[:-1, :-1] | solid[1:, :-1] | solid[:-1, 1:] | solid[1:, 1:] | np.ma.getmaskarray(values)[:-1, :-1]
    rows, cols = np.nonzero(~blocked)
    corners1 = np.stack([c1[cols], c1[cols + 1], c1[cols + 1], c1[cols]], axis=1)
    corners2 = np.stack([c2[rows], c2[rows], c2[rows + 1], c2[rows + 1]], axis=1)
    polygons = np.stack([corners1, corners2 * direction[0], corners2 * direction[1]], axis=-1)
    colours = colormaps[colouring.cmap](colouring.norm(np.ma.filled(values[rows, cols], np.nan)))
    colours[:, 3] = 0.82
    return list(polygons), colours


def fin_plane_direction(mesh: SurfaceMesh) -> np.ndarray:
    """Unit (y, z) direction of the fin closest to +y; by symmetry any fin plane is equivalent to fin 0's."""
    is_fin = np.asarray(mesh.is_fin, dtype=bool)
    if not is_fin.any():
        return np.array([1.0, 0.0])
    centres = np.asarray(mesh.vertices, dtype=float)[np.asarray(mesh.quads)[is_fin]].mean(axis=1)
    angles = np.arctan2(centres[:, 2], centres[:, 1])
    nearest = angles[np.argmin(np.abs(np.angle(np.exp(1j * angles))))]
    return np.array([np.cos(nearest), np.sin(nearest)])


def fin_outline_segments(mesh: SurfaceMesh) -> np.ndarray:
    """Feature edges of the fin quads: open boundaries plus folds sharper than 60° (LE/TE/tip of 2-sided fins)."""
    is_fin = np.asarray(mesh.is_fin, dtype=bool)
    if not is_fin.any():
        return np.zeros((0, 2, 3))
    vertices = np.asarray(mesh.vertices, dtype=float)
    quads = np.asarray(mesh.quads, dtype=int)[is_fin]
    edges = np.sort(np.stack([quads, np.roll(quads, -1, axis=1)], axis=-1).reshape(-1, 2), axis=1)
    edge_quad = np.repeat(np.arange(len(quads)), 4)
    unique, inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    feature = counts == 1
    shared = np.nonzero(counts == 2)[0]
    if shared.size:
        order = np.argsort(inverse.ravel(), kind="stable")
        starts = np.searchsorted(inverse.ravel()[order], shared)
        normals = _quad_normals(vertices, quads)
        cosine = np.einsum("ij,ij->i", normals[edge_quad[order[starts]]], normals[edge_quad[order[starts + 1]]])
        feature[shared] = cosine < FEATURE_EDGE_COS
    return vertices[unique[feature]]


def _quad_normals(vertices: np.ndarray, quads: np.ndarray) -> np.ndarray:
    corners = vertices[quads]
    normals = np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.where(lengths > 0, lengths, 1.0)


def _frame_3d(ax, mesh: SurfaceMesh, meridional: FieldSlice | None, direction: np.ndarray) -> float:
    """Box around body + slice with a modest radial stretch, viewed obliquely from above the fin plane and zoomed
    so the scene fills the (square) 3D drawing area. Returns the radial stretch factor."""
    points = _scene_points(mesh, meridional, direction)
    x_low, x_high = float(points[:, 0].min()), float(points[:, 0].max())
    radius = float(np.abs(points[:, 1:]).max())
    stretch = float(np.clip((x_high - x_low) / (2 * radius * TARGET_BOX_RATIO), 1.0, MAX_RADIAL_STRETCH))
    ax.set_xlim(x_low, x_high)
    ax.set_ylim(-radius, radius)
    ax.set_zlim(-radius, radius)
    ax.view_init(elev=VIEW_ELEVATION, azim=VIEW_AZIMUTH + float(np.degrees(np.arctan2(direction[1], direction[0]))))
    aspect, zoom = (x_high - x_low, 2 * radius * stretch, 2 * radius * stretch), 1.0
    for _ in range(3):                      # perspective makes the fit slightly non-linear: refine
        ax.set_box_aspect(aspect, zoom=zoom)
        zoom *= _fit_factor(ax, points)
    ax.set_box_aspect(aspect, zoom=zoom)
    return stretch


def _scene_points(mesh: SurfaceMesh, meridional: FieldSlice | None, direction: np.ndarray) -> np.ndarray:
    points = np.asarray(mesh.vertices, dtype=float)
    if meridional is None:
        return points
    c1 = (meridional.coord1[0], meridional.coord1[-1])
    c2 = (meridional.coord2[0], meridional.coord2[-1])
    corners = np.array([[a, b * direction[0], b * direction[1]] for a in c1 for b in c2])
    return np.vstack([points, corners])


def _fit_factor(ax, points: np.ndarray) -> float:
    """Zoom multiplier that makes the projected points fill SCENE_FILL of the 3D axes' 2D view box."""
    xs, ys, _ = proj3d.proj_transform(points[:, 0], points[:, 1], points[:, 2], ax.get_proj())
    view = ax.viewLim
    reach_x = float(np.max(np.abs(xs - (view.x0 + view.x1) / 2)))
    reach_y = float(np.max(np.abs(ys - (view.y0 + view.y1) / 2)))
    return SCENE_FILL * min(view.width / 2 / max(reach_x, 1e-12), view.height / 2 / max(reach_y, 1e-12))


# ---------------------------------------------------------------------------------------------- cross-flow view
def _draw_cross_view(ax, cross: FieldSlice | None, colouring: Colouring, greyed: bool) -> None:
    ax.set_title(CROSS_TITLE, fontsize=9)
    if cross is None:
        ax.set_axis_off()
        ax.text(0.5, 0.5, style.NO_FIELD_NOTE, transform=ax.transAxes, ha="center", color="#5f6368")
        return
    _draw_smooth_scalar(ax, cross, colouring, greyed)
    draw_streamlines(ax, cross, colouring.quantity.streamline_colour, greyed, density=1.5, in_plane_weighted=True,
                     arrows=True)
    draw_solids(ax, cross, fins_in_flow=True)
    ax.set_facecolor(style.FIELD_BACKGROUND)
    ax.set_xlim(cross.coord1[0], cross.coord1[-1])
    ax.set_ylim(cross.coord2[0], cross.coord2[-1])
    ax.set_aspect("equal")
    ax.set_xlabel(cross.axis_labels[0], fontsize=9)
    ax.set_ylabel(cross.axis_labels[1], fontsize=9)
    ax.tick_params(labelsize=8)
    ax.text(0.02, 0.02, "in-plane streamlines, width ∝ speed", transform=ax.transAxes,
            fontsize=7, color="#202124", va="bottom", zorder=9,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "none", "alpha": 0.8})


def _draw_smooth_scalar(ax, field: FieldSlice, colouring: Colouring, greyed: bool) -> None:
    """Bilinearly interpolated image on a uniform grid (no contour-banding 'diamonds' on a coarse slice grid);
    falls back to filled contours on non-uniform grids."""
    if not (_is_uniform(field.coord1) and _is_uniform(field.coord2)):
        draw_scalar(ax, field, colouring, greyed)
        return
    half1, half2 = 0.5 * (field.coord1[1] - field.coord1[0]), 0.5 * (field.coord2[1] - field.coord2[0])
    extent = (field.coord1[0] - half1, field.coord1[-1] + half1, field.coord2[0] - half2, field.coord2[-1] + half2)
    ax.imshow(field_values(field, colouring.quantity.field_attr, colouring.offset), origin="lower", extent=extent,
              cmap=colouring.cmap, norm=colouring.norm, interpolation="bilinear", alpha=0.45 if greyed else 1.0,
              zorder=1, gid="scalar-image")


def _is_uniform(coord: np.ndarray) -> bool:
    steps = np.diff(np.asarray(coord, dtype=float))
    return steps.size > 0 and bool(np.all(steps > 0)) and float(np.ptp(steps)) <= 1e-6 * float(np.abs(steps).max())
