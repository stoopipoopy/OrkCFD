"""M5a visualization tests: draw 2D / 3D / steady synthetic results on the Agg backend (no Qt)."""

from __future__ import annotations

import dataclasses
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib.figure import Figure
from matplotlib.patches import Polygon
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from orkcfd.model import FieldSlice, SurfaceMesh
from orkcfd.viz import QUANTITIES, ZOOM_PRESETS, draw_cd, draw_field_2d, draw_field_3d, draw_mass, draw_surface
from orkcfd.viz import field_3d, style
from orkcfd.viz.field_common import mirror_half_plane, rescaled_view

VIZ_DIR = Path(__file__).resolve().parents[1] / "orkcfd" / "viz"


# ---------------------------------------------------------------------------------------------- synthetic flow
def slender_body_velocity(rocket, wake, x, r, velocity):
    """Axial/radial velocity from a slender-body line-source distribution of body + wake closure (test data)."""
    xi = np.linspace(rocket.x_start, wake.x_start + wake.length, 400)
    radius = np.where(xi <= wake.x_start, rocket.radius_at(np.minimum(xi, wake.x_start)),
                      np.interp(xi, wake.x, wake.r))
    strength = velocity * np.gradient(np.pi * radius**2, xi) * (xi[1] - xi[0]) / (4 * np.pi)
    dx = x[..., None] - xi
    distance = (dx**2 + r[..., None] ** 2 + 1e-8) ** 1.5
    return velocity + np.sum(strength * dx / distance, axis=-1), np.sum(strength * r[..., None] / distance, axis=-1)


def fin_polygon(fin_set, sign=1.0):
    points = np.asarray(fin_set.points)
    return np.column_stack([fin_set.x_root_le + points[:, 0], sign * (fin_set.body_radius + points[:, 1])])


def make_slice(plane, coord1, coord2, u1, u2, solid, wake_mask, outlines, condition):
    speed = np.hypot(u1, u2) if plane == "meridional" else np.hypot(condition.velocity, np.hypot(u1, u2))
    cp = 1.0 - (speed / condition.velocity) ** 2
    labels = ("x (m)", "r (m)") if plane == "meridional" else ("y (m)", "z (m)")
    return FieldSlice(plane=plane, axis_labels=labels, coord1=coord1, coord2=coord2, u1=u1, u2=u2, speed=speed,
                      cp=cp, pressure=condition.pressure + condition.dynamic_pressure * cp,
                      local_mach=speed / condition.speed_of_sound, solid=solid, wake=wake_mask, outlines=outlines)


def meridional_slice(rocket, wake, condition, signed=False, n1=160, n2=48):
    extent = 6 * rocket.max_radius
    coord1 = np.linspace(-0.25 * rocket.length, wake.x_start + wake.length + 0.25 * rocket.length, n1)
    coord2 = np.linspace(-extent if signed else 0.0, extent, n2)
    c1, c2 = np.meshgrid(coord1, coord2)
    u, v = slender_body_velocity(rocket, wake, c1, np.abs(c2), condition.velocity)
    v = v * np.sign(c2 + 1e-15)
    solid = np.abs(c2) < rocket.radius_at(c1)
    wake_mask = (c1 > wake.x_start) & (np.abs(c2) < np.interp(c1, wake.x, wake.r, right=0.0))
    for fin_set in rocket.fin_sets if signed else ():
        for sign in (1.0, -1.0):
            poly = fin_polygon(fin_set, sign)
            inside = (c1 >= poly[:, 0].min()) & (c1 <= poly[:, 0].max()) & (np.abs(c2) <= np.abs(poly[:, 1]).max())
            solid |= inside & (np.sign(c2) == sign) & (np.abs(c2) >= rocket.max_radius)
    u, v = np.where(solid, 0.0, u), np.where(solid, 0.0, v)
    x_out, r_out = rocket.outline(120)
    body = np.column_stack([x_out, r_out])
    if signed:
        body = np.vstack([body, body[::-1] * [1.0, -1.0]])
    fins = tuple(fin_polygon(f, s) for f in rocket.fin_sets for s in ((1.0, -1.0) if signed else (1.0,)))
    return make_slice("meridional", coord1, coord2, u, v, solid, wake_mask, (body, *fins), condition)


def cross_slice(rocket, condition, n=90):
    fin_set = rocket.fin_sets[0]
    extent = 2.2 * (rocket.max_radius + fin_set.span)
    coord = np.linspace(-extent, extent, n)
    y, z = np.meshgrid(coord, coord)
    radius, theta = np.hypot(y, z), np.arctan2(z, y)
    half_t, tip = fin_set.thickness / 2, rocket.max_radius + fin_set.span
    on_fin = ((np.abs(z) < half_t) | (np.abs(y) < half_t)) & (radius < tip)
    solid = (radius < rocket.max_radius) | on_fin
    swirl = 0.03 * condition.velocity * np.sin(4 * theta) * np.exp(-((radius - tip) / tip) ** 2)
    radial = 0.01 * condition.velocity * rocket.max_radius / np.maximum(radius, 1e-6)
    u1 = np.where(solid, 0.0, radial * np.cos(theta) - swirl * np.sin(theta))
    u2 = np.where(solid, 0.0, radial * np.sin(theta) + swirl * np.cos(theta))
    angles = np.linspace(0, 2 * np.pi, 73)
    circle = rocket.max_radius * np.column_stack([np.cos(angles), np.sin(angles)])
    plate = np.array([[rocket.max_radius, -half_t], [tip, -half_t], [tip, half_t], [rocket.max_radius, half_t]])
    rotations = [np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) for a in np.arange(4) * np.pi / 2]
    return make_slice("cross", coord, coord, u1, u2, solid, np.zeros_like(solid), (circle, *(plate @ m.T for m in rotations)),
                      condition)


def finned_mesh(rocket, two_sided=False, n_axial=40, n_circ=24):
    """Body of revolution + 4 flat fin plates (optionally two faces sharing the perimeter vertices)."""
    x, r = rocket.outline(n_axial)
    phi = np.linspace(0, 2 * np.pi, n_circ, endpoint=False)
    vertices = [(xi, ri * np.cos(p), ri * np.sin(p)) for xi, ri in zip(x, r) for p in phi]
    quads = [(i * n_circ + j, i * n_circ + (j + 1) % n_circ, (i + 1) * n_circ + (j + 1) % n_circ, (i + 1) * n_circ + j)
             for i in range(n_axial - 1) for j in range(n_circ)]
    n_body = len(quads)
    fin_set = rocket.fin_sets[0]
    for k in range(4):
        _add_fin_plate(vertices, quads, fin_set, k * np.pi / 2, two_sided)
    vertices, quads = np.array(vertices), np.array(quads)
    centres = vertices[quads].mean(axis=1)
    cp = 1.0 - (1.0 + 0.4 * np.exp(-((centres[:, 0] - 0.04) / 0.04) ** 2)) ** 2 + 0.6 * np.exp(-(centres[:, 0] / 0.01) ** 2)
    is_fin = np.arange(len(quads)) >= n_body
    return SurfaceMesh(vertices=vertices, quads=quads, cp=cp, is_fin=is_fin)


def _add_fin_plate(vertices, quads, fin_set, angle, two_sided, n_chord=8, n_span=4):
    points = np.asarray(fin_set.points)
    start = len(vertices)
    for s in np.linspace(0, 1, n_span + 1):
        le = (points[1, 0] * s, points[1, 1] * s)
        te = (points[3, 0] + (points[2, 0] - points[3, 0]) * s, points[2, 1] * s)
        for c in np.linspace(0, 1, n_chord + 1):
            px, py = le[0] + (te[0] - le[0]) * c, fin_set.body_radius + le[1]
            vertices.append((fin_set.x_root_le + px, py * np.cos(angle), py * np.sin(angle)))
    row = n_chord + 1
    faces = [(start + i * row + j, start + i * row + j + 1, start + (i + 1) * row + j + 1, start + (i + 1) * row + j)
             for i in range(n_span) for j in range(n_chord)]
    quads.extend(faces)
    if two_sided:
        quads.extend(tuple(reversed(face)) for face in faces)


def make_3d_result(rocket, base_result):
    condition, wake = base_result.condition, base_result.wake
    fields = (meridional_slice(rocket, wake, condition, signed=True), cross_slice(rocket, condition))
    surfaces = tuple(dataclasses.replace(s, label=label) for s, label in
                     zip(base_result.surfaces, ("through fin", "between fins")))
    return dataclasses.replace(base_result, mode="3d", fields=fields, surfaces=surfaces,
                               surface_mesh=finned_mesh(rocket))


@pytest.fixture
def rocket(make_rocket):
    return make_rocket()


@pytest.fixture
def result_2d(rocket, make_flow_result, make_condition):
    base = make_flow_result(rocket, "2d", make_condition(time=2.0, velocity=180.0, altitude=150.0))
    return dataclasses.replace(base, fields=(meridional_slice(rocket, base.wake, base.condition),))


@pytest.fixture
def result_3d(rocket, make_flow_result, make_condition):
    return make_3d_result(rocket, make_flow_result(rocket, "3d", make_condition(time=2.0, velocity=180.0)))


def render(fig) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=60)
    return buffer.getvalue()


def all_texts(fig) -> str:
    texts = [t.get_text() for t in fig.findobj(matplotlib.text.Text)]
    return "\n".join(texts)


# ---------------------------------------------------------------------------------------------- style
def test_quantities_cover_contract_and_have_units():
    assert set(QUANTITIES) >= {"speed", "cp", "pressure", "mach"}
    assert QUANTITIES["speed"].colorbar_label.endswith("(m/s)")
    assert QUANTITIES["pressure"].colorbar_label.endswith("(Pa)")
    assert ZOOM_PRESETS == ("full", "nose", "fins_base")
    with pytest.raises(ValueError):
        style.get_quantity("vorticity")


def test_colour_norm_centres_diverging_quantities():
    norm = style.colour_norm([np.array([-0.8, 0.0, 0.3])], centre=0.0)
    assert norm.vmin < 0.0 < norm.vmax and norm(0.0) == pytest.approx(0.5)
    flat = style.colour_norm([np.full(10, 3.0)])
    assert flat.vmin < 3.0 < flat.vmax


def test_surface_cp_norm_ignores_singular_panels():
    cp = np.concatenate([np.linspace(-0.4, 0.3, 500), np.full(5, 150.0), np.full(5, -150.0), [np.nan]])
    norm = style.surface_cp_norm(cp)
    assert norm.vcenter == 0.0 and -0.45 <= norm.vmin <= -0.3 and 0.2 <= norm.vmax <= 0.35
    assert style.surface_cp_norm(np.full(40, 400.0)).vmax == pytest.approx(style.SURFACE_CP_MAX_HALF)
    assert style.surface_cp_norm(np.zeros(0)).vmax == pytest.approx(style.SURFACE_CP_MIN_HALF)


@pytest.mark.parametrize("value, text", [(0.012345, "0.0123"), (25.61, "25.6"), (32017.4, "32,017"),
                                         (0.0, "0"), (float("nan"), "–"), (-4.567, "-4.57")])
def test_format_sig_uses_significant_figures(value, text):
    assert style.format_sig(value) == text


def test_pressure_quantity_is_gauge_with_reference(make_condition):
    condition = make_condition(time=2.0, velocity=180.0, altitude=150.0)
    pressure = QUANTITIES["pressure"]
    assert pressure.offset(condition) == pytest.approx(condition.pressure)
    assert "p∞ =" in pressure.colorbar_text(condition)
    assert pressure.reference_value(condition) == pytest.approx(condition.dynamic_pressure)
    assert QUANTITIES["speed"].reference_value(condition) == pytest.approx(condition.velocity)
    assert QUANTITIES["cp"].offset(condition) == 0.0


def test_viz_package_has_no_qt_imports():
    for path in VIZ_DIR.glob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert "PySide" not in source and "PyQt" not in source and "backend_qt" not in source, path.name


# ---------------------------------------------------------------------------------------------- display rescaling
def test_rescaled_view_scales_velocity_and_pressure(result_2d, make_condition):
    display = make_condition(time=2.5, velocity=90.0, altitude=400.0)
    view = rescaled_view(result_2d, display)
    original, scaled = result_2d.fields[0], view.slice("meridional")
    assert np.allclose(scaled.speed, original.speed * 0.5)
    assert np.allclose(scaled.u2, original.u2 * 0.5)
    assert np.allclose(scaled.pressure, display.pressure + display.dynamic_pressure * original.cp)
    assert np.allclose(scaled.cp, original.cp)
    assert "t = 2.50 s" in view.title and "keyframe t = 2.00" in view.title and not view.greyed


def test_mirror_half_plane_flips_radial_velocity(result_2d):
    half = result_2d.fields[0]
    full = mirror_half_plane(half)
    assert len(full.coord2) == 2 * len(half.coord2) - 1        # r = 0 row not duplicated
    assert np.allclose(np.diff(full.coord2), np.diff(full.coord2)[0])
    assert np.allclose(full.u2[0], -half.u2[-1])
    assert full.outlines[0][:, 1].min() < 0                     # closed mirrored body polygon
    assert len(full.outlines) == 1 + 2 * (len(half.outlines) - 1)


# ---------------------------------------------------------------------------------------------- 2D field
@pytest.mark.parametrize("quantity", sorted(QUANTITIES))
@pytest.mark.parametrize("zoom", ZOOM_PRESETS)
def test_draw_field_2d_all_quantities_and_zooms(result_2d, make_condition, quantity, zoom):
    fig = Figure(figsize=(10, 4.5))
    draw_field_2d(fig, result_2d, quantity, make_condition(time=2.2, velocity=170.0), zoom)
    assert render(fig)[:4] == b"\x89PNG"
    field_ax = fig.axes[0]
    hatched = [p for p in field_ax.patches if p.get_gid() == "wake-hatch"]
    assert hatched and hatched[0].get_hatch() == "////"
    assert any(line.get_gid() == "fin-outline" and line.get_linestyle() == "--" for line in field_ax.lines)
    assert any(c.get_gid() == "streamlines" for c in field_ax.collections)
    texts = all_texts(fig)
    assert style.WAKE_LABEL in texts and "fins not in axisymmetric flow" in texts
    assert QUANTITIES[quantity].colorbar_label in texts
    if zoom != "full":
        assert field_ax.get_aspect() == 1.0


def test_draw_field_2d_conftest_result_and_steady_title(make_flow_result, make_condition):
    steady = make_flow_result(condition=make_condition(time=0.0, velocity=100.0, altitude=0.0))
    fig = Figure(figsize=(8, 4))
    draw_field_2d(fig, steady, "speed")
    render(fig)
    assert "steady CFD at V = 100.0 m/s" in all_texts(fig)
    assert style.OUT_OF_WINDOW_NOTE not in all_texts(fig)


def test_draw_field_2d_outside_window_is_greyed(result_2d):
    fig = Figure(figsize=(8, 4))
    draw_field_2d(fig, result_2d, "pressure", display=None)
    render(fig)
    assert style.OUT_OF_WINDOW_NOTE in all_texts(fig)


def test_draw_field_2d_without_fields_and_bad_arguments(result_2d):
    fig = Figure()
    draw_field_2d(fig, dataclasses.replace(result_2d, fields=()), "speed")
    assert style.NO_FIELD_NOTE in all_texts(fig)
    with pytest.raises(ValueError):
        draw_field_2d(Figure(), result_2d, "speed", zoom="tail")
    with pytest.raises(ValueError):
        draw_field_2d(Figure(), result_2d, "vorticity")


def test_draw_field_2d_colorbar_has_normalised_scale_and_clip_notes(result_2d, make_condition):
    display = make_condition(time=2.0, velocity=180.0, altitude=150.0)
    fig = Figure(figsize=(10, 4.5))
    draw_field_2d(fig, result_2d, "speed", display)
    render(fig)
    texts = all_texts(fig)
    assert "V / V∞" in texts and style.SCALING_NOTE in texts
    colorbar_ax = fig.axes[1]
    assert colorbar_ax.child_axes or any(isinstance(c, matplotlib.axes.Axes) for c in colorbar_ax.get_children())
    draw_field_2d(fig, result_2d, "pressure", display)
    render(fig)
    texts = all_texts(fig)
    assert "Δp" in texts and "p∞ =" in texts and "Cp = Δp / q∞" in texts
    mappable = fig.axes[0].collections[0]                      # the scalar contourf is drawn first
    vmin, vmax = mappable.norm.vmin, mappable.norm.vmax
    assert vmin < 0.0 < vmax and max(abs(vmin), abs(vmax)) < 0.5 * display.pressure


def test_clip_note_reports_values_outside_colour_range(result_2d, make_condition):
    field = result_2d.fields[0]
    speed = np.array(field.speed, dtype=float)
    speed[np.isfinite(speed)] = np.clip(speed[np.isfinite(speed)], 150.0, None)
    speed.flat[np.flatnonzero(np.isfinite(speed))[:3]] = 0.0          # a few stagnation points below the robust range
    spiky = dataclasses.replace(result_2d, fields=(dataclasses.replace(field, speed=speed),))
    fig = Figure(figsize=(10, 4.5))
    draw_field_2d(fig, spiky, "speed", make_condition(time=2.0, velocity=180.0, altitude=150.0))
    render(fig)
    notes = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_gid() == "clip-note"]
    assert any(note.startswith("min") for note in notes)


def test_redraw_on_same_figure_does_not_accumulate_axes(result_2d):
    fig = Figure()
    for quantity in ("speed", "cp", "speed"):
        draw_field_2d(fig, result_2d, quantity)
    assert len(fig.axes) == 2                                   # field + colorbar


# ---------------------------------------------------------------------------------------------- 3D field
@pytest.mark.parametrize("quantity", ["speed", "pressure"])
def test_draw_field_3d_shows_fins_in_body_view_and_cross_slice(result_3d, make_condition, quantity):
    fig = Figure(figsize=(14, 6))
    draw_field_3d(fig, result_3d, quantity, make_condition(time=2.1, velocity=175.0))
    assert render(fig)[:4] == b"\x89PNG"
    ax3d = next(ax for ax in fig.axes if ax.name == "3d")
    outlines = [c for c in ax3d.collections if isinstance(c, Line3DCollection) and c.get_gid() == "fin-outline"]
    assert outlines and len(outlines[0].get_segments()) > 0
    cross_ax = next(ax for ax in fig.axes if "cross-flow" in ax.get_title())
    fin_patches = [p for p in cross_ax.patches if isinstance(p, Polygon) and p.get_gid() == "fin-outline"]
    assert len(fin_patches) == 4
    assert QUANTITIES[quantity].colorbar_label in all_texts(fig)
    texts = all_texts(fig)
    assert "surface Cp (shaded)" in texts and f"slice: {QUANTITIES[quantity].colorbar_label}" in texts
    assert any(image.get_gid() == "scalar-image" for image in cross_ax.images)     # smooth, uniform-grid slice


def test_draw_field_3d_conftest_result_steady_and_greyed(make_flow_result, make_condition, result_3d):
    steady = make_flow_result(mode="3d", condition=make_condition(time=0.0, velocity=100.0))
    fig = Figure(figsize=(12, 5))
    draw_field_3d(fig, steady, "cp")
    render(fig)
    assert "steady CFD" in all_texts(fig)
    draw_field_3d(fig, result_3d, "mach", display=None)
    render(fig)
    assert style.OUT_OF_WINDOW_NOTE in all_texts(fig)


def test_draw_field_3d_without_fields(result_3d):
    fig = Figure()
    draw_field_3d(fig, dataclasses.replace(result_3d, fields=(), surface_mesh=None), "speed")
    render(fig)
    assert style.NO_FIELD_NOTE in all_texts(fig)


@pytest.mark.parametrize("two_sided", [False, True])
def test_fin_outline_segments_trace_fin_perimeters(rocket, two_sided):
    mesh = finned_mesh(rocket, two_sided=two_sided)
    segments = field_3d.fin_outline_segments(mesh)
    perimeter_edges_per_fin = 2 * (8 + 4)
    assert len(segments) == 4 * perimeter_edges_per_fin
    assert np.allclose(field_3d.fin_plane_direction(mesh), [1.0, 0.0])


# ---------------------------------------------------------------------------------------------- line plots
def test_draw_cd_flight_with_and_without_openrocket(make_analysis):
    cd = make_analysis().cd
    fig = Figure(figsize=(8, 7))
    draw_cd(fig, cd, t_now=1.5)
    render(fig)
    texts = all_texts(fig)
    assert style.CD_CAPTION in texts and "OpenRocket Cd" in texts and "Δ" in texts
    assert all(any(line.get_gid() == "time-marker" for line in ax.lines) for ax in fig.axes)
    draw_cd(fig, dataclasses.replace(cd, cd_openrocket=None, drag_force_openrocket=None), t_now=None)
    render(fig)
    assert "OpenRocket Cd not available" in all_texts(fig)


def test_time_marker_outside_data_keeps_x_range(make_analysis):
    analysis = make_analysis()
    late = float(analysis.cd.time[-1]) + 5.0
    fig = Figure(figsize=(8, 7))
    draw_cd(fig, analysis.cd, t_now=late)
    render(fig)
    for ax in fig.axes:
        assert ax.get_xlim() == pytest.approx((analysis.cd.time[0], analysis.cd.time[-1]))
    assert any(t.get_gid() == "time-marker-outside" for t in fig.findobj(matplotlib.text.Text))
    draw_mass(fig, analysis.mass, t_now=float(analysis.mass.time[-1]) + 5.0)
    render(fig)
    assert fig.axes[0].get_xlim()[1] == pytest.approx(analysis.mass.time[-1])


def test_draw_cd_steady_single_bar(make_analysis):
    fig = Figure()
    draw_cd(fig, make_analysis(steady=True).cd, t_now=0.0)
    render(fig)
    assert "Steady CFD" in all_texts(fig) and style.CD_CAPTION in all_texts(fig)


def test_draw_surface_2d_and_3d_with_separation(result_2d, result_3d):
    first = result_2d.surfaces[0]
    separated = np.zeros_like(first.separated)
    separated[-10:-4] = True
    flagged = dataclasses.replace(result_2d, surfaces=(dataclasses.replace(first, separated=separated),))
    fig = Figure(figsize=(8, 8))
    draw_surface(fig, flagged)
    render(fig)
    assert any(p.get_gid() == "separation" for ax in fig.axes for p in ax.patches)
    draw_surface(fig, result_3d)
    render(fig)
    assert "through fin" in all_texts(fig) and "between fins" in all_texts(fig)


@pytest.mark.parametrize("source", ["model", "flight"])
def test_draw_mass_marks_burnout(make_analysis, source):
    mass = dataclasses.replace(make_analysis().mass, source=source)
    fig = Figure()
    draw_mass(fig, mass, t_now=3.0)
    render(fig)
    texts = all_texts(fig)
    first_burnt = mass.time[np.argmax(mass.mass <= mass.mass.min() + 1e-9)]
    assert f"burnout t = {first_burnt:.2f} s" in texts
    assert ("mass model unavailable" in texts) == (source == "flight")


def test_draw_mass_constant_mass_has_no_burnout(make_analysis):
    mass = make_analysis().mass
    flat = dataclasses.replace(mass, mass=np.full_like(mass.mass, 0.5))
    fig = Figure()
    draw_mass(fig, flat, t_now=None)
    render(fig)
    assert "burnout" not in all_texts(fig).replace("motor burning", "")
