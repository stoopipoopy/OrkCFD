"""Single home for visual style: field quantities (labels, units, colormaps), colours, captions and axes styling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
from matplotlib.colors import Normalize, TwoSlopeNorm

from orkcfd.model.flow import FlowCondition


@dataclass(frozen=True)
class Quantity:
    """A scalar flow-field quantity that can be shown as filled contours."""

    key: str                      # stable id used by the GUI/export ("speed", "cp", ...)
    display_name: str             # GUI combo text
    label: str                    # axis/colorbar label without unit
    unit: str                     # "" for dimensionless quantities
    field_attr: str               # FieldSlice attribute holding the values
    cmap: str
    centre: Callable[[FlowCondition], float] | None = None   # diverging colormap centre (freestream value)
    streamline_colour: str = "#ffffff"                        # contrasts with the colormap's bulk colour
    gauge: bool = False           # display value − freestream (e.g. Δp = p − p∞) instead of the absolute value
    reference: Callable[[FlowCondition], float] | None = None   # freestream scale of the normalised colorbar axis
    reference_label: str = ""     # label of that normalised axis (e.g. "V / V∞")

    @property
    def colorbar_label(self) -> str:
        return f"{self.label} ({self.unit})" if self.unit else self.label

    def centre_value(self, condition: FlowCondition) -> float | None:
        """Freestream value the diverging colormap is centred on (None for sequential maps)."""
        return self.centre(condition) if self.centre else None

    def offset(self, condition: FlowCondition) -> float:
        """Value subtracted before display (the freestream value for gauge quantities, else 0)."""
        return float(self.centre(condition)) if self.gauge and self.centre else 0.0

    def display_centre(self, condition: FlowCondition) -> float | None:
        centre = self.centre_value(condition)
        return None if centre is None else centre - self.offset(condition)

    def colorbar_text(self, condition: FlowCondition) -> str:
        """Colorbar label; gauge quantities also state the freestream value they are relative to."""
        if self.gauge:
            return f"{self.colorbar_label}\np∞ = {format_sig(self.offset(condition))} {self.unit}"
        return self.colorbar_label

    def reference_value(self, condition: FlowCondition) -> float | None:
        """Positive freestream scale for the normalised colorbar axis, or None when not applicable."""
        value = float(self.reference(condition)) if self.reference else 0.0
        return value if np.isfinite(value) and value > 0 else None


QUANTITIES: dict[str, Quantity] = {
    "speed": Quantity("speed", "Velocity", "Flow speed |V|", "m/s", "speed", "turbo",
                      reference=lambda condition: condition.velocity, reference_label="V / V∞"),
    "cp": Quantity("cp", "Pressure (Cp)", "Pressure coefficient Cp", "", "cp", "RdBu_r", lambda condition: 0.0,
                   "#37474f"),
    "pressure": Quantity("pressure", "Pressure (Pa)", "Pressure Δp = p − p∞", "Pa", "pressure", "RdBu_r",
                         lambda condition: condition.pressure, "#37474f", gauge=True,
                         reference=lambda condition: condition.dynamic_pressure, reference_label="Cp = Δp / q∞"),
    "mach": Quantity("mach", "Local Mach", "Local Mach number", "", "local_mach", "inferno",
                     reference=lambda condition: condition.mach, reference_label="M / M∞"),
}
"""Extension point: a new field quantity = one entry here (plus the FieldSlice attribute it reads)."""


def get_quantity(key: str) -> Quantity:
    """Look up a quantity by key; ValueError lists the valid keys."""
    try:
        return QUANTITIES[key]
    except KeyError:
        raise ValueError(f"unknown field quantity {key!r}; expected one of {sorted(QUANTITIES)}") from None


# ---------------------------------------------------------------------------------------------- colours
SURFACE_CP_CMAP = "coolwarm"        # 3D body surface is always coloured by Cp (grey at Cp = 0, not white)
SURFACE_CP_MIN_HALF = 0.05          # surface Cp colour range is at least ±0.05 ...
SURFACE_CP_MAX_HALF = 1.5           # ... and at most ±1.5 (stagnation Cp ≈ 1–1.2 subsonic)
GREYED_CMAP = "Greys"
FIGURE_FACE = "#ffffff"
FIELD_BACKGROUND = "#20242c"        # visible only outside the computed field
BODY_FACE = "#b8bcc4"
BODY_EDGE = "#2b2f36"
FIN_FACE = "#4a4f5a"
FIN_EDGE = "#111317"
FIN_OUTLINE_2D = "#ffd54f"
WAKE_FACE = (0.05, 0.05, 0.08, 0.35)
WAKE_EDGE = "#f1f3f4"
STREAMLINE_GREYED = "#5f6368"
CFD_COLOUR = "#1a73e8"
OPENROCKET_COLOUR = "#e8710a"
DELTA_COLOUR = "#9334e6"
NOW_COLOUR = "#d93025"
SEPARATION_COLOUR = "#d93025"
MASS_COLOUR = "#188038"
MOTOR_MASS_COLOUR = "#7cb342"
CG_COLOUR = "#a142f4"
BOOST_SHADE = "#fbbc04"
COMPONENT_COLOURS = {"friction": "#8ab4f8", "pressure": "#81c995", "base": "#fdd663", "fins": "#f28b82"}
SURFACE_LINESTYLES = ("-", "--", "-.", ":")

# ---------------------------------------------------------------------------------------------- captions
WAKE_LABEL = "modelled separated wake (not resolved)"
FIN_NOTE_2D = "fin outline: fins not in axisymmetric flow"
OUT_OF_WINDOW_NOTE = "flow simulated from launch to apogee only"
NO_FIELD_NOTE = "flow field not computed for this result"
CD_CAPTION = "two reduced-order models; Δ is a method difference"
METHOD_NOTE = "panel-method CFD with boundary-layer coupling · base wake modelled, not resolved"
SCALING_NOTE = ("subsonic pattern scales with V∞ (compressibility via Prandtl–Glauert): compare the normalised "
                "colorbar scale across times")
LOCKED_SCALE_NOTE = "colour scale locked to the whole flight: the same colour is the same value at every time"


# ---------------------------------------------------------------------------------------------- helpers
def colour_norm(value_sets: Iterable[np.ndarray], centre: float | None = None) -> Normalize:
    """Robust (1–99 percentile) colour limits over all finite values; diverging maps symmetric about `centre`."""
    finite = [np.asarray(v, dtype=float) for v in value_sets]
    values = np.concatenate([v[np.isfinite(v)].ravel() for v in finite]) if finite else np.zeros(0)
    if values.size == 0:
        return Normalize(0.0, 1.0)
    low, high = np.percentile(values, [1.0, 99.0])
    if centre is not None:
        half = max(abs(low - centre), abs(high - centre), 1e-9 * max(1.0, abs(centre)))
        return Normalize(centre - half, centre + half)
    if high - low <= 1e-12 * max(1.0, abs(high)):
        pad = 1e-6 * max(1.0, abs(high))
        low, high = low - pad, high + pad
    return Normalize(low, high)


def surface_cp_norm(cp: np.ndarray) -> TwoSlopeNorm:
    """Cp limits for the 3D surface, centred on Cp = 0 with each side scaled separately (5–95 percentile) so the
    small suction on the long body tube is visible next to the nose stagnation; each side capped at the physically
    plausible |Cp| so a few near-singular panels cannot wash out the colouring."""
    values = np.asarray(cp, dtype=float)
    values = values[np.isfinite(values)]
    low, high = np.percentile(values, [5.0, 95.0]) if values.size else (0.0, 0.0)
    return TwoSlopeNorm(0.0, -float(np.clip(-low, SURFACE_CP_MIN_HALF, SURFACE_CP_MAX_HALF)),
                        float(np.clip(high, SURFACE_CP_MIN_HALF, SURFACE_CP_MAX_HALF)))


def format_sig(value: float, digits: int = 3) -> str:
    """Readable number: thousands separators for large values, `digits` significant figures for small ones."""
    if not np.isfinite(value):
        return "–"
    if abs(value) >= 10 ** (digits - 1):
        return f"{value:,.0f}"
    return f"{value:#.{digits}g}".rstrip(".") if value != 0 else "0"


def contour_levels(norm: Normalize, count: int = 48) -> np.ndarray:
    return np.linspace(norm.vmin, norm.vmax, count)


def style_axes(ax, grid: bool = True) -> None:
    """Clean report-style axes: light grid, no top/right spines."""
    ax.set_facecolor(FIGURE_FACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9aa0a6")
    ax.tick_params(colors="#3c4043", labelsize=8)
    if grid:
        ax.grid(True, color="#e8eaed", linewidth=0.7)
        ax.set_axisbelow(True)


def mark_time(ax, t_now: float | None) -> None:
    """Vertical marker for the current timeline position; never widens the data's x-range (a time outside it,
    e.g. during descent, is shown as an edge note instead)."""
    if t_now is None or not np.isfinite(t_now):
        return
    low, high = ax.get_xlim()
    if low <= t_now <= high:
        ax.axvline(t_now, color=NOW_COLOUR, linewidth=1.2, alpha=0.85, zorder=5, gid="time-marker")
    else:
        ax.text(1.0 if t_now > high else 0.0, 1.01, f"t = {t_now:.2f} s {'▶' if t_now > high else '◀'}",
                transform=ax.transAxes, ha="right" if t_now > high else "left", va="bottom", fontsize=7.5,
                color=NOW_COLOUR, gid="time-marker-outside", zorder=7,
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.85})
    ax.set_xlim(low, high)


def figure_note(fig, text: str) -> None:
    """Small grey caption below all axes (a figure supxlabel, so constrained layout reserves room for it)."""
    fig.supxlabel(text, fontsize=7.5, color="#5f6368", style="italic")
