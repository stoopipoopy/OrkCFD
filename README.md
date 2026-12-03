<img src="assets/icon.svg" width="64" height="64" alt="">

# OrkCFD

This program reads a .ork file and runs CFD over the simulated area to calculate values as well as diagnose errors

OrkCFD is a desktop app for hobby rocket designers. It opens an [OpenRocket](https://openrocket.info) `.ork` file,
takes the flight simulated in that file and shows **the airflow around the airframe along the ascent**: velocity
and pressure fields, streamlines, the modelled base wake and, in 3D mode, the flow around the fins. OpenRocket
only reports scalar values (one Cd, one CP); OrkCFD shows the flow itself and puts its own drag estimate next to
OpenRocket's.

What it shows:

* **Flow field over the flight**: a timeline slider over the simulated flight; the field (velocity, pressure as Cp
  or Pa, local Mach) is shown at every point from launch to apogee. Two modes, switchable in the GUI:
  **2D axisymmetric** (fast, fine grid) and **full 3D** (body + fins; the fins appear in the field, including a
  cross-flow slice through the fins).
* **Smooth playback**: after a run, all 200 frames of the ascent are rendered once in background processes
  (progress under the Run button), so scrubbing and Play just show images. Colours can be locked to one scale for
  the whole flight, so a colour means the same value at every moment. Untick "Smooth playback" to draw each moment
  live (needed for the pan/zoom toolbar).
* **Drag**: CFD drag coefficient and drag force over the flight, with friction / pressure / base / fin breakdown,
  next to OpenRocket's simulated Cd and the difference.
* **Body distributions**: surface pressure coefficient, edge velocity, skin friction, boundary-layer displacement
  thickness and separation markers along the body.
* **Motor mass loss**: rocket mass and CG over time from the component masses and the motor thrust curve
  (propellant burned in proportion to delivered impulse).
* **Design diagnostics**: stability margin, rail-exit speed, thrust-to-weight, transonic / critical Mach, flow
  separation, bluff base, fin flutter estimate, diameter steps, invalid geometry, stale simulation summaries.
* **Rocket information**: length, diameter, reference area, masses, CG/CP, stability, apogee, max velocity/Mach,
  max drag, mean Cd values.

## Install and run

Requires Python ≥ 3.11 (developed on 3.14) on Windows, macOS or Linux. From the repository root (PowerShell shown):

```
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev,openrocket]"
.venv\Scripts\python -m orkcfd [path\to\file.ork]          # GUI (also: the `orkcfd` console script)
.venv\Scripts\python -m pytest -q -m "not slow"            # fast test suite
.venv\Scripts\python -m pytest -q                          # full suite incl. 3D
```

Dependencies: numpy, scipy, matplotlib, PySide6 (pytest for tests). The `openrocket` extra installs JPype, which is
only needed for the optional OpenRocket bridge (below).

### Where the flight comes from

OrkCFD has no flight simulator of its own; the flow is driven by the trajectory OpenRocket computed:

1. If the `.ork` file contains simulation data (OpenRocket: run the simulation, then save — the data is stored
   when "save simulation data" is enabled), that data is used ("file data").
2. Otherwise, if **OpenRocket 24.12+** is installed (default install path, or `ORKCFD_OPENROCKET_JAR` /
   `ORKCFD_JVM`) and JPype is available, OrkCFD re-runs the file's own simulation headlessly in a separate
   process ("re-simulated by OpenRocket from this file"). Motor thrust curves missing from `orkcfd/data/motors`
   are exported the same way into `~/.orkcfd/motors/`.
3. Otherwise the app shows the geometry and a **steady CFD solution at a chosen speed and altitude**, with a clear
   message explaining how to get flight data.

### Command-line tools

| Command | Purpose |
|---|---|
| `python -m orkcfd.export FILE.ork [--sim 0] [--modes "2d,3d"] [--times auto\|t1,t2,…] [--quantities speed,pressure] [--out docs/screenshots] [--size 1600x1000]` | Headless screenshots of the real GUI window at several flight times, plus `summary.json` (times, Mach, CFD/OpenRocket Cd and difference per keyframe, findings, flight source). Exit 1 if fewer than 3 flight times could be rendered (e.g. steady mode). |
| `python scripts/check_load.py FILES…` | Load `.ork` files and list geometry and simulations. |
| `python scripts/validate_reference.py` | Solver check against a published reference case (see below). |
| `python scripts/compare_cd.py tests/data/whitetail_openrocket.ork --mode 2d` | CFD Cd vs OpenRocket Cd over the flight, with ΔCd and Δ%, then an "Ascent summary" (mean and median over samples with Mach ≥ 0.05; low-airspeed samples near launch and apogee, where both models' Cd blow up, are left out of the summary). |
| `python scripts/check_mass.py` | Mass model vs OpenRocket's simulated mass at every compared point (≤ 5 %). |
| `python scripts/check_diagnostics.py` | Flawed vs sound test rocket: the flawed one must report problems the sound one does not. |

## Method & limitations

The solver is a **panel-method CFD with boundary-layer coupling**: a compressibility-corrected potential-flow panel
method (Göthert / Prandtl–Glauert) + an integral boundary layer (Thwaites laminar, momentum-integral turbulent with
transition and separation detection) + a geometry-dependent base-wake model — **base wake modelled, not resolved**.
It is **not** a RANS or Euler solver; it does not resolve separated flow or shocks.

* **2D axisymmetric** mode solves ring-source panels on the body of revolution; fins are not part of the
  axisymmetric flow (their outline is drawn and their drag is estimated from strip theory).
* **3D** mode solves constant-source panels on a surface mesh of body *and* fins, so the fins disturb the field;
  it shows a meridional slice through a fin and a cross-flow slice at mid fin chord.
* Drag = skin friction (from the boundary layer, with surface-finish roughness) + body pressure drag + empirical
  base drag (Hoerner / OpenRocket correlation) + fin friction, leading-edge and trailing-edge drag.
* Blunt faces and diameter steps: nose shoulders, reducers and steps whose surface turns by more than 25° are treated
  as sharp corners, and the boundary layer is forced to separate there. Gentler cones stay attached and are handled
  by the normal boundary-layer march.
  * The separation bubble carries no skin friction and is flagged.
  * Its pressure is a constant bubble Cp: −0.5 for forward-facing bubbles (blunt shoulders) and the base-pressure
    Cp for backward-facing steps.
  * The layer reattaches once the adverse pressure gradient has ended and the bubble has bridged a few step heights.
    It then restarts turbulent from the momentum thickness at separation.
  * A layer that never reattaches stays separated to the base.

Limitations (also stated in the app):

* Flow is simulated **from launch to apogee only** (from the first moment the rocket exceeds 5 m/s); the slider
  covers the whole flight, but descent shows "flow simulated from launch to apogee only".
* The base wake is modelled as a closed "dead-air" region whose size depends on the base/boattail geometry; it is
  hatched in the field and labelled "modelled separated wake (not resolved)".
* Angle of attack is ignored (axial freestream only).
* Compressibility is linearized; above Mach 0.8 the correction is clamped at M = 0.8 and a warning is shown
  (transonic/supersonic flow is outside the method's validity).
* Linearised (Prandtl–Glauert/Göthert) compressibility scaling of the incompressible panel solution over-amplifies
  suction on nose shoulders at high subsonic Mach (above about 0.7), so the forebody pressure Cd can become slightly
  negative there. Total Cd remains dominated by friction, base and fin terms, and Mach > 0.8 is flagged transonic
  and clamped.
* Sharp-corner bubbles are an engineering assumption. Nose shoulders and reducers turning by more than 25° are
  treated as sharp corners with forced separation. The bubble then has a constant Cp: −0.5 for forward bubbles
  (representative of blunt-leading-edge bubbles in the literature) and the base Cp for steps. The Cp does not vary
  along each bubble. Gentler cones stay attached. Reducers steeper than 25° are all treated as steps, so their drag
  barely changes with the exact reducer angle.
* Multi-stage rockets, pods and motor clusters are only partially supported (first data branch; cluster = count ×
  motor mass; unsupported components are listed as findings).
* **CFD vs OpenRocket Cd compares two reduced-order models**: OrkCFD's panel-method CFD with boundary-layer coupling
  vs OpenRocket's semi-empirical Barrowman-type drag model. The difference is a method difference, not an error
  against truth, and it is shown, not tuned away. Both use the reference area defined in the file.
* Keyframe fields are solved at a set of flight times and displayed at the slider time by rescaling to the local
  speed and dynamic pressure; Cd and drag force are evaluated by CFD at every plotted point.

### Solver check against published data

`scripts/validate_reference.py` checks a 6:1 prolate spheroid at Re_L = 10⁷, M = 0.1 (sea level):
(A) panel-method surface Cp against the exact potential-flow solution (Lamb, *Hydrodynamics*), and (B) the total
drag coefficient against Hoerner's streamlined-body correlation (*Fluid-Dynamic Drag*, 1965;
C_D ≈ 0.0617 frontal) — it must be within 20 % in both 2D and 3D modes. A flat-plate friction baseline is
printed for context.

### Provenance of the reference data

The sample file `tests/data/whitetail.ork` (OpenRocket 24.12) contains **no simulation time series** — only
summaries. The OpenRocket data used for the Cd and mass comparisons, `tests/data/whitetail_openrocket.ork`, was
regenerated by running the file's own two simulations in OpenRocket 24.12 through the bridge
(`python -m orkcfd.io.openrocket_bridge simulate`) and saving with simulation data. Provenance: the re-simulated
Sim 1 matches the original file's stored summary (max velocity 231.0 vs 231.06 m/s, apogee at 11.967 s). Sim 2's
stored summary is stale in the original file, which the `SUMMARY_MISMATCH` diagnostic reports. OrkCFD's own mass
model is computed independently from the geometry and the vendored thrust curves in `orkcfd/data/motors`
(exported from OpenRocket's motor database). The team-made test rockets (`tests/data/sound_rocket.ork`,
`tests/data/flawed_rocket.ork`) are built from hand-written XML in `tests/data/team_rockets/` by
`scripts/make_test_rockets.py`.

## Diagnostics

| Code | Severity | Meaning |
|---|---|---|
| `STABILITY_LOW` / `STABILITY_MARGINAL` / `STABILITY_HIGH` | error / warning / warning | Minimum stability margin after rod exit < 1.0 cal / 1.0–1.5 cal / > 3.5 cal |
| `RAIL_EXIT_SLOW` | warning | Velocity at launch-rod clearance < 15 m/s |
| `THRUST_TO_WEIGHT_LOW` | warning | Average thrust / launch weight < 5 |
| `TRANSONIC` / `SUPERSONIC` | warning | Max Mach in [0.8, 1.2) / ≥ 1.2 |
| `CRITICAL_MACH` | warning | Local surface Mach ≥ 1 at some keyframe (location reported) |
| `FLOW_SEPARATION` | warning | Boundary layer separates upstream of the base, or the wake starts at a steep boattail |
| `BLUFF_BASE` | warning | Base drag > 35 % of total at max dynamic pressure (consider a boattail) |
| `CFD_DRAG_IMPLAUSIBLE` | warning | A keyframe or Cd-series total drag coefficient is non-finite or not positive |
| `FIN_FLUTTER` | warning | Max velocity > 0.8 × the estimated flutter speed (NACA TN-4197; always a warning because the estimate is conservative and material shear moduli are approximate) |
| `FLUTTER_NOT_EVALUATED` | info | Fin flutter could not be estimated (e.g. unknown fin material or no flight data) |
| `DIAMETER_STEP` | warning | Forward-facing diameter step > 3 % between sections |
| `GEOMETRY_INVALID` | error | Zero/negative dimensions, fins without area |
| `UNSUPPORTED_COMPONENT` | info | Components parsed but excluded from the analysis |
| `SUMMARY_MISMATCH` | warning | The file's stored simulation summary disagrees (> 5 %) with the flight data used |
| `NO_SIMULATIONS`, `NO_MOTOR`, `NO_FLIGHT_DATA`, `OPENROCKET_FAILED`, `ASCENT_TOO_SHORT` | info / warning | Why the app fell back to steady mode |
| `MOTOR_CURVE_MISSING`, `REFERENCE_AREA_MISMATCH` | error / warning | Thrust curve not found; file reference area differs from the geometry's |
| `MASS_FROM_FLIGHT` | info | No mass model (motor curve missing); the mass plot uses the file's simulated Mass column instead |
| `CHECK_FAILED` | info | A diagnostic check raised an error and was skipped; the others still run (the error text is shown) |

## How to add a feature

Every extension point is a registry, so a new feature is new code plus a one-line local edit:

| To add… | Write | Register it in |
|---|---|---|
| a rocket-information value (Info tab) | an `InfoItem(label, compute)` whose `compute(analysis) -> str` returns the text ("—" if not applicable) | `INFO_ITEMS` in `orkcfd/info_items.py` |
| a design diagnostic | a function `check_xxx(ctx: DiagnosticContext) -> list[Finding]` (in a new or existing module under `orkcfd/diagnostics/`) | `CHECKS` in `orkcfd/diagnostics/__init__.py` |
| a GUI tab | an `AnalysisPanel` subclass with `title`, `show_analysis(analysis)` and `set_time(t)` | `PANEL_CLASSES` in `orkcfd/gui/panels.py` |
| a flow-field quantity | a `Quantity(key, display_name, label, unit, field_attr, cmap)` | `QUANTITIES` in `orkcfd/viz/style.py` |
| a CFD solver | a class implementing the `FlowSolver` protocol (`orkcfd/model/flow.py`) | `SOLVERS` in `orkcfd/cfd/__init__.py` |
| a motor | a RASP `.eng` thrust curve file | `orkcfd/data/motors/` or `~/.orkcfd/motors/` |

Example — show the rocket's fineness ratio in the Info tab (one entry in `INFO_ITEMS`):

```python
InfoItem("Fineness ratio", lambda analysis: f"{analysis.document.rocket.length / analysis.document.rocket.reference_length:.1f}"),
```

Code layout (one purpose per module, each with a docstring header): `orkcfd/model` (shared data classes),
`orkcfd/io` (`.ork` parser and OpenRocket bridge), `orkcfd/physics` (motors, mass, stability), `orkcfd/cfd`
(solvers, boundary layer, drag), `orkcfd/pipeline` (flight source, sampling, analysis), `orkcfd/diagnostics`,
`orkcfd/viz` (matplotlib drawing), `orkcfd/gui` (PySide6 window and panels), `orkcfd/export.py` (headless
screenshots).

## Screenshots

Generated with
`python -m orkcfd.export tests/data/whitetail_openrocket.ork --modes "2d,3d" --times auto --out docs/screenshots`
(whitetail, OpenRocket-simulated flight, HP-H135W motor). See `docs/screenshots/summary.json` for the times, Mach
numbers and Cd values behind each image.

Times chosen automatically: mid-boost (1.04 s), maximum Mach (1.64 s, M 0.68), mid-coast (7.02 s) and just before
apogee (11.47 s). Each image is a full-window grab of the app.

**2D axisymmetric, velocity at maximum Mach (t = 1.64 s)**: nose and shoulder acceleration, stagnation at the
tip, the modelled base wake (hatched) and the fin outline:

![2D velocity at max Mach](docs/screenshots/whitetail_openrocket_2d_speed_t001.64s.png)

**2D axisymmetric, static pressure just before apogee (t = 11.47 s)**:

![2D pressure near apogee](docs/screenshots/whitetail_openrocket_2d_pressure_t011.47s.png)

**3D, velocity at maximum Mach (t = 1.64 s)**: surface Cp on body and fins with a meridional slice through a
fin (left) and the cross-flow plane at mid fin chord, where the four fins disturb the flow (right):

![3D velocity at max Mach](docs/screenshots/whitetail_openrocket_3d_speed_t001.64s.png)

**3D, static pressure in the coast phase (t = 7.02 s)**:

![3D pressure during coast](docs/screenshots/whitetail_openrocket_3d_pressure_t007.02s.png)

All images (both modes × velocity and pressure × 4 times) are in [`docs/screenshots`](docs/screenshots).

## License

See [LICENSE](LICENSE).
