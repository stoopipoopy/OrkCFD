"""Optional OpenRocket 24.12+ bridge: re-simulate an .ork file and export motor thrust curves via JPype.

The JVM only ever runs in a child process: the app calls `run_bridge`, which starts
`python -m orkcfd.io.openrocket_bridge simulate SRC DST | motors SRC OUTDIR` and kills it on cancel or timeout.
JPype is imported lazily, so importing this module never requires JPype or Java.
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator, Sequence
from pathlib import Path

from orkcfd.model.analysis import AnalysisCancelled
from orkcfd.model.flow import CancelCheck

logger = logging.getLogger(__name__)

JAR_ENV = "ORKCFD_OPENROCKET_JAR"
JVM_ENV = "ORKCFD_JVM"
DEFAULT_INSTALL_DIR = Path(r"C:\Program Files\OpenRocket")
JAR_GLOB = "jar/OpenRocket-*.jar"
BUNDLED_JVM = Path("jre") / "bin" / "server" / "jvm.dll"

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_UNSUPPORTED_VERSION = 3
UNSUPPORTED_VERSION_MESSAGE = "OpenRocket 24.12+ required for automatic re-simulation"

POLL_INTERVAL_S = 0.2
STDERR_TAIL_LINES = 20


class BridgeError(RuntimeError):
    """The OpenRocket bridge process failed, timed out or could not be started."""


class UnsupportedOpenRocketError(BridgeError):
    """The installed OpenRocket lacks the `info.openrocket` API (pre-24.12)."""


# ---------------------------------------------------------------------------------------------------------------
# Locating OpenRocket
# ---------------------------------------------------------------------------------------------------------------

def find_openrocket() -> tuple[Path, Path] | None:
    """Return (OpenRocket jar, jvm.dll) or None when JPype, the jar or the JVM is missing."""
    if importlib.util.find_spec("jpype") is None:
        return None
    jar = _find_jar()
    jvm = _find_jvm(jar) if jar else None
    if jar is None or jvm is None:
        return None
    return jar, jvm


def _find_jar() -> Path | None:
    env_jar = os.environ.get(JAR_ENV)
    if env_jar:
        return Path(env_jar) if Path(env_jar).is_file() else None
    candidates = sorted(glob.glob(str(DEFAULT_INSTALL_DIR / JAR_GLOB)))
    return Path(candidates[-1]) if candidates else None


def _find_jvm(jar: Path) -> Path | None:
    env_jvm = os.environ.get(JVM_ENV)
    if env_jvm:
        return Path(env_jvm) if Path(env_jvm).is_file() else None
    bundled = jar.parent.parent / BUNDLED_JVM
    if bundled.is_file():
        return bundled
    try:
        import jpype  # noqa: PLC0415 (optional dependency)
        return Path(jpype.getDefaultJVMPath())
    except Exception:  # noqa: BLE001 (JPype raises various errors when no Java is installed)
        return None


# ---------------------------------------------------------------------------------------------------------------
# Subprocess runner (the only way the app starts the bridge)
# ---------------------------------------------------------------------------------------------------------------

def run_bridge(args: list[str], cancel: CancelCheck | None, timeout: float = 180.0) -> None:
    """Run the bridge CLI with `args` in a child process; raise AnalysisCancelled or BridgeError on failure."""
    argv = [sys.executable, "-m", "orkcfd.io.openrocket_bridge", *[str(arg) for arg in args]]
    return_code, output_tail = run_subprocess(argv, cancel, timeout)
    if return_code == EXIT_UNSUPPORTED_VERSION:
        raise UnsupportedOpenRocketError(UNSUPPORTED_VERSION_MESSAGE)
    if return_code != EXIT_OK:
        raise BridgeError(f"OpenRocket bridge exited with code {return_code}:\n{output_tail}")


def run_subprocess(argv: Sequence[str], cancel: CancelCheck | None, timeout: float) -> tuple[int, str]:
    """Run `argv` (no shell), polling `cancel` every 0.2 s; return (exit code, tail of stdout+stderr).

    The process is killed on cancel (AnalysisCancelled) or after `timeout` seconds (BridgeError).
    Output goes to a temporary file so a chatty JVM can never block on a full pipe.
    """
    with tempfile.TemporaryFile() as output_file:
        try:
            process = subprocess.Popen(list(argv), stdout=output_file, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL)
        except OSError as error:
            raise BridgeError(f"could not start {argv[0]}: {error}") from error
        _wait_or_kill(process, cancel, timeout, output_file)
        return process.returncode, _read_tail(output_file)


def _wait_or_kill(process: subprocess.Popen, cancel: CancelCheck | None, timeout: float, output_file) -> None:
    deadline = time.monotonic() + timeout
    while process.poll() is None:
        if cancel is not None and cancel():
            _kill(process)
            raise AnalysisCancelled("OpenRocket bridge cancelled")
        if time.monotonic() > deadline:
            _kill(process)
            raise BridgeError(f"OpenRocket bridge timed out after {timeout:.0f} s:\n{_read_tail(output_file)}")
        time.sleep(POLL_INTERVAL_S)


def _kill(process: subprocess.Popen) -> None:
    process.kill()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        logger.warning("bridge process %s did not exit after kill", process.pid)


def _read_tail(output_file) -> str:
    output_file.flush()
    output_file.seek(0)
    lines = output_file.read().decode("utf-8", errors="replace").splitlines()
    return "\n".join(lines[-STDERR_TAIL_LINES:])


# ---------------------------------------------------------------------------------------------------------------
# In-process OpenRocket session (runs only inside the bridge child process)
# ---------------------------------------------------------------------------------------------------------------

def start_openrocket(jar: Path, jvm: Path):
    """Start the JVM headless, initialise OpenRocket's injector and return the `info.openrocket` package."""
    import jpype  # noqa: PLC0415 (optional dependency, child process only)
    import jpype.imports  # noqa: F401, PLC0415 (enables Java package imports)

    if not jpype.isJVMStarted():
        jpype.startJVM(str(jvm), "-Djava.awt.headless=true", classpath=[str(jar)], convertStrings=True)
    _quiet_java_logging()
    try:
        orp = jpype.JPackage("info").openrocket
        gui_module = orp.swing.startup.GuiModule()
        plugin_module = orp.core.plugin.PluginModule()
    except (AttributeError, TypeError) as error:
        raise UnsupportedOpenRocketError(UNSUPPORTED_VERSION_MESSAGE) from error
    guice = jpype.JClass("com.google.inject.Guice")
    orp.core.startup.Application.setInjector(guice.createInjector(gui_module, plugin_module))
    gui_module.startLoader()
    return orp


def _quiet_java_logging() -> None:
    """Raise OpenRocket's logback root level from DEBUG to WARN so the bridge output stays readable."""
    import jpype  # noqa: PLC0415
    try:
        root = jpype.JClass("org.slf4j.LoggerFactory").getLogger("ROOT")
        root.setLevel(jpype.JClass("ch.qos.logback.classic.Level").WARN)
    except Exception:  # noqa: BLE001 (logging backend differs between OpenRocket builds; purely cosmetic)
        logger.debug("could not adjust OpenRocket log level")


def load_document(orp, path: Path):
    """Load an .ork file into an OpenRocketDocument."""
    java_file = _java_file(path)
    return orp.core.file.GeneralRocketLoader(java_file).load()


def simulate_document(orp, document, destination: Path) -> None:
    """Run every simulation of `document` and save it to `destination` including the simulation data."""
    for index in range(document.getSimulationCount()):
        simulation = document.getSimulation(index)
        logger.info("simulating %s", simulation.getName())
        simulation.simulate()
    options = document.getDefaultStorageOptions()
    options.setSaveSimulationData(True)
    orp.core.file.GeneralRocketSaver().save(_java_file(destination), document, options)


def iter_document_motors(document) -> Iterator:
    """Yield each distinct motor (Java Motor) used by any flight configuration of the rocket."""
    rocket = document.getRocket()
    seen: set[str] = set()
    for config_id in rocket.getIds():
        configuration = rocket.getFlightConfiguration(config_id)
        for motor_configuration in configuration.getActiveMotors():
            motor = motor_configuration.getMotor()
            if motor is None:
                continue
            key = f"{motor.getManufacturer()}|{motor.getDesignation()}"
            if key not in seen:
                seen.add(key)
                yield motor


def export_motors(document, output_dir: Path) -> list[Path]:
    """Write a RASP .eng file for every motor of every configuration; return the written paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for motor in iter_document_motors(document):
        manufacturer = str(motor.getManufacturer().getSimpleName())
        designation = str(motor.getDesignation())
        path = output_dir / eng_file_name(manufacturer, designation)
        path.write_text(format_rasp(_motor_record(motor, manufacturer, designation)), encoding="ascii", newline="\n")
        logger.info("wrote %s", path)
        written.append(path)
    return written


def _motor_record(motor, manufacturer: str, designation: str) -> dict:
    return {
        "designation": designation,
        "manufacturer": manufacturer,
        "diameter": float(motor.getDiameter()),
        "length": float(motor.getLength()),
        "delays": [float(delay) for delay in motor.getStandardDelays()],
        "launch_mass": float(motor.getLaunchMass()),
        "burnout_mass": float(motor.getBurnoutMass()),
        "time": [float(t) for t in motor.getTimePoints()],
        "thrust": [float(f) for f in motor.getThrustPoints()],
        "comment": f"exported from OpenRocket motor database (digest {motor.getDigest()})",
    }


def _java_file(path: Path):
    import jpype  # noqa: PLC0415
    return jpype.JClass("java.io.File")(str(Path(path).resolve()))


# ---------------------------------------------------------------------------------------------------------------
# RASP formatting (pure Python)
# ---------------------------------------------------------------------------------------------------------------

def eng_file_name(manufacturer: str, designation: str) -> str:
    """`<Manufacturer>_<designation>.eng` with characters unsafe in file names replaced by '_'."""
    def safe(text: str) -> str:
        return re.sub(r"[^A-Za-z0-9.+\-_]", "_", text.strip())
    return f"{safe(manufacturer)}_{safe(designation)}.eng"


def format_delays(delays: Sequence[float]) -> str:
    """RASP delay field: dash-separated whole seconds, or 'P' (plugged) when there are no usable delays."""
    usable = [delay for delay in delays if delay == delay and 0 <= delay < 1000]  # drops NaN / plugged markers
    return "-".join(f"{delay:g}" for delay in usable) if usable else "P"


def format_rasp(record: dict) -> str:
    """Render a motor record (SI units) as RASP .eng text: comment, header line, `time thrust` rows."""
    header = " ".join([
        record["designation"].replace(" ", "_"),
        f"{record['diameter'] * 1000:g}",
        f"{record['length'] * 1000:g}",
        format_delays(record["delays"]),
        f"{record['launch_mass'] - record['burnout_mass']:.5f}",
        f"{record['launch_mass']:.5f}",
        record["manufacturer"].replace(" ", "_"),
    ])
    rows = [f"   {t:.4f} {f:.3f}" for t, f in zip(record["time"], record["thrust"]) if t > 0 or f > 0]
    if not rows or float(rows[-1].split()[1]) != 0.0:
        rows.append(f"   {record['time'][-1]:.4f} 0.000")
    return "\n".join([f"; {record['comment']}", header, *rows, ";"]) + "\n"


# ---------------------------------------------------------------------------------------------------------------
# Command line (executed in the child process)
# ---------------------------------------------------------------------------------------------------------------

def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m orkcfd.io.openrocket_bridge", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    simulate = commands.add_parser("simulate", help="run all simulations and save SRC with simulation data to DST")
    simulate.add_argument("source", type=Path)
    simulate.add_argument("destination", type=Path)
    motors = commands.add_parser("motors", help="export RASP .eng thrust curves of all motors in SRC to OUTDIR")
    motors.add_argument("source", type=Path)
    motors.add_argument("output_dir", type=Path)
    return parser.parse_args(argv)


def _run_command(args: argparse.Namespace, jar: Path, jvm: Path) -> None:
    orp = start_openrocket(jar, jvm)
    document = load_document(orp, args.source)
    if args.command == "simulate":
        simulate_document(orp, document, args.destination)
    else:
        if not export_motors(document, args.output_dir):
            raise BridgeError(f"no motors found in {args.source}")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; returns 0 ok, 1 failure, 3 unsupported/missing OpenRocket."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    located = find_openrocket()
    if located is None:
        logger.error("OpenRocket jar, JVM or JPype not found. %s", UNSUPPORTED_VERSION_MESSAGE)
        return EXIT_UNSUPPORTED_VERSION
    try:
        _run_command(args, *located)
    except UnsupportedOpenRocketError:
        logger.error(UNSUPPORTED_VERSION_MESSAGE)
        return EXIT_UNSUPPORTED_VERSION
    except Exception as error:  # noqa: BLE001 (Java exceptions surface as various types)
        logger.error("bridge %s failed: %s", args.command, error)
        return EXIT_FAILED
    return EXIT_OK


if __name__ == "__main__":
    sys.stdout.flush()
    # os._exit skips JVM shutdown hooks of OpenRocket's non-daemon threads, which can otherwise keep the process alive.
    exit_code = main()
    logging.shutdown()
    os._exit(exit_code)
