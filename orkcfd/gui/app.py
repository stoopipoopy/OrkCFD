"""QApplication bootstrap: create the app and main window, optionally open and analyze a file from the command line."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from PySide6.QtCore import QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="orkcfd", description="Airflow over OpenRocket designs during the ascent.")
    parser.add_argument("ork", nargs="?", help="OpenRocket .ork file to open and analyze")
    parser.add_argument("--mode", choices=("2d", "3d"), default="2d", help="CFD mode to start with")
    parser.add_argument("--verbose", action="store_true", help="log debug messages")
    return parser.parse_args(list(argv))


def _open_initial_file(window, path: str, mode: str) -> None:
    window.set_mode(mode)
    if window.load_file(path):
        window.run_analysis()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the GUI event loop; returns the process exit code."""
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app = QApplication.instance() or QApplication([sys.argv[0]])
    from orkcfd.gui.main_window import ICON_PATH, MainWindow  # noqa: PLC0415 (after QApplication exists)

    if ICON_PATH.is_file():
        app.setWindowIcon(QIcon(str(ICON_PATH)))
    window = MainWindow()
    window.show()
    if args.ork:
        QTimer.singleShot(0, lambda: _open_initial_file(window, args.ork, args.mode))
    return app.exec()
