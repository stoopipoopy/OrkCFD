"""Entry point of the desktop app: `python -m orkcfd [file.ork]` (also the `orkcfd` console script)."""

from orkcfd.gui.app import main

if __name__ == "__main__":
    raise SystemExit(main())
