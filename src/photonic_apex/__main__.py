"""Allow running via `python -m photonic_apex`."""

from __future__ import annotations

from photonic_apex.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
