"""Allow running FAST-MK via ``python -m fast_mk``."""

from fast_mk.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
