"""Allow `python -m omnix ...` as an alias for the omnix CLI."""

from omnix.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
