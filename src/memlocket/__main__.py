"""Allow ``python -m memlocket`` to behave exactly like the console script."""
from memlocket.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
