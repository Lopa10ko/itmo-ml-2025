import argparse
import sys
from pathlib import Path

from pydantic import ValidationError

from .settings import Settings
from .workflow import run_report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate an analytical report from an OWID Energy CSV.")
    parser.add_argument("--csv", type=Path, required=True, help="Input CSV file")
    parser.add_argument("--request", required=True, help="Report goal in natural language")
    args = parser.parse_args(argv)
    try:
        saved, message, reason = run_report(args.csv, args.request, Settings())
    except (OSError, ValueError, ValidationError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    if saved:
        path, complete = saved
        print(f"{'Complete' if complete else 'Partial'} report: {path.resolve()}")
        return 0 if complete else 1
    print(message or f"Report was not generated ({reason}).", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
