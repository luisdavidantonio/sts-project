"""CLI: python -m src.runners [stage ...] [--no-write] [--list]."""

from __future__ import annotations

import argparse
import warnings

import matplotlib

matplotlib.use("Agg")

from src.runners.context import RunContext, ensure_resources  # noqa: E402
from src.runners.stages import STAGES, resolve, run_stages  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m src.runners", description="Run STS experiment stages.")
    parser.add_argument("stages", nargs="*", default=["all"], metavar="stage",
                        help=f"stages to run (dependencies are added automatically): {', '.join(STAGES)}, all")
    parser.add_argument("--no-write", action="store_true", help="print results without writing results/, figures or slides")
    parser.add_argument("--list", action="store_true", help="list stages with their dependencies and exit")
    args = parser.parse_args()

    if args.list:
        for name, stage in STAGES.items():
            print(f"{name:13s} {(stage.func.__doc__ or '').strip()}  [after: {', '.join(stage.deps) or '-'}]")
        return

    unknown = sorted(set(args.stages) - {*STAGES, "all"})
    if unknown:
        parser.error(f"unknown stage(s): {', '.join(unknown)}")
    names = list(STAGES) if "all" in args.stages else args.stages
    warnings.filterwarnings("ignore")
    ensure_resources()
    print("running:", " -> ".join(resolve(names)))
    run_stages(names, RunContext(write=not args.no_write))


if __name__ == "__main__":
    main()
