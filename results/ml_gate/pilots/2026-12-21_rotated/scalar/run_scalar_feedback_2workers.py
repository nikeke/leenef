"""Run the frozen scalar-feedback diagnostic with two spawned workers."""

import argparse
from pathlib import Path

import run_scalar_feedback as run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--summary", action="store_true")
    args = parser.parse_args()

    run.forward.WORKERS = 2
    if args.summary:
        run.summarize(args.out)
    else:
        run.forward.configure()
        run.run(args.out, args.resume)


if __name__ == "__main__":
    main()
