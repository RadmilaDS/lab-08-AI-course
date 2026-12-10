"""Command-line entry point for shoplearn."""

import argparse
from pathlib import Path

from shoplearn.training import Settings, Training


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def train(args):
    options = {
        "fee": args.fee,
        "seed": args.seed,
        **{name: getattr(args, name) for name in ("alpha", "half_life", "epsilon")
           if getattr(args, name) is not None},
    }
    if args.resume is None:
        training = Training.start(Settings(**options))
    else:
        training = Training.load(args.resume)
        for name, value in options.items():
            if value != getattr(training.settings, name):
                flag = name.replace("_", "-")
                raise ValueError(f"--{flag} does not match the checkpoint")
    training.advance(args.days)
    training.save(args.out)


def main():
    parser = argparse.ArgumentParser(prog="python -m shoplearn")
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="train and save a Q-learning checkpoint")
    train_parser.add_argument("--fee", type=int, required=True)
    train_parser.add_argument("--days", type=positive_int, required=True)
    train_parser.add_argument("--seed", type=int, required=True)
    train_parser.add_argument("--out", type=Path, required=True)
    train_parser.add_argument("--resume", type=Path)
    train_parser.add_argument("--alpha", type=float)
    train_parser.add_argument("--half-life", type=float)
    train_parser.add_argument("--epsilon", type=float)
    train_parser.set_defaults(run=train)
    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, OverflowError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
