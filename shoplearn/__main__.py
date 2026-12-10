"""Command-line entry point for shoplearn."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from lab08_core import ShopParams, compare_strategies, greedy_policy, run_value_iteration, score_policy
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import GAMMA, Settings, Training


def nonnegative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be at least 0")
    return value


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


def evaluate(args):
    training = Training.load(args.file)
    policy = greedy_policy(training.q, training.mask)
    score = score_policy(training.params, policy, GAMMA)
    optimum = run_value_iteration(training.params, GAMMA, bellman_backup).score
    q_bytes = np.ascontiguousarray(training.q, dtype="<f8").tobytes()
    return {
        "days_trained": training.days_trained,
        "fee": training.settings.fee,
        "seed": training.settings.seed,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": policy.probs.argmax(axis=1).tolist(),
        "q_sha256": hashlib.sha256(q_bytes).hexdigest(),
    }


def compare(args):
    if args.n_seeds < 2:
        raise ValueError("--n-seeds must be at least 2")
    result = compare_strategies(
        ShopParams(order_fixed_cost=args.fee),
        GAMMA,
        backup=bellman_backup,
        choose_action=epsilon_greedy,
        update=q_update,
        q_steps=args.days,
        seeds=tuple(range(args.n_seeds)),
    )
    route_keys = ("route", "runs", "regret_mean", "score_sd")
    return {
        "fee": args.fee,
        "days": args.days,
        "n_seeds": args.n_seeds,
        "optimum": result.optimum,
        "routes": [{key: row[key] for key in route_keys} for row in result.rows()],
    }


def main():
    parser = argparse.ArgumentParser(prog="python -m shoplearn")
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="train and save a Q-learning checkpoint")
    train_parser.add_argument("--fee", type=nonnegative_int, required=True)
    train_parser.add_argument("--days", type=positive_int, required=True)
    train_parser.add_argument("--seed", type=nonnegative_int, required=True)
    train_parser.add_argument("--out", type=Path, required=True)
    train_parser.add_argument("--resume", type=Path)
    train_parser.add_argument("--alpha", type=float)
    train_parser.add_argument("--half-life", type=float)
    train_parser.add_argument("--epsilon", type=float)
    train_parser.set_defaults(run=train)

    evaluate_parser = commands.add_parser("evaluate", help="score a saved Q-learning policy")
    evaluate_parser.add_argument("file", type=Path)
    evaluate_parser.set_defaults(run=evaluate)

    compare_parser = commands.add_parser("compare", help="compare the three Lab 07 strategies")
    compare_parser.add_argument("--fee", type=nonnegative_int, required=True)
    compare_parser.add_argument("--days", type=positive_int, required=True)
    compare_parser.add_argument("--n-seeds", type=positive_int, required=True)
    compare_parser.set_defaults(run=compare)

    args = parser.parse_args()
    try:
        result = args.run(args)
        if result is not None:
            print(json.dumps(result, allow_nan=False))
    except (OSError, OverflowError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
