"""
Run LucidTree as a GTP engine on stdin/stdout.

    uv run python -m lucidtree.gtp                                  # v1.pt, MCTS 400 sims
    uv run python -m lucidtree.gtp --model models/v2.pt --sims 800 --device mps
    uv run python -m lucidtree.gtp --algo nn                        # policy head only
    uv run python -m lucidtree.gtp --algo random                    # no network

Logging goes to stderr, so stdout carries nothing but GTP responses.
"""

from __future__ import annotations

import argparse
import logging
import sys

from lucidtree.constants import KOMI
from lucidtree.gtp.engine import GTP_RULES, GtpEngine, build_picker


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m lucidtree.gtp", description="LucidTree GTP engine"
    )
    parser.add_argument(
        "--algo",
        choices=("mcts", "nn", "random"),
        default="mcts",
        help="move selection (default: mcts)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="checkpoint: a .pt path, or a name under models/ (default: v3)",
    )
    parser.add_argument(
        "--device", default="cpu", help="torch device: cpu, mps or cuda (default: cpu)"
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="torch CPU threads; use 1 when running several engines in parallel",
    )
    parser.add_argument(
        "--sims",
        type=int,
        default=400,
        help="MCTS simulations per move (default: 400)",
    )
    parser.add_argument("--c-puct", type=float, default=1.5)
    parser.add_argument(
        "--randomize-moves",
        type=int,
        default=0,
        help="sample the first N moves of a game in proportion to visits/policy "
        "instead of playing the best move (default: 0)",
    )
    parser.add_argument(
        "--resign-threshold",
        type=float,
        default=0.0,
        help="resign when the winrate stays below this (0-1); 0 disables (default)",
    )
    parser.add_argument(
        "--resign-consecutive",
        type=int,
        default=3,
        help="own moves in a row below the threshold before resigning (default: 3)",
    )
    parser.add_argument(
        "--pass-when-settled",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="pass instead of filling settled territory, so games end with two "
        "passes like human games (default: on; --no-pass-when-settled restores "
        "the raw search choice)",
    )
    parser.add_argument(
        "--avoid-repetition",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="never recreate an earlier board position (positional superko), "
        "so capture cycles cannot run a game to the move cap (default: on)",
    )
    parser.add_argument(
        "--max-ko-captures",
        type=int,
        default=8,
        help="stop retaking a ko once it has seen this many captures, so games "
        "end instead of cycling through several kos; 0 = no limit (default: 8)",
    )
    parser.add_argument(
        "--nn-cache-size",
        type=int,
        default=0,
        help="keep up to this many network evaluations for the whole game, so "
        "a search reuses the previous move's subtree; moves are unchanged, "
        "only faster (~1.5 KB each; 0 = a fresh cache per search, default)",
    )
    parser.add_argument("--komi", type=float, default=KOMI)
    parser.add_argument(
        "--rules",
        choices=GTP_RULES,
        default="chinese",
        help="scoring used at MCTS terminal nodes and by final_score (default: chinese)",
    )
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
    if args.threads is not None and args.algo != "random":
        import torch

        torch.set_num_threads(args.threads)
    picker = build_picker(
        algo=args.algo,
        model=args.model,
        device=args.device,
        num_simulations=args.sims,
        c_puct=args.c_puct,
        randomize_moves=args.randomize_moves,
        resign_threshold=args.resign_threshold,
        resign_consecutive=args.resign_consecutive,
        seed=args.seed,
        pass_when_settled=args.pass_when_settled,
        avoid_repetition=args.avoid_repetition,
        max_ko_captures=args.max_ko_captures,
        nn_cache_size=args.nn_cache_size,
    )
    GtpEngine(picker, komi=args.komi, rules=args.rules).run()


if __name__ == "__main__":
    main()
