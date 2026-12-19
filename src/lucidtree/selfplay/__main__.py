"""
Generate self-play training games.

    uv run python -m lucidtree.selfplay --model v3 --games 2000 --workers 12 \\
        --out data/selfplay/gen000 \\
        --referee "$HOME/opt/gnugo/bin/gnugo --mode gtp --chinese-rules"

See :mod:`lucidtree.selfplay.runner` for the output layout and
:mod:`lucidtree.selfplay.game` for how each game is played.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lucidtree.constants import SHARD_SIZE
from lucidtree.selfplay.game import SelfPlayConfig
from lucidtree.selfplay.runner import RunConfig, run


def _fpu(text: str) -> float | None:
    """--fpu-reduction: a number >= 0, or "off"/"none" for the unmodified search."""
    if text.lower() in ("off", "none"):
        return None
    value = float(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be >= 0, or 'off'")
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    defaults = SelfPlayConfig()
    parser = argparse.ArgumentParser(
        prog="python -m lucidtree.selfplay",
        description="Play self-play games with MCTS and write training shards.",
    )
    parser.add_argument("--model", default="v3", help="checkpoint name or .pt path")
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--device", default="cpu", help="cpu, mps or cuda (default: cpu)"
    )
    parser.add_argument(
        "--threads", type=int, default=1, help="torch threads per worker"
    )
    parser.add_argument(
        "--concurrent-games",
        type=int,
        default=1,
        help="games each worker plays at once, with their network evaluations "
        "run as one batch (for --device mps/cuda, e.g. 64 with 2-4 workers); "
        "1 = one game at a time (default)",
    )
    parser.add_argument("--generation", type=int, default=defaults.generation)
    parser.add_argument("--full-sims", type=int, default=defaults.full_sims)
    parser.add_argument("--fast-sims", type=int, default=defaults.fast_sims)
    parser.add_argument(
        "--full-prob",
        type=float,
        default=defaults.full_prob,
        help="share of moves that get a full search (1 = no playout caps)",
    )
    parser.add_argument("--c-puct", type=float, default=defaults.c_puct)
    parser.add_argument(
        "--dirichlet-alpha", type=float, default=defaults.dirichlet_alpha
    )
    parser.add_argument(
        "--dirichlet-epsilon", type=float, default=defaults.dirichlet_epsilon
    )
    parser.add_argument(
        "--fpu-reduction",
        type=_fpu,
        default=defaults.fpu_reduction,
        metavar="R|off",
        help="first-play urgency: unvisited moves score the node's value minus R * "
        "sqrt(explored prior) instead of 0 (default %(default)s; 'off' = the "
        "unmodified search)",
    )
    parser.add_argument("--sample-moves", type=int, default=defaults.sample_moves)
    parser.add_argument(
        "--sample-temperature",
        type=float,
        default=defaults.sample_temperature,
        help="opening sampling temperature on root visits (1 = proportional)",
    )
    parser.add_argument("--komi", type=float, default=defaults.komi)
    parser.add_argument(
        "--resign-threshold",
        type=float,
        default=defaults.resign_threshold,
        help="resign below this winrate (0 = never)",
    )
    parser.add_argument(
        "--resign-consecutive", type=int, default=defaults.resign_consecutive
    )
    parser.add_argument(
        "--resign-min-moves",
        type=int,
        default=defaults.resign_min_moves,
        help="no resigning before this move number",
    )
    parser.add_argument("--no-resign-prob", type=float, default=defaults.no_resign_prob)
    parser.add_argument("--max-moves", type=int, default=defaults.max_moves)
    parser.add_argument("--top-k", type=int, default=defaults.top_k)
    parser.add_argument(
        "--nn-cache-size",
        type=int,
        default=defaults.nn_cache_size,
        help="network evaluations kept for the whole game (~1.5 KB each per "
        "worker); same games, fewer forward passes; 0 = off",
    )
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--shard-size", type=int, default=SHARD_SIZE)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--referee",
        default=None,
        help="GTP engine command that scores games ending in passes or at the cap "
        "(GnuGo final_score); without it the naive count is used",
    )
    parser.add_argument("--save-sgf", action="store_true", help="also write sgf/")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    selfplay = SelfPlayConfig(
        full_sims=args.full_sims,
        fast_sims=args.fast_sims,
        full_prob=args.full_prob,
        c_puct=args.c_puct,
        dirichlet_alpha=args.dirichlet_alpha,
        dirichlet_epsilon=args.dirichlet_epsilon,
        fpu_reduction=args.fpu_reduction,
        sample_moves=args.sample_moves,
        sample_temperature=args.sample_temperature,
        komi=args.komi,
        resign_threshold=args.resign_threshold,
        resign_consecutive=args.resign_consecutive,
        resign_min_moves=args.resign_min_moves,
        no_resign_prob=args.no_resign_prob,
        max_moves=args.max_moves,
        top_k=args.top_k,
        nn_cache_size=args.nn_cache_size,
        generation=args.generation,
    )
    config = RunConfig(
        model=args.model,
        out=args.out,
        games=args.games,
        workers=args.workers,
        device=args.device,
        threads=args.threads,
        val_fraction=args.val_fraction,
        shard_size=args.shard_size,
        seed=args.seed,
        referee=args.referee,
        save_sgf=args.save_sgf,
        concurrent_games=args.concurrent_games,
    )
    summary = run(config, selfplay, log=lambda line: print(line, file=sys.stderr))
    print(json.dumps(summary, indent=2))
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
