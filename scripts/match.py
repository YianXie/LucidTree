"""
Play two GTP engines against each other and report the Elo difference.

    # new checkpoint vs the current one, 100 games, 4 at a time, pro openings
    uv run python -m scripts.match \\
        --engine-a "python -m lucidtree.gtp --model models/v2.pt --sims 200 --threads 1" \\
        --engine-b "python -m lucidtree.gtp --model models/v1.pt --sims 200 --threads 1" \\
        --name-a v2 --name-b v1 \\
        --games 100 --parallel 4 --openings data/raw/sgf --opening-moves 8 \\
        --referee "gnugo --mode gtp --chinese-rules" --out matches/v2-vs-v1

    # against GnuGo as a fixed yardstick
    uv run python -m scripts.match \\
        --engine-a "python -m lucidtree.gtp --sims 400 --threads 1" \\
        --engine-b "gnugo --mode gtp --level 10 --chinese-rules" --name-a lucidtree \\
        --name-b gnugo10 --games 50 --parallel 4 --openings data/raw/sgf

    # gate a candidate: stop as soon as "+35 Elo" or "no better" is clear
    uv run python -m scripts.match --engine-a "... --model models/gen002.pt ..." \\
        --engine-b "... --model models/gen001.pt ..." --games 400 --sprt --out matches/gate

Each pair of games shares an opening with colours swapped. Results stream to
stdout as games finish; with --out, every game is also saved as SGF plus one
JSON line in results.jsonl, each engine's stderr goes to logs/, and the final
numbers go to summary.json.

With --sprt the exit code is the verdict: 0 = A is stronger (H1 accepted),
1 = it is not (H0 accepted), 3 = undecided after --games games.

See lucidtree.gtp.match for how games are ended, scored and forfeited.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

from lucidtree.constants import BOARD_SIZE, KOMI, SUPPORTED_BOARD_SIZES
from lucidtree.gtp.match import (
    EloEstimate,
    GameResult,
    MatchConfig,
    MatchSummary,
    SprtConfig,
    load_openings,
    run_match,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.match",
        description="Play two GTP engines against each other and estimate Elo.",
    )
    parser.add_argument("--engine-a", required=True, help="command for engine A")
    parser.add_argument("--engine-b", required=True, help="command for engine B")
    parser.add_argument("--name-a", default="A")
    parser.add_argument("--name-b", default="B")
    parser.add_argument(
        "--games", type=int, default=20, help="games to play, rounded up to even"
    )
    parser.add_argument(
        "--parallel", type=int, default=1, help="games played at the same time"
    )
    parser.add_argument("--komi", type=float, default=KOMI)
    parser.add_argument(
        "--board-size",
        type=int,
        choices=SUPPORTED_BOARD_SIZES,
        default=BOARD_SIZE,
        help="board size; openings of other sizes are skipped (default: 19)",
    )
    parser.add_argument(
        "--rules",
        choices=("chinese", "japanese"),
        default="chinese",
        help="rules for the fallback naive score when there is no referee",
    )
    parser.add_argument(
        "--max-moves",
        type=int,
        default=450,
        help="stop and score a game after this many moves (default: 450)",
    )
    parser.add_argument(
        "--openings",
        type=Path,
        nargs="*",
        default=[],
        help="SGF files or directories to draw openings from",
    )
    parser.add_argument(
        "--opening-moves",
        type=int,
        default=8,
        help="moves taken from each opening game (default: 8)",
    )
    parser.add_argument(
        "--referee",
        default=None,
        help="GTP engine that scores finished games with final_score "
        '(e.g. "gnugo --mode gtp --chinese-rules")',
    )
    parser.add_argument("--out", type=Path, default=None, help="output directory")
    parser.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="seconds an engine may take per command (default: 600)",
    )
    parser.add_argument("--seed", type=int, default=0, help="opening shuffle seed")
    parser.add_argument(
        "--sprt",
        action="store_true",
        help="stop early with a sequential test of H1 (A is --sprt-elo1 stronger) "
        "against H0 (--sprt-elo0); --games is then the most to play",
    )
    parser.add_argument("--sprt-elo0", type=float, default=0.0)
    parser.add_argument("--sprt-elo1", type=float, default=35.0)
    parser.add_argument("--sprt-alpha", type=float, default=0.05)
    parser.add_argument("--sprt-beta", type=float, default=0.05)
    return parser.parse_args(argv)


def summary_dict(args: argparse.Namespace, summary: MatchSummary) -> dict[str, object]:
    """The match's final numbers, as written to summary.json."""
    elo = summary.elo

    def finite(value: float) -> float | None:
        return value if math.isfinite(value) else None

    sprt = None
    if summary.sprt is not None:
        sprt = {
            "elo0": args.sprt_elo0,
            "elo1": args.sprt_elo1,
            "alpha": args.sprt_alpha,
            "beta": args.sprt_beta,
            "llr": summary.sprt.llr,
            "lower": summary.sprt.lower,
            "upper": summary.sprt.upper,
            "decision": summary.sprt.decision,
        }
    return {
        "name_a": args.name_a,
        "name_b": args.name_b,
        "games": elo.games,
        "wins": elo.wins,
        "draws": elo.draws,
        "losses": elo.losses,
        "score": elo.score,
        "elo": finite(elo.elo),
        "elo_low": finite(elo.elo_low),
        "elo_high": finite(elo.elo_high),
        "black_wins": summary.black_wins,
        "void_games": summary.void_games,
        "capped_games": summary.capped_games,
        "duplicate_games": summary.duplicate_games,
        "sprt": sprt,
    }


def format_elo(elo: EloEstimate) -> str:
    def fmt(value: float) -> str:
        return (
            f"{value:+.0f}"
            if math.isfinite(value)
            else ("+inf" if value > 0 else "-inf")
        )

    return f"{fmt(elo.elo)} [{fmt(elo.elo_low)}, {fmt(elo.elo_high)}]"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    openings = []
    if args.openings:
        openings = load_openings(
            args.openings,
            args.opening_moves,
            rng=random.Random(args.seed),
            board_size=args.board_size,
        )
        print(f"Loaded {len(openings)} openings of {args.opening_moves} moves")
        if not openings:
            print("No usable openings found", file=sys.stderr)
            return 2
        pairs = (args.games + 1) // 2
        if len(openings) < pairs:
            print(
                f"Warning: {pairs} game pairs but only {len(openings)} openings; "
                "openings will repeat",
                file=sys.stderr,
            )

    config = MatchConfig(
        engine_a=args.engine_a,
        engine_b=args.engine_b,
        name_a=args.name_a,
        name_b=args.name_b,
        games=args.games,
        parallel=args.parallel,
        komi=args.komi,
        rules=args.rules,
        max_moves=args.max_moves,
        board_size=args.board_size,
        openings=openings,
        referee=args.referee,
        out_dir=args.out,
        timeout=args.timeout,
        sprt=SprtConfig(args.sprt_elo0, args.sprt_elo1, args.sprt_alpha, args.sprt_beta)
        if args.sprt
        else None,
    )

    def report(result: GameResult, elo: EloEstimate) -> None:
        notes = []
        if result.reason == "max_moves":
            notes.append(f"hit the {args.max_moves}-move cap")
        if result.error:
            notes.append(result.error)
        note = f"  ({'; '.join(notes)})" if notes else ""
        print(
            f"game {result.index:4d}  B={result.black:<12} W={result.white:<12} "
            f"{result.score:<8} {len(result.moves):3d} moves {result.seconds:7.1f}s  "
            f"| {args.name_a} {elo.wins}-{elo.draws}-{elo.losses} "
            f"Elo {format_elo(elo)}{note}",
            flush=True,
        )

    summary = run_match(config, on_result=report)
    elo = summary.elo
    played = elo.games
    print()
    print(f"{args.name_a} vs {args.name_b}: {played} games")
    print(f"  {args.name_a} wins {elo.wins}, draws {elo.draws}, losses {elo.losses}")
    print(f"  score {elo.score:.3f}")
    print(f"  Elo ({args.name_a} - {args.name_b}): {format_elo(elo)} (95% CI)")
    if played:
        print(f"  Black won {summary.black_wins} of {played}")
        ended = {
            reason: sum(1 for r in summary.results if r.reason == reason)
            for reason in ("score", "resign", "max_moves", "illegal")
        }
        print(
            f"  ended by two passes {ended['score']}, resignation {ended['resign']}, "
            f"move cap {ended['max_moves']}, forfeit {ended['illegal']}"
        )
    if summary.capped_games:
        print(
            f"  Warning: {summary.capped_games} game(s) hit the {args.max_moves}-move "
            "cap and were scored as they stood"
        )
    if summary.void_games:
        print(f"  {summary.void_games} void game(s) excluded; see the errors above")
    if summary.duplicate_games:
        print(
            f"  Warning: {summary.duplicate_games} game(s) duplicated another game "
            "move for move; use --openings or engine --randomize-moves for variety"
        )
    if args.out:
        (args.out / "summary.json").write_text(
            json.dumps(summary_dict(args, summary), indent=2) + "\n"
        )
    if summary.sprt is None:
        return 0
    sprt = summary.sprt
    verdict = {
        "H1": f"{args.name_a} is stronger (H1: {args.sprt_elo1:+g} Elo accepted)",
        "H0": f"{args.name_a} is not stronger (H0: {args.sprt_elo0:+g} Elo accepted)",
        None: f"undecided after {played} games",
    }[sprt.decision]
    print(
        f"  SPRT: {verdict}; LLR {sprt.llr:+.2f} "
        f"(bounds {sprt.lower:+.2f}, {sprt.upper:+.2f})"
    )
    return {"H1": 0, "H0": 1, None: 3}[sprt.decision]


if __name__ == "__main__":
    sys.exit(main())
