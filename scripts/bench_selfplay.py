"""
Measure how fast this machine can generate self-play games (RL plan, phase 0).

    # full run on the training machine (a few minutes per worker count)
    uv run python -m scripts.bench_selfplay --model v3 --out bench-selfplay.json

    # quick smoke test
    uv run python -m scripts.bench_selfplay --model v3 --seconds 5 --workers 1,2

It answers one question: how many self-play games a day can this machine make
with the current, golden-pinned MCTS? Four measurements:

1. Network throughput: evaluations/s of the model at batch sizes 1..64, on the
   CPU (1 thread and all threads) and on MPS/CUDA when present. Batch 1 is what
   the search uses today; the larger batches show what batching across games
   (plan phase 5) could gain.
2. One search process: simulations/s of ``MCTS.run`` playing a self-play-like
   game (root Dirichlet noise, most-visited move), and how that time splits
   between the network's forward pass, input encoding and everything else
   (board copies, move generation, tree bookkeeping).
3. Worker scaling: total simulations/s with N independent CPU processes, each
   with one torch thread, all running at the same time.
4. Estimate: games/day for each worker count, for 400 simulations on every move
   and for playout cap randomization (25% of moves at 400, the rest at 80).

The search is called exactly as ``lucidtree.mcts.search.MCTS`` defines it; this
script only times it and never changes it.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lucidtree.constants import BOARD_SIZE, PASS_INDEX
from lucidtree.go.board import Board
from lucidtree.go.coordinates import index_to_row_col
from lucidtree.go.player import Player
from lucidtree.nn.agent import load_model
from lucidtree.nn.features_v2 import encode_for_model
from lucidtree.nn.model import PolicyValueModel

# Self-play settings from the RL plan. Root noise as AlphaZero uses for 19x19.
DIRICHLET_ALPHA = 0.03
DIRICHLET_EPSILON = 0.25
C_PUCT = 1.5
# A game restarts from the empty board after this many moves, so the timed
# positions look like the opening and middle game of a real self-play game.
GAME_MOVES = 200
# Moves per game used for the games/day estimate (~220 moves, ~25% cut by resigning).
MOVES_PER_GAME = 165
FULL_SIMS = 400
FAST_SIMS = 80
FULL_SHARE = 0.25
# Below this the RL loop is too slow and the plan switches to KataGo distillation.
GO_THRESHOLD_GAMES_PER_DAY = 2000


# -- helpers ------------------------------------------------------------------


def new_board() -> Board:
    black = Player.black()
    white = Player.white()
    black.opponent = white
    white.opponent = black
    return Board(BOARD_SIZE, black, white)


def resolve_model_path(model: str) -> Path:
    """A bare name ("v3") means models/<name>.pt; anything else is a path."""
    path = Path(model)
    if path.suffix == ".pt" or path.parent != Path("."):
        return path
    return Path("models") / f"{model}.pt"


def sample_boards(count: int, seed: int = 0) -> list[Board]:
    """Boards from random legal games, 0 to 150 moves deep."""
    rng = np.random.default_rng(seed)
    boards: list[Board] = []
    for _ in range(count):
        board = new_board()
        for _ in range(int(rng.integers(0, 150))):
            color = board.get_current_player().get_color()
            legal = board.get_legal_moves(color)
            if not legal:
                break
            move = legal[int(rng.integers(len(legal)))]
            board.place_move((move.row, move.col), color)
        boards.append(board)
    return boards


def available_devices() -> list[str]:
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    if torch.backends.mps.is_available():
        devices.append("mps")
    return devices


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


# -- 1. network throughput ----------------------------------------------------


@dataclass
class NetworkResult:
    device: str
    threads: int
    batch_size: int
    evals_per_s: float
    ms_per_batch: float


@torch.no_grad()
def bench_network(
    model_path: Path,
    device_name: str,
    batch_sizes: list[int],
    seconds: float,
    threads: int,
) -> list[NetworkResult]:
    """Evaluations/s of the model's forward pass at each batch size."""
    if device_name == "cpu":
        torch.set_num_threads(threads)
    device = torch.device(device_name)
    model = load_model(model_path, device=device, use_cache=False).eval()
    planes = torch.stack(
        [encode_for_model(model, b) for b in sample_boards(64)]
    ).float()
    results: list[NetworkResult] = []
    for batch_size in batch_sizes:
        reps = -(-batch_size // planes.shape[0])
        x = planes.repeat(reps, 1, 1, 1)[:batch_size].to(device)
        for _ in range(3):  # warm-up (MPS compiles kernels on first use)
            model(x)
        synchronize(device)
        batches = 0
        start = time.perf_counter()
        while True:
            model(x)
            batches += 1
            if batches % 4 == 0:
                synchronize(device)
                if time.perf_counter() - start >= seconds:
                    break
        elapsed = time.perf_counter() - start
        results.append(
            NetworkResult(
                device=device_name,
                threads=threads if device_name == "cpu" else 0,
                batch_size=batch_size,
                evals_per_s=batches * batch_size / elapsed,
                ms_per_batch=1000.0 * elapsed / batches,
            )
        )
    return results


# -- 2. one search process ----------------------------------------------------


@dataclass
class SearchResult:
    device: str
    simulations: int
    moves: int
    seconds: float
    sims_per_s: float
    forward_share: float
    encode_share: float
    other_share: float
    nn_evaluations: int


class _ForwardTimer:
    """Adds up wall time spent inside model.forward (synchronized on GPUs)."""

    def __init__(self, model: torch.nn.Module, device: torch.device) -> None:
        self.total = 0.0
        self.calls = 0
        self._start = 0.0
        self._device = device
        self._handles = [
            model.register_forward_pre_hook(self._pre),
            model.register_forward_hook(self._post),
        ]

    def _pre(self, *_: Any) -> None:
        self._start = time.perf_counter()

    def _post(self, *_: Any) -> None:
        synchronize(self._device)
        self.total += time.perf_counter() - self._start
        self.calls += 1

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()


def _encode_seconds(model: PolicyValueModel, count: int) -> float:
    """Mean seconds per encode_for_model call on realistic boards."""
    boards = sample_boards(32, seed=1)
    start = time.perf_counter()
    for i in range(count):
        encode_for_model(model, boards[i % len(boards)])
    return (time.perf_counter() - start) / count


def play_selfplay(
    model: PolicyValueModel,
    device: torch.device,
    simulations: int,
    seconds: float,
    seed: int = 0,
    on_move: Any = None,
) -> tuple[int, int, int, float]:
    """
    Play self-play moves with the unmodified MCTS for about `seconds`.

    Returns (simulations run, moves played, network evaluations, elapsed seconds).
    A move that is in progress when time runs out is finished, not cut short.
    """
    from lucidtree.mcts.search import MCTS

    np.random.seed(seed)  # Dirichlet noise draws from the global NumPy RNG
    mcts = MCTS(model=model, device=device)
    board = new_board()
    sims = moves = evals = 0
    start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        if (moves and moves % GAME_MOVES == 0) or board.is_terminate():
            board = new_board()
        root = mcts.run(
            board=board.copy(),
            to_play=board.get_current_player(),
            num_simulations=simulations,
            c_puct=C_PUCT,
            dirichlet_alpha=DIRICHLET_ALPHA,
            dirichlet_epsilon=DIRICHLET_EPSILON,
        )
        sims += mcts.simulations_run
        evals += mcts.cache_stats["evaluations"]
        visits = np.where(root.legal_mask, root.N, -1)
        action = int(np.argmax(visits))
        if action == PASS_INDEX:
            board.pass_move()
        else:
            board.place_move(
                index_to_row_col(action), board.get_current_player().get_color()
            )
        moves += 1
        if on_move is not None:
            on_move()
    return sims, moves, evals, time.perf_counter() - start


def bench_search(
    model_path: Path, device_name: str, simulations: int, seconds: float
) -> SearchResult:
    """Simulations/s of one search process and where its time goes."""
    if device_name == "cpu":
        torch.set_num_threads(1)
    device = torch.device(device_name)
    model = load_model(model_path, device=device, use_cache=False).eval()
    play_selfplay(model, device, simulations, min(2.0, seconds))  # warm-up
    timer = _ForwardTimer(model, device)
    try:
        sims, moves, evals, elapsed = play_selfplay(model, device, simulations, seconds)
    finally:
        timer.remove()
    encode_total = _encode_seconds(model, 300) * evals
    forward_share = timer.total / elapsed
    encode_share = min(encode_total / elapsed, 1.0 - forward_share)
    return SearchResult(
        device=device_name,
        simulations=simulations,
        moves=moves,
        seconds=elapsed,
        sims_per_s=sims / elapsed,
        forward_share=forward_share,
        encode_share=encode_share,
        other_share=max(0.0, 1.0 - forward_share - encode_share),
        nn_evaluations=evals,
    )


# -- 3. worker scaling --------------------------------------------------------


def _worker(
    model_path: str,
    simulations: int,
    seconds: float,
    seed: int,
    barrier: Any,
    results: Any,
) -> None:
    torch.set_num_threads(1)
    device = torch.device("cpu")
    model = load_model(Path(model_path), device=device, use_cache=False).eval()
    play_selfplay(model, device, simulations, 1.0, seed=seed)  # warm-up
    barrier.wait()
    sims, moves, _, elapsed = play_selfplay(
        model, device, simulations, seconds, seed=seed
    )
    results.put((sims, moves, elapsed))


@dataclass
class ScalingResult:
    workers: int
    sims_per_s: float
    sims_per_s_per_worker: float
    games_per_day_full: float = 0.0
    games_per_day_capped: float = 0.0


def bench_workers(
    model_path: Path, workers: int, simulations: int, seconds: float
) -> ScalingResult:
    """Total simulations/s of `workers` CPU processes running together."""
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(workers)
    results = ctx.Queue()
    procs = [
        ctx.Process(
            target=_worker,
            args=(str(model_path), simulations, seconds, seed, barrier, results),
        )
        for seed in range(workers)
    ]
    for proc in procs:
        proc.start()
    rows = [results.get(timeout=seconds * 4 + 300) for _ in procs]
    for proc in procs:
        proc.join()
        if proc.exitcode != 0:
            raise RuntimeError(f"benchmark worker exited with code {proc.exitcode}")
    # Workers start together but finish their last move at slightly different
    # times, so add up each one's own rate.
    total = sum(sims / elapsed for sims, _, elapsed in rows)
    return ScalingResult(
        workers=workers, sims_per_s=total, sims_per_s_per_worker=total / workers
    )


# -- 4. estimate --------------------------------------------------------------


def average_sims_per_move(
    full_sims: int = FULL_SIMS,
    fast_sims: int = FAST_SIMS,
    full_share: float = FULL_SHARE,
) -> float:
    return full_share * full_sims + (1.0 - full_share) * fast_sims


def games_per_day(
    sims_per_s: float, sims_per_move: float, moves_per_game: int = MOVES_PER_GAME
) -> float:
    return sims_per_s * 86_400 / (sims_per_move * moves_per_game)


def verdict(best_games_per_day: float) -> str:
    if best_games_per_day < GO_THRESHOLD_GAMES_PER_DAY:
        return (
            f"NO-GO: under {GO_THRESHOLD_GAMES_PER_DAY:,} games/day. "
            "Prefer KataGo distillation (plan option B) or speed up the play path first."
        )
    return (
        f"GO: at least {GO_THRESHOLD_GAMES_PER_DAY:,} games/day with playout caps; "
        "proceed to phase 1."
    )


# -- report -------------------------------------------------------------------


@dataclass
class Report:
    model: str
    machine: dict[str, Any]
    settings: dict[str, Any]
    network: list[NetworkResult] = field(default_factory=list)
    search: list[SearchResult] = field(default_factory=list)
    scaling: list[ScalingResult] = field(default_factory=list)
    best_workers: int = 0
    best_games_per_day_capped: float = 0.0
    verdict: str = ""


def machine_info() -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "devices": available_devices(),
    }


def format_report(report: Report) -> str:
    lines = [f"Self-play benchmark: {report.model}", ""]
    if report.network:
        lines.append("Network throughput (evaluations/s)")
        lines.append(f"  {'device':<12}{'batch':>6}{'evals/s':>12}{'ms/batch':>11}")
        for r in report.network:
            dev = f"{r.device} x{r.threads}" if r.device == "cpu" else r.device
            lines.append(
                f"  {dev:<12}{r.batch_size:>6}{r.evals_per_s:>12,.0f}"
                f"{r.ms_per_batch:>11.2f}"
            )
        lines.append("")
    if report.search:
        lines.append("One search process (MCTS.run, self-play settings)")
        for r in report.search:
            lines.append(
                f"  {r.device:<5} {r.sims_per_s:>8,.0f} sims/s at {r.simulations} sims/move"
                f" ({r.moves} moves) | forward {r.forward_share:.0%},"
                f" encoding {r.encode_share:.0%}, board+tree {r.other_share:.0%}"
            )
        lines.append("")
    if report.scaling:
        full = report.settings["full_sims"]
        avg = report.settings["capped_avg_sims"]
        lines.append(
            f"CPU workers (1 thread each); games/day at {report.settings['moves_per_game']}"
            " moves/game"
        )
        lines.append(
            f"  {'workers':>7}{'sims/s':>10}{'per worker':>12}"
            f"{f'{full} sims':>14}{f'capped ({avg:g})':>16}"
        )
        for r in report.scaling:
            lines.append(
                f"  {r.workers:>7}{r.sims_per_s:>10,.0f}{r.sims_per_s_per_worker:>12,.0f}"
                f"{r.games_per_day_full:>14,.0f}{r.games_per_day_capped:>16,.0f}"
            )
        lines.append("")
        lines.append(
            f"Best: {report.best_workers} workers, "
            f"~{report.best_games_per_day_capped:,.0f} games/day with playout caps"
        )
        lines.append(report.verdict)
    return "\n".join(lines)


def parse_int_list(text: str) -> list[int]:
    values = [int(v) for v in text.split(",") if v.strip()]
    if not values or min(values) < 1:
        raise argparse.ArgumentTypeError(f"expected positive integers, got {text!r}")
    return values


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.bench_selfplay",
        description="Measure self-play throughput (simulations/s, games/day).",
    )
    parser.add_argument("--model", default="v3", help="checkpoint name or path")
    parser.add_argument(
        "--seconds", type=float, default=60.0, help="timed seconds per measurement"
    )
    parser.add_argument(
        "--workers",
        type=parse_int_list,
        default=None,
        help="comma-separated worker counts (default: 1,2,4,... up to the CPU count)",
    )
    parser.add_argument(
        "--sims",
        type=int,
        default=200,
        help="simulations per move while timing (sims/s barely depends on it)",
    )
    parser.add_argument("--batch-sizes", type=parse_int_list, default=[1, 8, 32, 64])
    parser.add_argument(
        "--devices",
        default=None,
        help="comma-separated devices for the network and search tests "
        "(default: cpu plus mps/cuda when present)",
    )
    parser.add_argument("--moves-per-game", type=int, default=MOVES_PER_GAME)
    parser.add_argument(
        "--skip",
        default="",
        help="comma-separated parts to skip: network, search, workers",
    )
    parser.add_argument("--out", type=Path, default=None, help="write JSON here")
    return parser.parse_args(argv)


def default_worker_counts(cpu_count: int | None) -> list[int]:
    cpus = cpu_count or 1
    counts = [1, 2, 4, 6, 8, 10, 12, 14, 16]
    picked = [c for c in counts if c <= cpus]
    if cpus not in picked:
        picked.append(cpus)
    return picked


def run(args: argparse.Namespace) -> Report:
    model_path = resolve_model_path(args.model)
    if not model_path.exists():
        raise SystemExit(
            f"{model_path} not found; fetch it with "
            "`uv run python -m scripts.download_checkpoint --model v3`"
        )
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    devices = args.devices.split(",") if args.devices else available_devices()
    workers = args.workers or default_worker_counts(os.cpu_count())
    capped = average_sims_per_move()
    report = Report(
        model=str(model_path),
        machine=machine_info(),
        settings={
            "seconds": args.seconds,
            "sims_while_timing": args.sims,
            "moves_per_game": args.moves_per_game,
            "full_sims": FULL_SIMS,
            "capped_avg_sims": capped,
            "capped": f"{FULL_SHARE:.0%} of moves at {FULL_SIMS}, rest at {FAST_SIMS}",
            "dirichlet": [DIRICHLET_ALPHA, DIRICHLET_EPSILON],
            "c_puct": C_PUCT,
        },
    )
    progress = sys.stderr
    if "network" not in skip:
        seconds = max(1.0, args.seconds / 10)
        for device in devices:
            threads_options = [1, torch.get_num_threads()] if device == "cpu" else [1]
            for threads in dict.fromkeys(threads_options):
                print(f"network: {device} threads={threads}", file=progress)
                report.network += bench_network(
                    model_path, device, args.batch_sizes, seconds, threads
                )
        torch.set_num_threads(os.cpu_count() or 1)
    if "search" not in skip:
        for device in devices:
            print(f"search: {device}", file=progress)
            report.search.append(
                bench_search(model_path, device, args.sims, args.seconds)
            )
    if "workers" not in skip:
        for count in workers:
            print(f"workers: {count}", file=progress)
            result = bench_workers(model_path, count, args.sims, args.seconds)
            result.games_per_day_full = games_per_day(
                result.sims_per_s, FULL_SIMS, args.moves_per_game
            )
            result.games_per_day_capped = games_per_day(
                result.sims_per_s, capped, args.moves_per_game
            )
            report.scaling.append(result)
        best = max(report.scaling, key=lambda r: r.sims_per_s)
        report.best_workers = best.workers
        report.best_games_per_day_capped = best.games_per_day_capped
        report.verdict = verdict(best.games_per_day_capped)
    return report


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run(args)
    print(format_report(report))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(asdict(report), indent=2) + "\n")
        print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
