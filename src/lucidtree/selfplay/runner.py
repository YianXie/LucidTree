"""
Run self-play on several processes and write training shards.

    uv run python -m lucidtree.selfplay --model v3 --games 2000 --workers 12 \\
        --out data/selfplay/gen000 --referee "$HOME/opt/gnugo/bin/gnugo --mode gtp --chinese-rules"

Each worker process loads the model (CPU, one torch thread by default), plays
games until the shared game count is reached, and sends each finished game to
the main process, which writes:

- ``<out>/train/NNNN.npz`` and ``<out>/val/NNNN.npz``: shuffled shards in the
  ``build_v2`` layout plus ``pi_idx``/``pi_prob`` (top-k visit distribution),
  ``full_search``, ``generation`` (see :mod:`lucidtree.selfplay.game`). A game
  goes to val with probability ``--val-fraction``.
- ``<out>/games.jsonl``: one line per game (length, result, how it ended).
- ``<out>/summary.json``: totals, end reasons, Black's win rate and the
  false-resign rate measured on the no-resign games.
- ``<out>/sgf/`` with ``--save-sgf``: every game as SGF, for inspection.
"""

from __future__ import annotations

import gc
import json
import multiprocessing as mp
import queue
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lucidtree.constants import BLACK_COLOR, BOARD_SIZE, SHARD_SIZE
from lucidtree.nn.datasets.build_v2 import ShardWriter
from lucidtree.selfplay.game import (
    GameRecord,
    SelfPlayConfig,
    make_picker,
    play_game,
    to_encoded_game,
)

SPLITS = ("train", "val")
GC_THRESHOLD = 100_000


@dataclass
class RunConfig:
    model: str
    out: Path
    games: int
    workers: int = 1
    device: str = "cpu"
    threads: int = 1
    val_fraction: float = 0.05
    shard_size: int = SHARD_SIZE
    seed: int = 0
    referee: str | None = None
    save_sgf: bool = False
    # Games each worker plays at once, their network evaluations batched
    # together (see lucidtree.selfplay.batching). 1 = one game at a time,
    # batch-1 evaluations, as before.
    concurrent_games: int = 1


def resolve_model_path(model: str) -> Path:
    """A bare name ("v3") means models/<name>.pt; anything else is a path."""
    path = Path(model)
    if path.suffix == ".pt" or path.parent != Path("."):
        return path
    return Path("models") / f"{model}.pt"


class RefereeScorer:
    """
    Scores finished games with a GTP engine's ``final_score`` (GnuGo removes
    dead stones). Returns None when the engine fails, and keeps the reason in
    `last_error` so the game record can say why.
    """

    def __init__(self, command: str, timeout: float = 120.0) -> None:
        self.command = command
        self.timeout = timeout
        self.last_error: str | None = None
        self._client: Any = None

    def __call__(
        self, board: Any, moves: list[str], komi: float
    ) -> tuple[int | None, str] | None:
        from lucidtree.gtp.engine import GtpError
        from lucidtree.gtp.match import EngineError, GtpClient, parse_final_score

        self.last_error = None
        step = "starting the referee"
        try:
            if self._client is None or not self._client.alive:
                self._client = GtpClient(
                    self.command, name="referee", timeout=self.timeout
                )
            step = "setting up the board"
            self._client.send(f"boardsize {BOARD_SIZE}")
            self._client.send("clear_board")
            self._client.send(f"komi {komi:g}")
            for number, entry in enumerate(moves, start=1):
                step = f"move {number} ({entry})"
                self._client.send(f"play {entry}")
            step = "final_score"
            letter, text = parse_final_score(self._client.send("final_score"))
        except (GtpError, EngineError, ValueError, OSError) as exc:
            self.last_error = f"{step}: {type(exc).__name__}: {exc}"
            self.close()
            return None
        winner = (
            None if letter is None else BLACK_COLOR if letter == "B" else -BLACK_COLOR
        )
        return winner, text

    def check(self) -> None:
        """
        Start the engine and make it play a move, so a bad --referee command
        fails at once instead of after hours of self-play. (Scoring itself is
        not tried: GnuGo can take minutes on an unfinished board.)

        Raises:
            RuntimeError: if the referee does not start or answer
        """
        from lucidtree.gtp.engine import GtpError
        from lucidtree.gtp.match import EngineError, GtpClient

        try:
            client = GtpClient(self.command, name="referee", timeout=self.timeout)
            try:
                client.send(f"boardsize {BOARD_SIZE}")
                client.send("clear_board")
                client.send("play B D4")
            finally:
                client.close()
        except (GtpError, EngineError, OSError) as exc:
            raise RuntimeError(
                f"--referee {self.command!r} does not work: {type(exc).__name__}: {exc}"
            ) from exc

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
        self._client = None


def _take_game(remaining: Any) -> bool:
    """Claim one of the games still to play (shared by all workers)."""
    with remaining.get_lock():
        if remaining.value <= 0:
            return False
        remaining.value -= 1
        return True


class _PausedScorer:
    """A referee whose (slow) scoring does not hold up the other games' batches."""

    def __init__(self, scorer: RefereeScorer, evaluator: Any) -> None:
        self.scorer = scorer
        self.evaluator = evaluator

    @property
    def last_error(self) -> str | None:
        return self.scorer.last_error

    def __call__(
        self, board: Any, moves: list[str], komi: float
    ) -> tuple[int | None, str] | None:
        with self.evaluator.paused():
            return self.scorer(board, moves, komi)


def _play_games(
    worker_id: int,
    slot: int,
    model: Any,
    device: Any,
    config: RunConfig,
    selfplay: SelfPlayConfig,
    remaining: Any,
    results: Any,
    evaluator: Any = None,
) -> None:
    """Play games until none remain. `slot` numbers the game threads of a worker."""
    # Slot 0 keeps the seeds of a one-game-at-a-time worker.
    seed = config.seed * 1_000_003 + worker_id + slot * 7_919
    spawn_key = (
        (config.seed, worker_id) if slot == 0 else (config.seed, worker_id, slot)
    )
    rng = np.random.default_rng(spawn_key)
    picker = make_picker(model, device, selfplay, seed=seed)
    scorer: Any = RefereeScorer(config.referee) if config.referee else None
    if scorer is not None and evaluator is not None:
        scorer = _PausedScorer(scorer, evaluator)
    while _take_game(remaining):
        start = time.perf_counter()
        record = play_game(picker, selfplay, rng, score_game=scorer)
        split = "val" if rng.random() < config.val_fraction else "train"
        results.put(("game", worker_id, split, record, time.perf_counter() - start))


def _play_concurrently(
    worker_id: int,
    model: Any,
    device: Any,
    config: RunConfig,
    selfplay: SelfPlayConfig,
    remaining: Any,
    results: Any,
) -> None:
    """`config.concurrent_games` game threads sharing one batched evaluator."""
    import threading

    import torch

    from lucidtree.selfplay.batching import BatchedModel, BatchEvaluator

    evaluator = BatchEvaluator(model, device)
    proxy = BatchedModel(evaluator).eval()
    cpu = torch.device("cpu")
    failures: list[BaseException] = []

    def game_thread(slot: int) -> None:
        evaluator.register()
        try:
            _play_games(
                worker_id,
                slot,
                proxy,
                cpu,
                config,
                selfplay,
                remaining,
                results,
                evaluator,
            )
        except BaseException as exc:  # noqa: BLE001 - re-raised by the worker
            failures.append(exc)
        finally:
            evaluator.unregister()

    threads = [
        threading.Thread(target=game_thread, args=(slot,), name=f"game-{slot}")
        for slot in range(config.concurrent_games)
    ]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        evaluator.close()
    results.put(("stats", worker_id, "", evaluator.stats(), 0.0))
    if failures:
        raise failures[0]


def _worker(
    worker_id: int,
    config: RunConfig,
    selfplay: SelfPlayConfig,
    remaining: Any,
    results: Any,
) -> None:
    import torch

    from lucidtree.nn.agent import load_model

    try:
        # A search allocates ~360 objects per simulation (Board.copy), so the
        # default threshold runs the cycle collector constantly: raising it is
        # ~1.5x on the Python side of a simulation, with no memory growth.
        gc.set_threshold(GC_THRESHOLD, 20, 20)
        torch.set_num_threads(config.threads)
        device = torch.device(config.device)
        model = load_model(
            resolve_model_path(config.model), device=device, use_cache=False
        )
        model.eval()
        seed = config.seed * 1_000_003 + worker_id
        torch.manual_seed(seed)
        np.random.seed(seed % 2**32)  # Dirichlet noise uses the global NumPy RNG
        if config.concurrent_games > 1:
            _play_concurrently(
                worker_id, model, device, config, selfplay, remaining, results
            )
        else:
            _play_games(
                worker_id, 0, model, device, config, selfplay, remaining, results
            )
    except Exception as exc:  # noqa: BLE001 - reported to the main process
        results.put(("error", worker_id, repr(exc), None, 0.0))
    finally:
        results.put(("done", worker_id, "", None, 0.0))


def write_sgf(path: Path, record: GameRecord, komi: float) -> None:
    from sgfmill import sgf

    from lucidtree.constants import PASS_MOVE_POSITION
    from lucidtree.gtp.engine import parse_vertex

    game = sgf.Sgf_game(size=BOARD_SIZE)
    root = game.get_root()
    root.set("KM", komi)
    root.set("RE", record.score)
    root.set("C", json.dumps(record.summary()))
    for entry in record.moves:
        letter, vertex = entry.split()
        if vertex == "resign":
            break
        position = parse_vertex(vertex)
        point = None if position == PASS_MOVE_POSITION else position
        game.extend_main_sequence().set_move(letter.lower(), point)
    path.write_bytes(game.serialise())


def summarize(summaries: list[dict[str, Any]], seconds: float) -> dict[str, Any]:
    """Totals for summary.json."""
    games = len(summaries)
    reasons = Counter(s["reason"] for s in summaries)
    scored_by = Counter(s["scored_by"] for s in summaries)
    decided = [s for s in summaries if s["winner"] is not None]
    no_resign = [s for s in summaries if s["false_resign"] is not None]
    false_resigns = sum(1 for s in no_resign if s["false_resign"])
    referee_errors = [s["referee_error"] for s in summaries if s.get("referee_error")]
    evaluations = sum(s.get("nn_evaluations", 0) for s in summaries)
    hits = sum(s.get("nn_cache_hits", 0) for s in summaries)
    return {
        "games": games,
        "positions": sum(s["positions"] for s in summaries),
        "full_search_positions": sum(s["full_search"] for s in summaries),
        "mean_moves": (sum(s["moves"] for s in summaries) / games) if games else 0.0,
        "end_reasons": dict(reasons),
        "scored_by": dict(scored_by),
        "black_win_rate": (
            sum(1 for s in decided if s["winner"] == "B") / len(decided)
            if decided
            else None
        ),
        "no_resign_games_checked": len(no_resign),
        "false_resign_rate": (false_resigns / len(no_resign)) if no_resign else None,
        "false_resigns": false_resigns,
        "referee_failures": len(referee_errors),
        "first_referee_error": referee_errors[0] if referee_errors else None,
        "nn_cache_hit_rate": (hits / evaluations) if evaluations else None,
        "seconds": seconds,
        "games_per_day": games * 86_400 / seconds if seconds > 0 else None,
    }


def run(
    config: RunConfig, selfplay: SelfPlayConfig, log: Any = print
) -> dict[str, Any]:
    """Play `config.games` games and write shards; returns the summary."""
    if config.games < 1 or config.workers < 1 or config.concurrent_games < 1:
        raise ValueError("games, workers and concurrent_games must be at least 1")
    model_path = resolve_model_path(config.model)
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} not found")
    for split in SPLITS:
        existing = config.out / split
        if existing.exists() and any(existing.glob("*.npz")):
            raise FileExistsError(f"{existing} already has shards; use a new --out")
    config.out.mkdir(parents=True, exist_ok=True)
    (config.out / "config.json").write_text(
        json.dumps(
            {
                "run": {**asdict(config), "out": str(config.out)},
                "selfplay": asdict(selfplay),
            },
            indent=2,
        )
        + "\n"
    )
    sgf_dir = config.out / "sgf"
    if config.save_sgf:
        sgf_dir.mkdir(exist_ok=True)
    writers = {
        split: ShardWriter(config.out / split, config.shard_size, seed=config.seed)
        for split in SPLITS
    }

    if config.referee:
        RefereeScorer(config.referee).check()
    else:
        log(
            "warning: no --referee, so games that end in passes are scored by the "
            "naive count (dead stones count as alive)"
        )
    ctx = mp.get_context("spawn")
    remaining = ctx.Value("i", config.games)
    results = ctx.Queue()
    procs = [
        ctx.Process(target=_worker, args=(i, config, selfplay, remaining, results))
        for i in range(config.workers)
    ]
    start = time.perf_counter()
    for proc in procs:
        proc.start()

    summaries: list[dict[str, Any]] = []
    errors: list[str] = []
    batches = 0
    batched_evaluations = 0
    done = 0
    try:
        with (config.out / "games.jsonl").open("a") as games_log:
            while done < len(procs):
                try:
                    kind, worker_id, text, record, seconds = results.get(timeout=5.0)
                except queue.Empty:
                    if not any(p.is_alive() for p in procs):
                        break
                    continue
                if kind == "done":
                    done += 1
                elif kind == "stats":
                    batches += record["batches"]
                    batched_evaluations += record["evaluations"]
                elif kind == "error":
                    errors.append(f"worker {worker_id}: {text}")
                    log(f"worker {worker_id} failed: {text}")
                else:
                    assert record is not None  # noqa: S101
                    writers[text].add(to_encoded_game(record, selfplay, text))
                    summary = {
                        "game": len(summaries),
                        "worker": worker_id,
                        "split": text,
                        "seconds": round(seconds, 2),
                        **record.summary(),
                    }
                    summaries.append(summary)
                    games_log.write(json.dumps(summary) + "\n")
                    games_log.flush()
                    if config.save_sgf:
                        write_sgf(
                            sgf_dir / f"{summary['game']:06d}.sgf",
                            record,
                            selfplay.komi,
                        )
                    elapsed = time.perf_counter() - start
                    log(
                        f"game {len(summaries)}/{config.games}: {summary['moves']} moves, "
                        f"{summary['score']} ({summary['reason']}), {seconds:.0f}s | "
                        f"{len(summaries) * 86_400 / elapsed:,.0f} games/day"
                    )
    finally:
        for writer in writers.values():
            writer.close()
        for proc in procs:
            proc.join(timeout=30)
            if proc.is_alive():
                proc.terminate()

    result = summarize(summaries, time.perf_counter() - start)
    result["concurrent_games"] = config.concurrent_games
    result["mean_batch_size"] = batched_evaluations / batches if batches else None
    result["errors"] = errors
    result["shards"] = {
        split: writer.written_shards for split, writer in writers.items()
    }
    (config.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    if errors and not summaries:
        raise RuntimeError("every self-play worker failed: " + "; ".join(errors))
    return result
