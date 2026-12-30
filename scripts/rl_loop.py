"""
The RL loop (plan phase 4): self-play -> train -> gate -> promote, repeated.

    # first run: gen001 is the best network so far, its games become gen001
    uv run python -m scripts.rl_loop --best models/gen001.pt --generation 1 \\
        --iterations 3 --referee "$HOME/opt/gnugo/bin/gnugo --mode gtp --chinese-rules"

    # later runs pick up from data/rl/state.json
    uv run python -m scripts.rl_loop --iterations 5 --referee "..."

One iteration at generation g, with `best` the strongest network so far:

1. Self-play: `best` plays --games games into data/selfplay/gen<g>, seeded with
   g so that a network which stays `best` plays new games every generation.
2. Train: a candidate models/gen<g+1>.pt starts from `best` and trains on the
   last --window generations plus the --replay shards (a slice of the v3 data).
3. Gate: the candidate plays `best` under an SPRT (scripts.match --sprt). It is
   promoted to `best` only if the test accepts "stronger" (H1); on "not
   stronger" or an undecided test `best` stays, and the next generation's games
   add to the training window.
4. The resign threshold for the next generation follows this generation's
   no-resign games: halved when more than --max-false-resign of them would
   have resigned a game they went on to win, raised a little when under half
   that.

Each step runs as its own process and is skipped when its output is already
complete, so an interrupted loop continues where it stopped: rerun the same
command. A half-written self-play or gate directory is renamed aside
(`<name>.partial-N`), never deleted. State lives in --state (JSON): the best
network, the generation, the resign threshold and one record per iteration.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess  # noqa: S404 - runs this project's own modules
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

Runner = Callable[[list[str]], int]

MIN_RESIGN_THRESHOLD = 0.002
MAX_RESIGN_THRESHOLD = 0.05
# No-resign games needed before the false-resign rate moves the threshold.
MIN_RESIGN_CHECKS = 20


@dataclass
class LoopState:
    """What survives between runs of the loop (the --state file)."""

    best: str  # checkpoint path of the strongest network so far
    generation: int  # the generation `best` plays next
    resign_threshold: float
    # The iteration under way: {"generation": g, "trained": bool}.
    current: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> LoopState:
        return cls(**json.loads(path.read_text()))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2) + "\n")
        tmp.replace(path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.rl_loop",
        description="Self-play -> train -> gate -> promote, repeated.",
    )
    parser.add_argument("--state", type=Path, default=Path("data/rl/state.json"))
    parser.add_argument(
        "--best",
        default=None,
        help="starting checkpoint; only for the first run (then read from --state)",
    )
    parser.add_argument(
        "--generation",
        type=int,
        default=None,
        help="generation number of the first self-play run; only for the first run",
    )
    parser.add_argument(
        "--iterations", type=int, default=1, help="iterations to run (default 1)"
    )
    parser.add_argument("--selfplay-dir", type=Path, default=Path("data/selfplay"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--matches-dir", type=Path, default=Path("matches/rl"))
    parser.add_argument(
        "--referee",
        required=True,
        help='GTP engine that scores finished games, e.g. "$HOME/opt/gnugo/bin/gnugo '
        '--mode gtp --chinese-rules"; "none" uses the naive count (not advised)',
    )

    selfplay = parser.add_argument_group("self-play")
    selfplay.add_argument("--games", type=int, default=2000)
    selfplay.add_argument("--workers", type=int, default=12)
    selfplay.add_argument(
        "--resign-threshold",
        type=float,
        default=0.01,
        help="starting resign threshold; only for the first run (then adapted)",
    )
    selfplay.add_argument("--resign-consecutive", type=int, default=5)
    selfplay.add_argument(
        "--max-false-resign",
        type=float,
        default=0.05,
        help="target ceiling for the false-resign rate (default 0.05)",
    )
    selfplay.add_argument(
        "--selfplay-args",
        default="",
        help='extra arguments for lucidtree.selfplay, e.g. "--device mps '
        '--workers 3 --concurrent-games 64"',
    )

    train = parser.add_argument_group("training")
    train.add_argument(
        "--window",
        type=int,
        default=4,
        help="most recent self-play generations to train on (default 4)",
    )
    train.add_argument(
        "--replay",
        nargs="*",
        default=["data/processed_v3:0.01"],
        metavar="DIR[:FRACTION]",
        help="other shards mixed in every time (default: 1%% of data/processed_v3)",
    )
    train.add_argument("--epochs", type=int, default=2)
    train.add_argument("--lr", type=float, default=2e-4)
    train.add_argument(
        "--value-komi-range",
        type=float,
        nargs=2,
        default=(0.0, 100.0),
        metavar=("LOW", "HIGH"),
        help="komi range of the replay's KataGo games that train the value head "
        "(default 0 100 = all). The trainer's own default, 7.0 7.5, keeps only "
        "games KataGo's White wins more often, which taught v3 a White bias",
    )
    train.add_argument(
        "--train-args", default="", help="extra arguments for lucidtree.nn.train"
    )

    gate = parser.add_argument_group("gate")
    gate.add_argument(
        "--gate-games", type=int, default=400, help="most games the gate plays"
    )
    gate.add_argument("--gate-parallel", type=int, default=8)
    gate.add_argument("--gate-sims", type=int, default=200)
    gate.add_argument("--gate-elo0", type=float, default=0.0)
    gate.add_argument("--gate-elo1", type=float, default=35.0)
    gate.add_argument(
        "--openings", type=Path, nargs="*", default=[Path("data/raw/sgf")]
    )
    gate.add_argument(
        "--gate-args", default="", help="extra arguments for scripts.match"
    )
    return parser.parse_args(argv)


def run_process(command: list[str]) -> int:
    """Run one step, streaming its output; returns the exit code."""
    return subprocess.run(command, check=False).returncode  # noqa: S603


def generation_name(generation: int) -> str:
    return f"gen{generation:03d}"


def set_aside(path: Path, log: Callable[[str], None]) -> None:
    """Rename a half-written output directory out of the way (never delete)."""
    n = 1
    while (target := path.with_name(f"{path.name}.partial-{n}")).exists():
        n += 1
    path.rename(target)
    log(f"Found an incomplete {path}; moved it to {target}")


def next_resign_threshold(
    threshold: float, summary: dict[str, Any], max_false_resign: float
) -> float:
    """
    The resign threshold for the next generation, from this one's no-resign
    games: halve it when too many of them would have resigned a won game,
    raise it by a quarter when the rate is under half the ceiling, and leave
    it alone on too few checked games.
    """
    checked = int(summary.get("no_resign_games_checked") or 0)
    rate = summary.get("false_resign_rate")
    if checked < MIN_RESIGN_CHECKS or rate is None:
        return threshold
    if rate > max_false_resign:
        threshold *= 0.5
    elif rate < max_false_resign / 2:
        threshold *= 1.25
    return min(MAX_RESIGN_THRESHOLD, max(MIN_RESIGN_THRESHOLD, threshold))


def selfplay_command(
    args: argparse.Namespace, state: LoopState, out: Path
) -> list[str]:
    command = [
        sys.executable, "-m", "lucidtree.selfplay",
        "--model", state.best,
        "--generation", str(state.generation),
        # After a failed gate the same network plays again; with the same seed it
        # would play the same games again.
        "--seed", str(state.generation),
        "--games", str(args.games),
        "--workers", str(args.workers),
        "--out", str(out),
        "--resign-threshold", f"{state.resign_threshold:g}",
        "--resign-consecutive", str(args.resign_consecutive),
    ]  # fmt: skip
    if args.referee != "none":
        command += ["--referee", args.referee]
    return command + shlex.split(args.selfplay_args)


def training_dirs(args: argparse.Namespace, generation: int) -> list[str]:
    """The last --window generations that have training shards, newest first."""
    dirs: list[str] = []
    for g in range(generation, -1, -1):
        directory = args.selfplay_dir / generation_name(g)
        if any((directory / "train").glob("*.npz")):
            dirs.append(str(directory))
        if len(dirs) == args.window:
            break
    return dirs


def train_command(
    args: argparse.Namespace, state: LoopState, candidate: Path
) -> list[str]:
    data = training_dirs(args, state.generation) + list(args.replay)
    command = [
        sys.executable, "-m", "lucidtree.nn.train",
        "--arch", "v3",
        "--init-from", state.best,
        "--data", *data,
        "--out", str(candidate),
        "--lr", f"{args.lr:g}",
        "--warmup-steps", "200",
        "--epochs", str(args.epochs),
        "--shard-cache", "16",
        "--value-komi-range", *(f"{komi:g}" for komi in args.value_komi_range),
        "--no-plot",
    ]  # fmt: skip
    return command + shlex.split(args.train_args)


def gate_command(
    args: argparse.Namespace, state: LoopState, candidate: Path, out: Path
) -> list[str]:
    def engine(model: str) -> str:
        return shlex.join(
            [
                sys.executable,
                "-m",
                "lucidtree.gtp",
                "--model",
                model,
                "--sims",
                str(args.gate_sims),
                "--threads",
                "1",
            ]  # fmt: skip
        )

    command = [
        sys.executable, "-m", "scripts.match",
        "--engine-a", engine(str(candidate)),
        "--engine-b", engine(state.best),
        "--name-a", candidate.stem,
        "--name-b", Path(state.best).stem,
        "--games", str(args.gate_games),
        "--parallel", str(args.gate_parallel),
        "--out", str(out),
        "--sprt",
        "--sprt-elo0", f"{args.gate_elo0:g}",
        "--sprt-elo1", f"{args.gate_elo1:g}",
    ]  # fmt: skip
    if args.openings:
        command += ["--openings", *map(str, args.openings)]
    if args.referee != "none":
        command += ["--referee", args.referee]
    return command + shlex.split(args.gate_args)


class StepFailedError(RuntimeError):
    """A step's process failed; the loop stops with its state saved."""


def run_iteration(
    args: argparse.Namespace,
    state: LoopState,
    *,
    run: Runner = run_process,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """
    One self-play -> train -> gate -> promote round. Updates `state` (saved to
    --state after every step) and returns the iteration's history record.

    Raises:
        StepFailedError: if a step exits with an error
    """
    g = state.generation
    if state.current.get("generation") != g:
        state.current = {"generation": g, "trained": False}
    name = generation_name(g)
    candidate = args.models_dir / f"{generation_name(g + 1)}.pt"

    # 1. Self-play with the best network.
    data = args.selfplay_dir / name
    summary_path = data / "summary.json"
    if summary_path.exists():
        log(f"[{name}] self-play already done: {data}")
    else:
        if data.exists():
            set_aside(data, log)
        log(
            f"[{name}] self-play: {args.games} games with {state.best} "
            f"(resign below {state.resign_threshold:g})"
        )
        if run(selfplay_command(args, state, data)) != 0 or not summary_path.exists():
            raise StepFailedError(f"self-play for {name} failed")
    selfplay = json.loads(summary_path.read_text())

    # 2. Train a candidate from the best network.
    if state.current.get("trained") and candidate.exists():
        log(f"[{name}] candidate already trained: {candidate}")
    else:
        log(f"[{name}] training {candidate} from {state.best}")
        if run(train_command(args, state, candidate)) != 0 or not candidate.exists():
            raise StepFailedError(f"training {candidate} failed")
        state.current["trained"] = True
        state.save(args.state)

    # 3. Gate: candidate vs best under an SPRT.
    match = args.matches_dir / f"{candidate.stem}-vs-{Path(state.best).stem}"
    gate_path = match / "summary.json"
    if gate_path.exists():
        log(f"[{name}] gate already played: {match}")
    else:
        if match.exists():
            set_aside(match, log)
        log(f"[{name}] gate: {candidate.stem} vs {Path(state.best).stem}")
        # The exit code is the verdict (0/1/3); anything else is a failure.
        code = run(gate_command(args, state, candidate, match))
        if code not in (0, 1, 3) or not gate_path.exists():
            raise StepFailedError(f"the gate match in {match} failed")
    gate = json.loads(gate_path.read_text())
    decision = (gate.get("sprt") or {}).get("decision")
    promoted = decision == "H1"

    # 4. Promote, adapt the resign threshold, move on.
    record = {
        "generation": g,
        "played_by": state.best,
        "candidate": str(candidate),
        "promoted": promoted,
        "gate": {
            key: gate.get(key)
            for key in (
                "games",
                "wins",
                "draws",
                "losses",
                "elo",
                "elo_low",
                "elo_high",
            )
        }
        | {"decision": decision},
        "selfplay": {
            key: selfplay.get(key)
            for key in (
                "games",
                "positions",
                "black_win_rate",
                "false_resign_rate",
                "no_resign_games_checked",
                "games_per_day",
            )
        },
        "resign_threshold": state.resign_threshold,
    }
    verdict = {"H1": "stronger", "H0": "not stronger", None: "undecided"}[decision]
    log(
        f"[{name}] gate {verdict}: {gate.get('wins')}-{gate.get('draws')}-"
        f"{gate.get('losses')}; "
        + (f"{candidate} is the new best" if promoted else f"{state.best} stays best")
    )
    threshold = next_resign_threshold(
        state.resign_threshold, selfplay, args.max_false_resign
    )
    if threshold != state.resign_threshold:
        log(
            f"[{name}] false resigns {selfplay.get('false_resign_rate'):.1%}: resign "
            f"threshold {state.resign_threshold:g} -> {threshold:g}"
        )
    if promoted:
        state.best = str(candidate)
    state.resign_threshold = threshold
    state.generation = g + 1
    state.current = {}
    state.history.append(record)
    state.save(args.state)
    return record


def load_state(args: argparse.Namespace) -> LoopState:
    """
    The saved state, or a new one from --best/--generation on the first run.

    Raises:
        SystemExit: if neither exists, or --best/--generation contradict the file
    """
    if args.state.exists():
        state = LoopState.load(args.state)
        if args.best is not None and args.best != state.best:
            raise SystemExit(
                f"{args.state} already has best = {state.best}; drop --best "
                "(or use another --state to start a new lineage)"
            )
        if args.generation is not None and args.generation != state.generation:
            raise SystemExit(
                f"{args.state} is at generation {state.generation}; drop --generation"
            )
        return state
    if args.best is None or args.generation is None:
        raise SystemExit(
            f"No {args.state} yet: pass --best CHECKPOINT and --generation N to start"
        )
    if not Path(args.best).exists():
        raise SystemExit(f"--best {args.best} does not exist")
    return LoopState(
        best=args.best,
        generation=args.generation,
        resign_threshold=args.resign_threshold,
    )


def main(argv: list[str] | None = None, *, run: Runner = run_process) -> int:
    args = parse_args(argv)
    state = load_state(args)
    state.save(args.state)
    try:
        for _ in range(args.iterations):
            run_iteration(args, state, run=run)
    except StepFailedError as error:
        state.save(args.state)
        print(f"Stopped: {error}. Fix it and rerun the same command.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        state.save(args.state)
        print("\nInterrupted; rerun the same command to continue.", file=sys.stderr)
        return 130
    print(f"Best network: {state.best} | next generation: {state.generation}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
