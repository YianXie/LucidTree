"""The SPRT gate (scripts.match --sprt) and the RL loop (scripts.rl_loop)."""

import json
import math
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from lucidtree.gtp import match
from lucidtree.gtp.match import (
    GameResult,
    MatchConfig,
    SprtConfig,
    run_match,
    sprt_status,
)
from scripts import rl_loop
from scripts.match import main as match_main

# -- SPRT -------------------------------------------------------------------


def test_sprt_bounds_and_decisions() -> None:
    config = SprtConfig(elo0=0, elo1=35, alpha=0.05, beta=0.05)
    empty = sprt_status([], config)
    assert empty.llr == 0.0 and empty.decision is None
    assert empty.upper == pytest.approx(math.log(19)) == pytest.approx(-empty.lower)

    # 60-40, the gen001-vs-v3 result: leaning towards H1 but not decided.
    leaning = sprt_status([1.0] * 60 + [0.0] * 40, config)
    assert 0 < leaning.llr < leaning.upper and leaning.decision is None
    # The same rate over more games crosses the bound; the mirror image fails.
    assert sprt_status([1.0] * 180 + [0.0] * 120, config).decision == "H1"
    assert sprt_status([0.0] * 180 + [1.0] * 120, config).decision == "H0"
    # An even score drifts towards H0 (the candidate is not +35).
    even = sprt_status([1.0, 0.0] * 300, config)
    assert even.llr < 0
    # A draw counts as half a win and half a loss.
    assert sprt_status([0.5, 0.5], config).llr == pytest.approx(
        sprt_status([1.0, 0.0], config).llr
    )


def test_sprt_config_validation() -> None:
    with pytest.raises(ValueError):
        SprtConfig(elo0=10, elo1=10)
    with pytest.raises(ValueError):
        SprtConfig(alpha=0.6)


RANDOM_ENGINE = f"{sys.executable} -m lucidtree.gtp --algo random --seed {{}}"


class FakeClient:
    """An engine process that never runs."""

    alive = True

    def __init__(self, command: str, name: str, **_: Any) -> None:
        self.name = name

    def close(self) -> None:
        pass


def test_match_stops_once_the_sprt_decides(tmp_path: Path) -> None:
    # Bounds so loose that the first game decides, whoever wins it.
    config = MatchConfig(
        engine_a=RANDOM_ENGINE.format(1),
        engine_b=RANDOM_ENGINE.format(2),
        name_a="r1",
        name_b="r2",
        games=10,
        parallel=1,
        max_moves=20,
        timeout=60,
        sprt=SprtConfig(elo0=0, elo1=400, alpha=0.4, beta=0.4),
    )
    summary = run_match(config)
    assert len(summary.results) == 1
    assert summary.sprt is not None and summary.sprt.decision in ("H1", "H0")

    without = run_match(MatchConfig("a", "b", name_a="a", name_b="b", games=0))
    assert without.sprt is None


def test_sprt_verdict_survives_games_under_way(monkeypatch: pytest.MonkeyPatch) -> None:
    # Two games run at once: A wins one, which decides the test, and then loses
    # the other, which takes the ratio back inside the bounds.
    both_started = threading.Barrier(2, timeout=30)
    win_counted = threading.Event()

    def play_game(index: int, *_: Any, **__: Any) -> GameResult:
        both_started.wait()
        if index == 1:
            assert win_counted.wait(timeout=30)
        # A is Black in game 0 and White in game 1, so Black winning both is 1-1.
        names = ("a", "b") if index == 0 else ("b", "a")
        return GameResult(index, *names, winner="B", reason="score", score="B+1")

    monkeypatch.setattr(match, "play_game", play_game)
    monkeypatch.setattr(match, "GtpClient", FakeClient)
    config = MatchConfig(
        "a",
        "b",
        name_a="a",
        name_b="b",
        games=10,
        parallel=2,
        sprt=SprtConfig(elo0=0, elo1=100, alpha=0.45, beta=0.45),
    )
    summary = run_match(config, on_result=lambda *_: win_counted.set())
    assert [r.winner for r in summary.results] == ["B", "B"]
    assert summary.sprt is not None
    assert summary.sprt.lower < summary.sprt.llr < summary.sprt.upper
    assert summary.sprt.decision == "H1"


def test_match_cli_sprt_exit_code_and_summary(tmp_path: Path) -> None:
    out = tmp_path / "gate"
    code = match_main(
        [
            "--engine-a", RANDOM_ENGINE.format(1), "--engine-b", RANDOM_ENGINE.format(2),
            "--name-a", "r1", "--name-b", "r2", "--games", "6", "--max-moves", "20",
            "--out", str(out), "--sprt", "--sprt-elo1", "400",
            "--sprt-alpha", "0.4", "--sprt-beta", "0.4",
        ]
    )  # fmt: skip
    summary = json.loads((out / "summary.json").read_text())
    assert summary["games"] == 1
    assert summary["sprt"]["decision"] == {0: "H1", 1: "H0"}[code]
    assert summary["wins"] + summary["losses"] + summary["draws"] == 1

    # Without --sprt: all games, exit 0, no verdict.
    plain = tmp_path / "plain"
    assert (
        match_main(
            [
                "--engine-a",
                RANDOM_ENGINE.format(1),
                "--engine-b",
                RANDOM_ENGINE.format(2),
                "--games",
                "2",
                "--max-moves",
                "20",
                "--out",
                str(plain),
            ]
        )  # fmt: skip
        == 0
    )
    summary = json.loads((plain / "summary.json").read_text())
    assert summary["games"] == 2 and summary["sprt"] is None


# -- loop -------------------------------------------------------------------


class FakeSteps:
    """Stands in for the three step processes: writes what each would."""

    def __init__(self, decisions: list[str | None], false_resign: float = 0.03):
        self.decisions = list(decisions)
        self.false_resign = false_resign
        self.calls: list[list[str]] = []
        self.fail: str | None = None

    def __call__(self, command: list[str]) -> int:
        self.calls.append(command)
        module = command[2]
        if module == self.fail:
            return 1
        out = Path(command[command.index("--out") + 1])
        if module == "lucidtree.selfplay":
            (out / "train").mkdir(parents=True)
            (out / "train" / "shard-00000.npz").write_bytes(b"")
            (out / "summary.json").write_text(
                json.dumps(
                    {
                        "games": 10,
                        "positions": 100,
                        "black_win_rate": 0.4,
                        "false_resign_rate": self.false_resign,
                        "no_resign_games_checked": 50,
                        "games_per_day": 1000.0,
                    }
                )
            )
            return 0
        if module == "lucidtree.nn.train":
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"checkpoint")
            return 0
        assert module == "scripts.match"
        decision = self.decisions.pop(0)
        out.mkdir(parents=True)
        (out / "summary.json").write_text(
            json.dumps(
                {
                    "games": 100,
                    "wins": 60,
                    "draws": 0,
                    "losses": 40,
                    "elo": 70.0,
                    "elo_low": 3.0,
                    "elo_high": 144.0,
                    "sprt": {"decision": decision},
                }
            )
        )
        return {"H1": 0, "H0": 1, None: 3}[decision]

    def modules(self) -> list[str]:
        return [c[2] for c in self.calls]


def loop_args(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--state", str(tmp_path / "state.json"),
        "--selfplay-dir", str(tmp_path / "selfplay"),
        "--models-dir", str(tmp_path / "models"),
        "--matches-dir", str(tmp_path / "matches"),
        "--referee", "gnugo --mode gtp",
        "--replay", "data/processed_v3:0.01",
        *extra,
    ]  # fmt: skip


@pytest.fixture
def best(tmp_path: Path) -> Path:
    path = tmp_path / "models" / "gen001.pt"
    path.parent.mkdir()
    path.write_bytes(b"best")
    return path


def test_loop_promotes_and_keeps_best(tmp_path: Path, best: Path) -> None:
    steps = FakeSteps(["H1", "H0", None])
    start = ["--best", str(best), "--generation", "1", "--iterations", "3"]
    assert rl_loop.main(loop_args(tmp_path, *start), run=steps) == 0
    assert (
        steps.modules()
        == ["lucidtree.selfplay", "lucidtree.nn.train", "scripts.match"] * 3
    )

    state = rl_loop.LoopState.load(tmp_path / "state.json")
    gen002 = str(tmp_path / "models" / "gen002.pt")
    # gen002 passed the gate; gen003 and gen004 did not, so gen002 stays best.
    assert state.best == gen002 and state.generation == 4
    assert [h["promoted"] for h in state.history] == [True, False, False]
    assert [h["played_by"] for h in state.history] == [str(best), gen002, gen002]
    assert [h["gate"]["decision"] for h in state.history] == ["H1", "H0", None]
    assert state.current == {}

    selfplay, train, gate = steps.calls[3:6]  # the second iteration
    assert selfplay[selfplay.index("--model") + 1] == gen002
    assert selfplay[selfplay.index("--generation") + 1] == "2"
    assert selfplay[selfplay.index("--referee") + 1] == "gnugo --mode gtp"
    assert train[train.index("--init-from") + 1] == gen002
    data = train[train.index("--data") + 1 : train.index("--out")]
    assert data == [
        str(tmp_path / "selfplay" / "gen002"),
        str(tmp_path / "selfplay" / "gen001"),
        "data/processed_v3:0.01",
    ]
    assert train[train.index("--out") + 1] == str(tmp_path / "models" / "gen003.pt")
    komi = train.index("--value-komi-range")
    assert train[komi + 1 : komi + 3] == ["0", "100"]
    assert "--sprt" in gate and gate[gate.index("--name-b") + 1] == "gen002"
    assert "gen003.pt" in gate[gate.index("--engine-a") + 1]


def test_loop_seeds_each_generation_differently(tmp_path: Path, best: Path) -> None:
    # No candidate passes, so the same network plays every generation: only the
    # seed keeps the games from being the same ones again.
    steps = FakeSteps(["H0"] * 3)
    start = ["--best", str(best), "--generation", "1", "--iterations", "3"]
    assert rl_loop.main(loop_args(tmp_path, *start), run=steps) == 0
    selfplay = [c for c in steps.calls if c[2] == "lucidtree.selfplay"]
    assert {c[c.index("--model") + 1] for c in selfplay} == {str(best)}
    assert [c[c.index("--seed") + 1] for c in selfplay] == ["1", "2", "3"]


def test_loop_window_limits_training_generations(tmp_path: Path, best: Path) -> None:
    steps = FakeSteps(["H0"] * 3)
    start = ["--best", str(best), "--generation", "1", "--iterations", "3"]
    rl_loop.main(loop_args(tmp_path, *start, "--window", "2"), run=steps)
    train = steps.calls[7]
    data = train[train.index("--data") + 1 : train.index("--out")]
    assert [Path(d).name for d in data[:-1]] == ["gen003", "gen002"]


def test_loop_resumes_after_a_failed_step(
    tmp_path: Path, best: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    steps = FakeSteps(["H1"])
    steps.fail = "scripts.match"
    start = ["--best", str(best), "--generation", "1"]
    assert rl_loop.main(loop_args(tmp_path, *start), run=steps) == 1
    assert "gate match" in capsys.readouterr().err
    state = rl_loop.LoopState.load(tmp_path / "state.json")
    assert state.generation == 1 and state.current == {"generation": 1, "trained": True}

    # Rerun without --best: self-play and training are not repeated.
    steps.fail = None
    steps.calls.clear()
    assert rl_loop.main(loop_args(tmp_path), run=steps) == 0
    assert steps.modules() == ["scripts.match"]
    assert rl_loop.LoopState.load(tmp_path / "state.json").generation == 2


def test_loop_sets_incomplete_outputs_aside(tmp_path: Path, best: Path) -> None:
    partial = tmp_path / "selfplay" / "gen001"
    (partial / "train").mkdir(parents=True)
    (partial / "games.jsonl").write_text("{}\n")
    steps = FakeSteps(["H1"])
    start = ["--best", str(best), "--generation", "1"]
    assert rl_loop.main(loop_args(tmp_path, *start), run=steps) == 0
    kept = tmp_path / "selfplay" / "gen001.partial-1"
    assert (kept / "games.jsonl").exists()  # moved, not deleted
    assert (partial / "summary.json").exists()


def test_loop_start_and_state_checks(tmp_path: Path, best: Path) -> None:
    with pytest.raises(SystemExit, match="--best"):
        rl_loop.main(loop_args(tmp_path), run=FakeSteps([]))
    missing = ["--best", str(tmp_path / "nope.pt"), "--generation", "1"]
    with pytest.raises(SystemExit, match="does not exist"):
        rl_loop.main(loop_args(tmp_path, *missing), run=FakeSteps([]))
    start = ["--best", str(best), "--generation", "1"]
    rl_loop.main(loop_args(tmp_path, *start), run=FakeSteps(["H1"]))
    with pytest.raises(SystemExit, match="already has best"):
        rl_loop.main(loop_args(tmp_path, *start), run=FakeSteps([]))


def test_resign_threshold_follows_false_resigns(tmp_path: Path, best: Path) -> None:
    def summary(rate: float | None, checked: int = 100) -> dict:
        return {"false_resign_rate": rate, "no_resign_games_checked": checked}

    step = rl_loop.next_resign_threshold
    assert step(0.02, summary(0.13), 0.05) == pytest.approx(0.01)  # too many: halve
    assert step(0.02, summary(0.04), 0.05) == 0.02  # in band: keep
    assert step(0.02, summary(0.01), 0.05) == pytest.approx(0.025)  # safe: raise
    assert step(0.02, summary(0.5, checked=5), 0.05) == 0.02  # too few games
    assert step(0.02, summary(None), 0.05) == 0.02
    assert step(0.003, summary(0.5), 0.05) == rl_loop.MIN_RESIGN_THRESHOLD
    assert step(0.045, summary(0.0), 0.05) == rl_loop.MAX_RESIGN_THRESHOLD

    steps = FakeSteps(["H1", "H1"], false_resign=0.13)
    start = ["--best", str(best), "--generation", "1", "--iterations", "2"]
    rl_loop.main(loop_args(tmp_path, *start, "--resign-threshold", "0.02"), run=steps)
    second = steps.calls[3]
    assert second[second.index("--resign-threshold") + 1] == "0.01"
    state = rl_loop.LoopState.load(tmp_path / "state.json")
    assert state.resign_threshold == pytest.approx(0.005)
