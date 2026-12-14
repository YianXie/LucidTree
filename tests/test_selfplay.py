import json
from pathlib import Path

import numpy as np
import pytest
import torch

from lucidtree.constants import BLACK_COLOR, PASS_INDEX, WHITE_COLOR
from lucidtree.gtp.engine import NetworkPicker, new_board
from lucidtree.nn.datasets.precomputed_dataset import PackedPolicyValueDataset
from lucidtree.nn.model import ResNetPolicyValueNetwork
from lucidtree.selfplay.game import (
    SELFPLAY_RL,
    SelfPlayConfig,
    make_picker,
    play_game,
    root_value,
    soft_target,
    to_encoded_game,
)
from lucidtree.selfplay.runner import RunConfig, run, summarize

TINY = {"blocks": 1, "channels": 16}


@pytest.fixture(scope="module")
def tiny_model() -> ResNetPolicyValueNetwork:
    torch.manual_seed(0)
    return ResNetPolicyValueNetwork(**TINY).eval()


@pytest.fixture(scope="module")
def tiny_checkpoint(
    tmp_path_factory: pytest.TempPathFactory, tiny_model: ResNetPolicyValueNetwork
) -> Path:
    path = tmp_path_factory.mktemp("selfplay") / "tiny.pt"
    torch.save(
        {
            "model_state_dict": tiny_model.state_dict(),
            "model_config": tiny_model.config(),
        },
        path,
    )
    return path


def fast_config(**overrides: object) -> SelfPlayConfig:
    settings: dict = {
        "full_sims": 8,
        "fast_sims": 2,
        "max_moves": 24,
        "sample_moves": 4,
        "top_k": 8,
    }
    settings.update(overrides)
    return SelfPlayConfig(**settings)  # type: ignore[arg-type]


def play(model: ResNetPolicyValueNetwork, config: SelfPlayConfig, seed: int = 0, **kw):
    np.random.seed(seed)
    picker = make_picker(model, torch.device("cpu"), config, seed=seed)
    return play_game(picker, config, np.random.default_rng(seed), **kw)


# -- soft targets -----------------------------------------------------------


def test_soft_target_keeps_top_k_and_normalizes() -> None:
    visits = np.zeros(PASS_INDEX + 1, dtype=np.int32)
    visits[[10, 20, 30, 40]] = [5, 3, 1, 1]
    legal = np.ones(PASS_INDEX + 1, dtype=np.bool_)
    idx, prob, best = soft_target(visits, legal, top_k=3)
    assert best == 10
    assert idx.tolist() == [10, 20, 30]
    assert prob.astype(np.float64).sum() == pytest.approx(1.0, abs=1e-3)
    assert float(prob[0]) == pytest.approx(5 / 9, abs=1e-3)


def test_soft_target_pads_and_ignores_illegal() -> None:
    visits = np.zeros(PASS_INDEX + 1, dtype=np.int32)
    visits[[7, 8]] = [4, 9]
    legal = np.ones(PASS_INDEX + 1, dtype=np.bool_)
    legal[8] = False
    idx, prob, best = soft_target(visits, legal, top_k=4)
    assert best == 7
    assert idx.tolist() == [7, -1, -1, -1]
    assert prob.astype(np.float64).tolist() == [1.0, 0.0, 0.0, 0.0]


def test_soft_target_without_visits_falls_back_to_a_legal_move() -> None:
    visits = np.zeros(PASS_INDEX + 1, dtype=np.int32)
    legal = np.zeros(PASS_INDEX + 1, dtype=np.bool_)
    legal[[42, 100]] = True
    idx, prob, best = soft_target(visits, legal, top_k=2)
    assert best == 42
    assert idx[0] == 42 and float(prob[0]) == 1.0


def test_root_value() -> None:
    assert root_value(np.array([2, 2]), np.array([1.0, -0.5])) == pytest.approx(0.125)
    assert root_value(np.zeros(3), np.zeros(3)) == 0.0


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        SelfPlayConfig(full_prob=1.5)
    with pytest.raises(ValueError):
        SelfPlayConfig(top_k=0)
    with pytest.raises(ValueError):
        SelfPlayConfig(fast_sims=0)


# -- the picker hook --------------------------------------------------------


def test_network_picker_defaults_leave_the_search_call_unchanged(
    tiny_model: ResNetPolicyValueNetwork,
) -> None:
    picker = NetworkPicker(tiny_model, torch.device("cpu"), num_simulations=4)
    assert picker.search_kwargs == {}
    assert picker.last_root is None
    board = new_board()
    picker.pick(board, 7.5, "chinese")
    assert picker.last_root is not None
    assert int(picker.last_root.N.sum()) == 4  # one visit per simulation


# -- one game ---------------------------------------------------------------


def test_play_game_records_every_position(tiny_model: ResNetPolicyValueNetwork) -> None:
    config = fast_config(resign_threshold=0.0)
    record = play(tiny_model, config)
    assert record.reason in ("two passes", "move cap")
    assert len(record.planes) == len(record.moves) <= config.max_moves
    assert record.colors[:2] == [BLACK_COLOR, WHITE_COLOR]
    assert all(m.split()[0] in ("B", "W") for m in record.moves)
    assert record.scored_by == "naive"

    game = to_encoded_game(record, config, "train")
    n = len(record.planes)
    assert game.x is not None and game.x.shape[0] == n
    assert game.extras["pi_idx"].shape == (n, config.top_k)
    assert game.extras["pi_prob"].shape == (n, config.top_k)
    assert set(np.unique(game.extras["selfplay"])) == {SELFPLAY_RL}
    assert game.y_policy is not None and game.y_value is not None
    assert (game.y_policy == game.extras["pi_idx"][:, 0]).all()
    if record.winner is not None:
        colors = np.asarray(record.colors)
        assert (game.y_value[colors == record.winner] == 1).all()
        assert (game.y_value[colors != record.winner] == -1).all()


def test_play_game_is_deterministic_for_a_seed(
    tiny_model: ResNetPolicyValueNetwork,
) -> None:
    config = fast_config(resign_threshold=0.0)
    assert (
        play(tiny_model, config, seed=3).moves == play(tiny_model, config, seed=3).moves
    )


def test_playout_caps_mark_full_searches(tiny_model: ResNetPolicyValueNetwork) -> None:
    every = play(tiny_model, fast_config(full_prob=1.0, resign_threshold=0.0))
    assert all(every.full_search)
    never = play(tiny_model, fast_config(full_prob=0.0, resign_threshold=0.0))
    assert not any(never.full_search)


def test_resigns_when_enabled(tiny_model: ResNetPolicyValueNetwork) -> None:
    config = fast_config(
        resign_threshold=1.01,
        full_prob=1.0,
        resign_consecutive=1,
        no_resign_prob=0.0,
        resign_min_moves=0,
    )
    record = play(tiny_model, config)
    assert record.reason == "resign"
    assert record.moves == ["B resign"]
    assert record.winner == WHITE_COLOR
    assert record.score == "W+R"
    assert record.summary()["false_resign"] is None


def test_no_resign_game_records_would_resign(
    tiny_model: ResNetPolicyValueNetwork,
) -> None:
    config = fast_config(
        resign_threshold=1.01,
        full_prob=1.0,
        resign_consecutive=1,
        no_resign_prob=1.0,
        resign_min_moves=0,
    )
    record = play(tiny_model, config)
    assert record.reason != "resign"
    assert record.would_resign == (BLACK_COLOR, 0)
    assert record.summary()["false_resign"] == (record.winner == BLACK_COLOR)


def test_referee_scorer_is_used_and_can_fall_back(
    tiny_model: ResNetPolicyValueNetwork,
) -> None:
    config = fast_config(resign_threshold=0.0)
    seen: list[int] = []

    def referee(board, moves, komi):
        seen.append(len(moves))
        return BLACK_COLOR, "B+0.5"

    record = play(tiny_model, config, score_game=referee)
    assert seen == [len(record.moves)]
    assert (record.winner, record.score, record.scored_by) == (
        BLACK_COLOR,
        "B+0.5",
        "referee",
    )

    fallback = play(tiny_model, config, score_game=lambda *_: None)
    assert fallback.scored_by == "naive (referee failed)"


# -- the runner -------------------------------------------------------------


def test_summarize_counts_false_resigns() -> None:
    base = {
        "moves": 10,
        "positions": 10,
        "full_search": 3,
        "winner": "B",
        "reason": "two passes",
        "scored_by": "naive",
        "false_resign": None,
    }
    rows = [
        base,
        {**base, "false_resign": True},
        {**base, "winner": "W", "false_resign": False},
    ]
    summary = summarize(rows, seconds=86_400)
    assert summary["games"] == 3
    assert summary["no_resign_games_checked"] == 2
    assert summary["false_resign_rate"] == pytest.approx(0.5)
    assert summary["black_win_rate"] == pytest.approx(2 / 3)
    assert summary["games_per_day"] == pytest.approx(3.0)


def test_run_writes_shards_the_trainer_can_read(
    tiny_checkpoint: Path, tmp_path: Path
) -> None:
    out = tmp_path / "gen000"
    config = RunConfig(
        model=str(tiny_checkpoint), out=out, games=2, workers=1, val_fraction=0.0
    )
    summary = run(config, fast_config(resign_threshold=0.0), log=lambda _: None)
    assert summary["games"] == 2
    assert summary["errors"] == []
    assert summary["shards"] == {"train": 1, "val": 0}
    lines = (out / "games.jsonl").read_text().splitlines()
    assert len(lines) == 2
    assert json.loads((out / "summary.json").read_text())["games"] == 2

    dataset = PackedPolicyValueDataset(out / "train")
    assert len(dataset) == summary["positions"]
    x, policy, value = dataset[0]
    assert x.shape[0] == 18
    assert 0 <= int(policy) <= PASS_INDEX

    with pytest.raises(FileExistsError):
        run(config, fast_config(), log=lambda _: None)


FAKE_REFEREE = """
import sys
for line in sys.stdin:
    command = line.strip()
    if command == "quit":
        print("=\\n", flush=True)
        break
    reply = "B+3.5" if command == "final_score" else ""
    print(f"= {reply}\\n", flush=True)
"""


def test_referee_scorer_talks_gtp(tmp_path: Path) -> None:
    import sys

    from lucidtree.selfplay.runner import RefereeScorer

    script = tmp_path / "referee.py"
    script.write_text(FAKE_REFEREE)
    score = RefereeScorer(f"{sys.executable} {script}")
    score.check()
    moves = ["B D4", "W pass", "B pass"]
    assert score(new_board(), moves, 7.5) == (BLACK_COLOR, "B+3.5")
    assert score(new_board(), moves, 7.5) == (BLACK_COLOR, "B+3.5")  # reused
    assert score.last_error is None
    score.close()

    broken = RefereeScorer(f"{sys.executable} {tmp_path / 'missing.py'}")
    assert broken(new_board(), ["B D4"], 7.5) is None
    assert broken.last_error is not None
    with pytest.raises(RuntimeError, match="does not work"):
        broken.check()


def test_failed_referee_error_is_recorded(
    tiny_model: ResNetPolicyValueNetwork,
) -> None:
    class Failing:
        last_error = "final_score: EngineError: referee exited"

        def __call__(self, *_):
            return None

    record = play(tiny_model, fast_config(resign_threshold=0.0), score_game=Failing())
    assert record.scored_by == "naive (referee failed)"
    assert record.summary()["referee_error"] == Failing.last_error


def test_fast_searches_never_resign(tiny_model: ResNetPolicyValueNetwork) -> None:
    config = fast_config(
        resign_threshold=1.01,
        full_prob=0.0,
        resign_consecutive=1,
        no_resign_prob=0.0,
        resign_min_moves=0,
    )
    record = play(tiny_model, config)
    assert record.reason != "resign"
    assert record.would_resign is None


def test_no_resigning_before_min_moves(tiny_model: ResNetPolicyValueNetwork) -> None:
    config = fast_config(
        resign_threshold=1.01,
        full_prob=1.0,
        resign_consecutive=1,
        no_resign_prob=0.0,
        resign_min_moves=10,
    )
    record = play(tiny_model, config)
    assert record.reason == "resign"
    assert len(record.moves) == 11  # 10 moves, then the resignation
    assert record.would_resign == (BLACK_COLOR, 10)


def test_sample_temperature(tiny_model: ResNetPolicyValueNetwork) -> None:
    picker = NetworkPicker(tiny_model, torch.device("cpu"), seed=0)
    assert picker.sample_temperature == 1.0
    weights = np.array([1.0, 3.0, 0.0])
    picks = [picker._choose(weights, sample=True) for _ in range(400)]
    assert 0.15 < picks.count(0) / 400 < 0.35  # proportional: 1 in 4
    picker.sample_temperature = 0.1
    picks = [picker._choose(weights, sample=True) for _ in range(200)]
    assert picks.count(1) == 200  # (1/3) ** 10 makes move 0 vanishingly rare
    assert picker._choose(np.array([0.0, 5.0]), sample=False) == 1


def test_config_rejects_bad_temperature() -> None:
    with pytest.raises(ValueError):
        SelfPlayConfig(sample_temperature=0.0)
