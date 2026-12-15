"""Tests for the v2 features, network, dataset build and training CLI."""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from sgfmill import sgf

from lucidtree.constants import BLACK_COLOR, BOARD_SIZE, PASS_MOVE_POSITION, WHITE_COLOR
from lucidtree.go.board import Board
from lucidtree.go.coordinates import index_to_row_col, row_col_to_index
from lucidtree.gtp.engine import RandomPicker, new_board
from lucidtree.mcts.search import MCTS
from lucidtree.nn.agent import load_model
from lucidtree.nn.datasets.build_v2 import (
    GameFilter,
    Kata1Stats,
    build,
    encode_game,
    normalize_komi,
    parse_kata1_comment,
    split_games,
)
from lucidtree.nn.datasets.precomputed_dataset import PackedPolicyValueDataset
from lucidtree.nn.features import encode_board
from lucidtree.nn.features_v2 import (
    POLICY_PERMUTATIONS,
    V2_PLANES,
    apply_symmetry,
    encode_board_v2,
    encode_for_model,
    liberty_counts,
)
from lucidtree.nn.model import (
    PolicyValueNetwork,
    ResNetPolicyValueNetwork,
    build_model,
)
from lucidtree.nn.train import build_training_model, make_scheduler, parse_args
from lucidtree.nn.train import main as train_main

# 121 pairwise non-adjacent points: three interleaved lattices of stride 3.
# Stones on these points never capture, so every prefix is a legal position.
SPREAD_POINTS: list[tuple[int, int]] = [
    (row, col)
    for offset in (0, 1, 2)
    for row in range(offset, BOARD_SIZE, 3)
    for col in range(offset, BOARD_SIZE, 3)
]


def play(board: Board, *moves: tuple[int, tuple[int, int]]) -> Board:
    for color, position in moves:
        board.place_move(position, color)
    return board


def random_game(moves: int, seed: int = 0) -> Board:
    board = new_board()
    picker = RandomPicker(seed)
    for _ in range(moves):
        choice = picker.pick(board, 7.5, "chinese")
        assert choice.position is not None
        board.place_move(choice.position, board.get_current_player().get_color())
    return board


# -- features ---------------------------------------------------------------


def test_liberty_counts_simple_groups() -> None:
    size = 5
    colors = [0] * 25
    colors[0] = BLACK_COLOR  # corner stone: 2 liberties
    colors[12] = WHITE_COLOR  # centre pair: 6 liberties
    colors[13] = WHITE_COLOR
    counts = liberty_counts(colors, size)
    assert counts[0] == 2
    assert counts[12] == counts[13] == 6
    assert counts[1] == 0  # empty


def test_encode_v2_planes() -> None:
    board = play(
        new_board(),
        (BLACK_COLOR, (3, 3)),
        (WHITE_COLOR, (3, 4)),
        (BLACK_COLOR, (15, 15)),
    )
    x = encode_board_v2(board)  # white to move
    assert x.shape == (V2_PLANES, BOARD_SIZE, BOARD_SIZE)
    assert x.dtype == torch.int16
    assert x[0, 3, 4] == 1 and x[0].sum() == 1  # own = white
    assert x[1, 3, 3] == 1 and x[1].sum() == 2  # opponent = black
    assert x[2].sum() == BOARD_SIZE * BOARD_SIZE - 3
    assert x[3].sum() == BOARD_SIZE * BOARD_SIZE
    assert x[5, 3, 4] == 0 and x[6, 3, 4] == 1  # white D5 stone: 3 liberties
    assert x[9, 3, 3] == 1 and x[9, 15, 15] == 1  # black stones: 3+ liberties
    assert x[11, 15, 15] == 1  # newest move
    assert x[12, 3, 4] == 1
    assert x[13, 3, 3] == 1
    assert x[14:17].sum() == 0
    assert x[17].sum() == 0  # white to move

    board.pass_move()  # white passes; black to move, newest move is a pass
    x = encode_board_v2(board)
    assert x[11].sum() == 0 and x[12, 15, 15] == 1
    assert x[17].sum() == BOARD_SIZE * BOARD_SIZE
    assert x[0, 3, 3] == 1  # own = black now


def test_encode_v2_atari_and_ko() -> None:
    # Black stone at (0,0) in atari after white plays (0,1).
    board = play(new_board(), (BLACK_COLOR, (0, 0)), (WHITE_COLOR, (0, 1)))
    x = encode_board_v2(board)  # black to move
    assert x[4, 0, 0] == 1  # own group with 1 liberty
    assert x[8, 0, 1] == 1  # white stone has 2 liberties

    # Black (1,2) captures the white stone at (1,1): ko at (1,1) for white.
    ko = play(
        new_board(),
        (BLACK_COLOR, (0, 1)),
        (WHITE_COLOR, (0, 2)),
        (BLACK_COLOR, (1, 0)),
        (WHITE_COLOR, (1, 1)),
        (BLACK_COLOR, (2, 1)),
        (WHITE_COLOR, (2, 2)),
        (BLACK_COLOR, (10, 10)),
        (WHITE_COLOR, (1, 3)),
        (BLACK_COLOR, (1, 2)),
    )
    assert ko.get_ko_point() == (1, 1)
    x = encode_board_v2(ko)
    assert x[10, 1, 1] == 1 and x[10].sum() == 1
    assert x[7, 1, 2] == 1  # the capturing stone is in atari (opponent's)


@pytest.mark.parametrize("symmetry", range(8))
def test_planes_are_equivariant_under_symmetries(symmetry: int) -> None:
    original = random_game(80, seed=symmetry)
    transformed = new_board()
    for move in original.get_all_moves():
        if move.is_passed():
            transformed.place_move(PASS_MOVE_POSITION, move.get_color())
            continue
        index = row_col_to_index(*move.get_position())
        new_index = int(POLICY_PERMUTATIONS[symmetry][index])
        transformed.place_move(index_to_row_col(new_index), move.get_color())
    expected = apply_symmetry(encode_board_v2(original).numpy(), symmetry)
    assert np.array_equal(encode_board_v2(transformed).numpy(), expected)


def test_policy_permutations_are_permutations() -> None:
    points = BOARD_SIZE * BOARD_SIZE
    for symmetry in range(8):
        row = POLICY_PERMUTATIONS[symmetry]
        assert sorted(row.tolist()) == list(range(points + 1))
        assert row[points] == points
    assert list(POLICY_PERMUTATIONS[0]) == list(range(points + 1))


def test_encode_for_model_dispatch() -> None:
    board = random_game(20)
    assert torch.equal(
        encode_for_model(PolicyValueNetwork(), board), encode_board(board)
    )
    assert torch.equal(
        encode_for_model(ResNetPolicyValueNetwork(blocks=1), board),
        encode_board_v2(board),
    )
    assert torch.equal(encode_for_model(object(), board), encode_board(board))


# -- network ----------------------------------------------------------------


def test_resnet_shapes_and_config_round_trip() -> None:
    model = ResNetPolicyValueNetwork(blocks=2, channels=16, gpool_every=1).eval()
    policy, value = model(torch.zeros(3, V2_PLANES, BOARD_SIZE, BOARD_SIZE))
    assert policy.shape == (3, BOARD_SIZE * BOARD_SIZE + 1)
    assert value.shape == (3,)
    assert torch.all(value.abs() <= 1)
    rebuilt = build_model(model.config())
    assert isinstance(rebuilt, ResNetPolicyValueNetwork)
    rebuilt.load_state_dict(model.state_dict())
    assert isinstance(build_model(None), PolicyValueNetwork)
    assert isinstance(build_model({"arch": "v1"}), PolicyValueNetwork)
    with pytest.raises(ValueError):
        build_model({"arch": "v9"})


def test_load_model_and_mcts_with_v2_checkpoint(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = ResNetPolicyValueNetwork(blocks=1, channels=16)
    path = tmp_path / "v2.pt"
    torch.save(
        {"model_state_dict": model.state_dict(), "model_config": model.config()}, path
    )
    loaded = load_model(path, torch.device("cpu"), use_cache=False)
    assert isinstance(loaded, ResNetPolicyValueNetwork)
    assert loaded.feature_set == "v2"

    board = random_game(10)
    root = MCTS(model=loaded.eval(), device=torch.device("cpu")).run(
        board, board.get_current_player(), num_simulations=8
    )
    assert int(root.N.sum()) == 8

    v1_path = tmp_path / "v1.pt"
    torch.save({"model_state_dict": PolicyValueNetwork().state_dict()}, v1_path)
    assert isinstance(
        load_model(v1_path, torch.device("cpu"), use_cache=False), PolicyValueNetwork
    )


# -- dataset build ----------------------------------------------------------


def sgf_bytes(moves: int = 40, **props: object) -> bytes:
    game = sgf.Sgf_game(size=BOARD_SIZE)
    root = game.get_root()
    for key, value in {"KM": 6.5, "RE": "B+R", **props}.items():
        if value is not None:
            root.set(key, value)
    for i in range(moves):
        node = game.extend_main_sequence()
        node.set_move("b" if i % 2 == 0 else "w", SPREAD_POINTS[i])
    return game.serialise()


def test_encode_game_filters() -> None:
    assert encode_game(sgf_bytes(), "train").skipped is None
    assert encode_game(sgf_bytes(HA=2), "train").skipped == "handicap/setup stones"
    assert encode_game(sgf_bytes(KM=None), "train").skipped == "komi missing"
    assert encode_game(sgf_bytes(KM=0.5), "train").skipped == "komi out of range"
    assert encode_game(sgf_bytes(KM=3.75), "train").skipped is None  # stones
    assert encode_game(sgf_bytes(KM=3.8), "train").skipped is None  # rounded stones
    assert encode_game(sgf_bytes(KM=375), "train").skipped is None  # scaled
    assert encode_game(sgf_bytes(KM=8.0), "train").skipped == "komi out of range"
    assert encode_game(sgf_bytes(RE="0"), "train").skipped == "no winner"
    assert encode_game(sgf_bytes(moves=10), "train").skipped == "too short"
    assert encode_game(b"garbage", "train").skipped == "unparseable"


@pytest.mark.parametrize(
    ("raw", "points"),
    [(6.5, 6.5), (7.5, 7.5), (5.5, 5.5), (3.75, 7.5), (3.8, 7.5), (3.25, 6.5),
     (3.3, 6.5), (2.75, 5.5), (2.8, 5.5), (375, 7.5), (650, 6.5), (0.5, 0.5),
     (8.0, 8.0)],
)  # fmt: skip
def test_normalize_komi(raw: float, points: float) -> None:
    assert normalize_komi(raw) == points


def test_encode_game_targets() -> None:
    game = encode_game(sgf_bytes(moves=40, RE="W+3.5"), "val", GameFilter(max_moves=30))
    assert game.x is not None and game.y_policy is not None
    assert game.y_value is not None
    assert len(game.x) == 30
    assert game.y_policy[0] == row_col_to_index(*SPREAD_POINTS[0])
    assert game.y_value[0] == -1 and game.y_value[1] == 1  # white won


def test_build_and_packed_dataset(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(10):
        (raw / f"good{i}.sgf").write_bytes(sgf_bytes(moves=36 + i))
    (raw / "handicap.sgf").write_bytes(sgf_bytes(HA=3))
    out = tmp_path / "out"
    stats = build(raw, out, shard_size=100, fractions=(0.6, 0.2, 0.2))
    assert stats["games"] == 10
    assert stats["skipped: handicap/setup stones"] == 1
    total = stats["train positions"] + stats["val positions"] + stats["test positions"]
    assert total == sum(36 + i for i in range(10))
    assert stats["train shards"] >= 2
    with pytest.raises(FileExistsError):
        build(raw, out)

    plain = PackedPolicyValueDataset(out / "train", augment=False)
    assert len(plain) == stats["train positions"]
    x, y_p, y_v = plain[0]
    assert x.shape == (V2_PLANES, BOARD_SIZE, BOARD_SIZE)
    assert x.dtype == torch.float32
    assert set(torch.unique(x).tolist()) <= {0.0, 1.0}
    assert x[3].sum() == BOARD_SIZE * BOARD_SIZE  # ones plane survives packing
    assert 0 <= int(y_p) <= BOARD_SIZE * BOARD_SIZE and float(y_v) in (-1.0, 1.0)
    # The target point is empty in the position (a legal move was played there).
    assert x[2].reshape(-1)[int(y_p)] == 1

    augmented = PackedPolicyValueDataset(out / "train", augment=True)
    seen = set()
    for index in range(40):
        ax, ay, _ = augmented[index]
        bx, by, _ = plain[index]
        # Same position under one of the 8 symmetries, target moved with it.
        matches = [
            k
            for k in range(8)
            if np.array_equal(apply_symmetry(bx.numpy(), k), ax.numpy())
            and POLICY_PERMUTATIONS[k][int(by)] == int(ay)
        ]
        assert matches
        seen.add(matches[0])
    assert len(seen) > 1  # it really does augment


# -- kata1 self-play SGFs ---------------------------------------------------


def kata1_sgf(
    moves: int = 40,
    root_comment: str = "startTurnIdx=0,initTurnNum=0,gameHash=AB12,gtype=normal",
    unannotated: int = 0,
    fast_every: int = 0,
    double_pass_at: int | None = None,
    **props: object,
) -> bytes:
    """A game in the shape KataGo's WriteSgf::writeSgf produces."""
    game = sgf.Sgf_game(size=BOARD_SIZE)
    root = game.get_root()
    base = {
        "KM": 7.5,
        "RU": "Chinese",
        "HA": 0,
        "RE": "W+R",
        "PB": "kata1-b28",
        "PW": "kata1-b28",
    }
    for key, value in {**base, **props}.items():
        if value is not None:
            root.set(key, value)
    root.set("C", root_comment)
    for i in range(moves):
        node = game.extend_main_sequence()
        color = "b" if i % 2 == 0 else "w"
        passing = double_pass_at is not None and i in (
            double_pass_at,
            double_pass_at + 1,
        )
        node.set_move(color, None if passing else SPREAD_POINTS[i])
        if i >= unannotated:
            weight = 0.0 if fast_every and i % fast_every == 0 else 1.0
            # White's view: win prob rises 0.40 -> 0.79 over the game.
            node.set(
                "C",
                f"{0.40 + i / 100:.2f} {0.60 - i / 100:.2f} 0.00 {i / 10 - 2:.1f} v=600 weight={weight:.2f}",
            )
    return game.serialise().replace(b"\n", b"")


def test_parse_kata1_comment() -> None:
    assert parse_kata1_comment("0.43 0.57 0.00 -1.2 v=600 weight=1.00") == Kata1Stats(
        0.43, 0.57, 0.0, -1.2, 600, 1.0
    )
    reanalyzed = parse_kata1_comment(
        "Pass for ko 0.50 0.49 0.01 0.3 v=50 rv=800 weight=0.75 result=W+0.5"
    )
    assert reanalyzed == Kata1Stats(0.5, 0.49, 0.01, 0.3, 800, 0.75)
    assert parse_kata1_comment("0.43 0.57 0.00 -1.2 v=600").weight == 1.0  # type: ignore[union-attr]
    assert parse_kata1_comment("startTurnIdx=0,gtype=normal") is None
    assert parse_kata1_comment("") is None


def test_split_games() -> None:
    a, b = kata1_sgf(), kata1_sgf(RE="B+3.5")
    assert split_games(a + b"\n" + b + b"\n\n", ".sgfs") == [a, b]
    assert split_games(a, ".sgf") == [a]


def test_encode_kata1_targets() -> None:
    f = GameFilter(source="kata1")
    game = encode_game(kata1_sgf(moves=40), "train", f)
    assert game.skipped is None and game.y_value is not None
    assert set(game.extras) == {
        "y_search_value",
        "y_score",
        "weight",
        "komi",
        "selfplay",
    }
    assert set(game.extras["komi"].tolist()) == {7.5}
    sv, score = game.extras["y_search_value"], game.extras["y_score"]
    assert sv.dtype == np.float16 and len(sv) == 40
    # Move 0 is Black's: White's 0.40 - 0.60 is +0.2 for Black.
    assert sv[0] == pytest.approx(0.2, abs=1e-3) and score[0] == pytest.approx(
        2.0, abs=1e-2
    )
    assert sv[1] == pytest.approx(-0.18, abs=1e-3) and score[1] == pytest.approx(
        -1.9, abs=1e-2
    )
    assert game.y_value[0] == -1 and game.y_value[1] == 1  # white won

    # Only positions KataGo trains on: annotated, weight > 0.
    partial = encode_game(kata1_sgf(moves=40, unannotated=10, fast_every=3), "train", f)
    assert partial.x is not None
    kept = [i for i in range(10, 40) if i % 3 != 0]
    assert len(partial.x) == len(kept)
    assert partial.y_policy is not None
    assert partial.y_policy.tolist() == [
        row_col_to_index(*SPREAD_POINTS[i]) for i in kept
    ]

    # Draws are kept with value 0; komi is not reinterpreted as stones.
    draw = encode_game(kata1_sgf(KM=7, RE="0"), "train", f)
    assert draw.y_value is not None and set(draw.y_value.tolist()) == {0}
    assert encode_game(kata1_sgf(KM=3.5), "train", f).skipped == "komi out of range"
    assert encode_game(kata1_sgf(KM=9), "train", f).skipped == "komi out of range"
    six = encode_game(kata1_sgf(KM=6), "train", f)  # kept: komi range 5.5-8.5
    assert six.skipped is None and set(six.extras["komi"].tolist()) == {6.0}
    assert encode_game(kata1_sgf(RE="Void"), "train", f).skipped == "no winner"
    cleanup = kata1_sgf(
        root_comment="startTurnIdx=0,gtype=cleanuptraining,beganInEncorePhase=1"
    )
    assert encode_game(cleanup, "train", f).skipped == "began in encore"
    # A start position without real handicap: the board starts from the stones.
    setup = encode_game(kata1_sgf(AB=[(2, 2)], AW=[(16, 16)], PL="b"), "train", f)
    assert setup.skipped is None and setup.x is not None
    first = np.unpackbits(setup.x[0], count=V2_PLANES * BOARD_SIZE * BOARD_SIZE)
    planes = first.reshape(V2_PLANES, BOARD_SIZE, BOARD_SIZE)
    assert planes[0, 2, 2] == 1 and planes[1, 16, 16] == 1  # own / opponent (Black)
    assert planes[0].sum() == 1 and planes[1].sum() == 1
    real_handicap = kata1_sgf(HA=2, AB=[(2, 2), (16, 16)])
    assert encode_game(real_handicap, "train", f).skipped == "handicap/setup stones"
    clash = kata1_sgf(AB=[(2, 2)], AW=[(2, 2)])
    assert encode_game(clash, "train", f).skipped in ("illegal move", "unparseable")
    assert (
        encode_game(kata1_sgf(unannotated=40), "train", f).skipped
        == "no annotated positions"
    )

    # Cut at the first double pass: moves 36 and 37 pass, so 36 positions + pass 36.
    cut = encode_game(kata1_sgf(moves=40, double_pass_at=35), "train", f)
    assert cut.y_policy is not None and len(cut.y_policy) == 36
    assert cut.y_policy[-1] == row_col_to_index(*PASS_MOVE_POSITION)

    # Pro games: search value = outcome, no score, weight 1, normalized komi;
    # draws and setup stones are still skipped.
    pro = encode_game(sgf_bytes(moves=40, RE="W+3.5", KM=3.75), "train")
    assert pro.skipped is None and pro.y_value is not None
    assert pro.extras["y_search_value"].tolist() == pro.y_value.tolist()
    assert np.isnan(pro.extras["y_score"]).all()
    assert set(pro.extras["weight"].tolist()) == {1.0}
    assert set(pro.extras["komi"].tolist()) == {7.5}
    forced = GameFilter(source="pro")
    assert encode_game(kata1_sgf(KM=7, RE="0"), "train", forced).skipped == "no winner"
    assert encode_game(sgf_bytes(AB=[(3, 3)]), "train").skipped == (
        "handicap/setup stones"
    )
    # "auto" (the default) tells them apart by KataGo's root comment.
    auto = encode_game(kata1_sgf(moves=40, unannotated=10), "train")
    assert auto.x is not None and len(auto.x) == 30


def test_build_kata1_shards(tmp_path: Path) -> None:
    raw = tmp_path / "raw" / "2026-12-03sgfs" / "kata1-b28"
    raw.mkdir(parents=True)
    for i in range(6):
        games = [
            kata1_sgf(moves=36 + i + j, RE="B+R" if j % 2 else "W+1.5")
            for j in range(3)
        ]
        (raw / f"{i}.sgfs").write_bytes(b"\n".join(games) + b"\n")
    out = tmp_path / "out"
    stats = build(
        tmp_path / "raw",
        out,
        shard_size=100,
        fractions=(0.5, 0.25, 0.25),
        game_filter=GameFilter(source="kata1", min_komi=7.0),
    )
    assert stats["games"] == 18
    total = stats["train positions"] + stats["val positions"] + stats["test positions"]
    assert total == sum(36 + i + j for i in range(6) for j in range(3))
    with np.load(sorted((out / "train").glob("*.npz"))[0]) as shard:
        n = len(shard["X"])
        for key in ("y_search_value", "y_score", "weight"):
            assert shard[key].shape == (n,) and shard[key].dtype == np.float16
        assert np.all(np.abs(shard["y_search_value"]) <= 1)
        # Shuffled together: in the fixture, value = 0.2 * score +/- 0.2 per row.
        sv = shard["y_search_value"].astype(np.float32)
        score = shard["y_score"].astype(np.float32)
        assert np.allclose(np.abs(sv - 0.2 * score), 0.2, atol=2e-3)
    dataset = PackedPolicyValueDataset(out / "train", augment=True)
    assert len(dataset) == stats["train positions"]
    x, _, y_v = dataset[0]
    assert x.shape == (V2_PLANES, BOARD_SIZE, BOARD_SIZE) and float(y_v) in (-1.0, 1.0)


def test_build_mixed_inputs_and_value_targets(tmp_path: Path) -> None:
    pro_dir, kata_dir = tmp_path / "pro", tmp_path / "kata1"
    pro_dir.mkdir()
    kata_dir.mkdir()
    for i in range(4):
        (pro_dir / f"p{i}.sgf").write_bytes(sgf_bytes(moves=40, KM=6.5))
        km = 7.5 if i % 2 else 6
        (kata_dir / f"k{i}.sgf").write_bytes(kata1_sgf(moves=40, KM=km))
    out = tmp_path / "out"
    stats = build([pro_dir, kata_dir], out, shard_size=1000, fractions=(1.0, 0.0, 0.0))
    assert stats["games"] == 8 and stats["train positions"] == 8 * 40

    with np.load(out / "train" / "0000.npz") as shard:
        komi = shard["komi"].astype(np.float32)
        outcome = shard["y_value"].astype(np.float32)
        search = shard["y_search_value"].astype(np.float32)
        selfplay = shard["selfplay"]
    assert selfplay.dtype == np.uint8 and int(selfplay.sum()) == 4 * 40
    assert sorted(set(komi.tolist())) == [6.0, 6.5, 7.5]
    in_range = (komi >= 7.0) & (komi <= 7.5)

    def targets(**kwargs: object) -> np.ndarray:
        dataset = PackedPolicyValueDataset(out / "train", **kwargs)  # type: ignore[arg-type]
        _, _, y_v = dataset.__getitems__(list(range(len(dataset))))
        return y_v.numpy()

    assert np.array_equal(targets(), outcome)  # default: outcome, no mask
    assert np.allclose(targets(value_target="search"), search)
    mixed = targets(value_target="mix", value_mix=0.25)
    assert np.allclose(mixed, 0.25 * search + 0.75 * outcome)
    # Only self-play positions are masked by default; pro games (komi 6.5) keep
    # their value target unless mask_pro_komi=True.
    expected = ~in_range & (selfplay == 1)
    assert sorted(set(komi[selfplay == 0].tolist())) == [6.5]
    masked = targets(value_target="search", value_komi_range=(7.0, 7.5))
    assert np.array_equal(np.isnan(masked), expected)
    assert np.allclose(masked[~expected], search[~expected])
    strict = targets(value_komi_range=(7.0, 7.5), mask_pro_komi=True)
    assert np.array_equal(np.isnan(strict), ~in_range)
    # Per-sample reads agree with the batched path.
    single = PackedPolicyValueDataset(out / "train", value_komi_range=(7.0, 7.5))
    for index in range(len(single)):
        value = float(single[index][2])
        assert np.isnan(value) == expected[index]

    # Old shards without komi/search arrays: outcome, komi counts as 7.5.
    legacy = tmp_path / "legacy" / "train"
    legacy.mkdir(parents=True)
    with np.load(out / "train" / "0000.npz") as shard:
        np.savez_compressed(
            legacy / "0000.npz",
            **{
                k: shard[k]
                for k in ("X", "y_policy", "y_value", "planes", "board_size")
            },
        )
    old = PackedPolicyValueDataset(
        legacy, value_target="mix", value_komi_range=(7.0, 7.5)
    )
    assert not old.has_search_value
    assert np.array_equal(old.__getitems__(list(range(len(old))))[2].numpy(), outcome)
    # ... and are never value-masked (no komi/selfplay arrays).
    off = PackedPolicyValueDataset(legacy, value_komi_range=(0.0, 1.0))
    assert not np.isnan(off.__getitems__([0, 1])[2].numpy()).any()


def test_masked_value_mse() -> None:
    from lucidtree.nn.evaluate import masked_value_mse

    value = torch.tensor([0.5, -0.5, 0.0, 1.0], requires_grad=True)
    target = torch.tensor([1.0, float("nan"), 0.0, float("nan")])
    loss, count = masked_value_mse(value, target)
    assert int(count) == 2 and float(loss.detach()) == pytest.approx(0.125)
    loss.backward()
    assert value.grad is not None and value.grad[1] == 0 and value.grad[3] == 0
    full = torch.tensor([1.0, -1.0, 0.0, 1.0])
    assert float(masked_value_mse(value, full)[0]) == pytest.approx(
        float(torch.nn.functional.mse_loss(value, full))
    )
    none, n = masked_value_mse(value, torch.full((4,), float("nan")))
    assert int(n) == 0 and float(none) == 0.0


def test_train_on_kata1_shards_with_value_mask(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(10):
        km = 7.5 if i % 2 else 6
        (raw / f"k{i}.sgf").write_bytes(kata1_sgf(moves=40, KM=km, RE="B+2.5"))
    data = tmp_path / "data"
    build(raw, data, shard_size=64, fractions=(0.6, 0.2, 0.2))
    args = parse_args(["--arch", "v2", "--data", str(data)])
    assert args.value_target is None and tuple(args.value_komi_range) == (7.0, 7.5)
    out = tmp_path / "v2.pt"
    with caplog.at_level(logging.INFO, logger="training"):
        train_main(
            [
                "--arch", "v2", "--data", str(data), "--out", str(out),
                "--blocks", "1", "--channels", "8", "--batch-size", "32",
                "--device", "cpu", "--warmup-steps", "2", "--no-plot", "--epochs", "1",
            ]
        )  # fmt: skip
    assert torch.load(out, weights_only=True)["epoch"] == 0
    assert "Value target mix" in caplog.text  # the default for kata1 shards
    done = [r.getMessage() for r in caplog.records if "value-masked" in r.getMessage()]
    assert done and "value-masked 0.0%" not in done[-1]


# -- training -------------------------------------------------------------


def test_scheduler_warmup_then_cosine() -> None:
    optim = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = make_scheduler(
        optim, schedule="cosine", total_steps=110, warmup_steps=10, min_lr_ratio=0.1
    )
    lrs = []
    for _ in range(110):
        lrs.append(optim.param_groups[0]["lr"])
        optim.step()
        sched.step()
    assert lrs[0] == pytest.approx(0.1)
    assert lrs[9] == pytest.approx(1.0)
    assert lrs[10] == pytest.approx(1.0)
    assert lrs[60] == pytest.approx(0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * 0.5)))
    assert lrs[-1] == pytest.approx(0.1, abs=0.01)
    assert all(a >= b for a, b in zip(lrs[10:], lrs[11:], strict=False))


def test_parse_args_arch_defaults() -> None:
    v1 = parse_args([])
    assert (v1.arch, v1.lr, v1.schedule) == ("v1", 2.8e-4, "constant")
    assert v1.out == Path("models/v1.pt")
    v2 = parse_args(["--arch", "v2", "--lr", "5e-4"])
    assert (v2.lr, v2.schedule, v2.warmup_steps) == (5e-4, "cosine", 1000)
    assert v2.data == [Path("data/processed_v2")] and v2.data_fractions == [1.0]
    assert v2.out == Path("models/v2.pt")
    assert v1.epochs == v2.epochs == 10
    v3 = parse_args(["--arch", "v3"])
    assert (v3.lr, v3.schedule, v3.warmup_steps, v3.epochs) == (1e-3, "cosine", 1000, 5)
    assert v3.data == [Path("data/processed_v3")] and v3.out == Path("models/v3.pt")
    assert parse_args(["--arch", "v3", "--epochs", "2"]).epochs == 2
    # v3 is the v2 network: same architecture, same input planes.
    model = build_training_model(v3)
    assert isinstance(model, ResNetPolicyValueNetwork)
    assert model.config()["arch"] == "v2" and model.feature_set == "v2"


def test_train_v2_end_to_end(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(10):
        (raw / f"g{i}.sgf").write_bytes(sgf_bytes(moves=40))
    data = tmp_path / "data"
    build(raw, data, shard_size=64, fractions=(0.6, 0.2, 0.2))
    out = tmp_path / "v2.pt"
    common = [
        "--arch", "v2", "--data", str(data), "--out", str(out),
        "--blocks", "1", "--channels", "8", "--batch-size", "32",
        "--device", "cpu", "--warmup-steps", "2", "--no-plot",
    ]  # fmt: skip
    train_main([*common, "--epochs", "1"])
    checkpoint = torch.load(out, weights_only=True)
    assert checkpoint["model_config"]["arch"] == "v2"
    assert checkpoint["epoch"] == 0 and len(checkpoint["val_losses"]) == 1
    assert "scheduler_state_dict" in checkpoint
    per_epoch = checkpoint["samples_seen"][0]
    assert len(checkpoint["samples_seen"]) == 1 and per_epoch > 0

    train_main([*common, "--epochs", "1", "--resume"])
    checkpoint = torch.load(out, weights_only=True)
    assert len(checkpoint["train_losses"]) in (1, 2)  # saved only if val improved
    n = len(checkpoint["train_losses"])
    assert checkpoint["samples_seen"] == [per_epoch * (i + 1) for i in range(n)]

    # Checkpoints saved before samples_seen existed: resuming backfills it.
    del checkpoint["samples_seen"]
    checkpoint["best_val_loss"] = float("inf")  # force a save after this epoch
    torch.save(checkpoint, out)
    train_main([*common, "--epochs", "1", "--resume"])
    checkpoint = torch.load(out, weights_only=True)
    n = len(checkpoint["train_losses"])
    assert checkpoint["samples_seen"] == [per_epoch * (i + 1) for i in range(n)]

    with pytest.raises(SystemExit):
        train_main([*common, "--channels", "16", "--epochs", "1", "--resume"])


def test_batched_getitems_matches_per_sample(tmp_path: Path) -> None:
    from torch.utils.data import DataLoader

    from lucidtree.nn.datasets.precomputed_dataset import identity_collate

    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(8):
        (raw / f"g{i}.sgf").write_bytes(sgf_bytes(moves=40 + i))
    out = tmp_path / "out"
    build(raw, out, shard_size=60, fractions=(1.0, 0.0, 0.0))
    plain = PackedPolicyValueDataset(out / "train", shard_cache_size=2)
    # Indices spanning several shards, out of order.
    indices = [5, 130, 7, 61, 299, 0, 200]
    x, y_p, y_v = plain.__getitems__(indices)
    assert x.shape == (len(indices), V2_PLANES, BOARD_SIZE, BOARD_SIZE)
    for row, index in enumerate(indices):
        sx, sp, sv = plain[index]
        assert torch.equal(x[row], sx)
        assert int(y_p[row]) == int(sp) and float(y_v[row]) == float(sv)

    augmented = PackedPolicyValueDataset(out / "train", augment=True)
    ax, ap, _ = augmented.__getitems__(indices)
    for row in range(len(indices)):
        assert any(
            np.array_equal(apply_symmetry(x[row].numpy(), k), ax[row].numpy())
            and POLICY_PERMUTATIONS[k][int(y_p[row])] == int(ap[row])
            for k in range(8)
        )

    loader = DataLoader(
        augmented, batch_size=32, num_workers=2, collate_fn=identity_collate
    )
    batches = list(loader)
    assert sum(b[0].shape[0] for b in batches) == len(augmented)
    assert batches[0][0].dtype == torch.float32 and batches[0][1].dtype == torch.int64


def test_train_one_epoch_logs_throughput(caplog: pytest.LogCaptureFixture) -> None:
    import logging

    from torch.utils.data import DataLoader, TensorDataset

    from lucidtree.nn.train import train_one_epoch

    model = ResNetPolicyValueNetwork(blocks=1, channels=8)
    data = TensorDataset(
        torch.zeros(8, V2_PLANES, BOARD_SIZE, BOARD_SIZE),
        torch.zeros(8, dtype=torch.int64),
        torch.zeros(8),
    )
    logger = logging.getLogger("throughput-test")
    with caplog.at_level(logging.INFO, logger="throughput-test"):
        train_one_epoch(
            model,
            DataLoader(data, batch_size=2),
            torch.optim.SGD(model.parameters(), lr=0.01),
            epoch=0,
            logger=logger,
            device=torch.device("cpu"),
            log_every=2,
        )
    lines = [r.message for r in caplog.records if "samples/s" in r.message]
    assert len(lines) == 2
    assert "waiting for data" in lines[0] and "batch 2/4" in lines[0]
