"""9x9 boards: coordinates, search, GTP, matches, shards and training."""

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from sgfmill import sgf

from lucidtree.constants import BLACK_COLOR, PASS_MOVE_POSITION, WHITE_COLOR
from lucidtree.engine.analysis import analyze_position, require_board_size
from lucidtree.engine.winrate import generate_winrate
from lucidtree.go.coordinates import (
    gtp_to_index,
    index_to_gtp,
    index_to_row_col,
    pass_index,
    row_col_to_index,
)
from lucidtree.go.exceptions import BadRequestError, InvalidCoordinateError
from lucidtree.gtp.engine import (
    GtpEngine,
    NetworkPicker,
    RandomPicker,
    new_board,
    parse_vertex,
)
from lucidtree.gtp.match import GameResult, load_openings, write_sgf
from lucidtree.mcts.search import MCTS
from lucidtree.nn.agent import load_model
from lucidtree.nn.datasets.build_v2 import (
    GameFilter,
    build,
    encode_game,
    equivalent_komi,
)
from lucidtree.nn.datasets.precomputed_dataset import PackedPolicyValueDataset
from lucidtree.nn.features_v2 import apply_symmetry, policy_permutations
from lucidtree.nn.model import PolicyValueNetwork, ResNetPolicyValueNetwork
from lucidtree.nn.train import main as train_main

AREA = "koSIMPLEscoreAREAtaxNONEsui0"
TERRITORY = "koPOSITIONALscoreTERRITORYtaxSEKIsui0"
CPU = torch.device("cpu")


def tiny_model() -> ResNetPolicyValueNetwork:
    torch.manual_seed(0)
    return ResNetPolicyValueNetwork(blocks=1, channels=8)


def kata1_game(rules: str = AREA, komi: float = 6.5, moves: int = 40) -> bytes:
    """A 9x9 self-play SGF whose every move has a full-search evaluation."""
    game = sgf.Sgf_game(size=9)
    root = game.get_root()
    root.set("KM", komi)
    root.set("RU", rules)
    root.set("RE", "B+0.5")
    root.set("C", "startTurnIdx=0,initTurnNum=0,gtype=normal")
    for i in range(moves):
        node = game.extend_main_sequence()
        # Rows 0, 2, 4, ...: no captures and no filled eyes.
        node.set_move("bw"[i % 2], (2 * (i // 9) % 9, i % 9))
        node.set("C", "0.40 0.60 0.00 -0.5 v=600 weight=1.00")
    return game.serialise()


def test_coordinates() -> None:
    assert pass_index(9) == 81
    assert row_col_to_index(8, 8, 9) == 80
    assert row_col_to_index(*PASS_MOVE_POSITION, 9) == 81
    assert index_to_row_col(81, 9) == PASS_MOVE_POSITION
    assert index_to_gtp(80, 9) == "J9"
    for index in range(82):
        assert gtp_to_index(index_to_gtp(index, 9), 9) == index
    with pytest.raises(InvalidCoordinateError):
        row_col_to_index(9, 0, 9)
    with pytest.raises(InvalidCoordinateError):
        index_to_row_col(82, 9)


def test_mcts_on_9x9() -> None:
    board = new_board(9)
    board.place_move((4, 4), BLACK_COLOR)
    root = MCTS(tiny_model(), device=CPU).run(
        board, board.get_current_player(), num_simulations=60
    )
    assert root.N.shape == root.P.shape == (82,)
    assert root.N.sum() == 60
    assert not root.legal_mask[row_col_to_index(4, 4, 9)]
    assert root.legal_mask[81]
    moves, _ = MCTS.pick_best_move_position(root, include_top_moves=82)
    assert len(moves) == 81  # 80 empty points and the pass
    assert PASS_MOVE_POSITION in moves


@pytest.mark.parametrize("algo", ["mcts", "nn"])
def test_gtp_plays_a_9x9_game(algo: str) -> None:
    picker = NetworkPicker(
        tiny_model(),
        CPU,
        algo=algo,
        num_simulations=4,
        pass_when_settled=True,
        avoid_repetition=True,
        max_ko_captures=8,
    )
    engine = GtpEngine(picker)
    assert engine.handle("boardsize 9")[0] == "=\n\n"
    for i in range(120):
        reply = engine.handle(f"genmove {'bw'[i % 2]}")[0]
        assert reply.startswith("= "), reply
        parse_vertex(reply[2:].strip(), 9)
        if engine.board.is_terminate():
            break
    engine.handle("clear_board")
    assert engine.board.size == 9
    assert engine.handle("play b K10")[0] == "? invalid vertex\n\n"
    assert engine.handle("showboard")[0].count("\n") == 12


def test_gtp_refuses_sizes_the_picker_cannot_play() -> None:
    v1 = GtpEngine(NetworkPicker(PolicyValueNetwork(), CPU))  # type: ignore[arg-type]
    assert v1.handle("boardsize 9")[0] == "? unacceptable size\n\n"
    assert v1.board.size == 19
    assert GtpEngine(RandomPicker()).handle("boardsize 13")[0].startswith("?")


def test_openings_and_sgf_round_trip(tmp_path: Path) -> None:
    result = GameResult(0, "a", "b", "B", "score", "B+0.5", ["B J9", "W E5", "B pass"])
    write_sgf(tmp_path / "g.sgf", result, 6.5, 9)
    assert load_openings([tmp_path], 2) == []
    assert load_openings([tmp_path], 2, board_size=9) == [
        [(BLACK_COLOR, (8, 8)), (WHITE_COLOR, (4, 4))]
    ]


def test_policy_permutations_match_the_planes() -> None:
    for symmetry in range(8):
        planes = np.zeros((1, 9, 9), dtype=np.uint8)
        planes[0, 2, 7] = 1
        moved = apply_symmetry(planes, symmetry).reshape(-1)
        table = policy_permutations(9)[symmetry]
        assert moved[table[row_col_to_index(2, 7, 9)]] == 1
        assert table[81] == 81


@pytest.mark.parametrize(
    ("rules", "komi", "expected"),
    [
        (AREA, 6.5, 6.5),
        (AREA + "button1", 6.0, 6.5),
        (TERRITORY, 5.5, 6.5),
    ],
)
def test_equivalent_komi(rules: str, komi: float, expected: float) -> None:
    assert equivalent_komi(komi, rules) == expected


@pytest.mark.parametrize("rules", ["koSIMPLEscoreAREAtaxALLsui0", "Japanese", ""])
def test_equivalent_komi_unknown(rules: str) -> None:
    assert math.isnan(equivalent_komi(6.5, rules))


def test_encode_game_keeps_only_the_requested_size() -> None:
    data = kata1_game()
    assert encode_game(data, "train").skipped == "not 19x19"
    game = encode_game(data, "train", GameFilter(board_size=9))
    assert game.skipped is None
    assert game.y_policy is not None
    assert game.y_policy.tolist() == [18 * (i // 9) + i % 9 for i in range(40)]


def test_build_and_train_9x9(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(12):
        rules = [AREA, TERRITORY, "koSIMPLEscoreAREAtaxALLsui0"][i % 3]
        (raw / f"{i}.sgf").write_bytes(kata1_game(rules))
    data = tmp_path / "shards"
    stats = build(
        raw,
        data,
        game_filter=GameFilter(board_size=9),
        fractions=(0.5, 0.25, 0.25),
    )
    assert stats["games"] == 12

    everything = PackedPolicyValueDataset(
        [data / s for s in ("train", "val", "test")],
        augment=True,
        value_komi_range=(5.5, 6.5),
        soft_policy=True,
    )
    x, policy, value = everything.__getitems__(list(range(len(everything))))
    assert x.shape[1:] == (18, 9, 9)
    assert policy.shape == (len(everything), 82)
    # Area komi 6.5 is in range; territory 6.5 (= 7.5) and taxed groups are not.
    assert torch.isnan(value).float().mean().item() == pytest.approx(2 / 3)

    init, out = tmp_path / "init.pt", tmp_path / "out.pt"
    model = tiny_model()
    torch.save(
        {"model_state_dict": model.state_dict(), "model_config": model.config()}, init
    )
    assert load_model(init).trained_board_size == 19
    command = f"--arch v3 --init-from {init} --data {data} --out {out} --epochs 1"
    command += " --batch-size 32 --device cpu --no-plot --value-komi-range 5.5 6.5"
    train_main(command.split())
    trained = load_model(out)
    assert trained.trained_board_size == 9
    require_board_size("out", trained, 9, trained=True)


def test_mixed_board_sizes_are_refused(tmp_path: Path) -> None:
    dirs = []
    for size in (9, 19):
        directory = tmp_path / str(size)
        directory.mkdir()
        np.savez_compressed(
            directory / "0000.npz",
            X=np.zeros((1, 1), dtype=np.uint8),
            planes=18,
            board_size=size,
        )
        dirs.append(directory)
    with pytest.raises(ValueError, match="19x19"):
        PackedPolicyValueDataset(dirs)


@pytest.mark.parametrize("algo", ["mcts", "nn"])
def test_analyze_and_winrate_on_9x9(algo: str, monkeypatch: pytest.MonkeyPatch) -> None:
    model = tiny_model()
    monkeypatch.setattr("lucidtree.engine.analysis.load_model", lambda **kw: model)
    board = new_board(9)
    result = analyze_position(
        algo=algo,
        board=board,
        komi=6.5,
        rules="chinese",
        to_play=board.get_black_player(),
        params={"num_simulations": 8},
        output={
            "include_top_moves": 3,
            "include_policy": True,
            "include_winrate": True,
            "include_prediction_graphs": True,
            "prediction_graph_lengths": 2,
        },
    )
    assert len(result["top_moves"]) == 3
    assert len(result["stats"]["policy"]) == 82
    winrates = generate_winrate(
        [(BLACK_COLOR, (8, 8)), (WHITE_COLOR, PASS_MOVE_POSITION)],
        device=CPU,
        temperature=0.0,
        model=model,
        board_size=9,
    )
    assert len(winrates) == 2


def test_require_board_size() -> None:
    v1, v2 = PolicyValueNetwork(), tiny_model()
    require_board_size("v1", v1, 19, trained=True)
    require_board_size("v3", v2, 9)
    with pytest.raises(BadRequestError, match="only supports 19x19"):
        require_board_size("v1", v1, 9)
    with pytest.raises(BadRequestError, match="trained on 19x19"):
        require_board_size("v3", v2, 9, trained=True)
