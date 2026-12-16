"""params.move_temperature: sampling the chosen move, reproducibly under params.seed."""

from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch

from lucidtree.engine.analysis import analyze_position
from lucidtree.go.board import Board
from lucidtree.go.exceptions import BadRequestError
from lucidtree.go.player import Player
from lucidtree.nn.agent import pick_moves_nn, sample_move_index
from lucidtree.nn.model import build_model


@pytest.fixture(scope="module")
def model() -> Any:
    torch.manual_seed(0)
    return build_model(None).eval()


def _board() -> tuple[Board, Player]:
    black, white = Player.black(), Player.white()
    black.opponent = white
    white.opponent = black
    return Board(19, black, white), black


def _analyze(model: Any, algo: str, **params: Any) -> dict[str, Any]:
    board, black = _board()
    base: dict[str, Any] = {"num_simulations": 16} if algo == "mcts" else {}
    with patch(
        "lucidtree.engine.analysis.load_requested_model",
        return_value=("random", model),
    ):
        return analyze_position(
            algo=algo,
            board=board,
            komi=7.5,
            rules="chinese",
            to_play=black,
            params={**base, **params},
            output={"include_top_moves": 3, "include_visits": True},
        )


def _first_move(result: dict[str, Any]) -> str:
    return result["top_moves"][0]["move"]


class TestSampleMoveIndex:
    def test_never_draws_zero_weight(self) -> None:
        np.random.seed(1)
        weights = np.array([0.0, 3.0, 0.0, 1.0])
        draws = {sample_move_index(weights, 1.0) for _ in range(200)}
        assert draws == {1, 3}

    def test_low_temperature_is_nearly_greedy(self) -> None:
        np.random.seed(2)
        weights = np.array([1.0, 2.0, 1.5])
        draws = [sample_move_index(weights, 0.01) for _ in range(50)]
        assert set(draws) == {1}


class TestPickMovesNn:
    def test_sampled_moves_vary_and_are_playable(self, model: Any) -> None:
        board, _ = _board()
        board.place_move((3, 3), 1)
        np.random.seed(3)
        firsts = {
            pick_moves_nn(model, board, move_temperature=5.0, include_top_moves=2)[0]
            for _ in range(20)
        }
        assert len(firsts) > 1
        assert (3, 3) not in firsts

    def test_zero_is_deterministic(self, model: Any) -> None:
        board, _ = _board()
        firsts = {pick_moves_nn(model, board)[0] for _ in range(5)}
        assert len(firsts) == 1

    def test_returns_no_duplicates(self, model: Any) -> None:
        board, _ = _board()
        np.random.seed(4)
        moves = pick_moves_nn(model, board, move_temperature=5.0, include_top_moves=5)
        assert len(moves) == len(set(moves)) == 5


@pytest.mark.parametrize("algo", ["nn", "mcts"])
class TestAnalyzeMoveTemperature:
    def test_without_it_the_move_is_fixed(self, model: Any, algo: str) -> None:
        moves = {_first_move(_analyze(model, algo, seed=s)) for s in range(6)}
        assert len(moves) == 1

    def test_seed_changes_the_sampled_move(self, model: Any, algo: str) -> None:
        moves = {
            _first_move(_analyze(model, algo, seed=s, move_temperature=5.0))
            for s in range(8)
        }
        assert len(moves) > 1

    def test_same_seed_same_move(self, model: Any, algo: str) -> None:
        a = _analyze(model, algo, seed=7, move_temperature=1.0)
        b = _analyze(model, algo, seed=7, move_temperature=1.0)
        assert a["top_moves"] == b["top_moves"]
        assert a["stats"]["move_temperature"] == 1.0


def test_negative_move_temperature_rejected(model: Any) -> None:
    with pytest.raises(BadRequestError):
        _analyze(model, "nn", move_temperature=-1)
