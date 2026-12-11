"""Finished games, pass/ko undo, move ranking, minimax fallback and seeding."""

import random
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch

from lucidtree.constants import BLACK_COLOR, BOARD_SIZE, WHITE_COLOR
from lucidtree.engine.analysis import analyze_position
from lucidtree.go.board import Board
from lucidtree.go.exceptions import BadRequestError
from lucidtree.go.player import Player
from lucidtree.mcts.node import Node
from lucidtree.mcts.search import MCTS
from lucidtree.minimax.search import next_best_moves
from lucidtree.nn.agent import DEFAULT_MODEL_NAME


def _board() -> tuple[Board, Player]:
    black, white = Player.black(), Player.white()
    black.opponent, white.opponent = white, black
    return Board(BOARD_SIZE, black, white), black


def _output(**kw: Any) -> dict[str, Any]:
    return {"include_top_moves": 1, **kw}


# --- 3: finished game ------------------------------------------------------


@pytest.mark.parametrize("algo", ["mcts", "nn", "minimax"])
def test_finished_game_is_a_bad_request(algo: str) -> None:
    board, black = _board()
    board.pass_move()
    board.pass_move()
    with pytest.raises(BadRequestError, match="already over"):
        analyze_position(
            algo=algo,
            board=board,
            komi=7.5,
            rules="japanese",
            to_play=black,
            params={"depth": 1, "num_simulations": 2},
            output=_output(),
        )


# --- 4: undo of a pass restores the ko point -------------------------------


def test_undo_pass_restores_ko() -> None:
    board, _ = _board()
    # Black captures a white stone at (9, 9) and leaves a ko at (9, 9).
    for pos, color in [
        ((8, 9), BLACK_COLOR),
        ((9, 9), WHITE_COLOR),
        ((10, 9), BLACK_COLOR),
        ((8, 10), WHITE_COLOR),
        ((9, 8), BLACK_COLOR),
        ((10, 10), WHITE_COLOR),
        ((3, 3), BLACK_COLOR),
        ((9, 11), WHITE_COLOR),
        ((9, 10), BLACK_COLOR),
    ]:
        board.place_move(pos, color)
    assert board.get_ko_point() == (9, 9)
    board.pass_move()
    assert board.get_ko_point() is None
    board.undo()
    assert board.get_ko_point() == (9, 9)


# --- 5, 6: ranking of the root's moves -------------------------------------


def _root_with(
    visits: dict[int, int], q: dict[int, float], priors: dict[int, float]
) -> Node:
    board, black = _board()
    root = Node(board=board, to_play=black)
    root.legal_mask[:] = False
    for idx in priors:
        root.legal_mask[idx] = True
        root.P[idx] = priors[idx]
    for idx, n in visits.items():
        root.N[idx] = n
        root.W[idx] = q.get(idx, 0.0) * n
    return root


def test_value_ranking_puts_visited_moves_first() -> None:
    a, b, c, d = 0, 1, 2, 3
    root = _root_with(
        visits={a: 10, b: 5},
        q={a: -0.2, b: -0.5},
        priors={a: 0.1, b: 0.1, c: 0.5, d: 0.3},
    )
    moves, _ = MCTS.pick_best_move_position(
        root, select_by="value", include_top_moves=4
    )
    assert moves == [(0, a), (0, b), (0, c), (0, d)]


def test_visit_ranking_breaks_ties_by_prior_and_never_returns_illegal() -> None:
    a, b, c = 5, 6, 7
    root = _root_with(visits={a: 3}, q={}, priors={a: 0.2, b: 0.1, c: 0.7})
    moves, visits = MCTS.pick_best_move_position(
        root, include_top_moves=362, include_visits=True
    )
    assert moves == [(0, a), (0, c), (0, b)]  # only the 3 legal moves
    assert visits == [3, 0, 0]


# --- 7: minimax under a tight time limit -----------------------------------


def test_minimax_expired_deadline_still_scores_depth_one() -> None:
    board, _ = _board()
    board.place_move((3, 3), BLACK_COLOR)
    stats: dict[str, Any] = {}
    moves = next_best_moves(
        board,
        isMax=True,
        depth=3,
        deadline=0.0,  # already passed
        stats_out=stats,
        include_top_moves=3,
    )
    assert stats["search_depth_reached"] == 1
    assert len(moves) == 3
    unrestricted = next_best_moves(board, isMax=True, depth=1, include_top_moves=3)
    assert moves == unrestricted


# --- 18: seeding does not leak into later requests -------------------------


@patch("lucidtree.engine.analysis.pick_moves_minimax", return_value=[(3, 3)])
def test_seed_is_scoped_to_the_request(_mock: Any) -> None:
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    expected = (random.random(), float(np.random.rand()), float(torch.rand(1)))

    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    board, black = _board()
    analyze_position(
        algo="minimax",
        board=board,
        komi=7.5,
        rules="japanese",
        to_play=black,
        params={"depth": 1, "seed": 123},
        output=_output(),
    )
    after = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    assert after == expected


def test_seed_makes_dirichlet_noise_reproducible() -> None:
    from lucidtree.nn.model import PolicyValueNetwork

    model = PolicyValueNetwork()

    def run() -> list[Any]:
        board, black = _board()
        with patch("lucidtree.engine.analysis.load_model", return_value=model):
            result = analyze_position(
                algo="mcts",
                board=board,
                komi=7.5,
                rules="japanese",
                to_play=black,
                params={
                    "num_simulations": 16,
                    "dirichlet_alpha": 0.3,
                    "dirichlet_epsilon": 0.25,
                    "seed": 7,
                },
                output=_output(include_top_moves=5, include_visits=True),
            )
        return result["top_moves"]

    assert run() == run()


def test_bad_seed_rejected() -> None:
    board, black = _board()
    with pytest.raises(BadRequestError, match="seed"):
        analyze_position(
            algo="minimax",
            board=board,
            komi=7.5,
            rules="japanese",
            to_play=black,
            params={"depth": 1, "seed": "abc"},
            output=_output(),
        )


@pytest.mark.parametrize("seed", [-1, 2**32, 10**20, 1.5, True])
def test_out_of_range_seed_rejected(seed: Any) -> None:
    # np.random.seed only takes 0 .. 2**32 - 1; anything else used to be a 500.
    board, black = _board()
    with pytest.raises(BadRequestError, match="seed"):
        analyze_position(
            algo="minimax",
            board=board,
            komi=7.5,
            rules="japanese",
            to_play=black,
            params={"depth": 1, "seed": seed},
            output=_output(),
        )


@pytest.mark.parametrize("seed", [0, 2**32 - 1, 7.0, "42"])
@patch("lucidtree.engine.analysis.pick_moves_minimax", return_value=[(3, 3)])
def test_in_range_seed_accepted(_mock: Any, seed: Any) -> None:
    board, black = _board()
    result = analyze_position(
        algo="minimax",
        board=board,
        komi=7.5,
        rules="japanese",
        to_play=black,
        params={"depth": 1, "seed": seed},
        output=_output(),
    )
    assert result["top_moves"] == [{"move": "D4"}]


def test_failed_seeding_still_restores_rng_state() -> None:
    from lucidtree.engine.analysis import _seeded_rngs

    random.seed(1)
    expected = random.random()
    random.seed(1)
    with patch("numpy.random.seed", side_effect=ValueError("boom")):
        with pytest.raises(ValueError, match="boom"):
            with _seeded_rngs(5):
                pass
    assert random.random() == expected


# --- unknown model names are a bad request, not a server error -------------


@pytest.mark.parametrize("algo", ["mcts", "nn"])
def test_unknown_model_is_a_bad_request(algo: str) -> None:
    board, black = _board()
    with patch(
        "lucidtree.engine.analysis.load_model",
        side_effect=FileNotFoundError("Model file not found: 'latest.pt'."),
    ):
        with pytest.raises(BadRequestError, match="'latest' is not available"):
            analyze_position(
                algo=algo,
                board=board,
                komi=7.5,
                rules="japanese",
                to_play=black,
                params={"model": "latest", "num_simulations": 2},
                output=_output(),
            )


def test_unknown_model_for_policy_output_is_a_bad_request() -> None:
    # minimax loads a network only for the policy/winrate output.
    board, black = _board()
    with (
        patch("lucidtree.engine.analysis.pick_moves_minimax", return_value=[(3, 3)]),
        patch(
            "lucidtree.engine.analysis.load_model",
            side_effect=FileNotFoundError("missing"),
        ),
    ):
        with pytest.raises(BadRequestError, match="'latest' is not available"):
            analyze_position(
                algo="minimax",
                board=board,
                komi=7.5,
                rules="japanese",
                to_play=black,
                params={"depth": 1, "model": "latest"},
                output=_output(include_policy=True),
            )


@pytest.mark.parametrize("params", [{}, {"model": DEFAULT_MODEL_NAME}])
def test_missing_default_model_stays_a_server_error(params: dict[str, Any]) -> None:
    board, black = _board()
    with patch(
        "lucidtree.engine.analysis.load_model",
        side_effect=FileNotFoundError("missing"),
    ):
        with pytest.raises(FileNotFoundError):
            analyze_position(
                algo="nn",
                board=board,
                komi=7.5,
                rules="japanese",
                to_play=black,
                params=params,
                output=_output(),
            )
