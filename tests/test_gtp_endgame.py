"""Tests for the GTP play path's endgame judgement (lucidtree.gtp.endgame)."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
import torch

from lucidtree.constants import BLACK_COLOR, BOARD_SIZE, PASS_INDEX, WHITE_COLOR
from lucidtree.go.board import Board
from lucidtree.go.coordinates import row_col_to_index
from lucidtree.gtp.endgame import (
    classify_points,
    pointless_points,
    position_key,
    previous_positions,
    repeats_position,
    single_captures,
)
from lucidtree.gtp.engine import NetworkPicker, _Ranking, new_board
from lucidtree.nn.model import PolicyValueNetwork


def board_with(stones: dict[tuple[int, int], int], to_play: int = BLACK_COLOR) -> Board:
    board = new_board()
    for position, color in stones.items():
        board.place_setup_stone(position, color)
    board.set_current_player(to_play)
    return board


def column(col: int, color: int) -> dict[tuple[int, int], int]:
    return {(row, col): color for row in range(BOARD_SIZE)}


def split_board() -> Board:
    """Black owns columns A-B behind a wall on C; White owns E-T behind D."""
    return board_with(column(2, BLACK_COLOR) | column(3, WHITE_COLOR))


def test_empty_board_has_no_pointless_points() -> None:
    board = new_board()
    assert pointless_points(board, BLACK_COLOR) == set()
    assert pointless_points(board, WHITE_COLOR) == set()


def test_own_settled_territory_is_pointless_and_opponents_is_an_invasion() -> None:
    board = split_board()
    black_area = {(row, col) for row in range(BOARD_SIZE) for col in (0, 1)}
    white_area = {
        (row, col) for row in range(BOARD_SIZE) for col in range(4, BOARD_SIZE)
    }

    black = classify_points(board, BLACK_COLOR)
    assert black.pointless == black_area
    assert black.invasion == white_area  # roomy: an invasion, not pointless

    white = classify_points(board, WHITE_COLOR)
    assert white.pointless == white_area
    # Columns A-B are two wide, so column A has points touching no stone.
    assert white.invasion == black_area


def test_narrow_opponent_region_is_pointless() -> None:
    # A white wall on S leaves White a one-wide strip on T.
    board = board_with(column(17, WHITE_COLOR) | {(9, 5): BLACK_COLOR})
    strip = {(row, 18) for row in range(BOARD_SIZE)}
    assert strip <= pointless_points(board, BLACK_COLOR)


def test_single_small_eye_is_not_settled() -> None:
    # Black's corner group has one three-point eye (A1-C1) and may need a move
    # there to live, so the eye is not pointless. A white stone elsewhere
    # keeps the rest of the board from counting as a black eye.
    corner = {(1, 0): BLACK_COLOR, (1, 1): BLACK_COLOR, (1, 2): BLACK_COLOR}
    corner |= {(0, 3): BLACK_COLOR, (1, 3): BLACK_COLOR}
    board = board_with(corner | {(10, 10): WHITE_COLOR})
    eye = {(0, 0), (0, 1), (0, 2)}
    assert not eye & pointless_points(board, BLACK_COLOR)
    assert not eye & pointless_points(board, WHITE_COLOR)

    # A second eye at E1 (walled in by D1, E2 and F1) makes the group alive.
    board = board_with(
        corner
        | {(0, 5): BLACK_COLOR, (1, 4): BLACK_COLOR, (1, 5): BLACK_COLOR}
        | {(10, 10): WHITE_COLOR}
    )
    assert eye | {(0, 4)} <= pointless_points(board, BLACK_COLOR)


@pytest.fixture(scope="module")
def picker() -> NetworkPicker:
    torch.manual_seed(0)
    return NetworkPicker(
        PolicyValueNetwork().eval(), torch.device("cpu"), pass_when_settled=True
    )


def ranking(board: Board, visits: dict[tuple[int, int], int]) -> _Ranking:
    color = board.get_current_player().get_color()
    legal = np.zeros(BOARD_SIZE * BOARD_SIZE + 1, dtype=np.bool_)
    for move in board.get_legal_moves(color):
        if move.is_passed():
            legal[PASS_INDEX] = True
        else:
            legal[row_col_to_index(*move.get_position())] = True
    weights = np.zeros(legal.size)
    for point, count in visits.items():
        weights[row_col_to_index(*point)] = count
    prior = np.where(legal, 1.0 / legal.sum(), 0.0)
    return _Ranking(weights, prior, legal)


def test_meaningful_choice_is_kept(picker: NetworkPicker) -> None:
    board = board_with({(9, 9): WHITE_COLOR})
    index = row_col_to_index(3, 3)
    assert picker._avoid_pointless(board, ranking(board, {(3, 3): 5}), index) == index


def test_pointless_choice_falls_back_to_an_ordinary_move(
    picker: NetworkPicker,
) -> None:
    # Black's territory on A-B is settled, the right side is still open.
    stones = column(2, BLACK_COLOR) | {(9, 12): WHITE_COLOR}
    board = board_with(stones)
    chosen = row_col_to_index(5, 0)
    # Even an unvisited ordinary move beats filling settled territory.
    result = picker._avoid_pointless(board, ranking(board, {(5, 0): 40}), chosen)
    assert result != PASS_INDEX
    assert result % BOARD_SIZE >= 3


def test_passes_when_only_pointless_moves_and_weak_invasions_are_left(
    picker: NetworkPicker,
) -> None:
    board = split_board()
    chosen = row_col_to_index(5, 0)
    weak = ranking(board, {(5, 0): 40, (9, 10): 2})
    assert picker._avoid_pointless(board, weak, chosen) == PASS_INDEX
    # An invasion the search clearly likes is still played.
    strong = ranking(board, {(5, 0): 40, (9, 10): 15})
    assert picker._avoid_pointless(board, strong, chosen) == row_col_to_index(9, 10)


def test_genmove_passes_on_a_settled_board(picker: NetworkPicker) -> None:
    from lucidtree.gtp.engine import GtpEngine

    engine = GtpEngine(picker)
    for position, color in (column(2, BLACK_COLOR) | column(3, WHITE_COLOR)).items():
        engine.board.place_setup_stone(position, color)
    # The tiny random network never wants a big invasion strongly enough.
    picker.min_meaningful_share = 1e9
    try:
        assert engine.handle("genmove b")[0] == "= pass\n\n"
    finally:
        picker.min_meaningful_share = 0.25


# -- repetition (positional superko) ------------------------------------------


def test_previous_positions_match_a_forward_replay() -> None:
    # Black captures the white stone on A1, so one position has a stone removed.
    moves = [((0, 0), WHITE_COLOR), ((0, 1), BLACK_COLOR), ((5, 5), WHITE_COLOR)]
    moves += [((1, 0), BLACK_COLOR), ((9, 9), WHITE_COLOR)]
    board = new_board()
    expected = {position_key(board)}
    for point, color in moves:
        board.place_move(point, color)
        expected.add(position_key(board))
    board.pass_move()
    assert board.state[0][0].color == 0  # captured
    assert previous_positions(board) == expected


def test_repeats_position() -> None:
    board = new_board()
    board.place_move((3, 3), BLACK_COLOR)
    seen = previous_positions(board)
    after = board.copy()
    after.place_move((15, 15), WHITE_COLOR)
    assert not repeats_position(board, (15, 15), WHITE_COLOR, seen)
    assert repeats_position(board, (15, 15), WHITE_COLOR, {position_key(after)})


def test_picker_skips_a_repeating_move(
    picker: NetworkPicker, monkeypatch: pytest.MonkeyPatch
) -> None:
    board = new_board()
    board.place_move((3, 3), BLACK_COLOR)
    board.place_move((3, 15), WHITE_COLOR)
    board.place_move((15, 9), BLACK_COLOR)
    banned = board.copy()
    banned.place_move((15, 15), WHITE_COLOR)
    picker.avoid_repetition = True
    monkeypatch.setattr(
        "lucidtree.gtp.engine.previous_positions",
        lambda b: {position_key(banned)},
    )
    choice = ranking(board, {(15, 15): 50, (15, 3): 20})
    index = row_col_to_index(15, 15)
    assert picker._avoid_cycles(board, choice, index) == row_col_to_index(15, 3)


def test_picker_passes_when_every_move_repeats(
    picker: NetworkPicker, monkeypatch: pytest.MonkeyPatch
) -> None:
    board = new_board()
    board.place_move((3, 3), BLACK_COLOR)
    picker.avoid_repetition = True
    monkeypatch.setattr(
        "lucidtree.gtp.engine.previous_positions",
        lambda b: _AlwaysContains(),
    )
    choice = ranking(board, {(15, 15): 50})
    assert picker._avoid_cycles(board, choice, row_col_to_index(15, 15)) == PASS_INDEX


class _AlwaysContains(set):
    def __contains__(self, item: object) -> bool:
        return True


def test_single_captures_counts_one_stone_captures_by_pair() -> None:
    board = new_board()
    board.place_move((0, 0), WHITE_COLOR)  # A1
    board.place_move((1, 0), BLACK_COLOR)  # A2
    board.place_move((5, 5), WHITE_COLOR)
    board.place_move((0, 1), BLACK_COLOR)  # B1 captures A1
    assert single_captures(board) == {frozenset({(0, 1), (0, 0)}): 1}


def test_picker_stops_retaking_a_ko_after_the_limit(
    picker: NetworkPicker, monkeypatch: pytest.MonkeyPatch
) -> None:
    board = new_board()
    board.place_move((0, 0), WHITE_COLOR)  # A1
    board.place_move((1, 0), BLACK_COLOR)  # A2
    board.place_move((15, 15), WHITE_COLOR)
    choice = ranking(board, {(0, 1): 50, (3, 3): 20})  # B1 would capture A1
    index = row_col_to_index(0, 1)
    picker.max_ko_captures = 2
    pair = frozenset({(0, 1), (0, 0)})
    monkeypatch.setattr(
        "lucidtree.gtp.engine.single_captures", lambda b: Counter({pair: 1})
    )
    assert picker._avoid_cycles(board, choice, index) == index
    monkeypatch.setattr(
        "lucidtree.gtp.engine.single_captures", lambda b: Counter({pair: 2})
    )
    assert picker._avoid_cycles(board, choice, index) == row_col_to_index(3, 3)
