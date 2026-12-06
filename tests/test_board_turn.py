"""Board turn tracking, capture credit and PASS handling in place_move."""

import pytest
import torch

from lucidtree.constants import BLACK_COLOR, BOARD_SIZE, PASS_MOVE_POSITION, WHITE_COLOR
from lucidtree.go.board import Board
from lucidtree.go.exceptions import (
    GameOverError,
    InvalidColorError,
    InvalidCoordinateError,
)
from lucidtree.go.player import Player
from lucidtree.mcts.search import MCTS
from lucidtree.nn.features import encode_board
from lucidtree.nn.model import PolicyValueNetwork


def _board() -> Board:
    black, white = Player.black(), Player.white()
    black.opponent, white.opponent = white, black
    return Board(BOARD_SIZE, black, white)


class TestTurnFollowsMoveColor:
    def test_alternating_play_unchanged(self) -> None:
        board = _board()
        board.place_move((3, 3), BLACK_COLOR)
        assert board.get_current_player() is board.white_player
        board.place_move((15, 15), WHITE_COLOR)
        assert board.get_current_player() is board.black_player

    def test_same_color_twice_gives_turn_to_opponent(self) -> None:
        board = _board()
        board.place_move((3, 3), BLACK_COLOR)
        board.place_move((15, 15), BLACK_COLOR)
        assert board.get_current_player() is board.white_player

    def test_first_move_by_white(self) -> None:
        board = _board()
        board.place_move((3, 3), WHITE_COLOR)
        assert board.get_current_player() is board.black_player

    def test_captures_credited_to_mover_out_of_turn(self) -> None:
        board = _board()
        board.place_move((0, 0), WHITE_COLOR)  # black to move by alternation
        board.place_move((0, 1), BLACK_COLOR)
        board.place_move((5, 5), WHITE_COLOR)
        # White moves again although it is black's turn by alternation.
        board.place_move((10, 10), WHITE_COLOR)
        board.place_move((1, 0), BLACK_COLOR)  # captures (0, 0)
        assert board.state[0][0].is_empty()
        assert board.black_player.get_capture_count() == 1
        assert board.white_player.get_capture_count() == 0

    def test_undo_restores_turn_and_capture_count(self) -> None:
        board = _board()
        board.place_move((0, 0), WHITE_COLOR)
        board.place_move((0, 1), BLACK_COLOR)
        board.place_move((10, 10), BLACK_COLOR)  # black twice
        board.place_move((1, 0), BLACK_COLOR)  # black again, captures
        assert board.black_player.get_capture_count() == 1
        board.undo()
        assert board.black_player.get_capture_count() == 0
        assert board.get_current_player() is board.black_player
        assert board.state[0][0].get_color() == WHITE_COLOR

    def test_set_current_player(self) -> None:
        board = _board()
        board.set_current_player(WHITE_COLOR)
        assert board.get_current_player() is board.white_player
        assert encode_board(board)[3].sum() == 0
        board.set_current_player(BLACK_COLOR)
        assert encode_board(board)[3].sum() == BOARD_SIZE * BOARD_SIZE

    def test_set_current_player_rejects_empty(self) -> None:
        with pytest.raises(InvalidColorError):
            _board().set_current_player(0)

    def test_copy_keeps_explicit_turn(self) -> None:
        board = _board()
        board.place_move((3, 3), BLACK_COLOR)
        board.set_current_player(BLACK_COLOR)
        assert board.copy().get_current_player().get_color() == BLACK_COLOR


class TestPassPosition:
    def test_place_move_pass_places_no_stone(self) -> None:
        board = _board()
        board.place_move(PASS_MOVE_POSITION, BLACK_COLOR)
        assert board.state[BOARD_SIZE - 1][BOARD_SIZE - 1].is_empty()
        last = board.get_last_move()
        assert last is not None and last.is_passed()
        assert board.get_current_player() is board.white_player

    def test_place_move_pass_by_color_out_of_turn(self) -> None:
        board = _board()
        board.place_move(PASS_MOVE_POSITION, WHITE_COLOR)
        assert board.get_current_player() is board.black_player
        board.undo()
        assert board.get_current_player() is board.white_player
        assert board.get_all_moves() == []

    def test_two_passes_end_the_game(self) -> None:
        board = _board()
        board.place_move(PASS_MOVE_POSITION, BLACK_COLOR)
        board.place_move(PASS_MOVE_POSITION, WHITE_COLOR)
        assert board.is_terminate()
        with pytest.raises(GameOverError):
            board.place_move(PASS_MOVE_POSITION, BLACK_COLOR)

    def test_pass_with_occupied_corner(self) -> None:
        board = _board()
        board.place_move((BOARD_SIZE - 1, BOARD_SIZE - 1), BLACK_COLOR)
        board.place_move(PASS_MOVE_POSITION, WHITE_COLOR)  # used to raise
        assert board.state[BOARD_SIZE - 1][BOARD_SIZE - 1].get_color() == BLACK_COLOR

    def test_get_move_at_pass_position_raises(self) -> None:
        with pytest.raises(InvalidCoordinateError):
            _board().get_move_at_position(PASS_MOVE_POSITION)


class TestMctsTurnGuard:
    def test_mismatched_to_play_rejected(self) -> None:
        board = _board()
        board.place_move((3, 3), BLACK_COLOR)  # white to move
        mcts = MCTS(model=PolicyValueNetwork(), device=torch.device("cpu"))
        with pytest.raises(ValueError, match="to_play"):
            mcts.run(board=board, to_play=board.black_player, num_simulations=2)

    def test_matching_to_play_runs(self) -> None:
        board = _board()
        board.place_move((3, 3), BLACK_COLOR)
        board.set_current_player(BLACK_COLOR)
        mcts = MCTS(model=PolicyValueNetwork(), device=torch.device("cpu"))
        root = mcts.run(board=board, to_play=board.black_player, num_simulations=4)
        assert int(root.N.sum()) == 4
