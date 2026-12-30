from typing import Any
from unittest.mock import patch

import pytest

from lucidtree.constants import BOARD_SIZE
from lucidtree.engine.analysis import _prediction_graphs, analyze_position
from lucidtree.go.board import Board
from lucidtree.go.exceptions import BadRequestError
from lucidtree.go.player import Player
from lucidtree.nn.model import PolicyValueNetwork


def _make_board(size: int = BOARD_SIZE) -> Board:
    b = Board(size, Player.black(), Player.white())
    return b


def _minimax_params(**overrides: Any) -> dict[str, Any]:
    params: dict[str, Any] = {
        "depth": 1,
        "use_alpha_beta": True,
        "max_time_ms": None,
    }
    params.update(overrides)
    return params


def _output(**overrides: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "include_top_moves": 1,
        "include_policy": False,
        "include_winrate": False,
        "include_visits": False,
    }
    out.update(overrides)
    return out


# ---------------------------------------------------------------------------
# Helper: build players with opponent set (required by MCTS / analysis)
# ---------------------------------------------------------------------------


def _to_play_black() -> Player:
    black = Player.black()
    white = Player.white()
    black.opponent = white
    white.opponent = black
    return black


# ---------------------------------------------------------------------------
# Wrong board size
# ---------------------------------------------------------------------------


class TestAnalyzePositionBoardSizeValidation:
    def test_v1_model_on_9x9_raises_bad_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = PolicyValueNetwork()
        monkeypatch.setattr("lucidtree.engine.analysis.load_model", lambda **kw: model)
        board = _make_board(size=9)
        black = _to_play_black()
        with pytest.raises(BadRequestError, match="19x19"):
            analyze_position(
                algo="mcts",
                board=board,
                komi=7.5,
                rules="japanese",
                to_play=black,
                params=_minimax_params(),
                output=_output(),
            )

    def test_minimax_with_non_19x19_raises(self) -> None:
        """analyze_position enforces 19x19 for minimax."""

        board = _make_board(size=9)
        black = _to_play_black()
        with pytest.raises(BadRequestError):
            analyze_position(
                algo="minimax",
                board=board,
                komi=7.5,
                rules="japanese",
                to_play=black,
                params=_minimax_params(),
                output=_output(),
            )


# ---------------------------------------------------------------------------
# Invalid algorithm
# ---------------------------------------------------------------------------


class TestAnalyzePositionInvalidAlgo:
    def test_invalid_algo_raises_bad_request(self) -> None:
        board = _make_board()
        black = _to_play_black()
        with pytest.raises(BadRequestError, match="Invalid algorithm"):
            analyze_position(
                algo="alphabeta",
                board=board,
                komi=7.5,
                rules="japanese",
                to_play=black,
                params=_minimax_params(),
                output=_output(),
            )


# ---------------------------------------------------------------------------
# Negative max_time_ms
# ---------------------------------------------------------------------------


class TestAnalyzePositionMaxTimeMs:
    def test_negative_max_time_ms_raises(self) -> None:
        board = _make_board()
        black = _to_play_black()
        with pytest.raises(BadRequestError, match="max_time_ms"):
            analyze_position(
                algo="minimax",
                board=board,
                komi=7.5,
                rules="japanese",
                to_play=black,
                params=_minimax_params(max_time_ms=-1),
                output=_output(),
            )


# ---------------------------------------------------------------------------
# Invalid include_top_moves
# ---------------------------------------------------------------------------


class TestAnalyzePositionIncludeTopMoves:
    def test_zero_include_top_moves_raises(self) -> None:
        board = _make_board()
        black = _to_play_black()
        with pytest.raises(BadRequestError, match="include_top_moves"):
            analyze_position(
                algo="minimax",
                board=board,
                komi=7.5,
                rules="japanese",
                to_play=black,
                params=_minimax_params(),
                output=_output(include_top_moves=0),
            )

    def test_non_int_include_top_moves_raises(self) -> None:
        board = _make_board()
        black = _to_play_black()
        with pytest.raises(BadRequestError, match="include_top_moves"):
            analyze_position(
                algo="minimax",
                board=board,
                komi=7.5,
                rules="japanese",
                to_play=black,
                params=_minimax_params(),
                output=_output(include_top_moves="five"),
            )


# ---------------------------------------------------------------------------
# Minimax integration (no model file needed)
# ---------------------------------------------------------------------------


class TestAnalyzePositionMinimax:
    @patch(
        "lucidtree.engine.analysis.pick_moves_minimax",
        return_value=[(3, 3)],
    )
    def test_minimax_returns_expected_shape(self, _mock: Any) -> None:
        board = _make_board()
        black = _to_play_black()
        result = analyze_position(
            algo="minimax",
            board=board,
            komi=7.5,
            rules="japanese",
            to_play=black,
            params=_minimax_params(),
            output=_output(),
        )
        assert result["algorithm"] == "minimax"
        assert "top_moves" in result
        assert "stats" in result
        assert result["top_moves"][0]["move"] == "D4"

    @patch(
        "lucidtree.engine.analysis.pick_moves_minimax",
        return_value=[(3, 3), (4, 4)],
    )
    def test_minimax_include_top_moves(self, _mock: Any) -> None:
        board = _make_board()
        black = _to_play_black()
        result = analyze_position(
            algo="minimax",
            board=board,
            komi=7.5,
            rules="japanese",
            to_play=black,
            params=_minimax_params(),
            output=_output(include_top_moves=2),
        )
        assert len(result["top_moves"]) == 2

    @patch(
        "lucidtree.engine.analysis.pick_moves_minimax",
        return_value=[(-1, -1)],  # PASS
    )
    def test_minimax_pass_move_in_result(self, _mock: Any) -> None:
        board = _make_board()
        black = _to_play_black()
        result = analyze_position(
            algo="minimax",
            board=board,
            komi=7.5,
            rules="japanese",
            to_play=black,
            params=_minimax_params(),
            output=_output(),
        )
        assert result["top_moves"][0]["move"] == "PASS"

    @patch(
        "lucidtree.engine.analysis.pick_moves_minimax",
        return_value=[(3, 3)],
    )
    def test_elapsed_ms_in_stats(self, _mock: Any) -> None:
        board = _make_board()
        black = _to_play_black()
        result = analyze_position(
            algo="minimax",
            board=board,
            komi=7.5,
            rules="japanese",
            to_play=black,
            params=_minimax_params(),
            output=_output(),
        )
        assert "elapsed_ms" in result["stats"]
        assert isinstance(result["stats"]["elapsed_ms"], float)


class TestPredictionGraphs:
    def test_records_follow_ups_and_restores_board(self) -> None:
        black, white = Player.black(), Player.white()
        black.opponent, white.opponent = white, black
        board = Board(BOARD_SIZE, black, white)
        board.place_move((9, 9), black.get_color())  # white to move
        snapshot = [[m.get_color() for m in row] for row in board.state]

        seen: list[tuple[int, int]] = []

        def pick_next(player: Player) -> tuple[int, int]:
            # Deterministic, always-empty point that depends on the move number.
            seen.append((player.get_color(), len(board.get_all_moves())))
            return (0, len(board.get_all_moves()))

        graphs, truncated = _prediction_graphs(board, [(3, 3), (15, 15)], 2, pick_next)

        assert not truncated
        assert graphs == [[(0, 2), (0, 3)], [(0, 2), (0, 3)]]
        # Picks alternate sides, starting with the player after the top move.
        assert [color for color, _ in seen] == [
            black.get_color(),
            white.get_color(),
        ] * 2
        assert [[m.get_color() for m in row] for row in board.state] == snapshot
        assert board.get_current_player() is white


class TestMctsVisits:
    @patch("lucidtree.engine.analysis.load_model")
    @patch(
        "lucidtree.engine.analysis.pick_moves_mcts",
        return_value=([(3, 3), (15, 15)], [42, 7]),
    )
    def test_visits_attached_without_policy_or_winrate(
        self, _pick: Any, _load: Any
    ) -> None:
        board = _make_board()
        result = analyze_position(
            algo="mcts",
            board=board,
            komi=7.5,
            rules="japanese",
            to_play=board.get_current_player(),
            params={"num_simulations": 8},
            output=_output(include_top_moves=2, include_visits=True),
        )
        assert [m["visits"] for m in result["top_moves"]] == [42, 7]

    @patch("lucidtree.engine.analysis.load_model")
    @patch(
        "lucidtree.engine.analysis.pick_moves_mcts",
        return_value=([(3, 3)], [42]),
    )
    def test_no_visits_when_not_requested(self, _pick: Any, _load: Any) -> None:
        board = _make_board()
        result = analyze_position(
            algo="mcts",
            board=board,
            komi=7.5,
            rules="japanese",
            to_play=board.get_current_player(),
            params={"num_simulations": 8},
            output=_output(include_visits=False),
        )
        assert "visits" not in result["top_moves"][0]


def _linked_board() -> tuple[Board, Player, Player]:
    black, white = Player.black(), Player.white()
    black.opponent, white.opponent = white, black
    return Board(BOARD_SIZE, black, white), black, white


class TestPredictionGraphsPass:
    def test_pass_top_move_places_no_stone(self) -> None:
        board, black, white = _linked_board()
        corner = board.state[BOARD_SIZE - 1][BOARD_SIZE - 1]

        def pick_next(player: Player) -> tuple[int, int]:
            assert corner.is_empty()
            return (0, len(board.get_all_moves()))

        graphs, _ = _prediction_graphs(board, [(-1, -1)], 3, pick_next)

        assert graphs == [[(0, 1), (0, 2), (0, 3)]]
        assert corner.is_empty()
        assert board.get_all_moves() == []
        assert board.get_current_player() is black

    def test_graph_stops_when_game_ends(self) -> None:
        board, black, _ = _linked_board()
        calls: list[int] = []

        def pick_next(player: Player) -> tuple[int, int]:
            calls.append(player.get_color())
            return (-1, -1)  # always pass

        graphs, truncated = _prediction_graphs(board, [(-1, -1)], 5, pick_next)

        # PASS, then one follow-up PASS ends the game: nothing more to predict.
        assert graphs == [[(-1, -1)]]
        assert not truncated
        assert len(calls) == 1
        assert not board.is_terminate()
        assert board.get_all_moves() == []
        assert board.get_current_player() is black

    def test_deadline_truncates_and_restores_board(self) -> None:
        board, black, _ = _linked_board()

        def pick_next(player: Player) -> tuple[int, int]:
            raise AssertionError("no search should start after the deadline")

        graphs, truncated = _prediction_graphs(
            board, [(3, 3)], 4, pick_next, deadline=0.0
        )

        assert graphs == [[]]
        assert truncated
        assert board.get_all_moves() == []
        assert board.get_current_player() is black


class TestTurnAlignment:
    @patch("lucidtree.engine.analysis.load_model")
    @patch("lucidtree.engine.analysis.pick_moves_mcts")
    def test_board_turn_follows_to_play(self, mock_pick: Any, _load: Any) -> None:
        board, black, _ = _linked_board()
        board.place_move((3, 3), black.get_color())  # strict alternation: White

        def fake_pick(b: Board, to_play: Player, **_: Any) -> Any:
            assert b.get_current_player().get_color() == to_play.get_color()
            return [(15, 15)], [1]

        mock_pick.side_effect = fake_pick
        analyze_position(
            algo="mcts",
            board=board,
            komi=7.5,
            rules="japanese",
            to_play=black,
            params={"num_simulations": 8},
            output=_output(),
        )
        mock_pick.assert_called_once()
        assert board.get_current_player().get_color() == black.get_color()


class TestTimeBudget:
    def test_minimax_default_depth_finishes_within_budget(self) -> None:
        """Depth 3 on an empty 19x19 board takes hours; the budget stops it."""
        import time

        board, black, _ = _linked_board()
        start = time.perf_counter()
        result = analyze_position(
            algo="minimax",
            board=board,
            komi=7.5,
            rules="japanese",
            to_play=black,
            params={},  # default depth 3, no max_time_ms
            output=_output(),
            time_budget_ms=1500,
        )
        elapsed = time.perf_counter() - start
        assert elapsed < 10
        assert len(result["top_moves"]) == 1
        assert result["stats"]["search_depth_reached"] < 3

    @patch("lucidtree.engine.analysis.load_model")
    @patch("lucidtree.engine.analysis.pick_moves_mcts", return_value=([(3, 3)], []))
    def test_budget_caps_search_time_limit(self, mock_pick: Any, _load: Any) -> None:
        board, black, _ = _linked_board()
        analyze_position(
            algo="mcts",
            board=board,
            komi=7.5,
            rules="japanese",
            to_play=black,
            params={"num_simulations": 8, "max_time_ms": 60_000},
            output=_output(),
            time_budget_ms=2000,
        )
        assert mock_pick.call_args.kwargs["max_time_ms"] <= 2000

    @patch("lucidtree.engine.analysis.load_model")
    @patch("lucidtree.engine.analysis.pick_moves_mcts", return_value=([(3, 3)], []))
    def test_no_budget_keeps_old_behaviour(self, mock_pick: Any, _load: Any) -> None:
        board, black, _ = _linked_board()
        analyze_position(
            algo="mcts",
            board=board,
            komi=7.5,
            rules="japanese",
            to_play=black,
            params={"num_simulations": 8},
            output=_output(),
        )
        assert "max_time_ms" not in mock_pick.call_args.kwargs

    def test_non_positive_budget_rejected(self) -> None:
        board, black, _ = _linked_board()
        with pytest.raises(BadRequestError):
            analyze_position(
                algo="minimax",
                board=board,
                komi=7.5,
                rules="japanese",
                to_play=black,
                params={"depth": 1},
                output=_output(),
                time_budget_ms=0,
            )
