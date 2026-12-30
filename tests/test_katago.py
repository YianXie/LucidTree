"""
KataGo engine integration (lucidtree.katago)

Most tests use a fake engine with canned KataGo responses. The tests marked
`real_katago` run the real binary and skip unless KATAGO_PATH and KATAGO_MODEL
are set (any network works, e.g. KataGo's small test net
cpp/tests/models/g170-b6c96-s175395328-d26788732.bin.gz).
"""

import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from rest_framework.test import APIClient

from lucidtree.constants import PASS_INDEX
from lucidtree.go.coordinates import gtp_to_row_col
from lucidtree.go.exceptions import BadRequestError
from lucidtree.katago import KataGoUnavailableError, katago_status
from lucidtree.katago.analysis import (
    _base_query,
    analyze_with_katago,
    katago_index_to_lucidtree,
    to_lucidtree_order,
    winrate_with_katago,
)
from lucidtree.katago.engine import (
    KataGoSettings,
    find_default_network,
    resolve_settings,
)


class FakeEngine:
    """Answers queries from a function, recording what was sent."""

    def __init__(self, respond: Any) -> None:
        self.settings = KataGoSettings(
            binary="katago", model=Path("/nets/kata1-test.bin.gz"), config=Path("x")
        )
        self.respond = respond
        self.sent: list[dict[str, Any]] = []

    def query_many(
        self,
        queries: list[dict[str, Any]],
        *,
        timeout_s: float,
        expected: list[int] | None = None,
    ) -> list[list[dict[str, Any]]]:
        self.sent.extend(queries)
        return [[self.respond(q)] for q in queries]

    def query(
        self, query: dict[str, Any], *, timeout_s: float, expected: int = 1
    ) -> list[dict[str, Any]]:
        return self.query_many([query], timeout_s=timeout_s)[0]


def _policy_with(points: dict[int, float]) -> list[float]:
    """A KataGo policy (top-down indices) with the given probabilities."""
    policy = [0.0] * 362
    for index, p in points.items():
        policy[index] = p
    return policy


# KataGo index of Q16: y = 19 - 16 = 3 (top-down), x = 15 (Q, skipping I).
Q16_KATAGO = 3 * 19 + 15
# LucidTree index of Q16: row 15 (bottom-up), col 15.
Q16_LUCIDTREE = 15 * 19 + 15


class TestIndexConversion:
    def test_top_left_maps_to_top_row(self) -> None:
        # KataGo index 0 is A19; LucidTree's A19 is row 18, col 0.
        assert katago_index_to_lucidtree(0) == 18 * 19

    def test_q16(self) -> None:
        assert katago_index_to_lucidtree(Q16_KATAGO) == Q16_LUCIDTREE

    def test_pass(self) -> None:
        assert katago_index_to_lucidtree(361) == PASS_INDEX

    def test_reorder_is_a_permutation(self) -> None:
        values = [float(i) for i in range(362)]
        assert sorted(to_lucidtree_order(values)) == values

    @pytest.mark.parametrize(
        ("katago", "lucidtree"),
        [
            (0, 72),  # A9: KataGo's first point, LucidTree's top row
            (8, 80),  # J9
            (40, 40),  # E5, the centre
            (72, 0),  # A1
            (81, 81),  # pass
        ],
    )
    def test_9x9(self, katago: int, lucidtree: int) -> None:
        assert katago_index_to_lucidtree(katago, board_size=9) == lucidtree

    @pytest.mark.parametrize("length", [81, 82])
    def test_9x9_reorder_swaps_top_and_bottom_rows(self, length: int) -> None:
        out = to_lucidtree_order([float(i) for i in range(length)], board_size=9)
        assert out[:9] == [float(i) for i in range(72, 81)]
        assert out[72:81] == [float(i) for i in range(9)]
        assert out[81:] == [81.0][: length - 81]


class TestBaseQuery:
    def test_empty_board_sets_initial_player(self) -> None:
        query = _base_query([], "W", 6.5, "japanese")
        assert query["initialPlayer"] == "W"
        assert query["moves"] == []

    def test_pass_spelling(self) -> None:
        query = _base_query([("B", "D4"), ("W", "PASS")], "B", 7.5, "chinese")
        assert query["moves"] == [["B", "D4"], ["W", "pass"]]
        assert query["rules"] == "chinese"

    def test_side_that_just_moved_gets_a_pass_before_it(self) -> None:
        query = _base_query([("B", "D4")], "B", 6.5, "japanese")
        assert query["moves"] == [["B", "D4"], ["W", "pass"]]

    def test_board_size(self) -> None:
        query = _base_query([], "B", 7.0, "chinese", board_size=9)
        assert (query["boardXSize"], query["boardYSize"]) == (9, 9)

    @pytest.mark.parametrize("komi", [6.3, 200])
    def test_rejects_komi_katago_cannot_use(self, komi: float) -> None:
        with pytest.raises(BadRequestError, match="komi"):
            _base_query([], "B", komi, "japanese")


class TestAnalyzeMcts:
    @staticmethod
    def respond(query: dict[str, Any]) -> dict[str, Any]:
        return {
            "moveInfos": [
                {
                    "move": "D4",
                    "order": 1,
                    "visits": 30,
                    "winrate": 0.4,
                    "scoreLead": -1.0,
                    "prior": 0.2,
                    "pv": ["D4", "Q4", "pass"],
                },
                {
                    "move": "Q16",
                    "order": 0,
                    "visits": 60,
                    "winrate": 0.55,
                    "scoreLead": 2.5,
                    "prior": 0.5,
                    "pv": ["Q16", "D16", "C3", "R3"],
                },
            ],
            "rootInfo": {"visits": 91, "winrate": 0.52, "scoreLead": 1.25},
            "policy": _policy_with({Q16_KATAGO: 0.5}),
            "ownership": [1.0] + [0.0] * 360,
        }

    def run(self, **output: Any) -> tuple[dict[str, Any], FakeEngine]:
        engine = FakeEngine(self.respond)
        result = analyze_with_katago(
            algo="mcts",
            moves=[("B", "D16")],
            to_play="W",
            komi=6.5,
            rules="japanese",
            params={"max_visits": 64, "max_time_ms": 2000, "wide_root_noise": 0.04},
            output={"include_top_moves": 5, **output},
            engine=engine,  # type: ignore[arg-type]
        )
        return result, engine

    def test_query(self) -> None:
        _, engine = self.run(include_ownership=True, include_policy=True)
        (query,) = engine.sent
        assert query["maxVisits"] == 64
        assert query["includeOwnership"] is True
        assert query["includePolicy"] is True
        assert query["overrideSettings"] == {"maxTime": 2.0, "wideRootNoise": 0.04}

    def test_num_simulations_is_the_fallback_visit_count(self) -> None:
        engine = FakeEngine(self.respond)
        analyze_with_katago(
            algo="mcts",
            moves=[],
            to_play="B",
            komi=6.5,
            rules="japanese",
            params={"num_simulations": 300},
            output={},
            engine=engine,  # type: ignore[arg-type]
        )
        assert engine.sent[0]["maxVisits"] == 300

    def test_top_moves_in_katago_order(self) -> None:
        result, _ = self.run(
            include_winrate=True, include_visits=True, include_policy=True
        )
        assert result["algorithm"] == "mcts"
        first, second = result["top_moves"]
        assert first == {
            "move": "Q16",
            "visits": 60,
            "winrate": {"black": 55.00000000000001, "white": 44.99999999999999},
            "policy": 0.5,
            "score_lead": 2.5,
        }
        assert second["move"] == "D4"

    def test_stats(self) -> None:
        result, _ = self.run(
            include_winrate=True,
            include_policy=True,
            include_ownership=True,
            include_prediction_graphs=True,
            prediction_graph_lengths=2,
        )
        stats = result["stats"]
        assert stats["model"] == "katago"
        assert stats["network"] == "kata1-test"
        assert stats["visits"] == 91
        assert stats["score_lead"] == 1.25
        assert stats["winrate"]["black"] == pytest.approx(52.0)
        assert stats["policy"][Q16_LUCIDTREE] == 0.5
        assert stats["ownership"][18 * 19] == 1.0  # KataGo's A19
        # The graphs follow each move's PV, without the move itself.
        assert stats["prediction_graphs"] == [[(15, 3), (2, 2)], [(3, 15), (-1, -1)]]

    def test_top_move_limit(self) -> None:
        result, _ = self.run(include_top_moves=1)
        assert [m["move"] for m in result["top_moves"]] == ["Q16"]


class TestAnalyzeNn:
    def test_ranks_by_policy_and_evaluates_children(self) -> None:
        def respond(query: dict[str, Any]) -> dict[str, Any]:
            assert query["maxVisits"] == 1
            if len(query["moves"]) == 0:
                return {
                    "rootInfo": {"rawWinrate": 0.5, "winrate": 0.5, "rawLead": 0.0},
                    "policy": _policy_with({Q16_KATAGO: 0.6, 0: 0.1, 361: 0.3}),
                }
            return {"rootInfo": {"rawWinrate": 0.7, "rawLead": 3.0}}

        engine = FakeEngine(respond)
        result = analyze_with_katago(
            algo="nn",
            moves=[],
            to_play="B",
            komi=7.5,
            rules="chinese",
            params={},
            output={"include_top_moves": 2, "include_winrate": True},
            engine=engine,  # type: ignore[arg-type]
        )
        assert [m["move"] for m in result["top_moves"]] == ["Q16", "PASS"]
        assert result["top_moves"][0]["winrate"]["black"] == pytest.approx(70.0)
        assert result["top_moves"][0]["score_lead"] == 3.0
        # One raw query, then one per candidate with that move played.
        assert [q["moves"] for q in engine.sent[1:]] == [
            [["B", "Q16"]],
            [["B", "pass"]],
        ]


class TestNineByNine:
    @staticmethod
    def run(algo: str, respond: Any, **params: Any) -> tuple[dict[str, Any], Any]:
        engine = FakeEngine(respond)
        result = analyze_with_katago(
            algo=algo,
            moves=[("B", "E5")],
            to_play="W",
            komi=7.0,
            rules="chinese",
            params=params,
            output={
                "include_top_moves": 2,
                "include_policy": True,
                "include_ownership": True,
                "include_prediction_graphs": True,
                "prediction_graph_lengths": 1,
            },
            board_size=9,
            engine=engine,  # type: ignore[arg-type]
        )
        return result, engine

    def test_search(self) -> None:
        policy = [0.0] * 82
        policy[8] = 0.5  # J9, top right
        policy[81] = 0.25  # pass

        def respond(query: dict[str, Any]) -> dict[str, Any]:
            moves = [("J9", 0.5), ("pass", 0.25)]
            return {
                "moveInfos": [
                    {"move": m, "order": i, "visits": 1, "prior": p, "pv": [m, "A1"]}
                    for i, (m, p) in enumerate(moves)
                ],
                "rootInfo": {"visits": 3, "scoreLead": 0.0},
                "policy": policy,
                "ownership": [1.0] + [0.0] * 80,
            }

        # A temperature reads the top moves' policy back out of the reordered
        # array, so it checks the 9x9 index of both a point and a pass.
        result, engine = self.run("mcts", respond, temperature=0.5)
        assert engine.sent[0]["boardXSize"] == 9
        assert [m["move"] for m in result["top_moves"]] == ["J9", "PASS"]
        assert [m["policy"] for m in result["top_moves"]] == pytest.approx([0.8, 0.2])
        assert len(result["stats"]["policy"]) == 82
        assert result["stats"]["ownership"].index(1.0) == 72  # A9
        assert result["stats"]["prediction_graphs"] == [[(0, 0)], [(0, 0)]]

    def test_raw_network(self) -> None:
        def respond(query: dict[str, Any]) -> dict[str, Any]:
            assert query["boardXSize"] == 9
            policy = [0.0] * 82
            policy[8] = 0.6  # J9
            policy[81] = 0.3  # pass
            return {
                "rootInfo": {"rawWinrate": 0.5, "winrate": 0.5},
                "policy": policy,
                "ownership": [0.0] * 81,
            }

        result, _ = self.run("nn", respond)
        assert [m["move"] for m in result["top_moves"]] == ["J9", "PASS"]
        assert result["stats"]["policy"][80] == 0.6
        assert result["stats"]["policy"][81] == 0.3
        assert result["stats"]["prediction_graphs"] == [[(8, 8)], [(8, 8)]]

    def test_winrate(self) -> None:
        engine = FakeEngine(lambda q: {"turnNumber": 1, "rootInfo": {"winrate": 0.4}})
        winrate_with_katago(
            [("B", "J9")],
            {},
            board_size=9,
            engine=engine,  # type: ignore[arg-type]
        )
        assert engine.sent[0]["boardXSize"] == 9


class TestUnsupported:
    def test_minimax(self) -> None:
        with pytest.raises(BadRequestError, match="not available with KataGo"):
            analyze_with_katago(
                algo="minimax",
                moves=[],
                to_play="B",
                komi=6.5,
                rules="japanese",
                params={},
                output={},
                engine=FakeEngine(lambda q: {}),  # type: ignore[arg-type]
            )


class TestWinrate:
    def test_one_value_per_move(self) -> None:
        def respond(query: dict[str, Any]) -> list[dict[str, Any]]:
            assert query["analyzeTurns"] == [1, 2]
            assert query["moves"] == [["B", "D4"], ["W", "pass"]]
            # Out of order, as KataGo may answer.
            return [
                {"turnNumber": 2, "rootInfo": {"winrate": 0.6, "scoreLead": 2.0}},
                {"turnNumber": 1, "rootInfo": {"winrate": 0.3, "scoreLead": -1.0}},
            ]

        class TurnsEngine(FakeEngine):
            def query(  # type: ignore[override]
                self, query: dict[str, Any], *, timeout_s: float, expected: int = 1
            ) -> list[dict[str, Any]]:
                assert expected == 2
                return self.respond(query)

        result = winrate_with_katago(
            [("B", "D4"), ("W", "PASS")],
            {},
            engine=TurnsEngine(respond),  # type: ignore[arg-type]
        )
        assert [round(r["black"]) for r in result] == [30, 60]
        assert [r["score_lead"] for r in result] == [-1.0, 2.0]


class TestSettings:
    def test_missing_binary(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("KATAGO_PATH", "/nonexistent/katago")
        with pytest.raises(KataGoUnavailableError, match="KATAGO_PATH"):
            resolve_settings()
        status = katago_status()
        assert status["available"] is False
        assert "KATAGO_PATH" in status["reason"]

    def test_missing_model(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        binary = tmp_path / "katago"
        binary.write_text("#!/bin/sh\n")
        binary.chmod(0o755)
        monkeypatch.setenv("KATAGO_PATH", str(binary))
        monkeypatch.setenv("KATAGO_MODEL", str(tmp_path / "none.bin.gz"))
        with pytest.raises(KataGoUnavailableError, match="KATAGO_MODEL"):
            resolve_settings()

    def test_available(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        binary = tmp_path / "katago"
        binary.write_text("#!/bin/sh\n")
        binary.chmod(0o755)
        model = tmp_path / "kata1-b18.bin.gz"
        model.write_bytes(b"")
        monkeypatch.setenv("KATAGO_PATH", str(binary))
        monkeypatch.setenv("KATAGO_MODEL", str(model))
        assert katago_status() == {"available": True, "network": "kata1-b18"}

    def test_default_network_prefers_kata1_in_first_directory(
        self, tmp_path: Path
    ) -> None:
        first, second = tmp_path / "a", tmp_path / "b"
        first.mkdir()
        second.mkdir()
        (first / "g170-b40.bin.gz").write_bytes(b"x" * 100)
        (first / "kata1-b18.bin.gz").write_bytes(b"x")
        (first / "notes.txt").write_bytes(b"")
        (second / "kata1-b28.bin.gz").write_bytes(b"x")
        found = find_default_network([first, second])
        assert found == first / "kata1-b18.bin.gz"
        assert find_default_network([tmp_path / "missing"]) is None


@pytest.mark.django_db
class TestApi:
    def test_analyze_without_katago_is_a_400(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("KATAGO_PATH", "/nonexistent/katago")
        response = APIClient().post(
            "/api/analyze/",
            {
                "to_play": "B",
                "moves": [],
                "algo": "mcts",
                "params": {"model": "katago"},
                "output": {},
            },
            format="json",
        )
        assert response.status_code == 400
        assert "KataGo is not available" in response.data["detail"]

    @patch("api.game_api.services.analyze_with_katago")
    def test_analyze_routes_to_katago(self, mock_analyze: Any) -> None:
        mock_analyze.return_value = {
            "top_moves": [{"move": "Q16"}],
            "algorithm": "mcts",
            "stats": {"model": "katago"},
        }
        response = APIClient().post(
            "/api/analyze/",
            {
                "to_play": "W",
                "moves": [["B", "D4"]],
                "algo": "mcts",
                "komi": 7.5,
                "rules": "chinese",
                "params": {"model": "katago", "max_visits": 200},
                "output": {"include_ownership": True},
            },
            format="json",
        )
        assert response.status_code == 200
        kwargs = mock_analyze.call_args.kwargs
        assert kwargs["moves"] == [("B", "D4")]
        assert kwargs["to_play"] == "W"
        assert kwargs["komi"] == 7.5
        assert kwargs["rules"] == "chinese"

    @pytest.mark.parametrize(
        ("params", "output"),
        [
            ({"model": "katago", "max_visits": 0}, {}),
            ({"model": "katago", "wide_root_noise": -1}, {}),
            ({"model": "katago"}, {"include_ownership": "yes"}),
        ],
    )
    def test_validation(self, params: dict[str, Any], output: dict[str, Any]) -> None:
        response = APIClient().post(
            "/api/analyze/",
            {
                "to_play": "B",
                "moves": [],
                "algo": "mcts",
                "params": params,
                "output": output,
            },
            format="json",
        )
        assert response.status_code == 400


real_katago = pytest.mark.skipif(
    not (os.environ.get("KATAGO_PATH") and os.environ.get("KATAGO_MODEL")),
    reason="set KATAGO_PATH and KATAGO_MODEL to run against a real KataGo",
)


@real_katago
class TestRealKataGo:
    def test_search(self) -> None:
        result = analyze_with_katago(
            algo="mcts",
            moves=[("B", "Q16"), ("W", "D4")],
            to_play="B",
            komi=6.5,
            rules="japanese",
            params={"max_visits": 32},
            output={
                "include_top_moves": 3,
                "include_winrate": True,
                "include_policy": True,
                "include_ownership": True,
                "include_prediction_graphs": True,
                "prediction_graph_lengths": 3,
            },
        )
        stats = result["stats"]
        assert len(result["top_moves"]) == 3
        assert len(stats["policy"]) == 362
        assert len(stats["ownership"]) == 361
        # Black's own stone is Black's, White's is White's.
        assert stats["ownership"][Q16_LUCIDTREE] > 0.5
        assert stats["ownership"][3 * 19 + 3] < -0.5
        assert all(len(g) == 3 for g in stats["prediction_graphs"])

    def test_illegal_move(self) -> None:
        with pytest.raises(BadRequestError, match="Illegal move"):
            analyze_with_katago(
                algo="nn",
                moves=[("B", "Q16"), ("W", "Q16")],
                to_play="B",
                komi=6.5,
                rules="japanese",
                params={},
                output={},
            )

    def test_winrate(self) -> None:
        result = winrate_with_katago([("B", "Q16"), ("W", "D4"), ("B", "PASS")], {})
        assert len(result) == 3
        assert all(0 <= r["black"] <= 100 for r in result)

    @pytest.mark.parametrize("algo", ["mcts", "nn"])
    def test_9x9(self, algo: str) -> None:
        result = analyze_with_katago(
            algo=algo,
            moves=[("B", "J9"), ("W", "A1")],
            to_play="B",
            komi=7.0,
            rules="chinese",
            params={"max_visits": 32},
            output={
                "include_top_moves": 5,
                "include_policy": True,
                "include_ownership": True,
            },
            board_size=9,
        )
        stats = result["stats"]
        assert len(stats["policy"]) == 82
        assert len(stats["ownership"]) == 81
        # Occupied points are illegal (-1): J9 is the last point, A1 the first.
        assert [i for i, p in enumerate(stats["policy"]) if p < 0] == [0, 80]
        for move in result["top_moves"]:
            row, col = gtp_to_row_col(move["move"])
            assert row < 9 and col < 9

    def test_9x9_winrate_rejects_a_point_off_the_board(self) -> None:
        with pytest.raises(BadRequestError):
            winrate_with_katago([("B", "Q16")], {}, board_size=9)
