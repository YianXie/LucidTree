# fmt: off

from typing import Any
from unittest.mock import patch

import pytest
import torch
from django.test import override_settings
from rest_framework.response import Response
from rest_framework.test import APIClient

from api.common.utils import parse_move, parse_player
from api.game_api.serializers import (
    AnalyzeRequestSerializer,
    WinrateRequestSerializer,
)
from api.game_api.services import analyze
from lucidtree.constants import BLACK_COLOR, PASS_MOVE_POSITION, WHITE_COLOR
from lucidtree.go.exceptions import BadRequestError
from lucidtree.nn.model import PolicyValueNetwork, ResNetPolicyValueNetwork

# fmt: on


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _valid_params() -> dict[str, Any]:
    return {
        "num_simulations": 250,
        "c_puct": 1.7,
        "select_by": "value",
        "policy_weight": 1.2,
        "value_weight": 0.8,
        "dirichlet_alpha": 0.0,
        "dirichlet_epsilon": 0.0,
        "max_time_ms": 1000,
        "temperature": 0.0,
        "seed": 123,
    }


def _valid_output() -> dict[str, Any]:
    return {
        "include_top_moves": 5,
        "include_policy": False,
        "include_winrate": False,
        "include_visits": False,
    }


def _valid_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "rules": "japanese",
        "komi": 6.5,
        "to_play": "B",
        "moves": [],
        "algo": "mcts",
        "params": _valid_params(),
        "output": _valid_output(),
    }
    payload.update(overrides)
    return payload


# ---------------------------------------------------------------------------
# AnalyzeRequestSerializer tests
# ---------------------------------------------------------------------------


class TestAnalyzeRequestSerializer:
    def test_valid_payload_passes(self) -> None:
        s = AnalyzeRequestSerializer(data=_valid_payload())
        assert s.is_valid(), s.errors

    def test_invalid_algo_rejected(self) -> None:
        s = AnalyzeRequestSerializer(data=_valid_payload(algo="alphabeta"))
        assert not s.is_valid()
        assert "algo" in s.errors

    def test_invalid_to_play_rejected(self) -> None:
        s = AnalyzeRequestSerializer(data=_valid_payload(to_play="X"))
        assert not s.is_valid()
        assert "to_play" in s.errors

    def test_valid_moves_normalised(self) -> None:
        payload = _valid_payload(moves=[["b", "d4"], ["W", "E5"]])
        s = AnalyzeRequestSerializer(data=payload)
        assert s.is_valid(), s.errors
        colors = [color for color, _ in s.validated_data["moves"]]
        assert colors == ["B", "W"]

    def test_move_invalid_color_rejected(self) -> None:
        s = AnalyzeRequestSerializer(data=_valid_payload(moves=[["X", "D4"]]))
        assert not s.is_valid()

    def test_move_empty_point_rejected(self) -> None:
        s = AnalyzeRequestSerializer(data=_valid_payload(moves=[["B", ""]]))
        assert not s.is_valid()


# ---------------------------------------------------------------------------
# Service-layer unit tests
# ---------------------------------------------------------------------------


class TestParsePlayer:
    def test_parse_black(self) -> None:
        assert parse_player("B").get_color() == BLACK_COLOR

    def test_parse_white(self) -> None:
        assert parse_player("W").get_color() == WHITE_COLOR

    def test_parse_invalid_raises(self) -> None:
        with pytest.raises(BadRequestError):
            parse_player("X")


class TestParseMove:
    def test_parse_pass(self) -> None:
        assert parse_move("PASS") == PASS_MOVE_POSITION

    def test_parse_a1(self) -> None:
        assert parse_move("A1") == (0, 0)

    def test_parse_j1_skips_i(self) -> None:
        # GTP skips 'I', so J → column 8
        assert parse_move("J1") == (0, 8)

    def test_out_of_bounds_row_raises(self) -> None:
        with pytest.raises(BadRequestError):
            parse_move("A20")  # row 19 is out of bounds

    def test_letter_i_rejected(self) -> None:
        with pytest.raises(BadRequestError):
            parse_move("I1")

    def test_corner_of_a_9x9_board(self) -> None:
        assert parse_move("J9", board_size=9) == (8, 8)

    @pytest.mark.parametrize("point", ["K1", "A10", "Q16"])
    def test_point_off_a_9x9_board_raises(self, point: str) -> None:
        with pytest.raises(BadRequestError, match="out of bounds for a 9x9 board"):
            parse_move(point, board_size=9)


# ---------------------------------------------------------------------------
# Analyze service integration tests (algorithm mocked)
# ---------------------------------------------------------------------------


class TestAnalyzeService:
    @patch("lucidtree.engine.analysis.load_model")
    @patch(
        "lucidtree.engine.analysis.pick_moves_mcts",
        return_value=([(3, 3)], []),
    )
    def test_mcts_returns_gtp_move(self, _mock: Any, _load: Any) -> None:
        result = analyze(_valid_payload())
        assert "top_moves" in result
        assert result["algorithm"] == "mcts"
        assert isinstance(result["top_moves"], list)
        assert result["top_moves"] and isinstance(result["top_moves"][0], dict)
        assert result["top_moves"][0]["move"] == "D4"

    @patch("lucidtree.engine.analysis.load_model")
    @patch(
        "lucidtree.engine.analysis.pick_moves_mcts",
        return_value=([(3, 3)], []),
    )
    def test_analysis_config_affects_mcts_call(
        self, mock_pick: Any, _load: Any
    ) -> None:
        analyze(_valid_payload())

        mock_pick.assert_called_once()
        assert mock_pick.call_args.kwargs["num_simulations"] == 250
        assert mock_pick.call_args.kwargs["c_puct"] == 1.7
        assert mock_pick.call_args.kwargs["select_by"] == "value"
        assert "stats_out" in mock_pick.call_args.kwargs

    def test_invalid_move_raises_bad_request(self) -> None:
        with pytest.raises(BadRequestError):
            analyze(_valid_payload(moves=[["B", "Z99"]]))


# ---------------------------------------------------------------------------
# Board size
# ---------------------------------------------------------------------------


class TestBoardSizeField:
    @pytest.mark.parametrize(
        "serializer_class", [AnalyzeRequestSerializer, WinrateRequestSerializer]
    )
    @pytest.mark.parametrize(("sent", "expected"), [({}, 19), ({"board_size": 9}, 9)])
    def test_defaults_to_19(
        self, serializer_class: Any, sent: dict[str, Any], expected: int
    ) -> None:
        s = serializer_class(data=_valid_payload(**sent))
        assert s.is_valid(), s.errors
        assert s.validated_data["board_size"] == expected

    @pytest.mark.parametrize(
        "serializer_class", [AnalyzeRequestSerializer, WinrateRequestSerializer]
    )
    @pytest.mark.parametrize("size", [0, 8, 10, 25, "big", None])
    def test_unsupported_size_rejected(self, serializer_class: Any, size: Any) -> None:
        s = serializer_class(data=_valid_payload(board_size=size))
        assert not s.is_valid()
        assert "board_size" in s.errors


@pytest.mark.django_db
class TestNineByNine:
    KATAGO = {"model": "katago"}
    # Black takes White's corner stone on J9: it only has H9 and J8 as
    # liberties on a 9x9 board, but K9 and J10 too on a 19x19 one.
    CORNER_CAPTURE = [
        ["B", "H9"],
        ["W", "J9"],
        ["B", "J8"],
        ["W", "C3"],
        ["B", "J9"],
    ]

    @staticmethod
    def _post(path: str, **overrides: Any) -> Any:
        return APIClient().post(
            f"/api/{path}/", _valid_payload(board_size=9, **overrides), format="json"
        )

    @patch(
        "api.game_api.services.analyze_with_katago",
        return_value={"top_moves": [], "algorithm": "mcts", "stats": {}},
    )
    def test_captures_at_the_9x9_edge(self, mock_analyze: Any) -> None:
        response = self._post(
            "analyze", moves=self.CORNER_CAPTURE, to_play="W", params=self.KATAGO
        )
        assert response.status_code == 200, response.data
        assert mock_analyze.call_args.kwargs["board_size"] == 9

    @patch("api.game_api.services.analyze_with_katago")
    def test_point_off_the_board_is_a_400(self, mock_analyze: Any) -> None:
        response = self._post("analyze", moves=[["B", "Q16"]], params=self.KATAGO)
        assert response.status_code == 400
        assert "9x9" in response.data["detail"]
        mock_analyze.assert_not_called()

    @patch("api.game_api.services.winrate_with_katago", return_value=[])
    def test_winrate_passes_the_size_to_katago(self, mock_winrate: Any) -> None:
        response = self._post("winrate", moves=[["B", "J9"]], params=self.KATAGO)
        assert response.status_code == 200
        assert mock_winrate.call_args.kwargs["board_size"] == 9

    @pytest.mark.parametrize(("path", "status"), [("analyze", 200), ("winrate", 400)])
    @patch("lucidtree.engine.analysis.load_model")
    def test_19x19_model_gives_moves_but_no_winrate(
        self, mock_load: Any, path: str, status: int
    ) -> None:
        mock_load.return_value = ResNetPolicyValueNetwork(blocks=1, channels=8)
        params = {"num_simulations": 2} if path == "analyze" else {}
        response = self._post(path, algo="mcts", moves=[], params=params)
        assert response.status_code == status, response.data
        if status == 400:
            assert "trained on 19x19" in response.data["detail"]

    @patch("lucidtree.engine.analysis.load_model")
    def test_9x9_model_gives_winrates(self, mock_load: Any) -> None:
        model = ResNetPolicyValueNetwork(blocks=1, channels=8)
        model.trained_board_size = 9
        mock_load.return_value = model
        response = self._post("winrate", moves=[["B", "J9"]], params={})
        assert response.status_code == 200, response.data
        assert len(response.data["winrate"]) == 1

    @pytest.mark.parametrize("path", ["analyze", "winrate"])
    @patch("lucidtree.engine.analysis.load_model")
    def test_v1_model_is_a_400_that_points_to_katago(
        self, mock_load: Any, path: str
    ) -> None:
        mock_load.return_value = PolicyValueNetwork()
        response = self._post(path, algo="nn", moves=[["B", "E5"]], params={})
        assert response.status_code == 400
        assert "19x19" in response.data["detail"]
        assert "katago" in response.data["detail"]


# ---------------------------------------------------------------------------
# View-level tests
# ---------------------------------------------------------------------------


@pytest.fixture()
def api_client() -> APIClient:
    return APIClient()


class TestHealthView:
    @patch("api.game_api.services.load_model")
    def test_health_returns_200(self, _load: Any, api_client: APIClient) -> None:
        response = api_client.get("/api/health/")
        assert response.status_code == 200
        assert response.data["status"] == "ok"
        assert response.data["model"] == "ok"

    @patch(
        "api.game_api.services.load_model",
        side_effect=FileNotFoundError("Model file not found: 'v3.pt'"),
    )
    def test_health_reports_missing_model(
        self, _load: Any, api_client: APIClient
    ) -> None:
        response = api_client.get("/api/health/")
        assert response.status_code == 503
        assert response.data["status"] == "degraded"
        assert response.data["model"] == "unavailable"

    @patch("api.game_api.services.load_model", side_effect=RuntimeError("bad zip"))
    def test_health_reports_unloadable_model(
        self, _load: Any, api_client: APIClient
    ) -> None:
        assert api_client.get("/api/health/").status_code == 503


class TestAnalyzeView:
    def _post(self, api_client: APIClient, payload: dict[str, Any]) -> Response:
        return api_client.post("/api/analyze/", payload, format="json")

    def test_missing_algo_returns_400(self, api_client: APIClient) -> None:
        payload = {k: v for k, v in _valid_payload().items() if k != "algo"}
        response = self._post(api_client, payload)
        assert response.status_code == 400

    @patch(
        "api.game_api.services.analyze",
        return_value={
            "top_moves": ["D4"],
            "algorithm": "minimax",
            "stats": {"depth": 1, "elapsed_ms": 5.0},
        },
    )
    @pytest.mark.django_db
    def test_valid_request_returns_200(self, _mock: Any, api_client: APIClient) -> None:
        response = self._post(api_client, _valid_payload())
        assert response.status_code == 200
        assert response.data is not None
        assert "top_moves" in response.data

    @patch("api.game_api.services.analyze", side_effect=RuntimeError("internal secret"))
    @pytest.mark.django_db
    def test_unexpected_exception_returns_generic_500(
        self, _mock: Any, api_client: APIClient
    ) -> None:
        response = self._post(api_client, _valid_payload())
        assert response.status_code == 500
        assert "internal secret" not in str(response.data)
        assert response.data is not None
        assert "detail" in response.data


# ---------------------------------------------------------------------------
# Request limits and rate limiting
# ---------------------------------------------------------------------------


class TestRequestLimits:
    @pytest.mark.parametrize(
        "params",
        [
            {"num_simulations": 20_001},
            {"num_simulations": 0},
            {"num_simulations": "1000"},
            {"num_simulations": True},
            {"depth": 4},
            {"depth": 1.5},
            {"max_time_ms": -1},
            {"max_time_ms": "fast"},
        ],
    )
    def test_out_of_range_params_rejected(self, params: dict[str, Any]) -> None:
        s = AnalyzeRequestSerializer(data=_valid_payload(params=params))
        assert not s.is_valid()
        assert "params" in s.errors

    @pytest.mark.parametrize(
        "output",
        [
            {"include_top_moves": 21},
            {"include_top_moves": "5"},
            {"prediction_graph_lengths": 11},
            {"prediction_graph_lengths": "3"},
        ],
    )
    def test_out_of_range_output_rejected(self, output: dict[str, Any]) -> None:
        s = AnalyzeRequestSerializer(data=_valid_payload(output=output))
        assert not s.is_valid()
        assert "output" in s.errors

    def test_limits_at_maximum_accepted(self) -> None:
        payload = _valid_payload(
            params={"num_simulations": 20_000, "depth": 3, "max_time_ms": 0},
            output={"include_top_moves": 20, "prediction_graph_lengths": 10},
        )
        s = AnalyzeRequestSerializer(data=payload)
        assert s.is_valid(), s.errors

    @override_settings(
        LUCIDTREE_LIMITS={
            "MAX_NUM_SIMULATIONS": 10,
            "MAX_MINIMAX_DEPTH": 1,
            "MAX_TOP_MOVES": 2,
            "MAX_MOVES": 1,
            "REQUEST_TIME_BUDGET_MS": 1000,
        }
    )
    def test_limits_come_from_settings(self) -> None:
        assert not AnalyzeRequestSerializer(
            data=_valid_payload(params={"num_simulations": 11})
        ).is_valid()
        assert not AnalyzeRequestSerializer(
            data=_valid_payload(moves=[["B", "D4"], ["W", "Q16"]])
        ).is_valid()
        assert not WinrateRequestSerializer(
            data={"moves": [["B", "D4"], ["W", "Q16"]]}
        ).is_valid()

    @override_settings(
        LUCIDTREE_LIMITS={
            "MAX_NUM_SIMULATIONS": 5000,
            "MAX_MINIMAX_DEPTH": 3,
            "MAX_TOP_MOVES": 20,
            "MAX_MOVES": 1000,
            "REQUEST_TIME_BUDGET_MS": 1234,
        }
    )
    @patch("api.game_api.services.analyze_position", return_value={})
    def test_service_passes_time_budget(self, mock_analyze: Any) -> None:
        analyze(_valid_payload())
        assert mock_analyze.call_args.kwargs["time_budget_ms"] == 1234

    @patch("lucidtree.engine.analysis.load_model")
    @patch(
        "lucidtree.engine.analysis.pick_moves_mcts",
        return_value=([(3, 3)], []),
    )
    def test_service_aligns_turn_with_to_play(self, mock_pick: Any, _load: Any) -> None:
        # One black move, then black to play again.
        analyze(_valid_payload(moves=[["B", "D4"]], to_play="B"))
        board, to_play = mock_pick.call_args.args[:2]
        assert board.get_current_player().get_color() == BLACK_COLOR
        assert to_play.get_color() == BLACK_COLOR


# ---------------------------------------------------------------------------
# Input validation (400 instead of 500) and model-name checks
# ---------------------------------------------------------------------------


class TestParamValidation:
    @pytest.mark.parametrize(
        "params",
        [
            {"c_puct": "high"},
            {"c_puct": 0},
            {"dirichlet_alpha": -0.1},
            {"dirichlet_epsilon": 1.5},
            {"value_weight": "1"},
            {"policy_weight": None, "temperature": -1},
            {"move_temperature": -0.5},
            {"move_temperature": "hot"},
            {"select_by": "random"},
            {"use_alpha_beta": "yes"},
            {"model": "../../etc/passwd"},
            {"model": "/var/data/evil"},
            {"model": ".hidden"},
            {"model": 5},
        ],
    )
    def test_bad_analyze_params_rejected(self, params: dict[str, Any]) -> None:
        s = AnalyzeRequestSerializer(data=_valid_payload(params=params))
        assert not s.is_valid()
        assert "params" in s.errors

    def test_good_analyze_params_accepted(self) -> None:
        params = {
            **_valid_params(),
            "select_by": "visit_count",
            "use_alpha_beta": False,
            "model": "v1",
        }
        s = AnalyzeRequestSerializer(data=_valid_payload(params=params))
        assert s.is_valid(), s.errors

    @pytest.mark.parametrize(
        "params",
        [
            {"device": "foo"},
            {"temperature": "abc"},
            {"temperature": -1},
            {"model": "../v1"},
            {"model": 2},
        ],
    )
    def test_bad_winrate_params_rejected(self, params: dict[str, Any]) -> None:
        s = WinrateRequestSerializer(data={"moves": [], "params": params})
        assert not s.is_valid()

    @patch("api.game_api.serializers.torch.cuda.is_available", return_value=False)
    def test_cuda_rejected_when_unavailable(self, _cuda: Any) -> None:
        s = WinrateRequestSerializer(data={"moves": [], "params": {"device": "cuda"}})
        assert not s.is_valid()

    @patch(
        "lucidtree.engine.analysis.load_model",
        side_effect=FileNotFoundError("Model file not found: 'latest.pt'."),
    )
    def test_unknown_model_returns_400(self, _load: Any, api_client: APIClient) -> None:
        response = api_client.post(
            "/api/analyze/",
            _valid_payload(algo="nn", params={"model": "latest"}),
            format="json",
        )
        assert response.status_code == 400
        assert "'latest' is not available" in response.data["detail"]

    def test_out_of_range_seed_returns_400(self, api_client: APIClient) -> None:
        response = api_client.post(
            "/api/analyze/",
            _valid_payload(algo="minimax", params={"depth": 1, "seed": -1}),
            format="json",
        )
        assert response.status_code == 400
        assert "seed" in response.data["detail"]

    def test_winrate_bad_device_returns_400(self, api_client: APIClient) -> None:
        response = api_client.post(
            "/api/winrate/",
            {"moves": [["B", "D4"]], "params": {"device": "foo"}},
            format="json",
        )
        assert response.status_code == 400

    @patch(
        "lucidtree.engine.analysis.load_model",
        side_effect=FileNotFoundError("Model file not found: 'v9.pt'."),
    )
    def test_winrate_unknown_model_returns_400(
        self, _load: Any, api_client: APIClient
    ) -> None:
        response = api_client.post(
            "/api/winrate/",
            {"moves": [["B", "D4"]], "params": {"model": "v9"}},
            format="json",
        )
        assert response.status_code == 400
        assert "'v9' is not available" in response.data["detail"]


# ---------------------------------------------------------------------------
# Model selection: /api/models/ and params.model on /winrate/
# ---------------------------------------------------------------------------


class TestModelSelection:
    def test_models_lists_checkpoints(
        self, tmp_path: Any, api_client: APIClient
    ) -> None:
        models_dir = tmp_path / "models"
        models_dir.mkdir()
        for name in ("v2.pt", "v1.pt", ".hidden.pt", "notes.txt"):
            (models_dir / name).write_bytes(b"")
        with (
            patch("lucidtree.nn.agent.root", tmp_path),
            patch(
                "api.game_api.services.katago_status",
                return_value={"available": True, "network": "kata1-b18"},
            ),
        ):
            response = api_client.get("/api/models/")
        assert response.status_code == 200
        assert response.data == {
            "models": ["v1", "v2"],
            "default": "v3",
            "defaults": {},
            "board_sizes": {},
            "katago": {"available": True, "network": "kata1-b18"},
        }

    def test_models_reports_board_sizes(
        self, tmp_path: Any, api_client: APIClient
    ) -> None:
        models_dir = tmp_path / "models"
        models_dir.mkdir()
        torch.save({}, models_dir / "v3.pt")
        torch.save({"board_size": 9}, models_dir / "v3-9x9.pt")
        with patch("lucidtree.nn.agent.root", tmp_path):
            response = api_client.get("/api/models/")
        assert response.data["defaults"] == {"19": "v3", "9": "v3-9x9"}
        assert response.data["board_sizes"] == {"v3": 19, "v3-9x9": 9}

    @patch("api.game_api.services.generate_winrate", return_value=[])
    @patch("lucidtree.engine.analysis.load_model")
    def test_9x9_uses_its_own_default(
        self, mock_load: Any, _mock_winrate: Any, api_client: APIClient
    ) -> None:
        mock_load.return_value.trained_board_size = 9
        response = api_client.post(
            "/api/winrate/", {"moves": [], "board_size": 9}, format="json"
        )
        assert response.status_code == 200
        assert mock_load.call_args.kwargs["model"] == "v3-9x9"

    @patch("lucidtree.engine.analysis.load_model", side_effect=FileNotFoundError)
    def test_9x9_without_its_model_is_a_bad_request(
        self, _mock_load: Any, api_client: APIClient
    ) -> None:
        response = api_client.post(
            "/api/winrate/", {"moves": [], "board_size": 9}, format="json"
        )
        assert response.status_code == 400
        assert "v3-9x9" in response.data["detail"]

    def test_models_empty_without_directory(
        self, tmp_path: Any, api_client: APIClient
    ) -> None:
        with (
            patch("lucidtree.nn.agent.root", tmp_path),
            patch(
                "api.game_api.services.katago_status",
                return_value={"available": False, "reason": "no katago"},
            ),
        ):
            response = api_client.get("/api/models/")
        assert response.data == {
            "models": [],
            "default": "v3",
            "defaults": {},
            "board_sizes": {},
            "katago": {"available": False, "reason": "no katago"},
        }

    @pytest.mark.parametrize(
        ("params", "expected"), [({"model": "v2"}, "v2"), ({}, "v3")]
    )
    @patch("api.game_api.services.generate_winrate", return_value=[])
    @patch("lucidtree.engine.analysis.load_model")
    def test_winrate_uses_requested_model(
        self,
        mock_load: Any,
        _winrate: Any,
        params: dict[str, Any],
        expected: str,
        api_client: APIClient,
    ) -> None:
        mock_load.return_value.trained_board_size = 19
        response = api_client.post(
            "/api/winrate/",
            {"moves": [["B", "D4"]], "params": params},
            format="json",
        )
        assert response.status_code == 200
        assert mock_load.call_args.kwargs["model"] == expected


class TestModelNameResolution:
    @pytest.mark.parametrize(
        "name", ["../x", "/var/data/evil", "..", ".hidden", "a/b", "a\\b", ""]
    )
    def test_load_model_rejects_paths(self, name: str) -> None:
        from lucidtree.nn.agent import load_model

        with pytest.raises(ValueError, match="Invalid model name"):
            load_model(model=name)

    def test_plain_name_resolves_inside_models(self) -> None:
        from lucidtree.nn.agent import model_path_for_name, root

        assert model_path_for_name("v1") == (root / "models" / "v1.pt").resolve()


class TestAdminRemoved:
    def test_admin_not_routed(self, api_client: APIClient) -> None:
        assert api_client.get("/admin/").status_code == 404
