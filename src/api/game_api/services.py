# fmt: off

import logging
from typing import Any

import torch
from django.conf import settings

from api.common.utils import build_board_from_request, parse_move, parse_player
from lucidtree.constants import BLACK_COLOR, BOARD_SIZE
from lucidtree.engine.analysis import analyze_position, load_requested_model
from lucidtree.engine.winrate import generate_winrate
from lucidtree.go.exceptions import BadRequestError
from lucidtree.go.player import Player
from lucidtree.katago import KATAGO_MODEL_NAME, katago_status
from lucidtree.katago.analysis import analyze_with_katago, winrate_with_katago
from lucidtree.nn.agent import DEFAULT_MODEL_NAME, available_model_names, load_model

# fmt: on

logger = logging.getLogger(__name__)


def _require_19x19(board_size: int) -> None:
    """
    Reject other board sizes for LucidTree's own algorithms

    The checkpoints are trained on 19x19 only.

    Raises:
        BadRequestError: if the board is not 19x19
    """
    if board_size != BOARD_SIZE:
        raise BadRequestError(
            f"LucidTree's own engines only support {BOARD_SIZE}x{BOARD_SIZE} boards. "
            f"Set params.model to '{KATAGO_MODEL_NAME}' for a "
            f"{board_size}x{board_size} board."
        )


def analyze(validated_data: dict[str, Any], /) -> dict[str, Any]:
    """
    Analyze a position from a request

    Args:
        validated_data (dict[str, Any]): the validated data

    Returns:
        dict[str, Any]: the analyzed position
    """
    algo = validated_data["algo"]
    komi = validated_data["komi"]
    board_size = validated_data.get("board_size", BOARD_SIZE)
    moves = validated_data["moves"]
    rules = validated_data["rules"]
    to_play_text = validated_data["to_play"]
    params = validated_data["params"]
    output = validated_data["output"]

    to_play = parse_player(to_play_text)
    opponent = Player.white() if to_play.get_color() == BLACK_COLOR else Player.black()
    to_play.opponent = opponent
    opponent.opponent = to_play
    if to_play.get_color() == BLACK_COLOR:
        board = build_board_from_request(
            moves=moves,
            black_player=to_play,
            white_player=opponent,
            board_size=board_size,
        )
    else:
        board = build_board_from_request(
            moves=moves,
            black_player=opponent,
            white_player=to_play,
            board_size=board_size,
        )

    if params.get("model") == KATAGO_MODEL_NAME:
        # The board above still validates the moves; KataGo analyzes them.
        if board.is_terminate():
            raise BadRequestError(
                "The game is already over (two consecutive passes), "
                "so there is no move to analyze."
            )
        return analyze_with_katago(
            algo=algo,
            moves=moves,
            to_play=to_play_text,
            komi=komi,
            rules=rules,
            params=params,
            output=output,
            board_size=board_size,
            time_budget_ms=settings.LUCIDTREE_LIMITS["REQUEST_TIME_BUDGET_MS"],
        )

    _require_19x19(board_size)
    return analyze_position(
        algo=algo,
        board=board,
        komi=komi,
        rules=rules,
        to_play=to_play,
        params=params,
        output=output,
        time_budget_ms=settings.LUCIDTREE_LIMITS["REQUEST_TIME_BUDGET_MS"],
    )


def winrate(validated_data: dict[str, Any], /) -> dict[str, Any]:
    """
    Generate the winrate data for a given game

    Args:
        validated_data (dict[str, Any]): the validated data

    Returns:
        dict[str, Any]: the winrate
    """
    moves = validated_data.get("moves", [])
    board_size = validated_data.get("board_size", BOARD_SIZE)
    params = validated_data.get("params", {})

    if params.get("model") == KATAGO_MODEL_NAME:
        return {
            "winrate": winrate_with_katago(
                [(str(c).upper(), str(p).upper()) for c, p in moves],
                params,
                komi=params.get("komi", 6.5),
                rules=params.get("rules", "japanese"),
                board_size=board_size,
                time_budget_ms=settings.LUCIDTREE_LIMITS["REQUEST_TIME_BUDGET_MS"],
            )
        }

    _require_19x19(board_size)
    device = params.get("device", None)
    temperature = params.get("temperature", 0.0)

    if device is None:
        device = (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
    else:
        device = torch.device(device)

    _, model = load_requested_model(params, device)

    return {
        "winrate": generate_winrate(
            [
                (parse_player(color).get_color(), parse_move(point))
                for color, point in moves
            ],
            device=device,
            temperature=temperature,
            model=model,
        )
    }


def list_models() -> dict[str, Any]:
    """
    The checkpoints this server can analyze with, for params.model

    Returns:
        dict[str, Any]: {"models": [...names], "default": "v3",
            "katago": {"available": bool, "network" or "reason": str}}.
            "katago" is the params.model value that selects KataGo; it is
            listed separately because it is an external engine, not a
            checkpoint, and may be missing.
    """
    return {
        "models": [n for n in available_model_names() if n != KATAGO_MODEL_NAME],
        "default": DEFAULT_MODEL_NAME,
        "katago": katago_status(),
    }


def model_available() -> bool:
    """
    Check that the default checkpoint loads

    Uses load_model's cache, so after the first successful call this only
    stats the checkpoint file.

    Returns:
        bool: True if models/v3.pt exists and loads, False otherwise
    """
    try:
        load_model()
    except Exception as e:
        logger.warning("Default model could not be loaded: %s", e)
        return False
    return True
