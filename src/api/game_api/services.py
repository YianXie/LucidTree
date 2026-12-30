# fmt: off

import logging
from typing import Any

import torch
from django.conf import settings

from api.common.utils import build_board_from_request, parse_move, parse_player
from lucidtree.constants import BLACK_COLOR, BOARD_SIZE
from lucidtree.engine.analysis import (
    analyze_position,
    load_requested_model,
    require_board_size,
)
from lucidtree.engine.winrate import generate_winrate
from lucidtree.go.exceptions import BadRequestError
from lucidtree.go.player import Player
from lucidtree.katago import KATAGO_MODEL_NAME, katago_status
from lucidtree.katago.analysis import analyze_with_katago, winrate_with_katago
from lucidtree.nn.agent import (
    DEFAULT_MODEL_NAME,
    DEFAULT_MODEL_NAMES,
    available_model_names,
    load_model,
    model_board_sizes,
)

# fmt: on

logger = logging.getLogger(__name__)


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

    device = params.get("device", None)
    temperature = params.get("temperature", 0.0)

    if device is None:
        device = (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
    else:
        device = torch.device(device)

    model_name, model = load_requested_model(params, device, board_size)
    require_board_size(model_name, model, board_size, trained=True)

    return {
        "winrate": generate_winrate(
            [
                (
                    parse_player(color).get_color(),
                    parse_move(point, board_size=board_size),
                )
                for color, point in moves
            ],
            device=device,
            temperature=temperature,
            model=model,
            board_size=board_size,
        )
    }


def list_models() -> dict[str, Any]:
    """
    The checkpoints this server can analyze with, for params.model

    Returns:
        dict[str, Any]: {"models": [...names], "default": "v3",
            "defaults": {"19": "v3", "9": "v3-9x9"},
            "board_sizes": {name: 9 or 19},
            "katago": {"available": bool, "network" or "reason": str}}.
            "defaults" is the model used for a board size when a request names
            none, listed only for the checkpoints that are here; "board_sizes"
            is the size each checkpoint was trained on.
            "katago" is the params.model value that selects KataGo; it is
            listed separately because it is an external engine, not a
            checkpoint, and may be missing.
    """
    models = [n for n in available_model_names() if n != KATAGO_MODEL_NAME]
    return {
        "models": models,
        "default": DEFAULT_MODEL_NAME,
        "defaults": {
            str(size): name
            for size, name in DEFAULT_MODEL_NAMES.items()
            if name in models
        },
        "board_sizes": model_board_sizes(),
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
