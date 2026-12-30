from typing import Any

import torch
from django.conf import settings
from rest_framework import serializers

from lucidtree.constants import BOARD_SIZE, SUPPORTED_BOARD_SIZES
from lucidtree.nn.agent import MODEL_NAME_PATTERN

ALGO_CHOICES = ("minimax", "nn", "mcts")
PLAYER_CHOICES = ("B", "W")
RULE_CHOICES = ("japanese", "chinese")
SELECT_BY_CHOICES = ("visit_count", "value")
DEVICE_CHOICES = ("cpu", "cuda")


class AnalyzeRequestSerializer(serializers.Serializer):
    """
    Serializer for the analyze requests

    Raises:
        serializers.ValidationError: If the moves are not valid
        serializers.ValidationError: If the color is not valid
        serializers.ValidationError: If the point is not valid
    """

    rules = serializers.ChoiceField(
        choices=RULE_CHOICES, required=False, default="japanese"
    )
    komi = serializers.FloatField(required=False, default=6.5)
    board_size = serializers.ChoiceField(
        choices=SUPPORTED_BOARD_SIZES, required=False, default=BOARD_SIZE
    )
    to_play = serializers.ChoiceField(choices=PLAYER_CHOICES, required=True)

    # Accept moves as list of [color, point]
    moves = serializers.ListField(
        child=serializers.ListField(
            child=serializers.CharField(),
            min_length=2,
            max_length=2,
        ),
        required=True,
    )

    algo = serializers.ChoiceField(choices=ALGO_CHOICES, required=True)
    params = serializers.DictField(required=True)
    output = serializers.DictField(required=True)

    def validate_moves(self, value: list[list[str]]) -> list[tuple[str, str]]:
        validated: list[tuple[str, str]] = []

        for i, item in enumerate(value):
            color, point = item
            color = str(color).strip().upper()
            point = str(point).strip().upper()

            if color not in PLAYER_CHOICES:
                raise serializers.ValidationError(
                    f"Invalid color '{color}' at moves[{i}]. Must be 'B' or 'W'."
                )

            if not point:
                raise serializers.ValidationError(
                    f"Move point cannot be empty at moves[{i}]."
                )

            validated.append((color, point))

        _check_moves_length(validated)
        return validated

    def validate_params(self, value: dict[str, Any]) -> dict[str, Any]:
        limits = settings.LUCIDTREE_LIMITS
        _check_int(value, "num_simulations", 1, limits["MAX_NUM_SIMULATIONS"])
        _check_int(value, "depth", 1, limits["MAX_MINIMAX_DEPTH"])
        # KataGo (params.model == "katago") only.
        _check_int(value, "max_visits", 1, limits["MAX_NUM_SIMULATIONS"])
        _check_number(value, "wide_root_noise", low=0, high=5)
        _check_number(value, "max_time_ms", low=0)
        _check_number(value, "c_puct", low=0, low_inclusive=False)
        _check_number(value, "dirichlet_alpha", low=0)
        _check_number(value, "dirichlet_epsilon", low=0, high=1)
        _check_number(value, "value_weight")
        _check_number(value, "policy_weight")
        _check_number(value, "temperature", low=0)
        _check_number(value, "move_temperature", low=0)
        _check_choice(value, "select_by", SELECT_BY_CHOICES)
        _check_bool(value, "use_alpha_beta")
        _check_model_name(value)
        return value

    def validate_output(self, value: dict[str, Any]) -> dict[str, Any]:
        limits = settings.LUCIDTREE_LIMITS
        _check_int(value, "include_top_moves", 1, limits["MAX_TOP_MOVES"])
        _check_int(value, "prediction_graph_lengths", 1, 10)
        _check_bool(value, "include_ownership")
        return value


def _check_moves_length(moves: list[Any]) -> None:
    max_moves = settings.LUCIDTREE_LIMITS["MAX_MOVES"]
    if len(moves) > max_moves:
        raise serializers.ValidationError(
            f"At most {max_moves} moves are allowed, got {len(moves)}."
        )


def _check_number(
    data: dict[str, Any],
    key: str,
    *,
    low: float | None = None,
    high: float | None = None,
    low_inclusive: bool = True,
) -> None:
    """Reject data[key] unless it is absent/None or a number within range."""
    value = data.get(key)
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise serializers.ValidationError(f"{key} must be a number.")
    if low is not None and (value < low or (not low_inclusive and value == low)):
        bound = ">=" if low_inclusive else ">"
        raise serializers.ValidationError(f"{key} must be {bound} {low}, got {value}.")
    if high is not None and value > high:
        raise serializers.ValidationError(f"{key} must be <= {high}, got {value}.")


def _check_bool(data: dict[str, Any], key: str) -> None:
    value = data.get(key)
    if value is not None and not isinstance(value, bool):
        raise serializers.ValidationError(f"{key} must be true or false.")


def _check_choice(data: dict[str, Any], key: str, choices: tuple[str, ...]) -> None:
    value = data.get(key)
    if value is not None and value not in choices:
        raise serializers.ValidationError(
            f"{key} must be one of {', '.join(choices)}, got {value!r}."
        )


def _check_model_name(data: dict[str, Any]) -> None:
    value = data.get("model")
    if value is None:
        return
    if not isinstance(value, str) or not MODEL_NAME_PATTERN.fullmatch(value):
        raise serializers.ValidationError(
            "model must be a checkpoint name (letters, digits, '_', '-', '.')."
        )


def _check_int(data: dict[str, Any], key: str, low: int, high: int) -> None:
    """Reject data[key] unless it is absent/None or an int in [low, high]."""
    value = data.get(key)
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise serializers.ValidationError(f"{key} must be an integer.")
    if not low <= value <= high:
        raise serializers.ValidationError(
            f"{key} must be between {low} and {high}, got {value}."
        )


class WinrateRequestSerializer(serializers.Serializer):
    """
    Serializer for the winrate requests
    """

    moves = serializers.ListField(
        child=serializers.ListField(
            child=serializers.CharField(),
            min_length=2,
            max_length=2,
        ),
        required=True,
    )
    board_size = serializers.ChoiceField(
        choices=SUPPORTED_BOARD_SIZES, required=False, default=BOARD_SIZE
    )
    params = serializers.DictField(required=False)

    def validate_moves(self, value: list[list[str]]) -> list[list[str]]:
        _check_moves_length(value)
        return value

    def validate_params(self, value: dict[str, Any]) -> dict[str, Any]:
        _check_number(value, "temperature", low=0)
        _check_choice(value, "device", DEVICE_CHOICES)
        # KataGo (params.model == "katago") only: it scores with komi/rules.
        _check_number(value, "komi")
        _check_choice(value, "rules", RULE_CHOICES)
        _check_int(
            value, "max_visits", 1, settings.LUCIDTREE_LIMITS["MAX_NUM_SIMULATIONS"]
        )
        if value.get("device") == "cuda" and not torch.cuda.is_available():
            raise serializers.ValidationError("device 'cuda' is not available.")
        _check_model_name(value)
        return value


class AnalyzeResponseSerializer(serializers.Serializer):
    """
    Serializer for the analyze responses
    """

    top_moves = serializers.ListField(required=True)
    algorithm = serializers.CharField(required=True)
    stats = serializers.DictField(required=True)


class WinrateResponseSerializer(serializers.Serializer):
    """
    Serializer for the generated winrate responses
    """

    winrate = serializers.ListField(required=True)
