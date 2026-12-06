from typing import Any

from django.conf import settings
from rest_framework import serializers

ALGO_CHOICES = ("minimax", "nn", "mcts")
PLAYER_CHOICES = ("B", "W")
RULE_CHOICES = ("japanese", "chinese")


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
        max_time_ms = value.get("max_time_ms")
        if max_time_ms is not None and (
            isinstance(max_time_ms, bool)
            or not isinstance(max_time_ms, (int, float))
            or max_time_ms < 0
        ):
            raise serializers.ValidationError(
                "max_time_ms must be a non-negative number."
            )
        return value

    def validate_output(self, value: dict[str, Any]) -> dict[str, Any]:
        limits = settings.LUCIDTREE_LIMITS
        _check_int(value, "include_top_moves", 1, limits["MAX_TOP_MOVES"])
        _check_int(value, "prediction_graph_lengths", 1, 10)
        return value


def _check_moves_length(moves: list[Any]) -> None:
    max_moves = settings.LUCIDTREE_LIMITS["MAX_MOVES"]
    if len(moves) > max_moves:
        raise serializers.ValidationError(
            f"At most {max_moves} moves are allowed, got {len(moves)}."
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
    params = serializers.DictField(required=False)

    def validate_moves(self, value: list[list[str]]) -> list[list[str]]:
        _check_moves_length(value)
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
