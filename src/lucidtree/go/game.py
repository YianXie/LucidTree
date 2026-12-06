from dataclasses import dataclass, field

from lucidtree.go.board import Board
from lucidtree.go.player import Player


@dataclass
class Game:
    """
    A data class that represents a Go game
    """

    board: Board
    black_player: Player
    white_player: Player
    winner: Player | None = None
    # Stones placed before the first move (SGF AB/AW, e.g. handicap), as
    # ((row, col), color). They are already on `board` but not in its history.
    setup: list[tuple[tuple[int, int], int]] = field(default_factory=list)
