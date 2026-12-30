"""
Input planes for the v2 network.

v1 (:func:`lucidtree.nn.features.encode_board`) gives the network the stones,
the side to move, the last move and the ko point. v2 adds what a small network
struggles to work out by itself: how many liberties each group has, and the
recent move history. Stones are encoded from the side to move's point of view
(own/opponent) rather than as black/white, so the same pattern looks the same
for both colours; a colour plane is kept because komi makes the game
asymmetric.

Every plane is 0/1 and spatially equivariant, so rotating or reflecting the
planes gives exactly the encoding of the rotated or reflected position. The
dataset relies on that to augment with all 8 symmetries at load time.

Planes (``V2_PLANES`` = 18):

====  ========================================================
0     own stones
1     opponent stones
2     empty points
3     all ones (marks the board, so convolutions can see the edge)
4-6   own stones in groups with 1, 2, 3+ liberties
7-9   opponent stones in groups with 1, 2, 3+ liberties
10    ko point (illegal recapture for the side to move)
11-16 the last 6 moves, newest first (empty plane for a pass)
17    all ones when Black is to move
====  ========================================================
"""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np
import torch

from lucidtree.constants import BLACK_COLOR, BOARD_SIZE
from lucidtree.go.board import Board
from lucidtree.nn.features import encode_board

HISTORY_MOVES = 6
V2_PLANES = 12 + HISTORY_MOVES

_NEIGHBORS_CACHE: dict[int, list[tuple[int, ...]]] = {}


def _neighbors(size: int) -> list[tuple[int, ...]]:
    """Orthogonal neighbours of every point, as flat indices."""
    cached = _NEIGHBORS_CACHE.get(size)
    if cached is not None:
        return cached
    table: list[tuple[int, ...]] = []
    for row in range(size):
        for col in range(size):
            points = []
            if row > 0:
                points.append((row - 1) * size + col)
            if row + 1 < size:
                points.append((row + 1) * size + col)
            if col > 0:
                points.append(row * size + col - 1)
            if col + 1 < size:
                points.append(row * size + col + 1)
            table.append(tuple(points))
    _NEIGHBORS_CACHE[size] = table
    return table


def liberty_counts(colors: list[int], size: int) -> list[int]:
    """
    Liberties of the group each point belongs to (0 for empty points).

    Args:
        colors (list[int]): flat row-major colours (BLACK/WHITE/EMPTY)
        size (int): the board size

    Returns:
        list[int]: the liberty count of each point's group
    """
    neighbors = _neighbors(size)
    counts = [0] * (size * size)
    seen = [False] * (size * size)
    for start, color in enumerate(colors):
        if color == 0 or seen[start]:
            continue
        group = [start]
        seen[start] = True
        liberties: set[int] = set()
        i = 0
        while i < len(group):
            for n in neighbors[group[i]]:
                c = colors[n]
                if c == 0:
                    liberties.add(n)
                elif c == color and not seen[n]:
                    seen[n] = True
                    group.append(n)
            i += 1
        count = len(liberties)
        for point in group:
            counts[point] = count
    return counts


def encode_board_v2(board: Board) -> torch.Tensor:
    """
    Encode `board` as the v2 input planes for the side to move.

    Args:
        board (Board): the position

    Returns:
        torch.Tensor: an int16 tensor of shape (V2_PLANES, size, size), the
            same dtype as v1's encoding
    """
    size = board.size
    colors = [move.color for row in board.state for move in row]
    to_play = board.get_current_player().get_color()

    grid = np.asarray(colors, dtype=np.int8).reshape(size, size)
    libs = np.asarray(liberty_counts(colors, size), dtype=np.int16).reshape(size, size)
    own = grid == to_play
    opp = grid == -to_play

    x = np.zeros((V2_PLANES, size, size), dtype=np.int16)
    x[0] = own
    x[1] = opp
    x[2] = grid == 0
    x[3] = 1
    x[4] = own & (libs == 1)
    x[5] = own & (libs == 2)
    x[6] = own & (libs >= 3)
    x[7] = opp & (libs == 1)
    x[8] = opp & (libs == 2)
    x[9] = opp & (libs >= 3)

    ko = board.get_ko_point()
    if ko is not None:
        x[10, ko[0], ko[1]] = 1

    # Newest first. Read the history directly: get_all_moves() builds a Move
    # object per move of the whole game.
    history: list[dict[str, Any]] = board._move_history
    for plane, entry in enumerate(reversed(history[-HISTORY_MOVES:])):
        position = entry["position"]
        if entry["type"] == "place" and position is not None:
            x[11 + plane, position[0], position[1]] = 1

    if to_play == BLACK_COLOR:
        x[17] = 1
    return torch.from_numpy(x)


def encode_for_model(model: object, board: Board) -> torch.Tensor:
    """
    Encode `board` with the feature set `model` was trained on.

    Models declare it in a `feature_set` attribute; anything without one is
    treated as v1, which keeps the v1 path byte-for-byte unchanged.
    """
    if getattr(model, "feature_set", "v1") == "v2":
        return encode_board_v2(board)
    return encode_board(board)


# -- symmetries -----------------------------------------------------------
#
# Symmetry k (0-7) is k % 4 quarter turns of the (row, col) array, followed by
# a left-right flip when k >= 4. The same function transforms the planes and
# (through policy_permutations) the policy target, so the two cannot disagree.


def apply_symmetry(planes: np.ndarray, symmetry: int) -> np.ndarray:
    """
    Rotate/reflect the last two axes of `planes` by symmetry `symmetry` (0-7).
    Returns a contiguous array.
    """
    out = np.rot90(planes, k=symmetry % 4, axes=(-2, -1))
    if symmetry >= 4:
        out = np.flip(out, axis=-1)
    return np.ascontiguousarray(out)


@cache
def policy_permutations(size: int) -> np.ndarray:
    """
    table[k][i] is where policy index `i` of a `size` board lands under symmetry
    `k`. Cached and shared, so callers must not modify it.
    """
    points = size * size
    table = np.empty((8, points + 1), dtype=np.int64)
    index_grid = np.arange(points).reshape(size, size)
    for symmetry in range(8):
        moved = apply_symmetry(index_grid, symmetry).reshape(-1)
        # moved[new_index] = old_index; invert it.
        table[symmetry, moved] = np.arange(points)
        table[symmetry, points] = points  # pass stays pass
    return table


# The 19x19 table.
POLICY_PERMUTATIONS = policy_permutations(BOARD_SIZE)
