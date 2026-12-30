import math

BOARD_SIZE = 19
"""
The default board size
"""

SUPPORTED_BOARD_SIZES = (9, 19)
"""
The board sizes a request may ask for. LucidTree's v2-architecture networks and
KataGo play both; v1 networks and minimax are 19x19 only
"""

EMPTY_COLOR = 0
"""
The color of the empty space
"""

BLACK_COLOR = 1
"""
The color of the black player
"""

WHITE_COLOR = -1
"""
The color of the white player
"""

KOMI = 7.5
"""
The Komi value for the game
"""

RULES = "japanese"
"""
The rules for scoring method
"""

PASS_MOVE_POSITION = (-1, -1)
"""
The position for a pass
"""

INFINITY = math.inf
"""
Represents a very large value
"""

CHANNEL_SIZE = 6
"""
The channel size for the encoded board in encode_position
"""

PASS_INDEX = BOARD_SIZE * BOARD_SIZE
"""
The index of a pass for the CNN Tensor on a 19x19 board. On a board of size n
it is n * n: see `coordinates.pass_index`
"""

SHARD_SIZE = 50_000
"""
The shard size for .npz datasets
"""
