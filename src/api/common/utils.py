from lucidtree.constants import BOARD_SIZE, PASS_MOVE_POSITION
from lucidtree.go.board import Board
from lucidtree.go.coordinates import gtp_to_row_col
from lucidtree.go.exceptions import BadRequestError
from lucidtree.go.player import Player


def parse_player(value: str, /) -> Player:
    """
    Parse a player from a string

    Args:
        value (str): the player string, should be either 'B' or 'W'

    Raises:
        BadRequestError: if the player is not valid, expecting 'B' or 'W'

    Returns:
        Player: the player object
    """
    value = value.upper()
    if value == "B":
        return Player.black()
    elif value == "W":
        return Player.white()
    else:
        raise BadRequestError(f"Invalid player: expecting 'B' or 'W', got '{value}'")


def parse_move(value: str, /, *, board_size: int = BOARD_SIZE) -> tuple[int, int]:
    """
    Parse a move from a string and validate it lies within the board.

    Args:
        value (str): the move string, should be in the format 'A1', 'B2', etc. or 'PASS'
        board_size (int, optional): the size of the board. Defaults to 19.

    Raises:
        BadRequestError: if the move is not valid, expecting 'A1', 'B2', etc. or 'PASS'

    Returns:
        tuple[int, int]: the move position
    """
    try:
        position = gtp_to_row_col(value)
    except Exception as e:
        raise BadRequestError(f"Invalid move: {e}")

    if position != PASS_MOVE_POSITION:
        row, col = position
        if not (0 <= row < board_size and 0 <= col < board_size):
            raise BadRequestError(
                f"Move '{value}' is out of bounds for a {board_size}x{board_size} board"
            )

    return position


def build_board_from_request(
    moves: list[tuple[str, str]],
    black_player: Player,
    white_player: Player,
    *,
    board_size: int = BOARD_SIZE,
) -> Board:
    """
    Build a board from a request moves

    Args:
        moves (list[tuple[str, str]]): the moves
        black_player (Player): the black player
        white_player (Player): the white player
        board_size (int, optional): the size of the board. Defaults to 19.

    Returns:
        Board: the board object
    """
    board = Board(board_size, black_player=black_player, white_player=white_player)

    for color_text, point_text in moves:
        player = parse_player(color_text)
        move_position = parse_move(point_text, board_size=board_size)

        try:
            if move_position == PASS_MOVE_POSITION:
                board.pass_move()
            else:
                board.place_move(move_position, player.get_color())
        except Exception as e:
            raise BadRequestError(f"Invalid move: {e}")

    return board
