import torch

from lucidtree.constants import BOARD_SIZE, PASS_MOVE_POSITION
from lucidtree.go.board import Board
from lucidtree.go.exceptions import BadRequestError
from lucidtree.go.player import Player
from lucidtree.nn.agent import get_policy_value
from lucidtree.nn.features import value_to_winrate
from lucidtree.nn.model import PolicyValueModel


def generate_winrate(
    moves: list[tuple[int, tuple[int, int]]],
    *,
    device: torch.device,
    temperature: float,
    model: PolicyValueModel,
    board_size: int = BOARD_SIZE,
) -> list[dict[str, float]]:
    """
    Generate the winrate after each move of a game

    Args:
        moves (list[tuple[int, tuple[int, int]]]): parsed moves as (color, (row, col)),
            with PASS_MOVE_POSITION for a pass
        device (torch.device): the device to use (e.g., cpu)
        temperature (float): the temperature to apply to the neural network
        model (PolicyValueModel): the nn model
        board_size (int, optional): the size of the board. Defaults to 19.

    Returns:
        dict[str, float]: the winrate in the format {black: x, white: x}
    """
    board = Board(board_size, Player.black(), Player.white())

    winrates = []
    for color, move_position in moves:
        try:
            if move_position == PASS_MOVE_POSITION:
                board.pass_move()
            else:
                board.place_move(move_position, color)
        except Exception as e:
            raise BadRequestError(f"Invalid move: {e}")

        _, value = get_policy_value(
            model, board, device=device, temperature=temperature
        )
        winrates.append(value_to_winrate(value, board.get_current_player().get_color()))

    return winrates
