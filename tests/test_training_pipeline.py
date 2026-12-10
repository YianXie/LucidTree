"""Handicap SGFs, dataset labels, symmetries, loss consistency, NaN/inf, logging."""

import importlib
import logging
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from sgfmill import sgf
from torch.utils.data import DataLoader, TensorDataset

from lucidtree.constants import BLACK_COLOR, BOARD_SIZE, PASS_INDEX, WHITE_COLOR
from lucidtree.go.board import Board
from lucidtree.go.player import Player
from lucidtree.nn.datasets.sgf_dataset import (
    SYMMETRIES,
    SgfPolicyValueDataset,
    transform_board,
)
from lucidtree.nn.datasets.sgf_parser import parse_sgf_game
from lucidtree.nn.evaluate import LABEL_SMOOTHING, LAMBDA_VALUE, evaluate
from lucidtree.nn.model import PolicyValueNetwork

HANDICAP_SGF = b"(;GM[1]SZ[19]HA[2]KM[0.5]RE[W+R]AB[dd][pp];W[dp];B[pd];W[tt])"


def _handicap_game() -> Any:
    return parse_sgf_game(sgf.Sgf_game.from_bytes(HANDICAP_SGF))


# --- 20: handicap games ----------------------------------------------------


def test_parser_places_handicap_stones() -> None:
    game = _handicap_game()
    black = sorted(pos for pos, color in game.setup if color == BLACK_COLOR)
    # sgfmill's (row, col) for "pp" and "dd" (row 0 is the bottom edge)
    assert black == [(3, 15), (15, 3)]
    assert game.board.get_move_at_position((15, 3)).get_color() == BLACK_COLOR
    assert game.board.get_move_at_position((3, 15)).get_color() == BLACK_COLOR
    moves = game.board.get_all_moves()
    assert [m.get_color() for m in moves] == [WHITE_COLOR, BLACK_COLOR, WHITE_COLOR]
    assert moves[-1].is_passed()


def test_setup_after_root_rejected() -> None:
    data = b"(;GM[1]SZ[19];B[dd];AB[pp]W[dp])"
    with pytest.raises(ValueError, match="Setup stones"):
        parse_sgf_game(sgf.Sgf_game.from_bytes(data))


def test_dataset_handicap_samples_use_mover_color() -> None:
    game = _handicap_game()
    ds = SgfPolicyValueDataset([game], augmentations=0)
    assert len(ds) == 3
    first_x = ds.X[0]
    # Handicap stones are on the board for the first sample...
    assert int(first_x[0].sum()) == 2
    # ...and White is to move (side-to-play plane is all zeros for White).
    assert int(first_x[3].sum()) == 0
    # Black's reply is encoded with Black to move.
    assert int(ds.X[1][3].sum()) == BOARD_SIZE * BOARD_SIZE
    # White won: White's moves get +1, Black's -1.
    assert ds.y_value.tolist() == [1, -1, 1]
    assert ds.y_policy[2].item() == PASS_INDEX


def test_dataset_augmentation_is_seeded_and_symmetric() -> None:
    game = _handicap_game()
    a = SgfPolicyValueDataset([game], augmentations=3, seed=5)
    b = SgfPolicyValueDataset([game], augmentations=3, seed=5)
    assert torch.equal(a.X, b.X) and torch.equal(a.y_policy, b.y_policy)
    assert len(a) == 3 * 4
    # Every copy keeps the same stone counts and labels.
    for k in range(4):
        assert int(a.X[3 * k][0].sum()) == 2
        assert a.y_value[3 * k : 3 * k + 3].tolist() == [1, -1, 1]


# --- 22: all 8 symmetries --------------------------------------------------


def test_symmetries_are_the_eight_distinct_board_maps() -> None:
    n = BOARD_SIZE
    images = set()
    for transform in SYMMETRIES:
        mapped = [transform(r, c, n) for r in range(n) for c in range(n)]
        assert sorted(mapped) == [(r, c) for r in range(n) for c in range(n)]
        images.add(tuple(mapped))
    assert len(images) == 8


def test_transform_board_can_return_all_seven() -> None:
    board = Board(BOARD_SIZE, Player.black(), Player.white())
    board.place_move((2, 5), BLACK_COLOR)
    import random

    boards = transform_board(board, amount=7, rng=random.Random(0))
    stones = {
        next(
            (r, c)
            for r in range(BOARD_SIZE)
            for c in range(BOARD_SIZE)
            if not b.state[r][c].is_empty()
        )
        for b in boards
    }
    assert len(stones) == 7 and (2, 5) not in stones
    assert (5, 2) in stones  # transpose
    assert (BOARD_SIZE - 6, BOARD_SIZE - 3) in stones  # anti-transpose


# --- 21: validation loss uses the training objective -----------------------


def test_evaluate_uses_training_loss_weights() -> None:
    torch.manual_seed(0)
    model = PolicyValueNetwork()
    x = torch.rand(4, 6, BOARD_SIZE, BOARD_SIZE)
    y_p = torch.tensor([0, 10, 100, PASS_INDEX])
    y_v = torch.tensor([1.0, -1.0, 0.0, 1.0])
    loader = DataLoader(TensorDataset(x, y_p, y_v), batch_size=4)

    model.eval()
    with torch.no_grad():
        logits, value = model(x)
    expected = (
        torch.nn.functional.cross_entropy(
            logits, y_p, label_smoothing=LABEL_SMOOTHING
        ).item()
        + LAMBDA_VALUE * torch.nn.functional.mse_loss(value, y_v).item()
    )

    loss, _, _ = evaluate(model, loader, torch.device("cpu"))
    assert loss == pytest.approx(expected, rel=1e-5)


# --- 23: non-finite losses -------------------------------------------------


class _InfModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = torch.zeros(x.shape[0], PASS_INDEX + 1) * self.w
        logits[0, 0] = float("inf")
        return logits, torch.zeros(x.shape[0]) * self.w


def test_train_one_epoch_raises_on_inf() -> None:
    from lucidtree.nn.train import NonFiniteLossError, train_one_epoch

    x = torch.zeros(2, 6, BOARD_SIZE, BOARD_SIZE)
    loader = DataLoader(
        TensorDataset(x, torch.tensor([0, 1]), torch.zeros(2)), batch_size=2
    )
    model = _InfModel()
    with pytest.raises(NonFiniteLossError):
        train_one_epoch(
            model,
            loader,
            torch.optim.SGD(model.parameters(), lr=0.1),
            epoch=0,
            logger=logging.getLogger("test"),
            device=torch.device("cpu"),
        )
    assert model.w.grad is None  # the bad batch was not back-propagated


# --- 27: logging -----------------------------------------------------------


def test_setup_logger_is_idempotent(tmp_path: Path, monkeypatch: Any) -> None:
    from lucidtree.common import logging as lt_logging

    monkeypatch.setattr(lt_logging, "get_project_root", lambda: tmp_path)
    name = "lucidtree-test-idempotent"
    first = lt_logging.setup_logger(name, "t.log")
    count = len(first.handlers)
    lt_logging.setup_logger(name, "t.log")
    lt_logging.setup_logger(name, "t.log")
    assert len(first.handlers) == count == 2
    for handler in list(first.handlers):
        handler.close()
        first.removeHandler(handler)


def test_importing_sgf_dataset_creates_no_handlers() -> None:
    sys.modules.pop("lucidtree.nn.datasets.sgf_dataset", None)
    module = importlib.import_module("lucidtree.nn.datasets.sgf_dataset")
    assert module.logger.handlers == []


def test_plot_history_uses_samples_seen_axis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    from lucidtree.nn.train import plot_history

    history: dict[str, list[float]] = {
        "train_losses": [3.0, 2.5],
        "val_losses": [3.1, 2.7],
        "val_acc1s": [0.2, 0.3],
        "val_acc5s": [0.5, 0.6],
        "samples_seen": [1_000_000, 2_500_000],
    }
    seen: dict[str, Any] = {}
    real_savefig = Figure.savefig

    def spy(fig: Figure, path: Path, **kwargs: Any) -> None:
        ax = fig.axes[0]
        seen["xlabel"] = ax.get_xlabel()
        seen["xs"] = [list(line.get_xdata()) for line in ax.lines]
        real_savefig(fig, path, **kwargs)

    monkeypatch.setattr(Figure, "savefig", spy)
    out = tmp_path / "curve.png"
    plot_history(history, title="t", path=out)

    assert out.exists()
    assert seen["xlabel"] == "Training positions seen"
    assert seen["xs"] == [[1_000_000, 2_500_000]] * 4
