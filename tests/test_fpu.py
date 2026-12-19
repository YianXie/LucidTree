"""Opt-in first-play urgency (MCTS.run fpu_reduction), used by self-play."""

import math

import numpy as np
import pytest
import torch

from lucidtree.gtp.engine import new_board
from lucidtree.mcts.node import Node
from lucidtree.mcts.search import MCTS
from lucidtree.nn.model import ResNetPolicyValueNetwork
from lucidtree.selfplay.__main__ import parse_args
from lucidtree.selfplay.game import SelfPlayConfig, make_picker, play_game


def expanded_node(fpu: float | None) -> Node:
    board = new_board()
    node = Node(board, board.get_current_player(), fpu_reduction=fpu)
    node.legal_mask[:] = True
    node.P[:] = 1.0 / node.total_actions
    node.P[0], node.P[1] = 0.3, 0.2
    node.nn_value = -0.5
    node.is_expanded = True
    return node


def test_fpu_off_keeps_unvisited_q_at_zero() -> None:
    node = expanded_node(None)
    node.N[0], node.W[0] = 4, -3.0
    q = node.Q_all()
    assert q[0] == pytest.approx(-0.75) and np.all(q[1:] == 0.0)
    assert node.Q(5) == 0.0 and node.fpu_value() == 0.0


def test_fpu_value_uses_parent_value_and_explored_prior() -> None:
    node = expanded_node(0.4)
    # Before any visit: the network's value, nothing explored yet.
    assert node.fpu_value() == pytest.approx(-0.5)
    node.N[0], node.W[0] = 4, -3.0
    node.N[1], node.W[1] = 1, -0.5
    expected = (-3.5 / 5) - 0.4 * math.sqrt(0.5)
    assert node.fpu_value() == pytest.approx(expected, rel=1e-6)
    q = node.Q_all()
    assert q[0] == pytest.approx(-0.75) and q[1] == pytest.approx(-0.5)
    assert np.allclose(q[2:], expected) and node.Q(7) == pytest.approx(expected)
    node.value_weight = 2.0
    assert node.fpu_value() == pytest.approx(2.0 * expected)


def test_losing_side_stays_on_searched_moves_with_fpu() -> None:
    # Two searched moves, both losing; everything else is unvisited.
    def searched(fpu: float | None) -> int:
        node = expanded_node(fpu)
        node.N[0], node.W[0] = 30, -15.0
        node.N[1], node.W[1] = 10, -6.0
        return int(node.select_action(c_puct=1.5))

    assert searched(None) not in (0, 1)  # Q 0 beats every searched move
    assert searched(0.4) in (0, 1)


@pytest.fixture(scope="module")
def tiny() -> ResNetPolicyValueNetwork:
    torch.manual_seed(0)
    return ResNetPolicyValueNetwork(blocks=1, channels=16).eval()


def test_run_without_fpu_is_unchanged(tiny: ResNetPolicyValueNetwork) -> None:
    def search(**kwargs: object) -> np.ndarray:
        board = new_board()
        root = MCTS(tiny, device=torch.device("cpu")).run(
            board, board.get_current_player(), num_simulations=64, **kwargs
        )
        return root.N.copy()

    plain = search()
    assert np.array_equal(plain, search(fpu_reduction=None))
    with_fpu = search(fpu_reduction=0.4)
    assert with_fpu.sum() == plain.sum()
    # FPU concentrates visits: fewer distinct root moves are tried.
    assert np.count_nonzero(with_fpu) <= np.count_nonzero(plain)


def test_selfplay_passes_fpu_to_every_search(tiny: ResNetPolicyValueNetwork) -> None:
    assert SelfPlayConfig().fpu_reduction == 0.4
    seen: list[dict] = []
    config = SelfPlayConfig(
        full_sims=4, fast_sims=2, max_moves=6, sample_moves=2, top_k=4,
        resign_threshold=0.0,
    )  # fmt: skip
    picker = make_picker(tiny, torch.device("cpu"), config, seed=0)
    original = picker.pick

    def spy(*args: object, **kwargs: object):
        seen.append(dict(picker.search_kwargs))
        return original(*args, **kwargs)

    picker.pick = spy  # type: ignore[method-assign]
    np.random.seed(0)
    play_game(picker, config, np.random.default_rng(0))
    assert seen and all(k.get("fpu_reduction") == 0.4 for k in seen)

    off = SelfPlayConfig(**{**config.__dict__, "fpu_reduction": None})
    seen.clear()
    play_game(picker, off, np.random.default_rng(0))
    assert seen and all("fpu_reduction" not in k for k in seen)
    with pytest.raises(ValueError):
        SelfPlayConfig(fpu_reduction=-0.1)


def test_selfplay_cli_fpu_flag() -> None:
    base = ["--games", "1", "--out", "x"]
    assert parse_args(base).fpu_reduction == 0.4
    assert parse_args([*base, "--fpu-reduction", "0.25"]).fpu_reduction == 0.25
    assert parse_args([*base, "--fpu-reduction", "off"]).fpu_reduction is None
    with pytest.raises(SystemExit):
        parse_args([*base, "--fpu-reduction", "-1"])
