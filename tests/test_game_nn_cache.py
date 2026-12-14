"""
The game-scoped network evaluation cache must save forward passes without
changing a single move: a hit returns exactly what the forward pass would.
These tests use a tiny random-weight network, so they run without a checkpoint.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from lucidtree.gtp.engine import NetworkPicker, new_board, trim_cache
from lucidtree.mcts.node import EvalCache
from lucidtree.mcts.search import MCTS
from lucidtree.nn.model import ResNetPolicyValueNetwork
from lucidtree.selfplay.game import SelfPlayConfig, make_picker, play_game

TINY = {"blocks": 1, "channels": 16}


@pytest.fixture(scope="module")
def tiny_model() -> ResNetPolicyValueNetwork:
    torch.manual_seed(0)
    return ResNetPolicyValueNetwork(**TINY).eval()


def _play(model: ResNetPolicyValueNetwork, nn_cache_size: int):
    config = SelfPlayConfig(
        full_sims=48,
        fast_sims=12,
        max_moves=30,
        sample_moves=6,
        top_k=8,
        nn_cache_size=nn_cache_size,
    )
    np.random.seed(3)
    picker = make_picker(model, torch.device("cpu"), config, seed=3)
    return play_game(picker, config, np.random.default_rng(3))


def test_game_cache_plays_the_same_game(tiny_model: ResNetPolicyValueNetwork) -> None:
    plain = _play(tiny_model, nn_cache_size=0)
    cached = _play(tiny_model, nn_cache_size=50_000)

    assert cached.moves == plain.moves
    assert cached.best_move == plain.best_move
    for a, b in zip(cached.pi_idx, plain.pi_idx, strict=True):
        assert np.array_equal(a, b)
    for a, b in zip(cached.pi_prob, plain.pi_prob, strict=True):
        assert np.array_equal(a, b)
    assert cached.root_value == plain.root_value
    assert cached.nn_evaluations == plain.nn_evaluations
    # The shared cache answers far more than the per-search one does.
    assert cached.nn_cache_hits > plain.nn_cache_hits
    assert cached.summary()["nn_cache_hits"] == cached.nn_cache_hits


def test_shared_cache_search_matches_fresh_search(
    tiny_model: ResNetPolicyValueNetwork,
) -> None:
    device = torch.device("cpu")
    board = new_board()
    shared: EvalCache = {}
    mcts = MCTS(tiny_model, device=device)
    first = mcts.run(
        board.copy(), board.get_current_player(), num_simulations=64, nn_cache=shared
    )
    assert mcts.cache_stats["unique"] == len(shared)

    # Play the most-visited move and search the next position both ways.
    best = int(np.argmax(first.N))
    child = first.children[best]
    assert child is not None
    nxt = child.board
    size_before = len(shared)
    reused = mcts.run(
        nxt.copy(), nxt.get_current_player(), num_simulations=64, nn_cache=shared
    )
    stats = mcts.cache_stats
    assert stats["unique"] == len(shared) - size_before
    assert stats["unique"] + stats["hits"] == stats["evaluations"]

    fresh = MCTS(tiny_model, device=device).run(
        nxt.copy(), nxt.get_current_player(), num_simulations=64
    )
    assert np.array_equal(reused.N, fresh.N)
    assert np.array_equal(reused.W, fresh.W)
    assert np.array_equal(reused.P, fresh.P)


def test_picker_trims_and_resets_the_cache(
    tiny_model: ResNetPolicyValueNetwork,
) -> None:
    picker = NetworkPicker(
        tiny_model, torch.device("cpu"), num_simulations=32, nn_cache_size=10
    )
    board = new_board()
    picker.pick(board, 7.5, "chinese")
    assert 0 < len(picker.nn_cache) <= 10
    picker.reset()
    assert picker.nn_cache == {}


def test_picker_without_cache_size_keeps_per_search_caches(
    tiny_model: ResNetPolicyValueNetwork,
) -> None:
    picker = NetworkPicker(tiny_model, torch.device("cpu"), num_simulations=16)
    picker.pick(new_board(), 7.5, "chinese")
    assert picker.nn_cache == {}


def test_trim_cache_drops_oldest_entries() -> None:
    probs = np.zeros(1, dtype=np.float32)
    cache: EvalCache = {bytes([i]): (probs, float(i)) for i in range(5)}
    trim_cache(cache, 3)
    assert list(cache) == [bytes([2]), bytes([3]), bytes([4])]
    trim_cache(cache, 10)
    assert len(cache) == 3


def test_negative_cache_size_is_rejected(
    tiny_model: ResNetPolicyValueNetwork,
) -> None:
    with pytest.raises(ValueError):
        NetworkPicker(tiny_model, torch.device("cpu"), nn_cache_size=-1)
    with pytest.raises(ValueError):
        SelfPlayConfig(nn_cache_size=-1)
