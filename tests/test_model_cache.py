"""load_model caches checkpoints instead of reloading them per request."""

import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from lucidtree.nn import agent
from lucidtree.nn.model import PolicyValueNetwork

CPU = torch.device("cpu")


@pytest.fixture()
def checkpoint(tmp_path: Path) -> Path:
    path = tmp_path / "model.pt"
    torch.manual_seed(0)
    torch.save({"model_state_dict": PolicyValueNetwork().state_dict()}, path)
    return path


@pytest.fixture(autouse=True)
def _fresh_cache() -> None:
    agent.clear_model_cache()


def test_second_load_is_cached(checkpoint: Path) -> None:
    with patch.object(agent, "_load_checkpoint", wraps=agent._load_checkpoint) as spy:
        first = agent.load_model(checkpoint, device=CPU)
        second = agent.load_model(checkpoint, device=CPU)
    assert first is second
    assert spy.call_count == 1
    assert not first.training


def test_replaced_file_is_reloaded(checkpoint: Path) -> None:
    first = agent.load_model(checkpoint, device=CPU)
    torch.manual_seed(1)
    torch.save({"model_state_dict": PolicyValueNetwork().state_dict()}, checkpoint)
    stat = checkpoint.stat()
    os.utime(checkpoint, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    second = agent.load_model(checkpoint, device=CPU)
    assert second is not first
    w1 = next(first.parameters())
    w2 = next(second.parameters())
    assert not torch.equal(w1, w2)


def test_use_cache_false_returns_private_copy(checkpoint: Path) -> None:
    cached = agent.load_model(checkpoint, device=CPU)
    private = agent.load_model(checkpoint, device=CPU, use_cache=False)
    assert private is not cached
    assert private is not agent.load_model(checkpoint, device=CPU, use_cache=False)


def test_cache_is_bounded(tmp_path: Path) -> None:
    paths = []
    for i in range(agent._MODEL_CACHE_SIZE + 2):
        p = tmp_path / f"m{i}.pt"
        torch.save({"model_state_dict": PolicyValueNetwork().state_dict()}, p)
        paths.append(p)
        agent.load_model(p, device=CPU)
    assert len(agent._MODEL_CACHE) == agent._MODEL_CACHE_SIZE


def test_missing_file_still_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        agent.load_model(tmp_path / "nope.pt", device=CPU)
