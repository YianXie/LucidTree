"""NPZPolicyValueDataset and ShardBlockSampler over compressed shards."""

from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from lucidtree.nn.datasets import precomputed_dataset as pd
from lucidtree.nn.datasets.precomputed_dataset import (
    NPZPolicyValueDataset,
    ShardBlockSampler,
)

SHARD_SIZES = [7, 5, 9, 3, 6]


@pytest.fixture()
def shard_dir(tmp_path: Path) -> Path:
    """Shards whose y_policy holds a globally unique sample id."""
    rng = np.random.default_rng(0)
    next_id = 0
    for i, n in enumerate(SHARD_SIZES):
        X = rng.integers(0, 2, size=(n, 6, 19, 19), dtype=np.int16)
        y_policy = np.arange(next_id, next_id + n, dtype=np.int16)
        y_value = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=n)
        np.savez_compressed(
            tmp_path / f"{i:03d}.npz", X=X, y_policy=y_policy, y_value=y_value
        )
        next_id += n
    return tmp_path


def test_lengths_read_without_decompressing(shard_dir: Path) -> None:
    with patch.object(pd.np, "load", side_effect=AssertionError("decompressed")):
        ds = NPZPolicyValueDataset(shard_dir)
    assert len(ds) == sum(SHARD_SIZES)
    assert sorted(ds.shard_lengths) == sorted(SHARD_SIZES)


def test_items_match_shard_contents(shard_dir: Path) -> None:
    ds = NPZPolicyValueDataset(shard_dir)
    for index in range(len(ds)):
        shard_id, local = ds.locate(index)
        with np.load(ds.shard_paths[shard_id]) as data:
            x, y_p, y_v = ds[index]
            assert torch.equal(x, torch.from_numpy(data["X"][local].astype(np.float32)))
            assert int(y_p) == int(data["y_policy"][local])
            assert float(y_v) == float(data["y_value"][local])
            assert x.dtype == torch.float32 and y_p.dtype == torch.int64


def test_negative_and_out_of_range_index(shard_dir: Path) -> None:
    ds = NPZPolicyValueDataset(shard_dir)
    assert int(ds[-1][1]) == int(ds[len(ds) - 1][1])
    with pytest.raises(IndexError):
        ds[len(ds)]


def test_shard_cache_bounded(shard_dir: Path) -> None:
    ds = NPZPolicyValueDataset(shard_dir, shard_cache_size=2)
    for index in range(len(ds)):
        ds[index]
    assert len(ds._cache) <= 2


def test_sampler_yields_every_index_once(shard_dir: Path) -> None:
    ds = NPZPolicyValueDataset(shard_dir, shard_cache_size=2)
    sampler = ShardBlockSampler(ds, seed=3)
    order = list(sampler)
    assert sorted(order) == list(range(len(ds)))
    assert len(sampler) == len(ds)


def test_sampler_changes_order_per_epoch_and_is_seeded(shard_dir: Path) -> None:
    ds = NPZPolicyValueDataset(shard_dir)
    a = ShardBlockSampler(ds, shards_per_block=2, seed=1)
    b = ShardBlockSampler(ds, shards_per_block=2, seed=1)
    first, second = list(a), list(a)
    assert first != second
    assert first == list(b)


def test_sampler_decompresses_each_shard_once(shard_dir: Path) -> None:
    ds = NPZPolicyValueDataset(shard_dir, shard_cache_size=2)
    loads: Counter[str] = Counter()
    real_load = np.load

    def counting_load(path: Path, *args: object, **kwargs: object) -> object:
        loads[str(path)] += 1
        return real_load(path, *args, **kwargs)

    with patch.object(pd.np, "load", side_effect=counting_load):
        for index in ShardBlockSampler(ds, seed=0):
            ds[index]
    assert len(loads) == len(SHARD_SIZES)
    assert set(loads.values()) == {1}


def test_dataloader_with_sampler(shard_dir: Path) -> None:
    ds = NPZPolicyValueDataset(shard_dir)
    loader = DataLoader(ds, batch_size=4, sampler=ShardBlockSampler(ds, seed=0))
    ids = torch.cat([y_p for _, y_p, _ in loader]).tolist()
    assert sorted(ids) == list(range(sum(SHARD_SIZES)))
