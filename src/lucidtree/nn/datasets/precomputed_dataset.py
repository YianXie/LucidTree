from __future__ import annotations

import bisect
import random
import zipfile
from collections import OrderedDict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


def _npz_length(path: Path, key: str = "X") -> int:
    """
    Read the number of samples in a `.npz` shard from the array header alone

    `np.load(...)["X"].shape` would decompress the whole array just to learn
    its length; the header at the start of the `.npy` member has the shape.

    Args:
        path (Path): the shard
        key (str, optional): the array to measure. Defaults to "X".

    Returns:
        int: the length of the array's first axis
    """
    with zipfile.ZipFile(path) as zf, zf.open(f"{key}.npy") as f:
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, _, _ = np.lib.format.read_array_header_1_0(f)
        else:
            shape, _, _ = np.lib.format.read_array_header_2_0(f)
    return int(shape[0])


class NPZPolicyValueDataset(Dataset[Any]):
    """
    A dataset over a directory of compressed `.npz` shards.

    Compressed `.npz` files cannot be memory-mapped (`np.load` ignores
    `mmap_mode` for them) and every `data["X"]` access decompresses the whole
    array. So the dataset decompresses a shard once, keeps the last
    `shard_cache_size` shards in memory, and serves samples from there.

    Reading in random order would still decompress a shard per sample; pair
    it with :class:`ShardBlockSampler` for training.
    """

    def __init__(
        self,
        path: Path,
        percentage: float = 1.0,
        shard_cache_size: int = 4,
        seed: int | None = 0,
    ) -> None:
        """
        Initialize a dataset from a given directory containing `.npz` files

        Args:
            path (Path): the path to the directory containing all the NPZ datasets
            percentage (float, optional): what percent of NPZ datasets should be loaded. Defaults to 1.0.
            shard_cache_size (int, optional): how many decompressed shards to keep
                in memory (per DataLoader worker). Defaults to 4.
            seed (int | None, optional): seed for shuffling the shard list (which
                decides the subset kept when percentage < 1). Defaults to 0;
                None uses fresh randomness.

        Raises:
            ValueError: if percentage is not between 0.0 and 1.0
            ValueError: if directory path is invalid
            FileNotFoundError: if no .npz shards are found
        """
        if not 0.0 < percentage <= 1.0:
            raise ValueError("Percentage must be between 0.0 and 1.0")
        if not path.is_dir():
            raise ValueError("Invalid path. Expecting a directory.")

        shard_paths = sorted(path.glob("*.npz"))
        if not shard_paths:
            raise FileNotFoundError(f"No .npz shards found in {path}")

        random.Random(seed).shuffle(shard_paths)
        max_shards = max(1, int(len(shard_paths) * percentage))
        self.shard_paths = shard_paths[:max_shards]

        self.shard_lengths: list[int] = [_npz_length(sp) for sp in self.shard_paths]
        # offsets[i] is the global index of shard i's first sample.
        self.offsets: list[int] = [0]
        for n in self.shard_lengths:
            self.offsets.append(self.offsets[-1] + n)

        self.shard_cache_size = max(1, shard_cache_size)
        self._cache: OrderedDict[int, dict[str, np.ndarray]] = OrderedDict()

    def __len__(self) -> int:
        return self.offsets[-1]

    def locate(self, index: int) -> tuple[int, int]:
        """
        Map a global sample index to (shard id, index within the shard)

        Args:
            index (int): the global index

        Raises:
            IndexError: if the index is out of range

        Returns:
            tuple[int, int]: the shard id and local index
        """
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(f"Index {index} out of range for {len(self)} samples")
        shard_id = bisect.bisect_right(self.offsets, index) - 1
        return shard_id, index - self.offsets[shard_id]

    def _get_shard(self, shard_id: int) -> dict[str, np.ndarray]:
        """Return a shard's decompressed arrays (LRU cache)."""
        if shard_id in self._cache:
            self._cache.move_to_end(shard_id)
            return self._cache[shard_id]

        while len(self._cache) >= self.shard_cache_size:
            self._cache.popitem(last=False)

        with np.load(self.shard_paths[shard_id]) as data:
            arrays = {
                # The planes are 0/1, so uint8 halves the int16 footprint.
                "X": data["X"].astype(np.uint8),
                "y_policy": data["y_policy"],
                "y_value": data["y_value"],
            }
        self._cache[shard_id] = arrays
        return arrays

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        shard_id, local_idx = self.locate(index)
        data = self._get_shard(shard_id)

        x = data["X"][local_idx].astype(np.float32)
        y_p = int(data["y_policy"][local_idx])
        y_v = float(data["y_value"][local_idx])
        return (
            torch.from_numpy(x),
            torch.tensor(y_p, dtype=torch.int64),
            torch.tensor(y_v, dtype=torch.float32),
        )


class ShardBlockSampler(Sampler[int]):
    """
    Shuffle an :class:`NPZPolicyValueDataset` without thrashing its shard cache.

    Each epoch the shards are shuffled and grouped into blocks of
    `shards_per_block`; the samples of a block are shuffled together and
    yielded before the next block starts. With `shards_per_block` no larger
    than the dataset's `shard_cache_size`, each shard is decompressed about
    once per epoch per DataLoader worker, while every batch still mixes
    positions from several shards.

    Successive epochs (successive calls to `iter`) use different orders,
    reproducible from `seed`.
    """

    def __init__(
        self,
        dataset: NPZPolicyValueDataset,
        shards_per_block: int | None = None,
        seed: int = 0,
    ) -> None:
        """
        Args:
            dataset (NPZPolicyValueDataset): the dataset to sample
            shards_per_block (int | None, optional): shards shuffled together.
                Defaults to the dataset's shard_cache_size.
            seed (int, optional): base seed for the shuffles. Defaults to 0.
        """
        self.dataset = dataset
        self.shards_per_block = max(
            1,
            shards_per_block
            if shards_per_block is not None
            else dataset.shard_cache_size,
        )
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.dataset)

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng((self.seed, self.epoch))
        self.epoch += 1

        offsets = self.dataset.offsets
        shard_order = rng.permutation(len(self.dataset.shard_lengths))
        for start in range(0, len(shard_order), self.shards_per_block):
            block = shard_order[start : start + self.shards_per_block]
            indices = np.concatenate(
                [np.arange(offsets[s], offsets[s + 1]) for s in block]
            )
            rng.shuffle(indices)
            yield from indices.tolist()
