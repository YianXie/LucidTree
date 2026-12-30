from __future__ import annotations

import bisect
import os
import random
import zipfile
from collections import OrderedDict
from collections.abc import Iterator, Sequence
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
        path: Path | Sequence[Path],
        percentage: float | Sequence[float] = 1.0,
        shard_cache_size: int = 4,
        seed: int | None = 0,
    ) -> None:
        """
        Initialize a dataset from one or more directories containing `.npz` files

        Args:
            path (Path | Sequence[Path]): the directory with the NPZ shards, or
                several directories whose shards are read as one dataset (a
                directory with no shards then adds nothing)
            percentage (float | Sequence[float], optional): what percent of each
                directory's shards should be loaded: one value for every
                directory, or one per directory. Defaults to 1.0.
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
        paths = [path] if isinstance(path, Path) else list(path)
        if isinstance(percentage, int | float):
            percentages = [float(percentage)] * len(paths)
        else:
            percentages = [float(p) for p in percentage]
        if not paths or len(percentages) != len(paths):
            raise ValueError("Expecting one percentage per directory")

        self.shard_paths: list[Path] = []
        for directory, fraction in zip(paths, percentages, strict=True):
            if not 0.0 < fraction <= 1.0:
                raise ValueError("Percentage must be between 0.0 and 1.0")
            if not directory.is_dir():
                raise ValueError(f"Invalid path {directory}. Expecting a directory.")
            shard_paths = sorted(directory.glob("*.npz"))
            if not shard_paths:
                continue
            random.Random(seed).shuffle(shard_paths)
            max_shards = max(1, int(len(shard_paths) * fraction))
            self.shard_paths.extend(shard_paths[:max_shards])
        if not self.shard_paths:
            raise FileNotFoundError(
                f"No .npz shards found in {', '.join(map(str, paths))}"
            )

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


class PackedPolicyValueDataset(NPZPolicyValueDataset):
    """
    The v2 shards written by :mod:`lucidtree.nn.datasets.build_v2`.

    Each shard holds `X` as bit-packed planes (uint8, one row per position,
    `planes` 0/1 planes of `board_size` x `board_size` before packing), plus `y_policy` and
    `y_value`. Positions are stored in one orientation; with `augment=True`
    every read picks one of the 8 board symmetries at random and transforms
    the planes and the policy target together.

    The value target returned is chosen by `value_target`:

    - ``"outcome"``: ``y_value``, the game result for the side to move
    - ``"search"``: ``y_search_value``, KataGo's search evaluation
    - ``"mix"``: ``value_mix * search + (1 - value_mix) * outcome``

    Shards without ``y_search_value`` (pro-only or older builds) use the outcome
    for it. With `value_komi_range=(low, high)` the value target is NaN for
    KataGo self-play positions (``selfplay`` = 1) whose ``komi`` is outside it;
    pro positions and shards without those arrays are never masked unless
    `mask_pro_komi=True`. The trainer leaves masked positions out of the value loss
    (:func:`lucidtree.nn.evaluate.masked_value_mse`) but still trains the policy
    on them.

    With `soft_policy=True` the policy target is a dense ``(batch, size * size + 1)`` float
    distribution instead of a move index: the search's visit distribution
    (``pi_idx``/``pi_prob``, written by :mod:`lucidtree.selfplay`) where a shard
    has one, else a one-hot of ``y_policy``. With `policy_full_search_only`
    (the default) self-play positions from fast searches (``full_search`` = 0)
    get an all-zero row, which :func:`lucidtree.nn.evaluate.policy_loss` leaves
    out of the policy loss; they still train the value head.
    """

    VALUE_TARGETS = ("outcome", "search", "mix")

    def __init__(
        self,
        path: Path | Sequence[Path],
        percentage: float | Sequence[float] = 1.0,
        shard_cache_size: int = 4,
        seed: int | None = 0,
        *,
        augment: bool = False,
        value_target: str = "outcome",
        value_mix: float = 0.5,
        value_komi_range: tuple[float, float] | None = None,
        mask_pro_komi: bool = False,
        soft_policy: bool = False,
        policy_full_search_only: bool = True,
    ) -> None:
        super().__init__(path, percentage, shard_cache_size, seed)
        if value_target not in self.VALUE_TARGETS:
            raise ValueError(f"value_target must be one of {self.VALUE_TARGETS}")
        self.augment = augment
        self.value_target = value_target
        self.value_mix = value_mix
        self.value_komi_range = value_komi_range
        self.mask_pro_komi = mask_pro_komi
        self.soft_policy = soft_policy
        self.policy_full_search_only = policy_full_search_only
        self.base_seed = 0 if seed is None else seed
        self._rng: np.random.Generator | None = None
        with np.load(self.shard_paths[0]) as data:
            self.planes = int(data["planes"])
            self.board_size = int(data["board_size"])
            self.has_search_value = "y_search_value" in data.files
        self.num_policy_outputs = self.board_size * self.board_size + 1
        # One shard per directory is enough: build_v2 and self-play write one size.
        for shard in {p.parent: p for p in self.shard_paths}.values():
            with np.load(shard) as data:
                if int(data["board_size"]) != self.board_size:
                    raise ValueError(
                        f"{shard} is for {int(data['board_size'])}x"
                        f"{int(data['board_size'])} boards, but {self.shard_paths[0]} "
                        f"is for {self.board_size}x{self.board_size}"
                    )
        self.has_soft_policy = any(_has_array(p, "pi_idx") for p in self.shard_paths)

    def _value_targets(self, data: dict[str, np.ndarray], local: Any) -> np.ndarray:
        """The value targets (float32, NaN = masked) for rows `local` of a shard."""
        outcome = np.asarray(data["y_value"][local], dtype=np.float32)
        if self.value_target == "outcome" or "y_search_value" not in data:
            target = outcome
        else:
            search = np.asarray(data["y_search_value"][local], dtype=np.float32)
            if self.value_target == "search":
                target = search
            else:
                target = self.value_mix * search + (1.0 - self.value_mix) * outcome
        if self.value_komi_range is not None and "komi" in data:
            low, high = self.value_komi_range
            komi = np.asarray(data["komi"][local], dtype=np.float32)
            # NaN komi (see build_v2.equivalent_komi) is out of every range.
            masked = ~((komi >= low) & (komi <= high))
            if not self.mask_pro_komi:
                if "selfplay" in data:
                    masked &= np.asarray(data["selfplay"][local]) == 1
                else:
                    masked[...] = False
            target = np.where(masked, np.nan, target)
        return np.asarray(target, dtype=np.float32)

    def _get_shard(self, shard_id: int) -> dict[str, np.ndarray]:
        if shard_id in self._cache:
            self._cache.move_to_end(shard_id)
            return self._cache[shard_id]
        while len(self._cache) >= self.shard_cache_size:
            self._cache.popitem(last=False)
        with np.load(self.shard_paths[shard_id]) as data:
            arrays = {
                "X": data["X"],
                "y_policy": data["y_policy"],
                "y_value": data["y_value"],
            }
            for key in (
                "y_search_value",
                "komi",
                "selfplay",
                "pi_idx",
                "pi_prob",
                "full_search",
            ):
                if key in data.files:
                    arrays[key] = data[key]
        self._cache[shard_id] = arrays
        return arrays

    def _policy_targets(self, data: dict[str, np.ndarray], local: Any) -> np.ndarray:
        """Dense policy targets (float32, ``(len(local), size * size + 1)``) for rows `local`."""
        y_policy = np.asarray(data["y_policy"][local], dtype=np.int64)
        n = len(y_policy)
        target = np.zeros((n, self.num_policy_outputs), dtype=np.float32)
        if "pi_idx" in data:
            idx = np.asarray(data["pi_idx"][local], dtype=np.int64)
            prob = np.asarray(data["pi_prob"][local], dtype=np.float32)
            rows, slots = np.nonzero(idx >= 0)
            target[rows, idx[rows, slots]] = prob[rows, slots]
        else:
            target[np.arange(n), y_policy] = 1.0
        if self.policy_full_search_only and "full_search" in data:
            fast = np.asarray(data["full_search"][local]) == 0
            target[fast] = 0.0
        return target

    def _generator(self) -> np.random.Generator:
        # Created lazily so each DataLoader worker seeds its own stream
        # instead of inheriting identical copies from the parent process.
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            worker = info.id if info is not None else 0
            self._rng = np.random.default_rng((self.base_seed, worker, os.getpid()))
        return self._rng

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from lucidtree.nn.features_v2 import apply_symmetry, policy_permutations

        if self.soft_policy:
            x, policy, value = self.__getitems__([index])
            return x[0], policy[0], value[0]
        shard_id, local_idx = self.locate(index)
        data = self._get_shard(shard_id)
        size = self.board_size
        bits = np.unpackbits(data["X"][local_idx], count=self.planes * size * size)
        x = bits.reshape(self.planes, size, size)
        y_p = int(data["y_policy"][local_idx])
        if self.augment:
            symmetry = int(self._generator().integers(8))
            x = apply_symmetry(x, symmetry)
            y_p = int(policy_permutations(size)[symmetry][y_p])
        return (
            torch.from_numpy(x.astype(np.float32)),
            torch.tensor(y_p, dtype=torch.int64),
            torch.tensor(
                float(self._value_targets(data, local_idx)), dtype=torch.float32
            ),
        )

    def __getitems__(
        self, indices: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Fetch a whole batch at once, already collated.

        DataLoader calls this instead of `__getitem__` once per sample when
        the dataset defines it. Unpacking and augmenting a batch with a few
        NumPy calls is several times cheaper than doing it per sample and
        then stacking, which leaves the loader workers mostly idle.

        The result is already a batch, so the DataLoader must not collate it
        again: pass ``collate_fn=identity_collate``.
        """
        from lucidtree.nn.features_v2 import apply_symmetry, policy_permutations

        n = len(indices)
        size = self.board_size
        packed = None
        y_policy = np.empty(n, dtype=np.int64)
        soft = (
            np.empty((n, self.num_policy_outputs), dtype=np.float32)
            if self.soft_policy
            else None
        )
        y_value = np.empty(n, dtype=np.float32)
        located = [self.locate(i) for i in indices]
        for shard_id in dict.fromkeys(s for s, _ in located):
            positions = [k for k, (s, _) in enumerate(located) if s == shard_id]
            local = [located[k][1] for k in positions]
            data = self._get_shard(shard_id)
            rows = data["X"][local]
            if packed is None:
                packed = np.empty((n, rows.shape[1]), dtype=np.uint8)
            packed[positions] = rows
            y_policy[positions] = data["y_policy"][local]
            if soft is not None:
                soft[positions] = self._policy_targets(data, local)
            y_value[positions] = self._value_targets(data, local)

        assert packed is not None  # noqa: S101 - indices is non-empty
        bits = np.unpackbits(packed, axis=1, count=self.planes * size * size)
        x = bits.reshape(n, self.planes, size, size)
        if self.augment:
            symmetries = self._generator().integers(8, size=n)
            for symmetry in np.unique(symmetries):
                mask = symmetries == symmetry
                x[mask] = apply_symmetry(x[mask], int(symmetry))
            permutations = policy_permutations(size)
            y_policy = permutations[symmetries, y_policy]
            if soft is not None:
                # Move i of row r lands at permutations[symmetry_r][i].
                moved = np.empty_like(soft)
                moved[np.arange(n)[:, None], permutations[symmetries]] = soft
                soft = moved
        return (
            torch.from_numpy(x.astype(np.float32)),
            torch.from_numpy(soft if soft is not None else y_policy),
            torch.from_numpy(y_value),
        )


def _has_array(path: Path, key: str) -> bool:
    """Whether the `.npz` shard at `path` stores array `key` (no decompression)."""
    with zipfile.ZipFile(path) as zf:
        return f"{key}.npy" in zf.namelist()


def identity_collate(batch: Any) -> Any:
    """`collate_fn` for datasets whose `__getitems__` already returns a batch."""
    return batch
