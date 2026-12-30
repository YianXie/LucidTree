"""
Supervised training on precomputed shards.

    # v3 (recommended): the v2 network trained on pro + KataGo kata1 shards
    uv run python -m lucidtree.nn.train --arch v3 --epochs 5

    # v2: residual net on the v2 planes, pro games only, cosine LR schedule
    uv run python -m lucidtree.nn.train --arch v2 --epochs 20

    # v1, as before (resume from models/v1.pt with --resume)
    uv run python -m lucidtree.nn.train

    # RL (plan phase 2): fine-tune v3 on a self-play generation plus 1% of the
    # v3 shards, with the search's visit distributions as policy targets
    uv run python -m lucidtree.nn.train --arch v3 --init-from models/v3.pt \
        --data data/selfplay/gen000 data/processed_v3:0.01 --out models/gen001.pt \
        --lr 2e-4 --warmup-steps 200 --epochs 2

Runs on CUDA, Apple-silicon GPUs (MPS) or CPU (`--device auto` picks the
first available). See `--help` for every option.
"""

import argparse
import datetime
import logging
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from matplotlib.ticker import EngFormatter
from torch.utils.data import DataLoader

from lucidtree.common.logging import setup_logger
from lucidtree.common.paths import get_project_root
from lucidtree.constants import BOARD_SIZE, INFINITY
from lucidtree.nn.datasets.precomputed_dataset import (
    NPZPolicyValueDataset,
    PackedPolicyValueDataset,
    ShardBlockSampler,
    identity_collate,
)
from lucidtree.nn.evaluate import (
    LABEL_SMOOTHING,
    LAMBDA_VALUE,
    evaluate,
    masked_value_mse,
    policy_loss,
)
from lucidtree.nn.model import (
    PolicyValueModel,
    PolicyValueNetwork,
    ResNetPolicyValueNetwork,
    build_model,
)


def _get_device(name: str = "auto") -> torch.device:
    """
    Resolve a device name; "auto" picks CUDA, then Apple's MPS, then CPU.
    """
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class NonFiniteLossError(FloatingPointError):
    """Training produced a NaN or inf loss."""


device = _get_device()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[Any],
    optim: torch.optim.Optimizer,
    *,
    epoch: int,
    logger: logging.Logger,
    device: torch.device = device,
    lambda_value: float = LAMBDA_VALUE,
    label_smoothing: float = LABEL_SMOOTHING,
    gradient_accumulation_steps: int = 1,
    scaler: torch.amp.GradScaler | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    autocast_dtype: torch.dtype | None = None,
    log_every: int = 200,
) -> float:
    """
    Train the model for one epoch

    Args:
        model (nn.Module): the model to train on
        loader (DataLoader[Any]): the DataLoader
        optim (torch.optim.Optimizer): the optimizer
        epoch (int): the current epoch count
        logger (logging.Logger): the logger to log outputs
        device (torch.device, optional): the device type (e.g, cuda or cpu). Defaults to default_device.
        lambda_value (float, optional): the lambda value to be multiplied to the value loss. Defaults to 0.5.
        label_smoothing (float, optional): the label smoothing value for cross_entropy loss. Defaults to 0.05.
        gradient_accumulation_steps (int, optional): accumulate gradients over this many batches before stepping.
            Use > 1 to reduce peak GPU memory (smaller effective batch per step). Defaults to 1.
        scaler (torch.amp.GradScaler | None, optional): loss scaler for fp16. Defaults
            to one that is enabled only when autocasting to float16 on CUDA.
        scheduler (LRScheduler | None, optional): stepped once per optimizer step.
        autocast_dtype (torch.dtype | None, optional): mixed-precision dtype
            (float16 on CUDA, bfloat16 on MPS), or None for full float32.
            Defaults to float16 on CUDA, None elsewhere.
        log_every (int, optional): log loss, throughput and the share of time
            spent waiting for data every this many batches. Defaults to 200.

    Returns:
        float: the average loss over the batches processed

    Raises:
        NonFiniteLossError: if the loss or the policy logits become NaN/inf.
            The offending batch is not back-propagated.
    """
    if autocast_dtype is None and device.type == "cuda":
        autocast_dtype = torch.float16
    if scaler is None:
        scaler = torch.amp.GradScaler(
            device.type,
            enabled=device.type == "cuda" and autocast_dtype == torch.float16,
        )

    model.train()
    total = 0.0
    optim.zero_grad(set_to_none=True)
    pending_step = False
    processed = 0

    logger.info(
        "Epoch %d started. Total batches: %d (grad accum steps: %d).",
        epoch,
        len(loader),
        gradient_accumulation_steps,
    )
    # Throughput accounting. "Waiting" is time blocked on the DataLoader; the
    # rest is the training step itself (the finiteness check below syncs with
    # the device every batch, so step time includes the GPU's work).
    window_start = time.perf_counter()
    step_end = window_start
    window_wait = 0.0
    window_samples = 0
    # Positions left out of the value loss (NaN value target; see
    # PackedPolicyValueDataset's value_komi_range).
    seen_positions = 0
    masked_positions = 0
    # Positions left out of the policy loss (self-play fast searches).
    policy_masked = 0
    for idx, batch in enumerate(loader):
        window_wait += time.perf_counter() - step_end
        x, y_policy, y_value = batch
        window_samples += x.shape[0]
        x = x.to(device, non_blocking=True)
        y_policy = y_policy.to(device, non_blocking=True)
        y_value = y_value.to(device, non_blocking=True)

        with torch.amp.autocast(
            device.type,
            enabled=autocast_dtype is not None,
            dtype=autocast_dtype or torch.float16,
        ):
            policy_logits, value = model(x)
            p_loss, policy_count = policy_loss(
                policy_logits, y_policy, label_smoothing=label_smoothing
            )
            value_loss, value_count = masked_value_mse(value, y_value)
            loss = (p_loss + lambda_value * value_loss) / gradient_accumulation_steps

        # isfinite catches inf as well as NaN (fp16 autocast overflows to inf).
        if not torch.isfinite(loss) or not torch.isfinite(policy_logits).all():
            logger.error("Non-finite loss or logits at epoch %d, batch %d", epoch, idx)
            raise NonFiniteLossError(f"non-finite loss at epoch {epoch}, batch {idx}")

        scaler.scale(loss).backward()
        pending_step = True

        if (idx + 1) % gradient_accumulation_steps == 0:
            scaler.step(optim)
            scaler.update()
            optim.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()
            pending_step = False

        total += float(loss.item()) * gradient_accumulation_steps
        processed += 1
        seen_positions += x.shape[0]
        masked_positions += x.shape[0] - int(value_count)
        policy_masked += x.shape[0] - int(policy_count)
        step_end = time.perf_counter()

        if (idx + 1) % log_every == 0:
            elapsed = step_end - window_start
            logger.info(
                "Epoch %d | batch %d/%d | loss %.4f | %.0f samples/s | "
                "waiting for data %.0f%% | value-masked %.1f%% | "
                "policy-masked %.1f%%",
                epoch,
                idx + 1,
                len(loader),
                total / processed,
                window_samples / max(elapsed, 1e-9),
                100.0 * window_wait / max(elapsed, 1e-9),
                100.0 * masked_positions / max(1, seen_positions),
                100.0 * policy_masked / max(1, seen_positions),
            )
            window_start, window_wait, window_samples = step_end, 0.0, 0

    if pending_step:
        scaler.step(optim)
        scaler.update()
        optim.zero_grad(set_to_none=True)
        if scheduler is not None:
            scheduler.step()

    logger.info(
        "Epoch %d done | %d positions | value-masked %.1f%% | policy-masked %.1f%%",
        epoch,
        seen_positions,
        100.0 * masked_positions / max(1, seen_positions),
        100.0 * policy_masked / max(1, seen_positions),
    )
    return total / max(1, processed)


def plot_history(history: dict[str, list[float]], *, title: str, path: Path) -> None:
    """
    Save the training curves against cumulative training positions seen.

    The x-axis is ``history["samples_seen"]`` (positions, i.e. batches times
    batch size) rather than the epoch number, so runs on datasets of
    different sizes line up by how much training they actually did.
    """
    xs = history["samples_seen"]
    fig, ax = plt.subplots()
    for key, label in (
        ("train_losses", "Train Losses"),
        ("val_losses", "Validation Losses"),
        ("val_acc1s", "Validation Accuracy (top 1)"),
        ("val_acc5s", "Validation Accuracy (top 5)"),
    ):
        ax.plot(xs, history[key], marker="o", markersize=3, label=label)
    ax.xaxis.set_major_formatter(EngFormatter())  # 2M, 500k, ...
    ax.set_xlabel("Training positions seen")
    ax.set_ylabel("Losses/Accuracy")
    ax.set_title(title)
    ax.legend()
    fig.savefig(path, dpi=300)
    plt.close(fig)


# -- configuration ---------------------------------------------------------

# Per-architecture defaults for options left unset on the command line. v1's
# reproduce the original script; v2's follow the recommendations in the PR
# that introduced it (higher peak LR with warmup and cosine decay).
ARCH_DEFAULTS: dict[str, dict[str, Any]] = {
    "v1": {
        "data": "data/processed_v1",
        "out": "models/v1.pt",
        "lr": 2.8e-4,
        "schedule": "constant",
        "warmup_steps": 0,
        "epochs": 10,
    },
    "v2": {
        "data": "data/processed_v2",
        "out": "models/v2.pt",
        "lr": 1e-3,
        "schedule": "cosine",
        "warmup_steps": 1000,
        "epochs": 10,
    },
    # v3 = the v2 network (same architecture and planes) trained on the combined
    # pro + KataGo kata1 shards; ~7x more positions, so fewer epochs.
    "v3": {
        "data": "data/processed_v3",
        "out": "models/v3.pt",
        "lr": 1e-3,
        "schedule": "cosine",
        "warmup_steps": 1000,
        "epochs": 5,
    },
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m lucidtree.nn.train", description="Train a LucidTree network."
    )
    parser.add_argument(
        "--arch",
        choices=tuple(ARCH_DEFAULTS),
        default="v1",
        help="model version: v1 (plain CNN), v2 (ResNet, pro games), "
        "v3 (v2 network on pro + kata1 data); see MODEL_VERSIONS.md",
    )
    parser.add_argument(
        "--data",
        nargs="+",
        default=None,
        metavar="DIR[:FRACTION]",
        help="shard directory with train/val/test (v1: data/processed_v1, "
        "v2: data/processed_v2, v3: data/processed_v3). v2/v3 take several, "
        "read as one dataset; DIR:0.01 uses 1%% of that directory's shards "
        "(e.g. a self-play generation plus a slice of data/processed_v3). A "
        "directory without a split (self-play has no test/) adds nothing to it",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="best-checkpoint path (v1: models/v1.pt, v2: models/v2.pt, "
        "v3: models/v3.pt)",
    )
    parser.add_argument(
        "--resume", action="store_true", help="continue from the --out checkpoint"
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        metavar="CHECKPOINT",
        help="start from this checkpoint's weights and architecture (e.g. "
        "models/v3.pt) with a fresh optimizer, LR schedule and history; "
        "--blocks/--channels are ignored. Not with --resume",
    )
    parser.add_argument(
        "--epochs", type=int, default=None, help="default: 10 (v1, v2), 5 (v3)"
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=None, help="peak learning rate")
    parser.add_argument("--weight-decay", type=float, default=2e-4)
    parser.add_argument("--schedule", choices=("constant", "cosine"), default=None)
    parser.add_argument(
        "--warmup-steps", type=int, default=None, help="linear LR warmup steps"
    )
    parser.add_argument(
        "--min-lr-ratio",
        type=float,
        default=0.02,
        help="cosine schedule floor, as a fraction of the peak LR",
    )
    parser.add_argument("--blocks", type=int, default=6, help="v2 residual blocks")
    parser.add_argument("--channels", type=int, default=128, help="v2 trunk width")
    parser.add_argument(
        "--device", default="auto", help="auto, cuda, mps or cpu (default: auto)"
    )
    parser.add_argument(
        "--amp",
        choices=("auto", "on", "off"),
        default="auto",
        help="mixed precision: fp16 on CUDA, bf16 on MPS. auto = on for CUDA only",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="DataLoader worker processes (default: CPU cores - 2, at most 8, on a "
        "GPU; 0 on CPU)",
    )
    parser.add_argument(
        "--data-fraction",
        type=float,
        default=1.0,
        help="fraction of shards to use (for quick trial runs)",
    )
    parser.add_argument(
        "--shard-cache",
        type=int,
        default=4,
        help="shards each loader worker keeps decompressed and shuffles together "
        "(default 4). Batches only mix positions from that many shards, so with "
        "several --data directories raise it towards the total shard count (each "
        "shard costs ~50 MB per worker) to mix the sources evenly",
    )
    parser.add_argument(
        "--value-target",
        choices=PackedPolicyValueDataset.VALUE_TARGETS,
        default=None,
        help="v2 value target: outcome (game result), search (KataGo's search "
        "value) or mix. Default: mix when the shards have search values, else "
        "outcome",
    )
    parser.add_argument(
        "--value-mix",
        type=float,
        default=0.5,
        help="weight of the search value in --value-target mix (default 0.5)",
    )
    parser.add_argument(
        "--value-komi-range",
        type=float,
        nargs=2,
        default=(7.0, 7.5),
        metavar=("LOW", "HIGH"),
        help="v2: train the value head only on KataGo self-play positions with "
        "komi in [LOW, HIGH] (pro positions always train it unless "
        "--mask-pro-komi); the policy uses every position. Pass -inf inf to turn "
        "the mask off (default: 7.0 7.5)",
    )
    parser.add_argument(
        "--soft-policy",
        choices=("auto", "on", "off"),
        default="auto",
        help="v2: train the policy on the search's visit distribution where the "
        "shards have one (self-play), a one-hot of the played move elsewhere. "
        "auto = on when any training shard has visit distributions",
    )
    parser.add_argument(
        "--policy-all-searches",
        action="store_true",
        help="also train the policy on self-play positions from fast (playout "
        "cap) searches; by default only full searches train it",
    )
    parser.add_argument(
        "--mask-pro-komi",
        action="store_true",
        help="apply --value-komi-range to pro games too",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--plot",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="save a training-curve figure under figures/ (default: on)",
    )
    args = parser.parse_args(argv)

    for key, value in ARCH_DEFAULTS[args.arch].items():
        if getattr(args, key) is None:
            setattr(args, key, [value] if key == "data" else value)
    args.out = Path(args.out)
    args.data, args.data_fractions = parse_data_dirs(args.data)
    if args.arch == "v1" and len(args.data) > 1:
        parser.error("v1 trains on one --data directory")
    if args.init_from is not None and args.resume:
        parser.error("--init-from starts a new run; --resume continues --out")
    return args


def parse_data_dirs(specs: list[str]) -> tuple[list[Path], list[float]]:
    """
    Split ``DIR`` / ``DIR:FRACTION`` arguments into directories and fractions.

    Raises:
        SystemExit: if a fraction is not a number in (0, 1]
    """
    dirs: list[Path] = []
    fractions: list[float] = []
    for spec in specs:
        directory, sep, fraction = str(spec).rpartition(":")
        if not sep or not directory:
            directory, fraction = str(spec), "1"
        try:
            value = float(fraction)
        except ValueError:
            directory, value = str(spec), 1.0  # a ':' that is part of the path
        if not 0.0 < value <= 1.0:
            raise SystemExit(f"--data {spec}: the fraction must be in (0, 1]")
        dirs.append(Path(directory))
        fractions.append(value)
    return dirs, fractions


def make_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    schedule: str,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    """
    A per-optimizer-step LR multiplier: linear warmup over `warmup_steps`, then
    either constant or a cosine decay to `min_lr_ratio` at `total_steps`.
    """

    def factor(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        if schedule == "constant":
            return 1.0
        span = max(1, total_steps - warmup_steps)
        progress = min(1.0, (step - warmup_steps) / span)
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def build_training_model(args: argparse.Namespace) -> PolicyValueModel:
    if args.arch == "v1":
        return PolicyValueNetwork()
    return ResNetPolicyValueNetwork(blocks=args.blocks, channels=args.channels)


def _split_dirs(args: argparse.Namespace, split: str) -> tuple[list[Path], list[float]]:
    """The --data directories that hold shards for `split`, with their fractions."""
    dirs: list[Path] = []
    fractions: list[float] = []
    for directory, fraction in zip(args.data, args.data_fractions, strict=True):
        path = directory / split
        if path.is_dir() and any(path.glob("*.npz")):
            dirs.append(path)
            fractions.append(fraction * args.data_fraction)
    return dirs, fractions


def load_datasets(
    args: argparse.Namespace,
) -> tuple[NPZPolicyValueDataset, NPZPolicyValueDataset, NPZPolicyValueDataset | None]:
    """
    The train, val and test sets; test is None when no --data directory has one.

    Raises:
        SystemExit: if there are no training or validation shards
    """
    if args.arch == "v1":
        train, val, test = (
            NPZPolicyValueDataset(args.data[0] / split / "19x19", args.data_fraction)
            for split in ("train", "val", "test")
        )
        return train, val, test
    splits = {split: _split_dirs(args, split) for split in ("train", "val", "test")}
    # Every --data directory must add training data: a mistyped or missing
    # directory would otherwise just shrink the mix without a word.
    missing = [d / "train" for d in args.data if d / "train" not in splits["train"][0]]
    if missing:
        names = ", ".join(map(str, missing))
        raise SystemExit(f"No training shards (*.npz) in {names}")
    if not splits["val"][0]:
        names = ", ".join(str(d / "val") for d in args.data)
        raise SystemExit(f"No val shards in {names}")
    probe = PackedPolicyValueDataset(*splits["train"])
    logger = logging.getLogger("training")
    for directory in splits["train"][0]:
        count = sum(
            n
            for p, n in zip(probe.shard_paths, probe.shard_lengths, strict=True)
            if p.parent == directory
        )
        logger.info("Train positions from %s: %d", directory, count)
    if args.value_target is None:
        args.value_target = "mix" if probe.has_search_value else "outcome"
    if args.soft_policy == "auto":
        args.soft_policy = "on" if probe.has_soft_policy else "off"
    options: dict[str, Any] = {
        "value_target": args.value_target,
        "value_mix": args.value_mix,
        "value_komi_range": tuple(args.value_komi_range),
        "mask_pro_komi": args.mask_pro_komi,
        "soft_policy": args.soft_policy == "on",
        "policy_full_search_only": not args.policy_all_searches,
        "shard_cache_size": args.shard_cache,
    }
    train = PackedPolicyValueDataset(
        *splits["train"], seed=args.seed, augment=True, **options
    )
    val = PackedPolicyValueDataset(*splits["val"], **options)
    test = (
        PackedPolicyValueDataset(*splits["test"], **options)
        if splits["test"][0]
        else None
    )
    return train, val, test


def load_initial_model(args: argparse.Namespace) -> PolicyValueModel:
    """
    The --init-from checkpoint's network with its weights (no optimizer state).

    Raises:
        SystemExit: if the checkpoint's input planes do not match --arch's data
    """
    root = get_project_root()
    path = args.init_from if args.init_from.is_absolute() else root / args.init_from
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(checkpoint.get("model_config"))
    expected = "v1" if args.arch == "v1" else "v2"
    if model.feature_set != expected:
        raise SystemExit(
            f"{path} expects {model.feature_set} planes, but --arch {args.arch} "
            f"trains on {expected} shards"
        )
    model.load_state_dict(checkpoint["model_state_dict"])
    return model


def resolve_autocast(amp: str, device: torch.device) -> torch.dtype | None:
    if amp == "off" or (amp == "auto" and device.type != "cuda"):
        return None
    if device.type == "cuda":
        return torch.float16
    if device.type == "mps":
        return torch.bfloat16
    return torch.bfloat16  # CPU autocast supports bfloat16


def save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    """Write a checkpoint atomically (a crash mid-write keeps the old file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    root = get_project_root()
    logger = setup_logger(name="training", log_file="training.log", level=logging.INFO)
    args.data = [d if d.is_absolute() else root / d for d in args.data]
    out_path = args.out if args.out.is_absolute() else root / args.out

    start_time = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    train_device = _get_device(args.device)
    autocast_dtype = resolve_autocast(args.amp, train_device)
    on_gpu = train_device.type in ("cuda", "mps")
    # On a GPU the loader workers only unpack and augment batches, which is
    # cheap with PackedPolicyValueDataset.__getitems__; a few cores suffice.
    default_workers = min(8, max(2, (os.cpu_count() or 4) - 2)) if on_gpu else 0
    workers = args.workers if args.workers is not None else default_workers

    model = build_training_model(args)
    if args.init_from is not None:
        model = load_initial_model(args)
    model = model.to(train_device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    logger.info("Arguments: %s", vars(args))
    logger.info(
        "Device %s | autocast %s | %d parameters | model %s",
        train_device,
        autocast_dtype,
        sum(p.numel() for p in model.parameters()),
        model.config(),
    )

    train_dataset, val_dataset, test_dataset = load_datasets(args)
    logger.info(
        "Positions: train %d | val %d | test %s",
        len(train_dataset),
        len(val_dataset),
        len(test_dataset) if test_dataset is not None else "none",
    )
    board_size = (
        train_dataset.board_size
        if isinstance(train_dataset, PackedPolicyValueDataset)
        else BOARD_SIZE
    )
    if args.arch != "v1":
        logger.info("Board size %dx%d", board_size, board_size)
        logger.info(
            "Value target %s (mix %.2f) | value head trained on komi %s-%s",
            args.value_target,
            args.value_mix,
            *args.value_komi_range,
        )
        logger.info(
            "Policy target %s | fast-search positions %s",
            "visit distribution" if args.soft_policy == "on" else "played move",
            "train it" if args.policy_all_searches else "left out",
        )

    def loader(dataset: NPZPolicyValueDataset, sampler: Any = None) -> DataLoader[Any]:
        return DataLoader[Any](
            dataset,
            batch_size=args.batch_size,
            sampler=sampler,
            shuffle=False,
            num_workers=workers,
            prefetch_factor=4 if workers > 0 else None,
            pin_memory=train_device.type == "cuda",
            persistent_workers=workers > 0,
            # Packed datasets return whole batches from __getitems__.
            collate_fn=identity_collate
            if isinstance(dataset, PackedPolicyValueDataset)
            else None,
        )

    # Shuffle within blocks of shards rather than globally: a global shuffle
    # would decompress a whole shard for nearly every sample.
    train_sampler = ShardBlockSampler(train_dataset, seed=args.seed)
    train_loader = loader(train_dataset, train_sampler)
    val_loader = loader(val_dataset)

    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    scheduler = make_scheduler(
        optimizer,
        schedule=args.schedule,
        total_steps=steps_per_epoch * args.epochs,
        warmup_steps=args.warmup_steps,
        min_lr_ratio=args.min_lr_ratio,
    )
    scaler = torch.amp.GradScaler(
        train_device.type,
        enabled=train_device.type == "cuda" and autocast_dtype == torch.float16,
    )

    history: dict[str, list[float]] = {
        "train_losses": [],
        "val_losses": [],
        "val_acc1s": [],
        "val_acc5s": [],
        # Cumulative training positions seen at the end of each epoch: the
        # plot's x-axis, since epochs grow with the dataset.
        "samples_seen": [],
    }
    best_val_loss = INFINITY
    epoch = 0
    # Where the weights started (kept across --resume): the RL lineage.
    init_from = str(args.init_from) if args.init_from is not None else None
    if args.resume:
        checkpoint = torch.load(out_path, map_location=train_device, weights_only=True)
        saved_config = checkpoint.get("model_config") or {"arch": "v1"}
        if saved_config != model.config():
            raise SystemExit(
                f"{out_path} holds {saved_config}, not {model.config()}; "
                "pass matching --arch/--blocks/--channels or a different --out"
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        best_val_loss = checkpoint["best_val_loss"]
        epoch = checkpoint["epoch"] + 1
        init_from = checkpoint.get("init_from")
        for key in history:
            history[key] = list(checkpoint.get(key, []))
        if len(history["samples_seen"]) < len(history["train_losses"]):
            # Checkpoints from before samples_seen was recorded: assume each
            # earlier epoch was the size of today's training set.
            logger.warning(
                "%s has no samples_seen; estimating it from the current "
                "training set size (%d positions per epoch)",
                out_path,
                len(train_dataset),
            )
            history["samples_seen"] = [
                (i + 1) * len(train_dataset)
                for i in range(len(history["train_losses"]))
            ]
        train_sampler.epoch = epoch
        logger.info("Resumed from %s at epoch %d", out_path, epoch)

    first_epoch = epoch
    while epoch < first_epoch + args.epochs:
        try:
            train_loss = train_one_epoch(
                model,
                train_loader,
                optimizer,
                device=train_device,
                epoch=epoch,
                logger=logger,
                gradient_accumulation_steps=args.grad_accum,
                scaler=scaler,
                scheduler=scheduler,
                autocast_dtype=autocast_dtype,
            )
        except KeyboardInterrupt:
            logger.info("Training stopped by user at epoch %d", epoch)
            break
        except NonFiniteLossError:
            # Weights may already be unstable; keep the best checkpoint saved
            # so far rather than evaluating or saving this epoch.
            logger.error("Training stopped at epoch %d: non-finite loss", epoch)
            break

        val_loss, val_acc1, val_acc5 = evaluate(model, val_loader, device=train_device)
        history["train_losses"].append(train_loss)
        history["val_losses"].append(val_loss)
        history["val_acc1s"].append(val_acc1)
        history["val_acc5s"].append(val_acc5)
        # A completed epoch visits every training position exactly once.
        previous = history["samples_seen"][-1] if history["samples_seen"] else 0
        history["samples_seen"].append(previous + len(train_dataset))
        logger.info(
            "Epoch %d | samples %d | train_loss %.4f | val_loss %.4f | "
            "val_acc1 %.4f | val_acc5 %.4f | lr %.2e",
            epoch,
            int(history["samples_seen"][-1]),
            train_loss,
            val_loss,
            val_acc1,
            val_acc5,
            optimizer.param_groups[0]["lr"],
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                out_path,
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model.config(),
                    "board_size": board_size,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "batch_size": args.batch_size,
                    "epoch": epoch,
                    "best_val_loss": best_val_loss,
                    "init_from": init_from,
                    **history,
                },
            )
            logger.info("Saved new best checkpoint to %s", out_path)
        epoch += 1

    if out_path.exists():
        checkpoint = torch.load(out_path, map_location=train_device, weights_only=True)
        model = build_model(checkpoint.get("model_config")).to(train_device)
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        logger.warning("No checkpoint saved; testing the last epoch's model.")
    if test_dataset is not None:
        test_loss, test_acc1, test_acc5 = evaluate(
            model, loader(test_dataset), device=train_device
        )
        logger.info(
            "TEST | loss = %.4f | acc1 = %.4f | acc5 = %.4f",
            test_loss,
            test_acc1,
            test_acc5,
        )
    else:
        logger.info("No test shards in --data; skipping the test evaluation.")

    duration = time.perf_counter() - start_time
    logger.info(
        "Total training time: %d seconds, or %s",
        duration,
        str(datetime.timedelta(seconds=duration)),
    )

    if args.plot and history["train_losses"]:
        (root / "figures").mkdir(exist_ok=True)
        plot_history(
            history,
            title=f"Training Overview ({args.arch})",
            path=root / f"figures/{datetime.datetime.now()}.png",
        )
    logger.info("Training end")


if __name__ == "__main__":
    main()
