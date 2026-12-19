"""Training on self-play shards (RL plan phase 2): soft policy targets,
fast-search policy masking, several data directories and --init-from."""

import logging
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from lucidtree.nn.datasets.precomputed_dataset import (
    NUM_POLICY_OUTPUTS,
    PackedPolicyValueDataset,
)
from lucidtree.nn.evaluate import evaluate, policy_loss
from lucidtree.nn.features_v2 import POLICY_PERMUTATIONS, apply_symmetry
from lucidtree.nn.model import ResNetPolicyValueNetwork
from lucidtree.nn.train import main as train_main
from lucidtree.nn.train import parse_args, parse_data_dirs
from lucidtree.selfplay.game import SelfPlayConfig
from lucidtree.selfplay.runner import RunConfig, run

TINY = {"blocks": 1, "channels": 8}


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    torch.manual_seed(0)
    model = ResNetPolicyValueNetwork(**TINY)
    path = tmp_path_factory.mktemp("rl") / "init.pt"
    torch.save(
        {"model_state_dict": model.state_dict(), "model_config": model.config()},
        path,
    )
    return path


@pytest.fixture(scope="module")
def generation(tmp_path_factory: pytest.TempPathFactory, checkpoint: Path) -> Path:
    """A small self-play generation with train/ and val/ (no test/)."""
    out = tmp_path_factory.mktemp("rl") / "gen000"
    config = SelfPlayConfig(
        full_sims=8,
        fast_sims=2,
        full_prob=0.5,
        max_moves=30,
        sample_moves=4,
        top_k=8,
        resign_threshold=0.0,
    )
    run_config = RunConfig(
        model=str(checkpoint),
        out=out,
        games=6,
        workers=1,
        val_fraction=0.5,
        shard_size=16,
    )
    summary = run(run_config, config, log=lambda _: None)
    assert summary["shards"]["train"] > 0 and summary["shards"]["val"] > 0
    return out


def strip_soft_targets(src: Path, dst: Path) -> Path:
    """Copy shards without pi_idx/pi_prob/full_search, like pro/kata1 shards."""
    dst.mkdir(parents=True)
    for shard in sorted(src.glob("*.npz")):
        with np.load(shard) as data:
            arrays = {
                k: data[k]
                for k in data.files
                if k not in ("pi_idx", "pi_prob", "full_search")
            }
        np.savez_compressed(dst / shard.name, **arrays)
    return dst


# -- loss -------------------------------------------------------------------


def test_policy_loss_one_hot_matches_index_targets() -> None:
    torch.manual_seed(0)
    logits = torch.randn(4, NUM_POLICY_OUTPUTS)
    moves = torch.tensor([3, 50, 361, 0])
    one_hot = F.one_hot(moves, NUM_POLICY_OUTPUTS).float()
    for smoothing in (0.0, 0.05):
        hard, n = policy_loss(logits, moves, smoothing)
        soft, m = policy_loss(logits, one_hot, smoothing)
        assert int(n) == int(m) == 4
        assert float(soft) == pytest.approx(float(hard), rel=1e-5)


def test_policy_loss_soft_and_masked_rows() -> None:
    torch.manual_seed(0)
    logits = torch.randn(3, NUM_POLICY_OUTPUTS)
    target = torch.zeros(3, NUM_POLICY_OUTPUTS)
    target[0, [1, 2]] = torch.tensor([0.75, 0.25])
    target[2, 7] = 1.0  # row 1 stays zero: left out
    loss, count = policy_loss(logits, target)
    expected = -(target[[0, 2]] * F.log_softmax(logits[[0, 2]], dim=1)).sum(1).mean()
    assert int(count) == 2
    assert float(loss) == pytest.approx(float(expected), rel=1e-5)
    none, zero = policy_loss(logits, torch.zeros_like(target), 0.05)
    assert int(zero) == 0 and float(none) == 0.0


# -- dataset ----------------------------------------------------------------


def test_soft_targets_follow_visits_and_mask_fast_searches(generation: Path) -> None:
    train = generation / "train"
    plain = PackedPolicyValueDataset(train)
    soft = PackedPolicyValueDataset(train, soft_policy=True)
    assert plain.has_soft_policy and soft.has_soft_policy
    indices = list(range(len(soft)))
    _, moves, _ = plain.__getitems__(indices)
    _, targets, values = soft.__getitems__(indices)
    assert targets.shape == (len(soft), NUM_POLICY_OUTPUTS)

    full = np.concatenate([np.load(s)["full_search"] for s in soft.shard_paths])
    mass = targets.sum(dim=1).numpy()
    assert 0 < full.sum() < len(full)  # both kinds of search were played
    assert np.allclose(mass[full == 1], 1.0, atol=1e-2)
    assert np.all(mass[full == 0] == 0.0)
    # The most-visited move (y_policy) carries the largest probability.
    rows = np.flatnonzero(full == 1)
    picked = targets[rows, moves[rows]]
    assert torch.equal(picked, targets[rows].max(dim=1).values)
    # Value targets are unchanged by the policy option.
    assert torch.equal(values, plain.__getitems__(indices)[2])

    everything = PackedPolicyValueDataset(
        train, soft_policy=True, policy_full_search_only=False
    )
    assert np.allclose(everything.__getitems__(indices)[1].sum(dim=1), 1.0, atol=1e-2)
    x0, t0, _ = soft[rows[0]]
    assert x0.shape[0] == 18 and torch.equal(t0, targets[rows[0]])


def test_soft_targets_are_augmented_with_the_planes(generation: Path) -> None:
    train = generation / "train"
    # Same seed: it also orders the shards, so the rows line up.
    base = PackedPolicyValueDataset(train, soft_policy=True, seed=3)
    aug = PackedPolicyValueDataset(train, soft_policy=True, augment=True, seed=3)
    indices = list(range(len(base)))
    x, target, _ = base.__getitems__(indices)
    x_aug, target_aug, _ = aug.__getitems__(indices)
    used = set()
    for row in range(len(indices)):
        # Symmetric positions can match several symmetries; one must also map
        # the policy target the same way.
        fits = [
            s
            for s in range(8)
            if np.array_equal(x_aug[row].numpy(), apply_symmetry(x[row].numpy(), s))
            and np.array_equal(
                target_aug[row].numpy()[POLICY_PERMUTATIONS[s]], target[row].numpy()
            )
        ]
        assert fits
        used.update(fits)
    assert len(used) > 1  # the rows were not all left as they were


def test_dataset_reads_several_directories(generation: Path, tmp_path: Path) -> None:
    train = generation / "train"
    hard = strip_soft_targets(train, tmp_path / "hard")
    empty = tmp_path / "empty"
    empty.mkdir()
    n = len(PackedPolicyValueDataset(train))
    both = PackedPolicyValueDataset([train, hard, empty], soft_policy=True)
    assert len(both) == 2 * n
    assert both.has_soft_policy
    _, targets, _ = both.__getitems__(list(range(len(both))))
    in_hard = np.concatenate(
        [
            np.full(n_, p.parent == hard)
            for p, n_ in zip(both.shard_paths, both.shard_lengths)
        ]
    )
    # Shards without visit distributions train on a one-hot of the move.
    assert torch.all(targets[torch.from_numpy(in_hard)].sum(dim=1) == 1.0)
    assert not PackedPolicyValueDataset(hard).has_soft_policy

    shards = len(list(train.glob("*.npz")))
    part = PackedPolicyValueDataset([train, hard], [1.0, 1 / shards])
    assert len(part.shard_paths) == shards + 1
    with pytest.raises(FileNotFoundError):
        PackedPolicyValueDataset([empty])
    with pytest.raises(ValueError):
        PackedPolicyValueDataset([train, hard], [1.0])


# -- trainer ----------------------------------------------------------------


def test_parse_data_dirs() -> None:
    dirs, fractions = parse_data_dirs(
        ["data/selfplay/gen000", "data/processed_v3:0.01"]
    )
    assert dirs == [Path("data/selfplay/gen000"), Path("data/processed_v3")]
    assert fractions == [1.0, 0.01]
    assert parse_data_dirs(["C:/odd:name"])[0] == [Path("C:/odd:name")]
    with pytest.raises(SystemExit):
        parse_data_dirs(["data:0"])
    args = parse_args(["--arch", "v3", "--data", "a", "b:0.5"])
    assert args.data == [Path("a"), Path("b")] and args.data_fractions == [1.0, 0.5]
    with pytest.raises(SystemExit):
        parse_args(["--arch", "v3", "--init-from", "x.pt", "--resume"])
    with pytest.raises(SystemExit):
        parse_args(["--data", "a", "b"])  # v1 takes one directory


def test_train_from_checkpoint_on_selfplay_and_mixed_data(
    generation: Path,
    checkpoint: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    other = tmp_path / "other"
    for split in ("train", "val"):
        strip_soft_targets(generation / split, other / split)
    out = tmp_path / "gen001.pt"
    args = [
        "--arch", "v3", "--init-from", str(checkpoint),
        "--data", str(generation), f"{other}:0.5", "--out", str(out),
        "--batch-size", "16", "--device", "cpu", "--warmup-steps", "1",
        "--lr", "1e-4", "--no-plot", "--epochs", "1",
    ]  # fmt: skip
    with caplog.at_level(logging.INFO, logger="training"):
        train_main(args)
    saved = torch.load(out, weights_only=True)
    # The architecture comes from the checkpoint, not --blocks/--channels.
    assert saved["model_config"] == ResNetPolicyValueNetwork(**TINY).config()
    assert saved["init_from"] == str(checkpoint)
    assert "Policy target visit distribution" in caplog.text
    assert "skipping the test evaluation" in caplog.text
    done = [r.getMessage() for r in caplog.records if "policy-masked" in r.getMessage()]
    assert done and "policy-masked 0.0%" not in done[-1]

    # Training moved the weights away from the starting point, a little.
    start = torch.load(checkpoint, weights_only=True)["model_state_dict"]
    changed = [
        k
        for k, v in saved["model_state_dict"].items()
        if v.is_floating_point() and not torch.equal(v, start[k])
    ]
    assert changed

    # The validation loss is the one training minimizes, on soft targets.
    model = ResNetPolicyValueNetwork(**TINY)
    model.load_state_dict(saved["model_state_dict"])
    val = PackedPolicyValueDataset(generation / "val", soft_policy=True)
    from torch.utils.data import DataLoader

    from lucidtree.nn.datasets.precomputed_dataset import identity_collate

    loader = DataLoader(val, batch_size=16, collate_fn=identity_collate)
    loss, acc1, acc5 = evaluate(model, loader, torch.device("cpu"))
    assert np.isfinite(loss) and 0.0 <= acc1 <= acc5 <= 1.0

    # --resume keeps the lineage.
    caplog.clear()
    train_main(
        [a for a in args if a not in ("--init-from", str(checkpoint))]
        + ["--resume", "--blocks", "1", "--channels", "8"]
    )
    assert torch.load(out, weights_only=True)["init_from"] == str(checkpoint)


def test_init_from_rejects_other_planes(tmp_path: Path, generation: Path) -> None:
    from lucidtree.nn.model import PolicyValueNetwork

    v1 = tmp_path / "v1.pt"
    torch.save({"model_state_dict": PolicyValueNetwork().state_dict()}, v1)
    with pytest.raises(SystemExit):
        train_main(
            [
                "--arch", "v3", "--init-from", str(v1), "--data", str(generation),
                "--out", str(tmp_path / "x.pt"), "--device", "cpu", "--no-plot",
                "--epochs", "1",
            ]
        )  # fmt: skip


def test_data_dir_without_training_shards_is_an_error(
    generation: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    common = [
        "--arch", "v3", "--out", str(tmp_path / "x.pt"), "--device", "cpu",
        "--no-plot", "--epochs", "1", "--blocks", "1", "--channels", "8",
    ]  # fmt: skip
    with pytest.raises(SystemExit, match="processed_v3"):
        train_main(
            [*common, "--data", str(generation), f"{tmp_path}/processed_v3:0.01"]
        )
    with caplog.at_level(logging.INFO, logger="training"):
        train_main([*common, "--data", str(generation), "--batch-size", "16"])
    assert f"Train positions from {generation / 'train'}:" in caplog.text
