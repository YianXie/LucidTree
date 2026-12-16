"""
Cross-game batched evaluation: game threads run the unmodified search against
a BatchedModel, and a BatchEvaluator answers them in batches.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from lucidtree.nn.model import ResNetPolicyValueNetwork
from lucidtree.selfplay.batching import BatchedModel, BatchEvaluator
from lucidtree.selfplay.game import SelfPlayConfig, make_picker, play_game
from lucidtree.selfplay.runner import RunConfig, run

TINY = {"blocks": 1, "channels": 16}
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def tiny_model() -> ResNetPolicyValueNetwork:
    torch.manual_seed(0)
    return ResNetPolicyValueNetwork(**TINY).eval()


def fast_config(**overrides: object) -> SelfPlayConfig:
    settings: dict = {
        "full_sims": 8,
        "fast_sims": 2,
        "max_moves": 24,
        "sample_moves": 4,
        "top_k": 8,
        "resign_threshold": 0.0,
    }
    settings.update(overrides)
    return SelfPlayConfig(**settings)  # type: ignore[arg-type]


def _play(model: object, seed: int = 0):
    config = fast_config()
    np.random.seed(seed)
    picker = make_picker(model, CPU, config, seed=seed)
    return play_game(picker, config, np.random.default_rng(seed))


def test_one_game_through_the_evaluator_is_the_same_game(
    tiny_model: ResNetPolicyValueNetwork,
) -> None:
    direct = _play(tiny_model)
    evaluator = BatchEvaluator(tiny_model, CPU)
    evaluator.register()
    try:
        batched = _play(BatchedModel(evaluator).eval())
    finally:
        evaluator.unregister()
        evaluator.close()

    assert batched.moves == direct.moves
    assert batched.root_value == direct.root_value
    for a, b in zip(batched.pi_prob, direct.pi_prob, strict=True):
        assert np.array_equal(a, b)
    stats = evaluator.stats()
    assert stats["mean_batch"] == 1.0
    assert stats["evaluations"] == direct.nn_evaluations - direct.nn_cache_hits


def test_threads_are_answered_in_batches_with_their_own_rows(
    tiny_model: ResNetPolicyValueNetwork,
) -> None:
    threads_n, rounds = 6, 5
    torch.manual_seed(1)
    inputs = torch.rand(threads_n, rounds, 1, 18, 19, 19)
    with torch.inference_mode():
        expected_logits, expected_value = tiny_model(inputs.reshape(-1, 18, 19, 19))
    expected_logits = expected_logits.reshape(threads_n, rounds, -1)
    expected_value = expected_value.reshape(threads_n, rounds)

    evaluator = BatchEvaluator(tiny_model, CPU)
    model = BatchedModel(evaluator).eval()
    assert model.feature_set == tiny_model.feature_set
    assert model.config() == tiny_model.config()
    assert list(model.parameters()) == []
    failures: list[str] = []
    start = threading.Barrier(threads_n)

    def worker(index: int) -> None:
        evaluator.register()
        try:
            start.wait()
            for r in range(rounds):
                logits, value = model(inputs[index, r])
                if logits.shape != (1, 362) or value.shape != (1,):
                    failures.append(f"shapes {logits.shape} {value.shape}")
                if not torch.allclose(logits[0], expected_logits[index, r], atol=1e-5):
                    failures.append(f"thread {index} round {r}: wrong logits")
                if not torch.allclose(value[0], expected_value[index, r], atol=1e-5):
                    failures.append(f"thread {index} round {r}: wrong value")
        finally:
            evaluator.unregister()

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(threads_n)]
    began = time.monotonic()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    evaluator.close()

    assert failures == []
    stats = evaluator.stats()
    assert stats["evaluations"] == threads_n * rounds
    assert stats["mean_batch"] > 1.0
    # Never fell back on max_wait (5 s) to form a batch.
    assert time.monotonic() - began < 4.0


def test_max_batch_caps_a_batch(tiny_model: ResNetPolicyValueNetwork) -> None:
    evaluator = BatchEvaluator(tiny_model, CPU, max_batch=2)
    model = BatchedModel(evaluator)

    def worker() -> None:
        evaluator.register()
        try:
            for _ in range(3):
                model(torch.rand(1, 18, 19, 19))
        finally:
            evaluator.unregister()

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    evaluator.close()
    assert evaluator.evaluations == 12
    assert evaluator.batches >= 6


def test_a_paused_thread_does_not_hold_up_the_others(
    tiny_model: ResNetPolicyValueNetwork,
) -> None:
    evaluator = BatchEvaluator(tiny_model, CPU)
    model = BatchedModel(evaluator)
    evaluator.register()  # this thread: registered, like a game thread
    release = threading.Event()
    paused = threading.Event()

    def scorer() -> None:
        evaluator.register()
        with evaluator.paused():
            paused.set()
            release.wait(timeout=60)
        evaluator.unregister()

    other = threading.Thread(target=scorer)
    other.start()
    assert paused.wait(timeout=10)
    began = time.monotonic()
    model(torch.rand(1, 18, 19, 19))
    assert time.monotonic() - began < 10.0
    release.set()
    other.join(timeout=10)
    evaluator.unregister()
    evaluator.close()


def test_a_failing_network_fails_the_waiting_games() -> None:
    class Broken(ResNetPolicyValueNetwork):
        def forward(self, x: torch.Tensor):  # type: ignore[override]
            raise ValueError("boom")

    evaluator = BatchEvaluator(Broken(**TINY).eval(), CPU)
    evaluator.register()
    with pytest.raises(RuntimeError, match="batched evaluation failed"):
        BatchedModel(evaluator)(torch.rand(1, 18, 19, 19))
    evaluator.unregister()
    evaluator.close()
    with pytest.raises(RuntimeError, match="closed"):
        evaluator.evaluate(torch.rand(1, 18, 19, 19))


def test_run_with_concurrent_games(tmp_path: Path, tiny_model) -> None:
    checkpoint = tmp_path / "tiny.pt"
    torch.save(
        {
            "model_state_dict": tiny_model.state_dict(),
            "model_config": tiny_model.config(),
        },
        checkpoint,
    )
    out = tmp_path / "gen"
    config = RunConfig(
        model=str(checkpoint),
        out=out,
        games=5,
        workers=1,
        val_fraction=0.0,
        concurrent_games=3,
    )
    summary = run(config, fast_config(), log=lambda _: None)
    assert summary["games"] == 5
    assert summary["errors"] == []
    assert summary["concurrent_games"] == 3
    assert summary["mean_batch_size"] > 1.0
    assert len((out / "games.jsonl").read_text().splitlines()) == 5
    assert json.loads((out / "summary.json").read_text())["mean_batch_size"] > 1.0


def test_run_rejects_zero_concurrent_games(tmp_path: Path) -> None:
    config = RunConfig(model="x", out=tmp_path, games=1, concurrent_games=0)
    with pytest.raises(ValueError):
        run(config, fast_config(), log=lambda _: None)
