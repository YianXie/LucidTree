import json
from pathlib import Path

import pytest
import torch

from lucidtree.nn.model import ResNetPolicyValueNetwork
from scripts import bench_selfplay as bench


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small random v2-architecture checkpoint, fast enough for CI."""
    torch.manual_seed(0)
    model = ResNetPolicyValueNetwork(blocks=1, channels=16)
    path = tmp_path_factory.mktemp("bench") / "tiny.pt"
    torch.save(
        {"model_state_dict": model.state_dict(), "model_config": model.config()}, path
    )
    return path


def test_average_sims_per_move_matches_plan() -> None:
    # 25% of moves at 400, 75% at 80.
    assert bench.average_sims_per_move() == pytest.approx(160.0)
    assert bench.average_sims_per_move(400, 400, 0.5) == pytest.approx(400.0)


def test_games_per_day() -> None:
    # 4,000 sims/s at 160 sims/move and 165 moves/game.
    assert bench.games_per_day(4000, 160, 165) == pytest.approx(
        4000 * 86_400 / (160 * 165)
    )


def test_verdict_threshold() -> None:
    assert bench.verdict(bench.GO_THRESHOLD_GAMES_PER_DAY - 1).startswith("NO-GO")
    assert bench.verdict(bench.GO_THRESHOLD_GAMES_PER_DAY).startswith("GO")


def test_resolve_model_path() -> None:
    assert bench.resolve_model_path("v3") == Path("models/v3.pt")
    assert bench.resolve_model_path("other/x.pt") == Path("other/x.pt")
    assert bench.resolve_model_path("x.pt") == Path("x.pt")


def test_default_worker_counts() -> None:
    assert bench.default_worker_counts(1) == [1]
    assert bench.default_worker_counts(5) == [1, 2, 4, 5]
    assert bench.default_worker_counts(14) == [1, 2, 4, 6, 8, 10, 12, 14]
    assert bench.default_worker_counts(None) == [1]


def test_parse_int_list_rejects_bad_values() -> None:
    assert bench.parse_int_list("1,2, 4") == [1, 2, 4]
    with pytest.raises(Exception):
        bench.parse_int_list("0")


def test_bench_network(tiny_checkpoint: Path) -> None:
    results = bench.bench_network(tiny_checkpoint, "cpu", [1, 4], 0.05, threads=1)
    assert [r.batch_size for r in results] == [1, 4]
    assert all(r.evals_per_s > 0 for r in results)


def test_bench_search_splits_time(tiny_checkpoint: Path) -> None:
    result = bench.bench_search(tiny_checkpoint, "cpu", simulations=8, seconds=0.3)
    assert result.moves >= 1
    assert result.sims_per_s > 0
    shares = result.forward_share + result.encode_share + result.other_share
    assert shares <= 1.0 + 1e-6
    assert min(result.encode_share, result.other_share) >= 0.0
    assert 0.0 < result.forward_share <= 1.0


def test_main_writes_report(tiny_checkpoint: Path, tmp_path: Path) -> None:
    out = tmp_path / "report.json"
    code = bench.main(
        [
            "--model",
            str(tiny_checkpoint),
            "--seconds",
            "0.3",
            "--sims",
            "8",
            "--workers",
            "1",
            "--skip",
            "network,search",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    report = json.loads(out.read_text())
    assert report["best_workers"] == 1
    assert report["scaling"][0]["sims_per_s"] > 0
    assert report["verdict"]


def test_missing_model_exits(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        bench.main(["--model", str(tmp_path / "missing.pt")])
