"""scripts/download_checkpoint.py validates before installing."""

import io
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch

from lucidtree.nn.model import PolicyValueNetwork
from scripts import download_checkpoint as dl


class _FakeResponse(io.BytesIO):
    def __init__(self, body: bytes, content_type: str) -> None:
        super().__init__(body)
        self.headers = {"Content-Type": content_type}

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def _checkpoint_bytes(tmp_path: Path) -> bytes:
    p = tmp_path / "src.pt"
    torch.save({"model_state_dict": PolicyValueNetwork().state_dict()}, p)
    return p.read_bytes()


def _serve(body: bytes, content_type: str = "application/octet-stream") -> Any:
    return patch.object(
        dl.urllib.request,
        "urlopen",
        return_value=_FakeResponse(body, content_type),
    )


def test_valid_checkpoint_installed(tmp_path: Path) -> None:
    body = _checkpoint_bytes(tmp_path)
    dest = tmp_path / "models" / "v1.pt"
    with _serve(body):
        dl.download_checkpoint("https://example.invalid/x", dest)
    assert dest.read_bytes() == body
    assert list(dest.parent.glob("*.part")) == []


@pytest.mark.parametrize(
    ("body", "content_type"),
    [
        (b"<!DOCTYPE html><html>Google Drive - Virus scan warning</html>", "text/html"),
        (b"<!DOCTYPE html>" + b"x" * 2_000_000, "application/octet-stream"),
        (b"PK\x03\x04" + b"\x00" * 2_000_000, "application/octet-stream"),
        (b"PK\x03\x04tiny", "application/octet-stream"),
    ],
    ids=["html-content-type", "html-body", "corrupt-zip", "too-small"],
)
def test_bad_download_rejected_and_old_file_kept(
    tmp_path: Path, body: bytes, content_type: str
) -> None:
    dest = tmp_path / "models" / "v1.pt"
    dest.parent.mkdir()
    dest.write_bytes(b"previous checkpoint")
    with _serve(body, content_type), pytest.raises(dl.CheckpointError):
        dl.download_checkpoint("https://example.invalid/x", dest)
    assert dest.read_bytes() == b"previous checkpoint"
    assert list(dest.parent.glob("*.part")) == []


def test_wrong_state_dict_rejected(tmp_path: Path) -> None:
    p = tmp_path / "other.pt"
    torch.save({"model_state_dict": torch.nn.Linear(2000, 2000).state_dict()}, p)
    with pytest.raises(dl.CheckpointError, match="does not load"):
        dl.validate_checkpoint(p)


def test_main_exits_non_zero_on_failure() -> None:
    with patch.object(dl, "download_checkpoint", side_effect=dl.CheckpointError("x")):
        assert dl.main([]) == 1


@pytest.mark.parametrize("name", ["v1", "v2", "v3", "v3-9x9"])
def test_main_downloads_named_model_from_hugging_face(name: str) -> None:
    with patch.object(dl, "download_checkpoint") as download:
        assert dl.main(["--model", name]) == 0
    download.assert_called_once_with(
        f"https://huggingface.co/YianXie/LucidTree/resolve/main/{name}.pt",
        Path("models") / f"{name}.pt",
    )


def test_main_all_downloads_every_model() -> None:
    with patch.object(dl, "download_checkpoint") as download:
        assert dl.main(["--model", "all"]) == 0
    assert [c.args[1] for c in download.call_args_list] == [
        Path("models") / f"{name}.pt" for name in dl.MODEL_NAMES
    ]


def test_main_skip_existing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "v1.pt").write_bytes(b"x")
    with patch.object(dl, "download_checkpoint") as download:
        assert dl.main(["--model", "all", "--skip-existing"]) == 0
    assert [c.args[1] for c in download.call_args_list] == [
        Path("models") / "v2.pt",
        Path("models") / "v3.pt",
        Path("models") / "v3-9x9.pt",
    ]
