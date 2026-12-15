"""scripts/download_data.py against a local server that mimics the Hugging Face Hub."""

import io
import json
import tarfile
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Literal
from unittest.mock import patch
from urllib.parse import unquote, urlparse

import pytest

from scripts import download_data as dd


def _tar(files: dict[str, bytes], mode: Literal["w:zst", "w:bz2"]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode=mode) as tar:
        for name, body in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(body)
            tar.addfile(info, io.BytesIO(body))
    return buf.getvalue()


REPO_FILES = {
    "raw/pro_sgf.tar.zst": _tar({"sgf/a.sgf": b"(;GM[1])"}, "w:zst"),
    "raw/kata1/2026-11-12sgfs.tar.bz2": _tar({"day1/x.sgfs": b"(;GM[1])\n"}, "w:bz2"),
    "raw/kata1/2026-11-13sgfs.tar.bz2": _tar({"day2/y.sgfs": b"(;GM[1])\n"}, "w:bz2"),
    "processed_v2/train/0000.npz": b"shard-train",
    "processed_v2/val/0000.npz": b"shard-val",
    "processed_v2/test/0000.npz": b"shard-test",
}
TREE_PREFIX = f"/api/datasets/{dd.HF_REPO}/tree/main/"
FILE_PREFIX = f"/datasets/{dd.HF_REPO}/resolve/main/"


class _Hub(BaseHTTPRequestHandler):
    files: dict[str, bytes] = REPO_FILES
    requests: list[str] = []

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass

    def do_GET(self) -> None:
        url = urlparse(self.path)
        path = unquote(url.path)
        type(self).requests.append(path)
        if path.startswith(TREE_PREFIX):
            directory = path.removeprefix(TREE_PREFIX)
            entries = [
                {"type": "file", "path": p, "size": len(b)}
                for p, b in self.files.items()
                if p.startswith(directory + "/")
            ]
            # Two pages, to exercise the Link header
            page = 1 if "cursor=2" in url.query else 0
            half = (len(entries) + 1) // 2
            body = json.dumps(entries[half:] if page else entries[:half]).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            if not page and len(entries) > 1:
                self.send_header(
                    "Link",
                    f'<http://{self.headers["Host"]}{url.path}?recursive=true&cursor=2>; rel="next"',
                )
        elif path.removeprefix(FILE_PREFIX) in self.files:
            body = self.files[path.removeprefix(FILE_PREFIX)]
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
        else:
            body = b"<html>not found</html>"
            self.send_response(404)
            self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def hub() -> Iterator[type[_Hub]]:
    _Hub.requests = []
    _Hub.files = dict(REPO_FILES)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Hub)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    with patch.object(dd, "HF_BASE", f"http://127.0.0.1:{server.server_port}"):
        yield _Hub
    server.shutdown()


def _downloads(hub: type[_Hub]) -> list[str]:
    return [r for r in hub.requests if r.startswith(FILE_PREFIX)]


def test_raw_unpacks_pro_and_kata1(hub: type[_Hub], tmp_path: Path) -> None:
    assert dd.main(["--data-dir", str(tmp_path)]) == 0
    assert (tmp_path / "raw/sgf/a.sgf").read_bytes() == b"(;GM[1])"
    assert (tmp_path / "raw/kata1/sgf/day1/x.sgfs").exists()
    assert (tmp_path / "raw/kata1/sgf/day2/y.sgfs").exists()
    # Archives are deleted after unpacking; nothing half-written is left
    leftovers = [p for p in tmp_path.rglob("*") if p.suffix in (".part", ".download")]
    assert leftovers == []
    assert not (tmp_path / "processed_v2").exists()


def test_rerun_skips_unpacked_archives(hub: type[_Hub], tmp_path: Path) -> None:
    assert dd.main(["--data", "kata1", "--data-dir", str(tmp_path)]) == 0
    assert len(_downloads(hub)) == 2
    assert dd.main(["--data", "kata1", "--data-dir", str(tmp_path)]) == 0
    assert len(_downloads(hub)) == 2


def test_shards_keep_layout_and_skip_complete_ones(
    hub: type[_Hub], tmp_path: Path
) -> None:
    truncated = tmp_path / "processed_v2/val/0000.npz"
    truncated.parent.mkdir(parents=True)
    truncated.write_bytes(b"shard")
    complete = tmp_path / "processed_v2/test/0000.npz"
    complete.parent.mkdir(parents=True)
    complete.write_bytes(b"shard-test")

    assert dd.main(["--data", "v2", "--data-dir", str(tmp_path)]) == 0
    for split in ("train", "val", "test"):
        assert (tmp_path / f"processed_v2/{split}/0000.npz").read_bytes() == (
            f"shard-{split}".encode()
        )
    assert sorted(_downloads(hub)) == [
        FILE_PREFIX + "processed_v2/train/0000.npz",
        FILE_PREFIX + "processed_v2/val/0000.npz",
    ]


def test_missing_data_fails(hub: type[_Hub], tmp_path: Path) -> None:
    assert dd.main(["--data", "v3", "--data-dir", str(tmp_path)]) == 1


def test_wrong_size_is_not_installed(hub: type[_Hub], tmp_path: Path) -> None:
    with patch.object(
        dd, "list_files", return_value=[("processed_v2/train/0000.npz", 999)]
    ):
        assert dd.main(["--data", "v2", "--data-dir", str(tmp_path)]) == 1
    assert list((tmp_path / "processed_v2/train").iterdir()) == []


def test_corrupt_archive_is_not_marked_done(hub: type[_Hub], tmp_path: Path) -> None:
    hub.files["raw/pro_sgf.tar.zst"] = b"not an archive"
    assert dd.main(["--data", "pro", "--data-dir", str(tmp_path)]) == 1
    assert not (tmp_path / "raw/.unpacked/pro_sgf.tar.zst").exists()
