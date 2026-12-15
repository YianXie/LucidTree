"""
Download LucidTree's training data from Hugging Face into data/.

The data lives in the dataset repo https://huggingface.co/datasets/YianXie/LucidTree:

- `raw` (default): the raw game records, unpacked
    - `pro`: 23k professional games -> data/raw/sgf/ (6 MB download)
    - `kata1`: 22 days of KataGo self-play -> data/raw/kata1/sgf/ (1.2 GB, 14 GB unpacked)
- `v1`, `v2`, `v3`: the prebuilt shards each model trained on
  -> data/processed_vN/{train,val,test}/ (1.8 GB, 845 MB, 7.4 GB)
- `all`: everything above

Re-running is cheap: a shard already on disk with the right size, or an archive
already unpacked, is skipped. Every file is fetched to a temporary path and only
moved into place once complete, so an interrupted run never leaves a truncated
shard behind. Any failure exits non-zero.
"""

import argparse
import json
import os
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

HF_REPO = "YianXie/LucidTree"
HF_BASE = "https://huggingface.co"
DATA_DIR = Path("./data")

# What each --data choice fetches: (repo directory to list, path prefix to keep, kind)
SOURCES: dict[str, tuple[str, str, str]] = {
    "pro": ("raw", "raw/pro_sgf.tar.zst", "archive"),
    "kata1": ("raw/kata1", "raw/kata1/", "archive"),
    "v1": ("processed_v1", "processed_v1/", "shards"),
    "v2": ("processed_v2", "processed_v2/", "shards"),
    "v3": ("processed_v3", "processed_v3/", "shards"),
}
GROUPS = {"raw": ("pro", "kata1"), "all": ("pro", "kata1", "v1", "v2", "v3")}
CHOICES = (*GROUPS, *SOURCES)
DEFAULT_DATA = "raw"


class DataDownloadError(Exception):
    """A file could not be downloaded or unpacked."""


def file_url(path: str) -> str:
    """The download URL of `path` in the dataset repo."""
    return f"{HF_BASE}/datasets/{HF_REPO}/resolve/main/{urllib.parse.quote(path)}"


def list_files(directory: str, prefix: str) -> list[tuple[str, int]]:
    """
    List the files under `directory` in the dataset repo whose path starts with `prefix`.

    Returns:
        list[tuple[str, int]]: (repo path, size in bytes), sorted by path

    Raises:
        DataDownloadError: if there are none
    """
    url: str | None = (
        f"{HF_BASE}/api/datasets/{HF_REPO}/tree/main/{urllib.parse.quote(directory)}"
        "?recursive=true"
    )
    files: list[tuple[str, int]] = []
    while url:
        with urllib.request.urlopen(url) as response:  # noqa: S310
            entries = json.load(response)
            url = _next_link(response.headers.get("Link", ""))
        files += [
            (e["path"], int(e["size"]))
            for e in entries
            if e["type"] == "file" and e["path"].startswith(prefix)
        ]
    if not files:
        raise DataDownloadError(f"Nothing found at {prefix} in {HF_REPO}")
    return sorted(files)


def _next_link(header: str) -> str | None:
    """The rel="next" URL of an HTTP Link header (the Hub paginates long listings)."""
    for part in header.split(","):
        if 'rel="next"' in part:
            return part.split(";")[0].strip().strip("<>")
    return None


def download_file(url: str, dest: Path, size: int) -> None:
    """
    Download `url` to `dest` through a temporary file, checking it has `size` bytes.

    Raises:
        DataDownloadError: if the server returns HTML or the size is wrong
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, suffix=".part")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        with urllib.request.urlopen(url) as response:  # noqa: S310
            content_type = response.headers.get("Content-Type", "")
            if content_type.startswith("text/html"):
                raise DataDownloadError(
                    f"Server returned an HTML page instead of {dest.name}"
                )
            with open(tmp, "wb") as f:
                while chunk := response.read(1024 * 1024):
                    f.write(chunk)
        got = tmp.stat().st_size
        if got != size:
            raise DataDownloadError(f"{dest.name}: got {got} bytes, expected {size}")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def archive_target(repo_path: str, data_dir: Path) -> Path:
    """Where an archive unpacks: kata1 days into raw/kata1/sgf, the pro games into raw."""
    if repo_path.startswith("raw/kata1/"):
        return data_dir / "raw" / "kata1" / "sgf"
    return data_dir / "raw"


def unpack(archive: Path, target: Path) -> None:
    """Unpack a .tar.zst / .tar.bz2 archive into `target` (no paths outside it)."""
    target.mkdir(parents=True, exist_ok=True)
    mode = "r:zst" if archive.name.endswith(".zst") else "r:*"
    try:
        with tarfile.open(archive, mode) as tar:
            tar.extractall(target, filter="data")
    except (tarfile.TarError, OSError, EOFError) as e:
        raise DataDownloadError(f"Could not unpack {archive.name}: {e}") from e


def fetch_shards(files: list[tuple[str, int]], data_dir: Path) -> None:
    """Download shards into data/<repo path>, skipping ones already complete."""
    total = sum(size for _, size in files)
    print(f"  {len(files)} shards, {total / 1e9:.2f} GB")
    for i, (path, size) in enumerate(files, 1):
        dest = data_dir / path
        if dest.exists() and dest.stat().st_size == size:
            continue
        print(f"  [{i}/{len(files)}] {path} ({size / 1e6:.0f} MB)")
        download_file(file_url(path), dest, size)


def fetch_archives(files: list[tuple[str, int]], data_dir: Path) -> None:
    """
    Download and unpack archives one at a time.

    The archive is deleted once unpacked; a marker in data/raw/.unpacked/ records
    it, so a re-run skips it.
    """
    markers = data_dir / "raw" / ".unpacked"
    markers.mkdir(parents=True, exist_ok=True)
    for i, (path, size) in enumerate(files, 1):
        name = Path(path).name
        marker = markers / name
        if marker.exists():
            print(f"  {name} already unpacked; skipping")
            continue
        target = archive_target(path, data_dir)
        print(f"  [{i}/{len(files)}] {name} ({size / 1e6:.0f} MB) -> {target}")
        archive = markers / f"{name}.download"
        try:
            download_file(file_url(path), archive, size)
            unpack(archive, target)
        finally:
            archive.unlink(missing_ok=True)
        marker.touch()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=f"Download LucidTree training data from huggingface.co/datasets/{HF_REPO}."
    )
    parser.add_argument(
        "--data",
        choices=CHOICES,
        default=DEFAULT_DATA,
        help=(
            "raw = pro + kata1 game records (default); pro, kata1 = one of them; "
            "v1, v2, v3 = that model's prebuilt shards; all = everything"
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help="where to put it (default: data)",
    )
    args = parser.parse_args(argv)
    names = GROUPS.get(args.data, (args.data,))
    try:
        for name in names:
            directory, prefix, kind = SOURCES[name]
            print(f"{name}:")
            files = list_files(directory, prefix)
            if kind == "shards":
                fetch_shards(files, args.data_dir)
            else:
                fetch_archives(files, args.data_dir)
    except Exception as e:
        print(f"Data download failed: {e}", file=sys.stderr)
        return 1
    print(f"Done: {', '.join(names)} in {args.data_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
