"""
Download the pretrained checkpoint into models/latest.pt.

The file is fetched to a temporary path, checked, and only then moved into
place, so a failed or bogus download (for example an HTML error or
confirmation page from Google Drive) never replaces a working checkpoint.
Any failure exits non-zero, which fails `render-build.sh` (it runs with
`set -e`) instead of deploying a server that cannot load its model.
"""

import os
import sys
import tempfile
import urllib.request
from pathlib import Path

CHECKPOINT_URL = (
    "https://drive.google.com/uc?export=download&id=1aEjZLND1T1rgDNQqe_FFmpd_mLAuATYe"
)
CHECKPOINT_PATH = Path("./models/latest.pt")

# The current checkpoint is ~6.9 MB. Anything far smaller is an error page.
MIN_CHECKPOINT_BYTES = 1_000_000
# torch.save writes a zip archive; an HTML page starts with "<".
ZIP_MAGIC = b"PK\x03\x04"


class CheckpointError(Exception):
    """The downloaded file is not a usable checkpoint."""


def validate_checkpoint(path: Path) -> None:
    """
    Check that `path` is a checkpoint `load_model` can use.

    Args:
        path (Path): the file to check

    Raises:
        CheckpointError: if the file is too small, is not a torch archive, or
            does not load into the architecture its model_config names (v1 if none)
    """
    size = path.stat().st_size
    if size < MIN_CHECKPOINT_BYTES:
        raise CheckpointError(
            f"Downloaded file is only {size} bytes; expected a checkpoint of at "
            f"least {MIN_CHECKPOINT_BYTES} bytes (probably an error page)."
        )
    with open(path, "rb") as f:
        head = f.read(len(ZIP_MAGIC))
    if head != ZIP_MAGIC:
        raise CheckpointError(
            f"Downloaded file does not look like a torch checkpoint "
            f"(starts with {head!r})."
        )

    import torch

    from lucidtree.nn.model import build_model

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        build_model(checkpoint.get("model_config")).load_state_dict(
            checkpoint["model_state_dict"]
        )
    except Exception as e:
        raise CheckpointError(f"Checkpoint does not load: {e}") from e


def download_checkpoint(
    url: str = CHECKPOINT_URL, dest: Path = CHECKPOINT_PATH
) -> None:
    """
    Download, validate and atomically install the checkpoint.

    Args:
        url (str): where to download from
        dest (Path): where to install it

    Raises:
        CheckpointError: if the download is not a usable checkpoint
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, suffix=".part")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        with urllib.request.urlopen(url) as response:  # noqa: S310
            content_type = response.headers.get("Content-Type", "")
            if content_type.startswith("text/html"):
                raise CheckpointError(
                    f"Server returned an HTML page instead of a checkpoint "
                    f"(Content-Type: {content_type})."
                )
            with open(tmp, "wb") as f:
                while chunk := response.read(64 * 1024):
                    f.write(chunk)
        validate_checkpoint(tmp)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def main() -> int:
    try:
        download_checkpoint()
    except Exception as e:
        print(f"Checkpoint download failed: {e}", file=sys.stderr)
        return 1
    print(f"Downloaded checkpoint to {CHECKPOINT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
