"""
A long-lived `katago analysis` subprocess and the settings that locate it.

KataGo's analysis engine reads one JSON query per line on stdin and writes one
JSON response per line on stdout, matched by the query's `id`. Queries are
answered concurrently and out of order, so :class:`KataGoEngine` keeps a table
of pending queries and a reader thread that routes each response to its query.

Where KataGo comes from (all optional, see `src/api/.env.example`):

- `KATAGO_PATH`: the `katago` binary (default: `katago` on PATH)
- `KATAGO_MODEL`: the network file (default: the first network found in
  `models/katago/`, then in Homebrew's `share/katago/`, preferring kata1 nets)
- `KATAGO_CONFIG`: an analysis config (default: `default_analysis.cfg` next to
  this file). A custom config must keep `reportAnalysisWinratesAs = BLACK`.
"""

import atexit
import json
import logging
import os
import shutil
import subprocess  # nosec B404: runs the user's own katago binary
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lucidtree.common.paths import get_project_root
from lucidtree.go.exceptions import BadRequestError

logger = logging.getLogger(__name__)

# The params.model value that selects KataGo instead of a LucidTree checkpoint.
KATAGO_MODEL_NAME = "katago"

DEFAULT_CONFIG_PATH = Path(__file__).with_name("default_analysis.cfg")

# Network file extensions KataGo loads.
NETWORK_SUFFIXES = (".bin.gz", ".txt.gz", ".bin")

# Where `brew install katago` puts its networks (Apple Silicon, Intel, Linux).
HOMEBREW_SHARE_DIRS = (
    Path("/opt/homebrew/share/katago"),
    Path("/usr/local/share/katago"),
    Path("/home/linuxbrew/.linuxbrew/share/katago"),
)


class KataGoError(Exception):
    """KataGo failed while answering a query (crash, timeout, bad output)."""


class KataGoUnavailableError(BadRequestError):
    """KataGo is not installed or configured on this server.

    A BadRequestError, like asking for a checkpoint the server does not have,
    so the reason reaches the client as a 400 instead of a bare 500.
    """


@dataclass(frozen=True)
class KataGoSettings:
    binary: str
    model: Path
    config: Path

    @property
    def network_name(self) -> str:
        name = self.model.name
        for suffix in NETWORK_SUFFIXES:
            if name.endswith(suffix):
                return name[: -len(suffix)]
        return name


def _network_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return [
        path
        for path in directory.iterdir()
        if path.is_file() and path.name.endswith(NETWORK_SUFFIXES)
    ]


def find_default_network(search_dirs: list[Path] | None = None) -> Path | None:
    """
    The network to use when KATAGO_MODEL is unset: the first directory (in
    order) that holds any network wins; within it, kata1 networks come before
    older ones (e.g. Homebrew's g170 nets), then the larger file.
    """
    if search_dirs is None:
        search_dirs = [
            get_project_root() / "models" / "katago",
            *HOMEBREW_SHARE_DIRS,
        ]
    for directory in search_dirs:
        files = _network_files(directory)
        if files:
            return max(
                files,
                key=lambda p: (p.name.startswith("kata1"), p.stat().st_size, p.name),
            )
    return None


def resolve_settings() -> KataGoSettings:
    """
    Find the KataGo binary, network and config from the environment

    Raises:
        KataGoUnavailableError: with a reason a user can act on

    Returns:
        KataGoSettings: where KataGo is
    """
    binary_setting = os.environ.get("KATAGO_PATH", "").strip()
    binary = shutil.which(binary_setting or "katago")
    if binary is None:
        if binary_setting:
            raise KataGoUnavailableError(
                f"KataGo is not available: KATAGO_PATH={binary_setting!r} "
                "is not an executable file."
            )
        raise KataGoUnavailableError(
            "KataGo is not available: no 'katago' binary on PATH. Install it "
            "(e.g. 'brew install katago') or set KATAGO_PATH."
        )

    model_setting = os.environ.get("KATAGO_MODEL", "").strip()
    if model_setting:
        model = Path(model_setting).expanduser()
        if not model.is_file():
            raise KataGoUnavailableError(
                f"KataGo is not available: KATAGO_MODEL={model_setting!r} "
                "is not a file."
            )
    else:
        found = find_default_network()
        if found is None:
            raise KataGoUnavailableError(
                "KataGo is not available: no network found. Put a KataGo "
                "network (.bin.gz) in models/katago/ or set KATAGO_MODEL."
            )
        model = found

    config_setting = os.environ.get("KATAGO_CONFIG", "").strip()
    config = (
        Path(config_setting).expanduser() if config_setting else DEFAULT_CONFIG_PATH
    )
    if not config.is_file():
        raise KataGoUnavailableError(
            f"KataGo is not available: config {str(config)!r} is not a file."
        )

    return KataGoSettings(binary=binary, model=model.resolve(), config=config.resolve())


def katago_status() -> dict[str, Any]:
    """
    Whether KataGo can be used, without starting it

    Returns:
        dict[str, Any]: {"available": True, "network": name} or
            {"available": False, "reason": why}
    """
    try:
        settings = resolve_settings()
    except KataGoUnavailableError as e:
        return {"available": False, "reason": str(e)}
    return {"available": True, "network": settings.network_name}


@dataclass
class _Pending:
    expected: int
    responses: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    done: threading.Event = field(default_factory=threading.Event)


class KataGoEngine:
    """One `katago analysis` process, shared by every request."""

    def __init__(self, settings: KataGoSettings) -> None:
        self.settings = settings
        self._pending: dict[str, _Pending] = {}
        self._lock = threading.Lock()
        self._stderr_tail: deque[str] = deque(maxlen=30)
        self._closed = False
        command = [
            settings.binary,
            "analysis",
            "-config",
            str(settings.config),
            "-model",
            str(settings.model),
        ]
        logger.info("Starting KataGo: %s", " ".join(command))
        self._proc = subprocess.Popen(  # noqa: S603 - fixed argv from settings, no shell
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

    @property
    def alive(self) -> bool:
        return not self._closed and self._proc.poll() is None

    def _read_stderr(self) -> None:
        assert self._proc.stderr is not None  # noqa: S101
        for line in self._proc.stderr:
            line = line.rstrip()
            if line:
                self._stderr_tail.append(line)
                logger.debug("katago: %s", line)

    def _read_stdout(self) -> None:
        assert self._proc.stdout is not None  # noqa: S101
        for line in self._proc.stdout:
            line = line.strip()
            if not line.startswith("{"):
                # Some builds (e.g. AppImages) print notices on stdout.
                if line:
                    logger.debug("katago (non-JSON): %s", line)
                continue
            try:
                response = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("KataGo wrote invalid JSON: %s", line[:200])
                continue
            self._dispatch(response)
        # stdout closed: the process exited. Fail whatever is still waiting.
        self._fail_all(f"KataGo exited unexpectedly{self._stderr_summary()}")

    def _dispatch(self, response: dict[str, Any]) -> None:
        query_id = response.get("id")
        with self._lock:
            pending = self._pending.get(query_id) if isinstance(query_id, str) else None
            if pending is None:
                return
            if "error" in response:
                pending.error = str(response["error"])
                pending.done.set()
                return
            if "warning" in response and "rootInfo" not in response:
                logger.warning("KataGo warning: %s", response["warning"])
                return
            if response.get("isDuringSearch"):
                return
            pending.responses.append(response)
            if len(pending.responses) >= pending.expected:
                pending.done.set()

    def _fail_all(self, message: str) -> None:
        with self._lock:
            for pending in self._pending.values():
                if not pending.done.is_set():
                    pending.error = message
                    pending.done.set()

    def _stderr_summary(self) -> str:
        if not self._stderr_tail:
            return "."
        return ": " + " | ".join(list(self._stderr_tail)[-5:])

    def _send(self, query: dict[str, Any]) -> None:
        if not self.alive or self._proc.stdin is None:
            raise KataGoError(f"KataGo is not running{self._stderr_summary()}")
        try:
            self._proc.stdin.write(json.dumps(query) + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise KataGoError(f"Could not write to KataGo: {e}") from e

    def query_many(
        self,
        queries: list[dict[str, Any]],
        *,
        timeout_s: float,
        expected: list[int] | None = None,
    ) -> list[list[dict[str, Any]]]:
        """
        Send several queries at once (KataGo answers them concurrently) and
        wait for all of them

        Args:
            queries: KataGo queries without ids (ids are assigned here)
            timeout_s: how long to wait for all of them together
            expected: responses to wait for per query (default 1 each; a
                query with analyzeTurns gets one response per turn)

        Raises:
            BadRequestError: if KataGo rejects a query (e.g. an illegal move)
            KataGoError: if KataGo dies or does not answer in time

        Returns:
            list[list[dict[str, Any]]]: each query's final responses
        """
        if expected is None:
            expected = [1] * len(queries)
        ids = [uuid.uuid4().hex for _ in queries]
        pendings = [_Pending(expected=max(1, n)) for n in expected]
        with self._lock:
            for query_id, pending in zip(ids, pendings, strict=True):
                self._pending[query_id] = pending
        try:
            for query_id, query in zip(ids, queries, strict=True):
                self._send({**query, "id": query_id})
            deadline = time.monotonic() + timeout_s
            for pending in pendings:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not pending.done.wait(remaining):
                    for query_id in ids:
                        self._terminate(query_id)
                    raise KataGoError(
                        f"KataGo did not answer within {timeout_s:.0f} s."
                    )
            for pending in pendings:
                if pending.error is not None:
                    if pending.error.startswith("KataGo exited"):
                        raise KataGoError(pending.error)
                    raise BadRequestError(
                        f"KataGo rejected the request: {pending.error}"
                    )
            return [pending.responses for pending in pendings]
        finally:
            with self._lock:
                for query_id in ids:
                    self._pending.pop(query_id, None)

    def query(
        self, query: dict[str, Any], *, timeout_s: float, expected: int = 1
    ) -> list[dict[str, Any]]:
        return self.query_many([query], timeout_s=timeout_s, expected=[expected])[0]

    def _terminate(self, query_id: str) -> None:
        try:
            self._send(
                {
                    "id": f"terminate-{query_id}",
                    "action": "terminate",
                    "terminateId": query_id,
                }
            )
        except KataGoError:
            pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()


_ENGINE: KataGoEngine | None = None
_ENGINE_LOCK = threading.Lock()


def get_engine() -> KataGoEngine:
    """
    The shared KataGo process, started on first use and restarted if it died
    or the settings changed

    Raises:
        KataGoUnavailableError: if KataGo is not installed or configured
    """
    global _ENGINE
    settings = resolve_settings()
    with _ENGINE_LOCK:
        if _ENGINE is not None and (not _ENGINE.alive or _ENGINE.settings != settings):
            _ENGINE.close()
            _ENGINE = None
        if _ENGINE is None:
            try:
                _ENGINE = KataGoEngine(settings)
            except OSError as e:
                raise KataGoUnavailableError(
                    f"KataGo is not available: could not start {settings.binary}: {e}"
                ) from e
        return _ENGINE


def shutdown_engine() -> None:
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is not None:
            _ENGINE.close()
            _ENGINE = None


atexit.register(shutdown_engine)
