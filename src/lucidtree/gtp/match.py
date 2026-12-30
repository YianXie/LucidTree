"""
Play two GTP engines against each other and estimate their Elo difference.

The command-line front end is ``python -m scripts.match``. Everything here works
with any GTP engine (LucidTree via ``python -m lucidtree.gtp``, GnuGo, KataGo,
...), and imports no torch, so the runner itself stays light.

How a match is laid out:

- Games come in pairs that share an opening: engine A takes Black in one and
  White in the other, so neither colour nor opening favours either side.
- Openings are the first few moves of SGF games (``--openings``). Without
  them every pair starts from the empty board; two deterministic engines then
  replay the same two games, which the summary flags as duplicates.
- The game record is kept by the runner on a :class:`Board`, which checks every
  move. An illegal move or a GTP error from an engine forfeits the game.
- A game ends on resignation, two passes, or ``max_moves``. It is then scored by
  the referee engine if one is given (``final_score``; GnuGo removes dead
  stones), and otherwise by the board's naive count, which assumes every stone
  is alive and so is only right once dead stones have been captured.
"""

from __future__ import annotations

import hashlib
import json
import math
import queue
import random
import shlex
import subprocess
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from sgfmill import sgf

from lucidtree.constants import BLACK_COLOR, BOARD_SIZE, PASS_MOVE_POSITION, WHITE_COLOR
from lucidtree.go.board import Board
from lucidtree.go.exceptions import GameOverError, IllegalMoveError
from lucidtree.gtp.engine import GtpError, format_vertex, new_board, parse_vertex

Position = tuple[int, int]
ColoredMove = tuple[int, Position]
COLOR_LETTER = {BLACK_COLOR: "B", WHITE_COLOR: "W"}


class EngineError(Exception):
    """An engine crashed, timed out, or answered a command with an error."""


class GtpClient:
    """
    A GTP engine running as a subprocess.

    A background thread reads the engine's stdout into a queue so that every
    command can time out instead of hanging the match on a stuck engine.
    """

    def __init__(
        self,
        command: str,
        *,
        name: str = "engine",
        timeout: float = 600.0,
        stderr_path: Path | None = None,
    ) -> None:
        self.command = command
        self.name = name
        self.timeout = timeout
        self._stderr = open(stderr_path, "ab") if stderr_path else None  # noqa: SIM115
        self._process = subprocess.Popen(  # noqa: S603  # user-supplied engine command
            shlex.split(command),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr if self._stderr else subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._reader = threading.Thread(target=self._read_stdout, daemon=True)
        self._reader.start()

    def _read_stdout(self) -> None:
        stdout = self._process.stdout
        if stdout is None:
            return
        for line in stdout:
            self._lines.put(line)
        self._lines.put(None)  # EOF

    @property
    def alive(self) -> bool:
        """False once the process has exited or been killed after a timeout."""
        return self._process.poll() is None

    def _timed_out(self) -> EngineError:
        # A late answer would be read as the reply to the next command and
        # shift every response after it, so a timed-out engine is not reused.
        self._process.kill()
        self._process.wait()
        return EngineError(f"{self.name}: timed out after {self.timeout:g}s")

    def _readline(self, deadline: float) -> str:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise self._timed_out()
        try:
            line = self._lines.get(timeout=remaining)
        except queue.Empty:
            raise self._timed_out() from None
        if line is None:
            raise EngineError(f"{self.name}: engine exited")
        return line

    def send(self, command: str) -> str:
        """
        Send one command and return the response text (without "= ").

        Raises:
            GtpError: if the engine answered with an error ("? ...")
            EngineError: if the engine died or did not answer in time
        """
        stdin = self._process.stdin
        if stdin is None or self._process.poll() is not None:
            raise EngineError(f"{self.name}: engine is not running")
        try:
            stdin.write(command + "\n")
            stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise EngineError(f"{self.name}: {exc}") from None

        deadline = time.monotonic() + self.timeout
        line = self._readline(deadline)
        while not line.strip():  # tolerate stray blank lines before a response
            line = self._readline(deadline)
        lines = [line.rstrip("\n")]
        while True:
            line = self._readline(deadline)
            if not line.strip():
                break
            lines.append(line.rstrip("\n"))

        status, text = lines[0][:1], "\n".join([lines[0][1:], *lines[1:]])
        # Drop the optional command id and the separating space.
        text = text.lstrip("0123456789").strip()
        if status == "?":
            raise GtpError(text or "error")
        if status != "=":
            raise EngineError(f"{self.name}: malformed response {lines[0]!r}")
        return text

    def close(self) -> None:
        """Ask the engine to quit, then make sure it is gone."""
        if self._process.poll() is None:
            try:
                self.send("quit")
            except EngineError, GtpError:
                pass
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
        if self._stderr:
            self._stderr.close()


@dataclass
class GameResult:
    """The outcome of one game, from the runner's point of view."""

    index: int
    black: str
    white: str
    winner: str | None  # "B", "W", or None for a draw / void game
    reason: str  # resign, score, max_moves, illegal, error
    score: str  # e.g. "B+R", "W+3.5", "0", "Void"
    moves: list[str] = field(default_factory=list)
    opening_moves: int = 0
    seconds: float = 0.0
    error: str | None = None

    def score_for(self, name: str) -> float | None:
        """1 for a win by `name`, 0.5 for a draw, 0 for a loss; None if void."""
        if self.reason == "error":
            return None
        if self.winner is None:
            return 0.5
        winner_name = self.black if self.winner == "B" else self.white
        return 1.0 if winner_name == name else 0.0


def load_openings(
    paths: Iterable[Path],
    num_moves: int,
    *,
    rng: random.Random | None = None,
    board_size: int = BOARD_SIZE,
) -> list[list[ColoredMove]]:
    """
    Read the first `num_moves` moves of every usable SGF game under `paths`
    (files, or directories searched recursively).

    Games are skipped if they are not `board_size` (19), have setup stones (handicap), are
    shorter than `num_moves`, contain a pass within the opening, or fail to
    parse or replay legally. Duplicate openings are dropped. The result is
    shuffled with `rng` when one is given.
    """
    files: list[Path] = []
    for path in paths:
        files.extend(sorted(path.rglob("*.sgf")) if path.is_dir() else [path])

    openings: list[list[ColoredMove]] = []
    seen: set[tuple[ColoredMove, ...]] = set()
    for file in files:
        try:
            game = sgf.Sgf_game.from_bytes(file.read_bytes())
            # None for HA[0], which KataGo writes in even games.
            handicap = game.get_handicap()
        except ValueError, OSError:
            continue
        root = game.get_root()
        if game.get_size() != board_size or root.has_property("AB"):
            continue
        if root.has_property("AW") or handicap is not None:
            continue
        moves: list[ColoredMove] = []
        for node in game.get_main_sequence():
            color, point = node.get_move()
            if color is None:
                continue
            if point is None:
                break
            moves.append((BLACK_COLOR if color == "b" else WHITE_COLOR, point))
            if len(moves) == num_moves:
                break
        if len(moves) < num_moves or not _replays_legally(moves, board_size):
            continue
        key = tuple(moves)
        if key not in seen:
            seen.add(key)
            openings.append(moves)
    if rng is not None:
        rng.shuffle(openings)
    return openings


def _replays_legally(moves: list[ColoredMove], board_size: int) -> bool:
    board = new_board(board_size)
    try:
        for color, position in moves:
            board.place_move(position, color)
    except IllegalMoveError, GameOverError, ValueError:
        return False
    return True


def parse_final_score(text: str) -> tuple[str | None, str]:
    """
    Parse a GTP final_score response ("B+3.5", "W+R", "0").

    Returns:
        tuple[str | None, str]: the winner ("B", "W" or None for a draw) and
            the score text, normalised to upper case
    """
    text = text.strip().upper()
    if text in ("0", "DRAW", "JIGO"):
        return None, "0"
    if text[:2] in ("B+", "W+"):
        return text[0], text
    raise ValueError(f"unrecognised final_score {text!r}")


def naive_score(board: Board, komi: float, rules: str) -> tuple[str | None, str]:
    """Score with the board's own count (all stones alive)."""
    black, white = board.calculate_score(komi=komi, rules=rules)
    if black == white:
        return None, "0"
    winner = "B" if black > white else "W"
    return winner, f"{winner}+{abs(black - white):g}"


def play_game(
    index: int,
    engines: dict[int, GtpClient],
    names: dict[int, str],
    *,
    opening: list[ColoredMove],
    komi: float,
    rules: str,
    max_moves: int,
    referee: GtpClient | None = None,
    board_size: int = BOARD_SIZE,
) -> GameResult:
    """
    Play one game. `engines` and `names` map BLACK_COLOR / WHITE_COLOR to the
    engine playing that colour and its display name.

    An engine that fails on genmove or plays an illegal move forfeits. A
    failure outside the engine's own move (setup, the opening, the opponent
    rejecting a move the runner's board accepted) voids the game instead. The
    caller should restart engines whose process died.
    """
    start = time.monotonic()
    board = new_board(board_size)
    record: list[str] = []
    result = GameResult(
        index=index,
        black=names[BLACK_COLOR],
        white=names[WHITE_COLOR],
        winner=None,
        reason="score",
        score="",
        opening_moves=len(opening),
    )

    def finish(winner: str | None, reason: str, score: str) -> GameResult:
        result.winner, result.reason, result.score = winner, reason, score
        result.moves = record
        result.seconds = round(time.monotonic() - start, 2)
        return result

    # Set up both engines and replay the opening on them.
    for color, engine in engines.items():
        try:
            engine.send(f"boardsize {board_size}")
            engine.send("clear_board")
            engine.send(f"komi {komi:g}")
        except (GtpError, EngineError) as exc:
            result.error = f"{engine.name}: setup failed: {exc}"
            return finish(None, "error", "Void")
    for color, position in opening:
        board.place_move(position, color)
        vertex = format_vertex(position)
        record.append(f"{COLOR_LETTER[color]} {vertex}")
        for engine in engines.values():
            try:
                engine.send(f"play {COLOR_LETTER[color]} {vertex}")
            except (GtpError, EngineError) as exc:
                result.error = f"{engine.name}: opening rejected: {exc}"
                return finish(None, "error", "Void")

    color = WHITE_COLOR if opening and opening[-1][0] == BLACK_COLOR else BLACK_COLOR
    while not board.is_terminate():
        if len(record) >= max_moves:
            winner, score = _score(board, record, komi, rules, referee, result)
            return finish(winner, "max_moves", score)

        letter, other = COLOR_LETTER[color], -color
        other_letter = COLOR_LETTER[other]
        try:
            reply = engines[color].send(f"genmove {letter}")
        except (GtpError, EngineError) as exc:
            result.error = f"{names[color]} failed on genmove: {exc}"
            return finish(other_letter, "illegal", f"{other_letter}+F")

        if reply.strip().lower() == "resign":
            record.append(f"{letter} resign")
            return finish(other_letter, "resign", f"{other_letter}+R")
        try:
            position = parse_vertex(reply, board_size)
            board.place_move(position, color)
        except GtpError, IllegalMoveError, GameOverError:
            result.error = f"{names[color]} played illegal move {reply!r}"
            return finish(other_letter, "illegal", f"{other_letter}+F")

        vertex = format_vertex(position)
        record.append(f"{letter} {vertex}")
        try:
            engines[other].send(f"play {letter} {vertex}")
        except (GtpError, EngineError) as exc:
            # The runner's board accepted the move, so the opponent's rules
            # differ (e.g. superko) or it broke: void rather than misattribute.
            result.error = f"{names[other]} rejected {letter} {vertex}: {exc}"
            return finish(None, "error", "Void")
        color = other

    winner, score = _score(board, record, komi, rules, referee, result)
    return finish(winner, "score", score)


def _score(
    board: Board,
    record: list[str],
    komi: float,
    rules: str,
    referee: GtpClient | None,
    result: GameResult,
) -> tuple[str | None, str]:
    if referee is not None:
        try:
            referee.send(f"boardsize {board.size}")
            referee.send("clear_board")
            referee.send(f"komi {komi:g}")
            for entry in record:
                referee.send(f"play {entry}")
            return parse_final_score(referee.send("final_score"))
        except (GtpError, EngineError, ValueError) as exc:
            result.error = f"referee failed, used naive score: {exc}"
    return naive_score(board, komi, rules)


@dataclass
class EloEstimate:
    """Elo of A relative to B, with a 95% confidence interval."""

    games: int
    wins: int
    draws: int
    losses: int
    score: float
    elo: float
    elo_low: float
    elo_high: float


def _score_to_elo(score: float) -> float:
    if score <= 0.0:
        return -math.inf
    if score >= 1.0:
        return math.inf
    return 400.0 * math.log10(score / (1.0 - score))


def estimate_elo(scores: list[float]) -> EloEstimate:
    """
    Elo difference from per-game scores (1 win, 0.5 draw, 0 loss) under the
    logistic Elo model, with a normal-approximation 95% interval on the mean
    score mapped through the same curve. A perfect or zero score gives an
    infinite estimate: play more games, or a stronger/weaker opponent.
    """
    n = len(scores)
    if n == 0:
        return EloEstimate(0, 0, 0, 0, 0.5, 0.0, -math.inf, math.inf)
    wins = sum(1 for s in scores if s == 1.0)
    draws = sum(1 for s in scores if s == 0.5)
    mean = sum(scores) / n
    variance = sum((s - mean) ** 2 for s in scores) / n
    margin = 1.96 * math.sqrt(variance / n)
    return EloEstimate(
        games=n,
        wins=wins,
        draws=draws,
        losses=n - wins - draws,
        score=mean,
        elo=_score_to_elo(mean),
        elo_low=_score_to_elo(mean - margin),
        elo_high=_score_to_elo(mean + margin),
    )


@dataclass
class SprtConfig:
    """
    A sequential probability ratio test of "A is `elo1` stronger than B" (H1)
    against "A is `elo0` stronger" (H0), with error rates `alpha` (accepting
    H1 when H0 holds) and `beta` (accepting H0 when H1 holds).
    """

    elo0: float = 0.0
    elo1: float = 35.0
    alpha: float = 0.05
    beta: float = 0.05

    def __post_init__(self) -> None:
        if not self.elo1 > self.elo0:
            raise ValueError("SPRT needs elo1 > elo0")
        if not (0.0 < self.alpha < 0.5 and 0.0 < self.beta < 0.5):
            raise ValueError("SPRT alpha and beta must be in (0, 0.5)")


@dataclass
class SprtResult:
    """
    Where the test stands: `decision` is "H1", "H0" or None (keep playing). After
    a match `llr` covers every game, so games that were under way when the test
    decided can leave it back inside the bounds; `decision` is still the verdict.
    """

    llr: float
    lower: float
    upper: float
    decision: str | None


def _elo_to_score(elo: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-elo / 400.0))


def sprt_status(scores: list[float], config: SprtConfig) -> SprtResult:
    """
    The log-likelihood ratio of H1 over H0 after `scores` (1 win, 0.5 draw,
    0 loss for A), under the logistic Elo model with each game a win or a
    loss; a draw counts as half of each. H1 is accepted once the ratio
    reaches log((1 - beta) / alpha), H0 once it falls to log(beta / (1 - alpha)).
    """
    p0, p1 = _elo_to_score(config.elo0), _elo_to_score(config.elo1)
    wins = sum(scores)
    losses = len(scores) - wins
    llr = wins * math.log(p1 / p0) + losses * math.log((1.0 - p1) / (1.0 - p0))
    lower = math.log(config.beta / (1.0 - config.alpha))
    upper = math.log((1.0 - config.beta) / config.alpha)
    decision = "H1" if llr >= upper else "H0" if llr <= lower else None
    return SprtResult(llr=llr, lower=lower, upper=upper, decision=decision)


def write_sgf(
    path: Path, result: GameResult, komi: float, board_size: int = BOARD_SIZE
) -> None:
    """Save a finished game as SGF."""
    game = sgf.Sgf_game(size=board_size)
    root = game.get_root()
    root.set("PB", result.black)
    root.set("PW", result.white)
    root.set("KM", komi)
    root.set("RE", result.score if result.reason != "error" else "Void")
    for entry in result.moves:
        letter, vertex = entry.split()
        if vertex == "resign":
            break
        position = parse_vertex(vertex, board_size)
        point = None if position == PASS_MOVE_POSITION else position
        game.extend_main_sequence().set_move(letter.lower(), point)
    path.write_bytes(game.serialise())


@dataclass
class MatchConfig:
    engine_a: str
    engine_b: str
    name_a: str = "A"
    name_b: str = "B"
    games: int = 20
    parallel: int = 1
    komi: float = 7.5
    rules: str = "chinese"
    max_moves: int = 450
    board_size: int = BOARD_SIZE
    openings: list[list[ColoredMove]] = field(default_factory=list)
    referee: str | None = None
    out_dir: Path | None = None
    timeout: float = 600.0
    # With a test, `games` is the most to play: the match stops handing out
    # games once the test decides. Games already under way still count in the
    # score, but the decision stands: they can't undo it.
    sprt: SprtConfig | None = None


@dataclass
class MatchSummary:
    elo: EloEstimate
    results: list[GameResult]
    black_wins: int
    void_games: int
    duplicate_games: int
    capped_games: int = 0  # stopped at max_moves instead of ending normally
    sprt: SprtResult | None = None  # None without MatchConfig.sprt


def schedule(config: MatchConfig) -> list[tuple[int, bool, list[ColoredMove]]]:
    """
    The games to play as (index, a_is_black, opening). Games come in pairs
    that share an opening with colours swapped; an odd count is rounded up.
    """
    pairs = (config.games + 1) // 2
    tasks: list[tuple[int, bool, list[ColoredMove]]] = []
    for pair in range(pairs):
        opening = (
            config.openings[pair % len(config.openings)] if config.openings else []
        )
        tasks.append((2 * pair, True, opening))
        tasks.append((2 * pair + 1, False, opening))
    return tasks


def run_match(
    config: MatchConfig,
    *,
    on_result: Callable[[GameResult, EloEstimate], None] | None = None,
) -> MatchSummary:
    """
    Play the match with `config.parallel` workers. Each worker starts its own
    engine A, engine B and referee processes and reuses them for its games,
    restarting them after an engine failure.
    """
    if config.name_a == config.name_b:
        raise ValueError("the two engines need different names")
    tasks: queue.Queue[tuple[int, bool, list[ColoredMove]]] = queue.Queue()
    for task in schedule(config):
        tasks.put(task)

    results: list[GameResult] = []
    lock = threading.Lock()
    decided = threading.Event()  # the SPRT reached a decision: start no more games
    verdict: str | None = None  # that first decision, kept whatever finishes later
    sgf_dir = config.out_dir / "sgf" if config.out_dir else None
    log_dir = config.out_dir / "logs" if config.out_dir else None
    for directory in (sgf_dir, log_dir):
        if directory:
            directory.mkdir(parents=True, exist_ok=True)
    jsonl = config.out_dir / "results.jsonl" if config.out_dir else None

    def start(command: str, name: str, worker: int) -> GtpClient:
        stderr = log_dir / f"{name}-worker{worker}.log" if log_dir else None
        return GtpClient(command, name=name, timeout=config.timeout, stderr_path=stderr)

    def worker(worker_id: int) -> None:
        nonlocal verdict
        clients: dict[str, GtpClient | None] = {"a": None, "b": None, "ref": None}

        def ensure() -> tuple[GtpClient, GtpClient, GtpClient | None]:
            if clients["a"] is None:
                clients["a"] = start(config.engine_a, config.name_a, worker_id)
            if clients["b"] is None:
                clients["b"] = start(config.engine_b, config.name_b, worker_id)
            if config.referee and clients["ref"] is None:
                clients["ref"] = start(config.referee, "referee", worker_id)
            return clients["a"], clients["b"], clients["ref"]  # type: ignore[return-value]

        try:
            while True:
                if decided.is_set():
                    return
                try:
                    index, a_is_black, opening = tasks.get_nowait()
                except queue.Empty:
                    return
                a, b, ref = ensure()
                black, white = (a, b) if a_is_black else (b, a)
                result = play_game(
                    index,
                    {BLACK_COLOR: black, WHITE_COLOR: white},
                    {BLACK_COLOR: black.name, WHITE_COLOR: white.name},
                    opening=opening,
                    komi=config.komi,
                    rules=config.rules,
                    max_moves=config.max_moves,
                    board_size=config.board_size,
                    referee=ref,
                )
                if result.error:
                    # Restart any engine whose process died or was killed
                    # after a timeout.
                    for key, client in clients.items():
                        if client is not None and not client.alive:
                            client.close()
                            clients[key] = None
                with lock:
                    results.append(result)
                    if sgf_dir and result.moves:
                        write_sgf(
                            sgf_dir / f"game{index:04d}.sgf",
                            result,
                            config.komi,
                            config.board_size,
                        )
                    if jsonl:
                        with jsonl.open("a") as handle:
                            handle.write(json.dumps(asdict(result)) + "\n")
                    if config.sprt and verdict is None:
                        verdict = _sprt_for(results, config).decision
                        if verdict is not None:
                            decided.set()
                    if on_result:
                        on_result(result, _elo_for(results, config.name_a))
        finally:
            for client in clients.values():
                if client is not None:
                    client.close()

    threads = [
        threading.Thread(target=worker, args=(i,), daemon=True)
        for i in range(max(1, config.parallel))
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    results.sort(key=lambda r: r.index)
    sprt = _sprt_for(results, config) if config.sprt else None
    if sprt is not None:
        sprt.decision = verdict
    digests = [
        hashlib.sha256(" ".join(r.moves).encode()).hexdigest()
        for r in results
        if r.reason != "error"
    ]
    return MatchSummary(
        elo=_elo_for(results, config.name_a),
        results=results,
        black_wins=sum(1 for r in results if r.winner == "B"),
        void_games=sum(1 for r in results if r.reason == "error"),
        duplicate_games=len(digests) - len(set(digests)),
        capped_games=sum(1 for r in results if r.reason == "max_moves"),
        sprt=sprt,
    )


def _sprt_for(results: list[GameResult], config: MatchConfig) -> SprtResult:
    assert config.sprt is not None  # noqa: S101 - callers check
    scores = [s for r in results if (s := r.score_for(config.name_a)) is not None]
    return sprt_status(scores, config.sprt)


def _elo_for(results: list[GameResult], name: str) -> EloEstimate:
    scores = [s for r in results if (s := r.score_for(name)) is not None]
    return estimate_elo(scores)
