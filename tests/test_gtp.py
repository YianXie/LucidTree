"""Tests for the GTP engine (lucidtree.gtp.engine) and match runner (lucidtree.gtp.match)."""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import pytest
import torch
from sgfmill import sgf

from lucidtree.constants import BLACK_COLOR, PASS_MOVE_POSITION, WHITE_COLOR
from lucidtree.go.board import Board
from lucidtree.gtp.engine import (
    GtpEngine,
    GtpError,
    MoveChoice,
    NetworkPicker,
    RandomPicker,
)
from lucidtree.gtp.match import (
    EngineError,
    GameResult,
    GtpClient,
    MatchConfig,
    estimate_elo,
    load_openings,
    parse_final_score,
    play_game,
    run_match,
    schedule,
)
from lucidtree.nn.model import PolicyValueNetwork


class FixedPicker:
    """Plays the given moves in order (None = resign), then passes."""

    def __init__(self, moves: list[tuple[int, int] | None]) -> None:
        self.moves = list(moves)
        self.resets = 0

    def pick(self, board: Board, komi: float, rules: str) -> MoveChoice:
        if not self.moves:
            return MoveChoice(PASS_MOVE_POSITION, 0.5)
        return MoveChoice(self.moves.pop(0), 0.25)

    def reset(self) -> None:
        self.resets += 1


def respond(engine: GtpEngine, line: str) -> str:
    return engine.handle(line)[0]


# -- engine ---------------------------------------------------------------


def test_protocol_basics() -> None:
    engine = GtpEngine(RandomPicker(seed=0))
    assert respond(engine, "protocol_version") == "= 2\n\n"
    assert respond(engine, "7 name") == "=7 LucidTree\n\n"
    assert respond(engine, "known_command genmove") == "= true\n\n"
    assert respond(engine, "known_command frobnicate") == "= false\n\n"
    assert respond(engine, "frobnicate") == "? unknown command\n\n"
    assert respond(engine, "# just a comment") == ""
    assert respond(engine, "boardsize 13") == "? unacceptable size\n\n"
    assert respond(engine, "boardsize 19") == "=\n\n"
    assert engine.handle("quit") == ("=\n\n", True)


def test_play_and_illegal_moves() -> None:
    engine = GtpEngine(RandomPicker(seed=0))
    assert respond(engine, "play b d4") == "=\n\n"
    assert engine.board.state[3][3].color == BLACK_COLOR
    assert respond(engine, "play w D4") == "? illegal move\n\n"
    assert respond(engine, "play w Z99") == "? invalid vertex\n\n"
    assert respond(engine, "play purple D5") == "? invalid color\n\n"
    assert respond(engine, "undo") == "=\n\n"
    assert engine.board.state[3][3].color == 0
    assert respond(engine, "undo") == "? cannot undo\n\n"


def test_genmove_plays_on_the_board() -> None:
    engine = GtpEngine(FixedPicker([(15, 15)]))
    assert respond(engine, "genmove b") == "= Q16\n\n"
    assert engine.board.state[15][15].color == BLACK_COLOR
    assert respond(engine, "lucidtree-winrate") == "= 0.2500\n\n"
    # The engine plays whichever colour it is asked for, even out of turn.
    assert respond(engine, "genmove b") == "= pass\n\n"


def test_genmove_resign_and_finished_game() -> None:
    engine = GtpEngine(FixedPicker([None]))
    assert respond(engine, "genmove w") == "= resign\n\n"
    engine = GtpEngine(FixedPicker([]))
    respond(engine, "play b pass")
    respond(engine, "play w pass")
    assert engine.board.is_terminate()
    assert respond(engine, "genmove b") == "= pass\n\n"


def test_clear_board_resets_picker_and_komi_score() -> None:
    picker = FixedPicker([])
    engine = GtpEngine(picker)
    respond(engine, "komi 6.5")
    respond(engine, "play b D4")
    respond(engine, "play w Q16")
    respond(engine, "play b Q4")
    # Area count with no territory: B 2 stones, W 1 stone + 6.5 komi.
    assert respond(engine, "final_score") == "= W+5.5\n\n"
    respond(engine, "clear_board")
    assert picker.resets == 1
    assert engine.board.get_all_moves() == []


def test_random_picker_never_fills_own_eye() -> None:
    engine = GtpEngine(RandomPicker(seed=1))
    # Black owns A1's neighbours, so A1 is a black eye.
    respond(engine, "play b B1")
    respond(engine, "play w Q16")
    respond(engine, "play b A2")
    state = engine.board.state
    for _ in range(30):
        if state[0][1].color != BLACK_COLOR or state[1][0].color != BLACK_COLOR:
            break  # the eye's walls were captured
        assert respond(engine, "genmove b") != "= A1\n\n"
        respond(engine, "genmove w")


@pytest.fixture(scope="module")
def tiny_model() -> PolicyValueNetwork:
    torch.manual_seed(0)
    return PolicyValueNetwork().eval()


@pytest.mark.parametrize("algo", ["mcts", "nn"])
def test_network_picker_plays_legal_moves(
    tiny_model: PolicyValueNetwork, algo: str
) -> None:
    picker = NetworkPicker(
        tiny_model,
        torch.device("cpu"),
        algo=algo,
        num_simulations=8,
        randomize_moves=2,
        seed=0,
    )
    engine = GtpEngine(picker)
    for color in ("b", "w", "b", "w"):
        reply = respond(engine, f"genmove {color}")
        assert reply.startswith("= ") and "illegal" not in reply
        winrate = float(respond(engine, "lucidtree-winrate")[2:])
        assert 0.0 <= winrate <= 1.0
    assert len(engine.board.get_all_moves()) == 4


def test_network_picker_resigns_after_streak(tiny_model: PolicyValueNetwork) -> None:
    picker = NetworkPicker(
        tiny_model,
        torch.device("cpu"),
        algo="nn",
        resign_threshold=1.01,  # every winrate is below this
        resign_consecutive=2,
    )
    engine = GtpEngine(picker)
    assert respond(engine, "genmove b") != "= resign\n\n"
    assert respond(engine, "genmove b") == "= resign\n\n"
    respond(engine, "clear_board")
    assert respond(engine, "genmove b") != "= resign\n\n"


# -- match ----------------------------------------------------------------


class InProcessClient:
    """Stands in for GtpClient, routing commands to an in-process GtpEngine."""

    def __init__(self, engine: GtpEngine, name: str) -> None:
        self.engine = engine
        self.name = name

    def send(self, command: str) -> str:
        response = self.engine.handle(command)[0].strip()
        if response.startswith("?"):
            raise GtpError(response[1:].strip())
        return response[1:].strip()


def test_parse_final_score() -> None:
    assert parse_final_score("B+3.5") == ("B", "B+3.5")
    assert parse_final_score("w+r") == ("W", "W+R")
    assert parse_final_score("0") == (None, "0")
    with pytest.raises(ValueError):
        parse_final_score("??")


def test_estimate_elo() -> None:
    even = estimate_elo([1.0, 0.0] * 10)
    assert even.elo == pytest.approx(0.0)
    assert even.elo_low < 0 < even.elo_high
    strong = estimate_elo([1.0, 1.0, 1.0, 0.0] * 25)
    assert strong.elo == pytest.approx(400 * math.log10(3))
    assert (strong.wins, strong.draws, strong.losses) == (75, 0, 25)
    assert estimate_elo([1.0, 1.0]).elo == math.inf
    assert estimate_elo([0.5]).draws == 1


def test_schedule_pairs_openings_with_colours_swapped() -> None:
    openings = [[(BLACK_COLOR, (3, 3))], [(BLACK_COLOR, (15, 15))]]
    tasks = schedule(MatchConfig("a", "b", games=5, openings=openings))
    assert len(tasks) == 6
    assert [t[1] for t in tasks] == [True, False] * 3
    assert tasks[0][2] == tasks[1][2] == openings[0]
    assert tasks[2][2] == openings[1]
    assert tasks[4][2] == openings[0]  # wraps around


def _write_sgf(path: Path, moves: list[tuple[str, tuple[int, int]]], **root) -> None:
    game = sgf.Sgf_game(size=19)
    for key, value in root.items():
        game.get_root().set(key, value)
    for color, point in moves:
        game.extend_main_sequence().set_move(color, point)
    path.write_bytes(game.serialise())


def test_load_openings_skips_unusable_games(tmp_path: Path) -> None:
    moves = [("b", (3, 3)), ("w", (15, 15)), ("b", (3, 15)), ("w", (15, 3))]
    _write_sgf(tmp_path / "good.sgf", moves)
    _write_sgf(tmp_path / "dup.sgf", moves)
    _write_sgf(tmp_path / "short.sgf", moves[:2])
    _write_sgf(tmp_path / "handicap.sgf", moves, HA=2)
    (tmp_path / "broken.sgf").write_text("not an sgf")
    openings = load_openings([tmp_path], 3, rng=random.Random(0))
    assert openings == [
        [(BLACK_COLOR, (3, 3)), (WHITE_COLOR, (15, 15)), (BLACK_COLOR, (3, 15))]
    ]


def test_load_openings_accepts_zero_handicap(tmp_path: Path) -> None:
    # KataGo's self-play games say HA[0]
    (tmp_path / "even.sgf").write_text("(;GM[1]SZ[19]HA[0];B[dd];W[pp])")
    (tmp_path / "bad.sgf").write_text("(;GM[1]SZ[19]HA[1];B[dd];W[pp])")
    assert len(load_openings([tmp_path], 2)) == 1


def test_play_game_resign_and_opening() -> None:
    black = InProcessClient(GtpEngine(FixedPicker([(2, 2)])), "a")
    white = InProcessClient(GtpEngine(FixedPicker([None])), "b")
    result = play_game(
        0,
        {BLACK_COLOR: black, WHITE_COLOR: white},  # ty: ignore[invalid-argument-type]
        {BLACK_COLOR: "a", WHITE_COLOR: "b"},
        opening=[(BLACK_COLOR, (3, 3)), (WHITE_COLOR, (15, 15))],
        komi=7.5,
        rules="chinese",
        max_moves=100,
    )
    assert result.winner == "B" and result.score == "B+R"
    assert result.moves == ["B D4", "W Q16", "B C3", "W resign"]
    assert result.score_for("a") == 1.0 and result.score_for("b") == 0.0
    # Both engines saw the opening and black's move.
    assert white.engine.board.state[2][2].color == BLACK_COLOR


def test_play_game_illegal_move_forfeits() -> None:
    black = InProcessClient(GtpEngine(FixedPicker([(3, 3)])), "a")
    white = InProcessClient(GtpEngine(FixedPicker([])), "b")
    # White claims to play on black's stone; its own engine does not check
    # what it reports, so fake the reply.
    white.send = lambda command: "D4" if command.startswith("genmove") else ""  # type: ignore[method-assign]
    result = play_game(
        1,
        {BLACK_COLOR: black, WHITE_COLOR: white},  # ty: ignore[invalid-argument-type]
        {BLACK_COLOR: "a", WHITE_COLOR: "b"},
        opening=[],
        komi=7.5,
        rules="chinese",
        max_moves=100,
    )
    assert (result.winner, result.reason, result.score) == ("B", "illegal", "B+F")
    assert result.error and "illegal" in result.error


def test_play_game_two_passes_scores_with_naive_count() -> None:
    black = InProcessClient(GtpEngine(FixedPicker([(3, 3)])), "a")
    white = InProcessClient(GtpEngine(FixedPicker([])), "b")
    result = play_game(
        2,
        {BLACK_COLOR: black, WHITE_COLOR: white},  # ty: ignore[invalid-argument-type]
        {BLACK_COLOR: "a", WHITE_COLOR: "b"},
        opening=[],
        komi=0.5,
        rules="chinese",
        max_moves=100,
    )
    # B D4, W pass, B pass, W pass would be one too many: two passes end it.
    assert result.moves == ["B D4", "W pass", "B pass"]
    assert result.reason == "score"
    assert result.score == "B+360.5"  # 1 stone + 360 points of territory


def test_void_game_counts_for_nobody() -> None:
    result = GameResult(0, "a", "b", None, "error", "Void")
    assert result.score_for("a") is None


def test_run_match_end_to_end(tmp_path: Path) -> None:
    command = f"{sys.executable} -m lucidtree.gtp --algo random --seed {{}}"
    config = MatchConfig(
        engine_a=command.format(1),
        engine_b=command.format(2),
        name_a="r1",
        name_b="r2",
        games=4,
        parallel=2,
        max_moves=30,
        out_dir=tmp_path,
        timeout=60,
    )
    summary = run_match(config)
    assert len(summary.results) == 4
    assert summary.void_games == 0
    assert summary.elo.games == 4
    assert [r.index for r in summary.results] == [0, 1, 2, 3]
    assert {r.black for r in summary.results} == {"r1", "r2"}
    assert all(r.reason == "max_moves" for r in summary.results)
    assert summary.capped_games == 4
    assert len(list((tmp_path / "sgf").glob("*.sgf"))) == 4
    assert len((tmp_path / "results.jsonl").read_text().splitlines()) == 4


def test_timed_out_engine_is_killed_not_reused() -> None:
    # Reads commands but never answers: a late reply must not be read as the
    # answer to a later command, so the client kills the engine.
    command = (
        f'{sys.executable} -c "import sys, time\nfor _ in sys.stdin: time.sleep(60)"'
    )
    client = GtpClient(command, name="slow", timeout=0.5)
    try:
        with pytest.raises(EngineError, match="timed out"):
            client.send("genmove b")
        assert not client.alive
    finally:
        client.close()
