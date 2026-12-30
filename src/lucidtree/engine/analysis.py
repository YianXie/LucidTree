# fmt: off

import random
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any, cast

import numpy as np
import torch

from lucidtree.constants import BOARD_SIZE
from lucidtree.go.board import Board
from lucidtree.go.coordinates import gtp_to_index, gtp_to_row_col, row_col_to_gtp
from lucidtree.go.exceptions import BadRequestError
from lucidtree.go.player import Player
from lucidtree.nn.agent import (
    DEFAULT_MODEL_NAME,
    DEFAULT_MODEL_NAMES,
    get_policy_value,
    load_model,
    pick_moves_mcts,
    pick_moves_minimax,
    pick_moves_nn,
)
from lucidtree.nn.features import value_to_winrate
from lucidtree.nn.model import PolicyValueModel

# fmt: on

# Seeded requests reseed the process-wide RNGs. Holding this lock while one
# runs keeps two seeded requests from interleaving their random streams.
_SEED_LOCK = threading.Lock()

# np.random.seed accepts only 0 .. 2**32 - 1.
MAX_SEED = 2**32 - 1


def load_requested_model(
    params: dict[str, Any], device: torch.device, board_size: int = BOARD_SIZE
) -> tuple[str, PolicyValueModel]:
    """
    Load the checkpoint a request names in params.model (by default, the one
    for the board size: v3 on 19x19, v3-9x9 on 9x9)

    A model the client asked for that this server does not have is a bad
    request, and so is a 9x9 board without the optional 9x9 checkpoint. A
    missing main default (v3) stays a server error, which the health check
    also reports.

    Raises:
        BadRequestError: if params.model names a checkpoint that is not present

    Returns:
        tuple[str, PolicyValueModel]: the model name and the loaded model
    """
    default = DEFAULT_MODEL_NAMES.get(board_size, DEFAULT_MODEL_NAME)
    model_name = params.get("model", default)
    try:
        return model_name, load_model(model=model_name, device=device)
    except FileNotFoundError:
        if model_name == DEFAULT_MODEL_NAME:
            raise
        raise BadRequestError(
            f"Model '{model_name}' is not available on this server."
        ) from None


def require_board_size(
    model_name: str, model: PolicyValueModel, size: int, *, trained: bool = False
) -> None:
    """
    Check that a model can be used on a board of `size`

    Args:
        model_name (str): the name to show in the error
        model (PolicyValueModel): the loaded model
        size (int): the requested board size
        trained (bool, optional): also require that the model was trained on
            this size. A v2-architecture network runs on any size, but its
            winrates mean nothing on one it has never seen. Defaults to False.

    Raises:
        BadRequestError: if it cannot
    """
    if model.supports_board_size(size) and (
        not trained or model.trained_board_size == size
    ):
        return
    own = model.trained_board_size
    reason = "is trained on" if trained else "only supports"
    raise BadRequestError(
        f"Model '{model_name}' {reason} {own}x{own} boards, but a {size}x{size} "
        f"board was provided. Use a {size}x{size} model, or 'katago'."
    )


@contextmanager
def _seeded_rngs(seed: int) -> Generator[None]:
    """
    Seed Python, NumPy and torch for the duration of the block, then put
    their previous states back, so a request's seed does not leak into the
    requests that follow it on the same worker.
    """
    with _SEED_LOCK:
        py_state = random.getstate()
        np_state = np.random.get_state()
        devices = (
            list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        )
        with torch.random.fork_rng(devices=devices):
            try:
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                yield
            finally:
                random.setstate(py_state)
                np.random.set_state(np_state)


def analyze_position(
    algo: str,
    board: Board,
    komi: float,
    rules: str,
    to_play: Player,
    params: dict[str, Any],
    output: dict[str, Any],
    *,
    time_budget_ms: float | None = None,
) -> dict[str, Any]:
    """
    Analyze a position

    See :func:`_analyze_position` for the arguments. When `params.seed` is
    set, the analysis runs with all RNGs seeded from it and the previous RNG
    states are restored afterwards.

    Raises:
        BadRequestError: if params.seed is not an integer, or for any invalid
            request detail reported by :func:`_analyze_position`
    """
    kwargs: dict[str, Any] = {
        "algo": algo,
        "board": board,
        "komi": komi,
        "rules": rules,
        "to_play": to_play,
        "params": params,
        "output": output,
        "time_budget_ms": time_budget_ms,
    }
    seed = params.get("seed", None)
    if seed is None or seed == "":
        return _analyze_position(**kwargs)
    if isinstance(seed, bool) or (isinstance(seed, float) and not seed.is_integer()):
        raise BadRequestError(f"params.seed must be a valid integer, but got '{seed}'.")
    try:
        seed = int(seed)
    except (ValueError, TypeError, OverflowError):
        raise BadRequestError(f"params.seed must be a valid integer, but got '{seed}'.")
    if not 0 <= seed <= MAX_SEED:
        raise BadRequestError(
            f"params.seed must be between 0 and {MAX_SEED}, but got {seed}."
        )
    with _seeded_rngs(seed):
        return _analyze_position(**kwargs)


def _prediction_graphs(
    board: Board,
    top_moves: list[tuple[int, int]],
    length: int,
    pick_next: Callable[[Player], tuple[int, int]],
    *,
    deadline: float | None = None,
) -> tuple[list[list[tuple[int, int]]], bool]:
    """
    For each top move, play it and then `length` follow-up moves chosen by
    `pick_next(player_to_move)`, recording the follow-ups. The board is
    restored afterwards.

    A graph stops early when the game ends (two passes in a row), or when
    `deadline` (a `time.perf_counter()` value) has passed.

    Returns:
        tuple[list[list[tuple[int, int]]], bool]: the graphs, and whether any
            graph was cut short by the deadline
    """
    graphs: list[list[tuple[int, int]]] = []
    truncated = False
    original_player = board.get_current_player()
    for move in top_moves:
        graph: list[tuple[int, int]] = []
        next_best_move = move
        current_player = original_player
        played = 0
        for _ in range(length):
            if board.is_terminate():
                break
            board.place_move(next_best_move, current_player.get_color())
            played += 1
            current_player = cast(Player, current_player.opponent)
            if board.is_terminate():
                break
            if deadline is not None and time.perf_counter() >= deadline:
                truncated = True
                break
            next_best_move = pick_next(current_player)
            graph.append(next_best_move)
        for _ in range(played):
            board.undo()
        graphs.append(graph)
    return graphs, truncated


def _analyze_position(
    algo: str,
    board: Board,
    komi: float,
    rules: str,
    to_play: Player,
    params: dict[str, Any],
    output: dict[str, Any],
    *,
    time_budget_ms: float | None = None,
) -> dict[str, Any]:
    """
    Analyze a position

    Args:
        algo (str): the algorithm to use
        board (Board): the board
        komi (float): the komi value to apply when calculating scores
        rules (str): the rules (japanese or chinese) to apply when calculating scores
        to_play (Player): the player to play
        params (dict[str, Any]): the parameters for the algorithm
        output (dict[str, Any]): the output for the algorithm
        time_budget_ms (float | None, optional): a wall-clock budget for the
            whole analysis, prediction graphs included. Every search is given
            at most the time that remains, and prediction graphs stop early
            once it runs out. None means no overall budget.

    Raises:
        BadRequestError: if the algorithm or the requested model cannot play
            on a board of this size

    Returns:
        dict[str, Any]: the analyzed position
    """
    # Minimax's default depth is already slow on 19x19 and it is not tuned for
    # other sizes. The networks are checked once they are loaded.
    if algo == "minimax" and board.size != BOARD_SIZE:
        raise BadRequestError(
            f"Algorithm '{algo}' only supports {BOARD_SIZE}x{BOARD_SIZE} boards, "
            f"but a {board.size}x{board.size} board was provided."
        )
    max_time_ms = params.get("max_time_ms")
    if max_time_ms is not None:
        if not isinstance(max_time_ms, (int, float)) or max_time_ms < 0:
            raise BadRequestError(
                "params.max_time_ms must be non-negative when provided; "
                "use a positive value for a time limit, or 0 / omit for no limit."
            )
    use_time_limit = max_time_ms is not None and max_time_ms > 0
    if time_budget_ms is not None and time_budget_ms <= 0:
        raise BadRequestError("time_budget_ms must be positive when provided.")

    include_top_moves = output.get("include_top_moves", 5)
    if not isinstance(include_top_moves, int) or include_top_moves < 1:
        raise BadRequestError(
            "output.include_top_moves must be a positive integer, "
            f"but got {include_top_moves}."
        )

    include_prediction_graphs = output.get("include_prediction_graphs", False)
    prediction_graph_lengths: int | None = output.get("prediction_graph_lengths", None)
    if include_prediction_graphs and (
        prediction_graph_lengths is None
        or prediction_graph_lengths <= 0
        or prediction_graph_lengths > 10
    ):
        raise BadRequestError(
            f"output.prediction_graph_lengths must be between 1-10 when output.include_prediction_graphs is set to true, received {prediction_graph_lengths}"
        )
    if include_prediction_graphs and (
        board.get_black_player().opponent is None
        or board.get_white_player().opponent is None
    ):
        raise BadRequestError("One or more player attributes in the board are None.")

    if board.is_terminate():
        raise BadRequestError(
            "The game is already over (two consecutive passes), "
            "so there is no move to analyze."
        )

    # The network reads the side to move from the board, while the searches
    # take it from `to_play`. Make them agree, so a request whose move list
    # does not alternate (or that passes the turn explicitly) is analyzed for
    # the side it names instead of with a flipped value.
    board.set_current_player(to_play.get_color())

    start = time.perf_counter()
    deadline = start + time_budget_ms / 1000.0 if time_budget_ms is not None else None

    def search_time_limit() -> float | None:
        """The max_time_ms for the next search: the request's own limit,
        capped by whatever remains of the overall budget."""
        if deadline is None:
            return max_time_ms if use_time_limit else None
        remaining_ms = max(1.0, (deadline - time.perf_counter()) * 1000.0)
        if use_time_limit:
            return min(float(cast(float, max_time_ms)), remaining_ms)
        return remaining_ms

    model: PolicyValueModel | None = None
    policy_device: torch.device | None = None
    include_visits = False  # only MCTS produces visit counts
    visits: list[int] | None = None

    # Sample the chosen move (top_moves[0]) instead of always taking the best
    # one: from the root visits (MCTS) or the policy (nn). 0 = deterministic.
    # Prediction graphs stay deterministic. Minimax ignores it.
    move_temperature = float(params.get("move_temperature", 0.0) or 0.0)
    if move_temperature < 0:
        raise BadRequestError(
            f"params.move_temperature must be >= 0, but got {move_temperature}."
        )

    match algo:
        case "mcts":
            num_simulations = params.get("num_simulations", 1000)
            c_puct = params.get("c_puct", 1.5)
            dirichlet_alpha = params.get("dirichlet_alpha", 0.0)
            dirichlet_epsilon = params.get("dirichlet_epsilon", 0.0)
            value_weight = params.get("value_weight", 1.0)
            policy_weight = params.get("policy_weight", 1.0)
            select_by = params.get("select_by", "visit_count")
            include_visits = output.get("include_visits", True)

            # Load once: every search below (and the policy/winrate block) reuses it.
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model_name, model = load_requested_model(params, device, board.size)
            require_board_size(model_name, model, board.size)
            policy_device = device

            mcts_stats: dict[str, Any] = {}
            mcts_kw: dict[str, Any] = {
                "model": model,
                "num_simulations": num_simulations,
                "c_puct": c_puct,
                "dirichlet_alpha": dirichlet_alpha,
                "dirichlet_epsilon": dirichlet_epsilon,
                "value_weight": value_weight,
                "policy_weight": policy_weight,
                "select_by": select_by,
                "komi": komi,
                "rules": rules,
                "stats_out": mcts_stats,
                "include_top_moves": include_top_moves,
                "include_visits": include_visits,
            }
            limit = search_time_limit()
            if limit is not None:
                mcts_kw["max_time_ms"] = limit
            top_moves, visits = pick_moves_mcts(
                board, to_play, move_temperature=move_temperature, **mcts_kw
            )

            stats = {
                "model": str(model_name) if model_name is not None else None,
                "num_simulations": num_simulations,
                "c_puct": c_puct,
                "dirichlet_alpha": dirichlet_alpha,
                "dirichlet_epsilon": dirichlet_epsilon,
                "value_weight": value_weight,
                "policy_weight": policy_weight,
                "select_by": select_by,
                "include_visits": include_visits,
                "move_temperature": move_temperature,
                "simulations_run": mcts_stats.get("simulations_run", num_simulations),
            }
            if use_time_limit:
                stats["max_time_ms"] = max_time_ms

            if include_prediction_graphs:
                mcts_kw_single: dict[str, Any] = {**mcts_kw, "include_top_moves": 1}

                def pick_next_mcts(player: Player) -> tuple[int, int]:
                    kw = dict(mcts_kw_single)
                    limit = search_time_limit()
                    if limit is not None:
                        kw["max_time_ms"] = limit
                    return pick_moves_mcts(board, player, **kw)[0][0]

                graphs, truncated = _prediction_graphs(
                    board,
                    top_moves,
                    cast(int, prediction_graph_lengths),
                    pick_next_mcts,
                    deadline=deadline,
                )
                stats["prediction_graphs"] = graphs
                stats["prediction_graphs_truncated"] = truncated

        case "nn":
            policy_softmax_temperature = params.get("temperature", 0.0)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            nn_kw: dict[str, Any] = {
                "device": device,
                "temperature": policy_softmax_temperature,
                "include_top_moves": include_top_moves,
            }
            if use_time_limit:
                nn_kw["max_time_ms"] = max_time_ms

            model_name, checkpoint_model = load_requested_model(
                params, device, board.size
            )
            require_board_size(model_name, checkpoint_model, board.size)
            top_moves = pick_moves_nn(
                model=checkpoint_model,
                board=board,
                move_temperature=move_temperature,
                **nn_kw,
            )

            model = checkpoint_model
            policy_device = device

            stats = {
                "model": str(model_name) if model_name is not None else None,
                "policy_softmax_temperature": policy_softmax_temperature,
                "move_temperature": move_temperature,
            }

            if include_prediction_graphs:
                nn_kw_single = {**nn_kw, "include_top_moves": 1}
                graphs, truncated = _prediction_graphs(
                    board,
                    top_moves,
                    cast(int, prediction_graph_lengths),
                    lambda _player: pick_moves_nn(
                        model=checkpoint_model, board=board, **nn_kw_single
                    )[0],
                    deadline=deadline,
                )
                stats["prediction_graphs"] = graphs
                stats["prediction_graphs_truncated"] = truncated

        case "minimax":
            depth = params.get("depth", 3)
            use_alpha_beta = params.get("use_alpha_beta", True)

            minimax_stats: dict[str, Any] = {}
            mm_kw: dict[str, Any] = {
                "depth": depth,
                "use_alpha_beta": use_alpha_beta,
                "komi": komi,
                "rules": rules,
                "stats_out": minimax_stats,
                "include_top_moves": include_top_moves,
            }
            limit = search_time_limit()
            if limit is not None:
                mm_kw["max_time_ms"] = limit

            top_moves = pick_moves_minimax(board, to_play, **mm_kw)

            stats = {
                "depth": depth,
                "use_alpha_beta": use_alpha_beta,
                "search_depth_reached": minimax_stats.get(
                    "search_depth_reached", depth
                ),
            }
            if use_time_limit:
                stats["max_time_ms"] = max_time_ms

            if include_prediction_graphs:
                mm_kw_single = {**mm_kw, "include_top_moves": 1, "stats_out": None}

                def pick_next_minimax(player: Player) -> tuple[int, int]:
                    kw = dict(mm_kw_single)
                    limit = search_time_limit()
                    if limit is not None:
                        kw["max_time_ms"] = limit
                    return pick_moves_minimax(board, player, **kw)[0]

                graphs, truncated = _prediction_graphs(
                    board,
                    top_moves,
                    cast(int, prediction_graph_lengths),
                    pick_next_minimax,
                    deadline=deadline,
                )
                stats["prediction_graphs"] = graphs
                stats["prediction_graphs_truncated"] = truncated

        case _:
            raise BadRequestError(f"Invalid algorithm {algo}")

    end = time.perf_counter()
    elapsed_ms = round((end - start) * 1000, 2)

    top_moves_gtp: list[dict[str, Any]] = []
    for top_move_row_col in top_moves:
        top_moves_gtp.append({"move": row_col_to_gtp(*top_move_row_col)})

    include_policy = output.get("include_policy", False)
    include_winrate = output.get("include_winrate", False)
    if include_policy or include_winrate:
        infer_device: torch.device
        if model is None:
            infer_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            _, model = load_requested_model(params, infer_device)
        else:
            infer_device = cast(torch.device, policy_device)
        policy_softmax_temperature = float(params.get("temperature", 0.0))
        policy, value = get_policy_value(
            model,
            board,
            device=infer_device,
            temperature=policy_softmax_temperature,
        )
        if include_policy:
            policy = policy.tolist()
            stats["policy"] = policy
            for top_move_gtp in top_moves_gtp:
                top_move_gtp["policy"] = policy[
                    gtp_to_index(top_move_gtp["move"], board.size)
                ]
        if include_winrate:
            stats["winrate"] = value_to_winrate(
                value, board.get_current_player().get_color()
            )
            for top_move_gtp in top_moves_gtp:
                board.place_move(
                    gtp_to_row_col(top_move_gtp["move"]), to_play.get_color()
                )
                _, value = get_policy_value(
                    model,
                    board,
                    device=infer_device,
                    temperature=policy_softmax_temperature,
                )
                top_move_gtp["winrate"] = value_to_winrate(
                    value, board.get_current_player().get_color()
                )
                board.undo()

    if include_visits and visits is not None:
        for top_move_gtp, visit_count in zip(top_moves_gtp, visits, strict=False):
            top_move_gtp["visits"] = visit_count

    return {
        "top_moves": top_moves_gtp,
        "algorithm": algo,
        "stats": {
            **stats,
            "elapsed_ms": elapsed_ms,
        },
    }
