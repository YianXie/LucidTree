"""
Translate LucidTree analysis/winrate requests to KataGo queries and back.

The response has the same shape as LucidTree's own analysis
(`engine.analysis.analyze_position`), so clients render it the same way, plus
KataGo extras: `score_lead` per move and for the position, and `ownership`.

Index conventions, on a board of size n: LucidTree's policy/ownership index is
`row * n + col` with row 0 at the bottom (GTP row 1); KataGo's is `y * n + x`
with y = 0 at the top (GTP row n). A pass is n * n in both. Winrates, score
leads and ownership are reported from Black's point of view (see
default_analysis.cfg).
"""

import time
from collections.abc import Callable
from typing import Any

from lucidtree.constants import BOARD_SIZE
from lucidtree.go.coordinates import gtp_to_row_col
from lucidtree.go.exceptions import BadRequestError
from lucidtree.katago.engine import KATAGO_MODEL_NAME, KataGoEngine, get_engine

# Waiting this long past a search's own maxTime is a KataGo failure.
RESPONSE_GRACE_S = 30.0

KATAGO_RULES = {"japanese": "japanese", "chinese": "chinese"}

DEFAULT_MAX_VISITS = 500


def katago_index_to_lucidtree(index: int, board_size: int = BOARD_SIZE) -> int:
    """KataGo's top-down board index to LucidTree's bottom-up one."""
    if index == board_size * board_size:
        return index  # pass
    y, x = divmod(index, board_size)
    return (board_size - 1 - y) * board_size + x


def to_lucidtree_order(
    values: list[float], board_size: int = BOARD_SIZE
) -> list[float]:
    """Reorder a KataGo policy (362 on 19x19) or ownership (361) array."""
    out = [0.0] * len(values)
    for i, value in enumerate(values):
        out[katago_index_to_lucidtree(i, board_size)] = value
    return out


def _gtp(move: str) -> str:
    """KataGo's move text in LucidTree's spelling ('pass' -> 'PASS')."""
    return move.upper()


def _katago_move(point: str) -> str:
    return "pass" if point.strip().upper() == "PASS" else point.strip().upper()


def _winrate(black: float) -> dict[str, float]:
    black_pct = black * 100.0
    return {"black": black_pct, "white": 100.0 - black_pct}


def _row_col(move: str) -> tuple[int, int]:
    return gtp_to_row_col(_gtp(move))


def _scale_policy(policy: list[float], temperature: float) -> list[float]:
    """Softmax temperature on probabilities, as LucidTree's network applies
    it: 0 and 1 mean unscaled; illegal points (KataGo's -1) stay -1."""
    if temperature in (0.0, 1.0):
        return policy
    scaled = [
        p ** (1.0 / temperature) if p > 0 else (0.0 if p == 0 else p) for p in policy
    ]
    total = sum(p for p in scaled if p > 0)
    if total <= 0:
        return policy
    return [p / total if p >= 0 else p for p in scaled]


def _base_query(
    moves: list[tuple[str, str]],
    to_play: str,
    komi: float,
    rules: str,
    board_size: int = BOARD_SIZE,
) -> dict[str, Any]:
    if rules not in KATAGO_RULES:
        raise BadRequestError(f"KataGo does not support rules {rules!r}.")
    if not (komi * 2).is_integer() or not -150 <= komi <= 150:
        raise BadRequestError(
            f"KataGo needs a komi that is a whole or half number, got {komi}."
        )
    katago_moves = [[color, _katago_move(point)] for color, point in moves]
    query: dict[str, Any] = {
        "moves": katago_moves,
        "rules": KATAGO_RULES[rules],
        "komi": komi,
        "boardXSize": board_size,
        "boardYSize": board_size,
    }
    if not katago_moves:
        query["initialPlayer"] = to_play
    elif katago_moves[-1][0] == to_play:
        # KataGo takes the side to move from the move list. When the request
        # names the side that just moved, let the other side pass first.
        query["moves"] = [*katago_moves, ["W" if to_play == "B" else "B", "pass"]]
    return query


def _time_left_s(deadline: float | None) -> float | None:
    if deadline is None:
        return None
    return max(0.05, deadline - time.perf_counter())


def analyze_with_katago(
    *,
    algo: str,
    moves: list[tuple[str, str]],
    to_play: str,
    komi: float,
    rules: str,
    params: dict[str, Any],
    output: dict[str, Any],
    board_size: int = BOARD_SIZE,
    time_budget_ms: float | None = None,
    engine: KataGoEngine | None = None,
) -> dict[str, Any]:
    """
    Analyze a position with KataGo

    `algo` "mcts" runs KataGo's search (params.max_visits, falling back to
    params.num_simulations; params.wide_root_noise; params.max_time_ms).
    `algo` "nn" reads KataGo's raw network (one visit), ranking moves by policy.

    Raises:
        BadRequestError: for an algorithm KataGo has no equivalent of, an
            unsupported komi/rule, a move KataGo rejects, or KataGo missing
        KataGoError: if KataGo crashes or does not answer

    Returns:
        dict[str, Any]: {"top_moves", "algorithm", "stats"} like LucidTree's
    """
    if algo not in ("mcts", "nn"):
        raise BadRequestError(
            f"Algorithm '{algo}' is not available with KataGo; use 'mcts' "
            "(KataGo's search) or 'nn' (KataGo's raw network)."
        )
    engine = engine or get_engine()
    start = time.perf_counter()
    deadline = start + time_budget_ms / 1000.0 if time_budget_ms is not None else None

    include_top_moves = int(output.get("include_top_moves", 5))
    include_policy = bool(output.get("include_policy", False))
    include_winrate = bool(output.get("include_winrate", False))
    include_visits = bool(output.get("include_visits", True)) and algo == "mcts"
    include_ownership = bool(output.get("include_ownership", False))
    graph_length = (
        int(output.get("prediction_graph_lengths") or 0)
        if output.get("include_prediction_graphs", False)
        else 0
    )
    temperature = float(params.get("temperature", 0.0) or 0.0)

    base = _base_query(moves, to_play, komi, rules, board_size)
    top_moves: list[dict[str, Any]]
    stats: dict[str, Any] = {
        "model": KATAGO_MODEL_NAME,
        "network": engine.settings.network_name,
    }

    def timeout_s(search_s: float | None) -> float:
        left = _time_left_s(deadline)
        if left is not None:
            return left + RESPONSE_GRACE_S
        return (search_s or 600.0) + RESPONSE_GRACE_S

    if algo == "mcts":
        max_visits = params.get("max_visits") or params.get("num_simulations")
        max_visits = int(max_visits or DEFAULT_MAX_VISITS)
        override: dict[str, Any] = {}
        max_time_ms = params.get("max_time_ms")
        max_time_s: float | None = (
            float(max_time_ms) / 1000.0 if max_time_ms and max_time_ms > 0 else None
        )
        left = _time_left_s(deadline)
        if left is not None:
            max_time_s = left if max_time_s is None else min(max_time_s, left)
        if max_time_s is not None:
            override["maxTime"] = max_time_s
        wide_root_noise = params.get("wide_root_noise")
        if wide_root_noise is not None:
            override["wideRootNoise"] = float(wide_root_noise)
        query = {
            **base,
            "maxVisits": max_visits,
            "includePolicy": include_policy,
            "includeOwnership": include_ownership,
            "analysisPVLen": max(1, graph_length + 1),
        }
        if override:
            query["overrideSettings"] = override
        response = engine.query(query, timeout_s=timeout_s(max_time_s))[0]

        move_infos = sorted(response.get("moveInfos", []), key=lambda m: m["order"])
        move_infos = move_infos[:include_top_moves]
        root = response.get("rootInfo", {})
        top_moves = []
        for info in move_infos:
            entry: dict[str, Any] = {
                "move": _gtp(info["move"]),
                "score_lead": info.get("scoreLead"),
            }
            if include_visits:
                entry["visits"] = info.get("visits")
            if include_winrate:
                entry["winrate"] = _winrate(info["winrate"])
            if include_policy:
                entry["policy"] = info.get("prior")
            top_moves.append(entry)
        stats.update(
            {
                "max_visits": max_visits,
                "visits": root.get("visits"),
                "score_lead": root.get("scoreLead"),
            }
        )
        if max_time_ms:
            stats["max_time_ms"] = max_time_ms
        if wide_root_noise is not None:
            stats["wide_root_noise"] = wide_root_noise
        if include_winrate:
            stats["winrate"] = _winrate(root["winrate"])
        if include_policy and "policy" in response:
            stats["policy"] = to_lucidtree_order(
                _scale_policy(response["policy"], temperature), board_size
            )
            if temperature not in (0.0, 1.0):
                # Keep top-move priors consistent with the scaled policy.
                for entry, info in zip(top_moves, move_infos, strict=True):
                    row_col = _row_col(info["move"])
                    entry["policy"] = stats["policy"][_lt_index(row_col, board_size)]
        if include_ownership and "ownership" in response:
            stats["ownership"] = to_lucidtree_order(response["ownership"], board_size)
        if graph_length:
            stats["prediction_graphs"] = [
                [_row_col(m) for m in info.get("pv", [])[1 : graph_length + 1]]
                for info in move_infos
            ]
            stats["prediction_graphs_truncated"] = False

    else:  # "nn": KataGo's raw network, one visit
        raw_query = {
            **base,
            "maxVisits": 1,
            "includePolicy": True,
            "includeOwnership": include_ownership,
        }
        response = engine.query(raw_query, timeout_s=timeout_s(None))[0]
        root = response.get("rootInfo", {})
        policy = response["policy"]
        ranked = sorted(
            (i for i, p in enumerate(policy) if p >= 0),
            key=lambda i: policy[i],
            reverse=True,
        )[:include_top_moves]
        top_points = [_katago_point(i, board_size) for i in ranked]
        top_moves = [{"move": point, "score_lead": None} for point in top_points]
        stats.update({"score_lead": root.get("rawLead", root.get("scoreLead"))})
        if include_winrate:
            stats["winrate"] = _winrate(root.get("rawWinrate", root["winrate"]))
        scaled = _scale_policy(policy, temperature)
        if include_policy:
            stats["policy"] = to_lucidtree_order(scaled, board_size)
            for entry, i in zip(top_moves, ranked, strict=True):
                entry["policy"] = scaled[i]
        if include_ownership and "ownership" in response:
            stats["ownership"] = to_lucidtree_order(response["ownership"], board_size)
        stats["policy_softmax_temperature"] = temperature

        if include_winrate and top_moves:
            # The value after each candidate: one raw evaluation per move,
            # sent together so KataGo batches them.
            child_queries = [_child_query(base, to_play, point) for point in top_points]
            children = engine.query_many(child_queries, timeout_s=timeout_s(None))
            for entry, child in zip(top_moves, children, strict=True):
                child_root = child[0].get("rootInfo", {})
                entry["winrate"] = _winrate(
                    child_root.get("rawWinrate", child_root.get("winrate", 0.5))
                )
                entry["score_lead"] = child_root.get(
                    "rawLead", child_root.get("scoreLead")
                )

        if graph_length:
            graphs, truncated = _greedy_graphs(
                engine,
                base,
                to_play,
                top_points,
                graph_length,
                deadline,
                timeout_s,
                board_size,
            )
            stats["prediction_graphs"] = graphs
            stats["prediction_graphs_truncated"] = truncated

    stats["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 2)
    return {"top_moves": top_moves, "algorithm": algo, "stats": stats}


def _lt_index(row_col: tuple[int, int], board_size: int) -> int:
    row, col = row_col
    if row < 0:
        return board_size * board_size  # pass
    return row * board_size + col


def _katago_point(katago_index: int, board_size: int) -> str:
    """A KataGo policy index as a GTP point ('PASS' for the last one)."""
    if katago_index == board_size * board_size:
        return "PASS"
    y, x = divmod(katago_index, board_size)
    letters = "ABCDEFGHJKLMNOPQRST"
    return f"{letters[x]}{board_size - y}"


def _other(color: str) -> str:
    return "W" if color == "B" else "B"


def _child_query(base: dict[str, Any], color: str, point: str) -> dict[str, Any]:
    query = {k: v for k, v in base.items() if k != "initialPlayer"}
    query["moves"] = [*base["moves"], [color, _katago_move(point)]]
    query["maxVisits"] = 1
    return query


def _greedy_graphs(
    engine: KataGoEngine,
    base: dict[str, Any],
    to_play: str,
    top_points: list[str],
    length: int,
    deadline: float | None,
    timeout_s: Callable[[float | None], float],
    board_size: int,
) -> tuple[list[list[tuple[int, int]]], bool]:
    """
    For each candidate, follow KataGo's top policy move `length` times (the
    raw-network counterpart of a principal variation). All candidates advance
    one ply per round, in one batch.
    """
    lines: list[list[list[str]]] = [
        [*base["moves"], [to_play, _katago_move(p)]] for p in top_points
    ]
    colors = [_other(to_play) for _ in top_points]
    graphs: list[list[tuple[int, int]]] = [[] for _ in top_points]
    active = [True] * len(top_points)
    truncated = False
    for _ in range(length):
        indices = [i for i, a in enumerate(active) if a]
        if not indices:
            break
        if deadline is not None and time.perf_counter() >= deadline:
            truncated = True
            break
        queries = []
        for i in indices:
            query = {k: v for k, v in base.items() if k != "initialPlayer"}
            query.update({"moves": lines[i], "maxVisits": 1, "includePolicy": True})
            queries.append(query)
        results = engine.query_many(queries, timeout_s=timeout_s(None))
        for i, result in zip(indices, results, strict=True):
            policy = result[0]["policy"]
            best = max(range(len(policy)), key=lambda j: policy[j])
            point = _katago_point(best, board_size)
            graphs[i].append(gtp_to_row_col(point))
            last = lines[i][-1][1]
            lines[i] = [*lines[i], [colors[i], _katago_move(point)]]
            colors[i] = _other(colors[i])
            if point == "PASS" and last == "pass":
                active[i] = False
    return graphs, truncated


def winrate_with_katago(
    moves: list[tuple[str, str]],
    params: dict[str, Any],
    *,
    komi: float = 6.5,
    rules: str = "japanese",
    board_size: int = BOARD_SIZE,
    time_budget_ms: float | None = None,
    engine: KataGoEngine | None = None,
) -> list[dict[str, float]]:
    """
    Black/White winrate after each move, from KataGo's raw network
    (params.max_visits, default 1, for a searched value instead)

    Returns:
        list[dict[str, float]]: per move {"black", "white", "score_lead"}
    """
    if not moves:
        return []
    engine = engine or get_engine()
    query = {
        **_base_query(moves, moves[0][0], komi, rules, board_size),
        "maxVisits": int(params.get("max_visits") or 1),
        "analyzeTurns": list(range(1, len(moves) + 1)),
    }
    # _base_query may append a pass to fix the side to move; not wanted here.
    query["moves"] = [[c, _katago_move(p)] for c, p in moves]
    query.pop("initialPlayer", None)
    timeout = (time_budget_ms / 1000.0 if time_budget_ms else 600.0) + RESPONSE_GRACE_S
    responses = engine.query(query, timeout_s=timeout, expected=len(moves))
    responses.sort(key=lambda r: r["turnNumber"])
    result = []
    for response in responses:
        root = response.get("rootInfo", {})
        value = root.get("winrate", root.get("rawWinrate", 0.5))
        result.append(
            {
                **_winrate(value),
                "score_lead": root.get("scoreLead", root.get("rawLead")),
            }
        )
    return result
