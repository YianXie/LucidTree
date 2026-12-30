# fmt: off

import logging
import re
import threading
import time
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lucidtree.common.paths import get_project_root
from lucidtree.constants import BOARD_SIZE, KOMI, RULES, WHITE_COLOR
from lucidtree.go.board import Board
from lucidtree.go.coordinates import index_to_row_col, pass_index, row_col_to_index
from lucidtree.go.move import Move
from lucidtree.go.player import Player
from lucidtree.minimax.search import next_best_moves
from lucidtree.nn.features_v2 import encode_for_model
from lucidtree.nn.model import PolicyValueModel, build_model

# fmt: on

logger = logging.getLogger(__name__)

root = get_project_root()

# A checkpoint *name* (as opposed to a Path) is a bare file stem under models/.
MODEL_NAME_PATTERN = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,99}")

# The checkpoint used when a request (or load_model) names no model.
DEFAULT_MODEL_NAME = "v3"

# The same, per board size: each network's winrates only hold on its own size.
DEFAULT_MODEL_NAMES = {BOARD_SIZE: DEFAULT_MODEL_NAME, 9: "v3-9x9"}


def model_path_for_name(name: str) -> Path:
    """
    Resolve a checkpoint name to models/<name>.pt

    Args:
        name (str): the checkpoint name, e.g. "v1"

    Raises:
        ValueError: if the name is not a plain file stem (letters, digits,
            "_", "-", "."; not starting with "."), so it cannot point outside
            the models directory

    Returns:
        Path: the checkpoint path
    """
    models_dir = (root / "models").resolve()
    path = (models_dir / f"{name}.pt").resolve()
    if not MODEL_NAME_PATTERN.fullmatch(name) or path.parent != models_dir:
        raise ValueError(f"Invalid model name: {name!r}")
    return path


def available_model_names() -> list[str]:
    """
    List the checkpoints a request can name: models/<name>.pt for every
    valid name, sorted.

    Returns:
        list[str]: the checkpoint names, e.g. ["v1", "v2"]
    """
    models_dir = root / "models"
    if not models_dir.is_dir():
        return []
    return sorted(
        path.stem
        for path in models_dir.glob("*.pt")
        if path.is_file() and MODEL_NAME_PATTERN.fullmatch(path.stem)
    )


def model_board_sizes() -> dict[str, int]:
    """
    The board size each available checkpoint was trained on

    Returns:
        dict[str, int]: e.g. {"v3": 19, "v3-9x9": 9}. Unreadable checkpoints
            are left out.
    """
    sizes: dict[str, int] = {}
    for name in available_model_names():
        path = model_path_for_name(name)
        try:
            stat = path.stat()
            sizes[name] = _checkpoint_board_size(path, stat.st_mtime_ns, stat.st_size)
        except Exception as e:
            logger.warning("Could not read checkpoint %s: %s", path.name, e)
    return sizes


@lru_cache(maxsize=64)
def _checkpoint_board_size(path: Path, mtime_ns: int, size: int) -> int:
    """
    A checkpoint's `board_size` (absent means 19), cached until the file
    changes. The weights are memory-mapped, not read.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return int(checkpoint.get("board_size", BOARD_SIZE))


# Loaded checkpoints, keyed by (resolved path, mtime_ns, size, device). The key
# includes the file's mtime and size so a replaced checkpoint is picked up
# without a restart. Bounded because each distinct device/checkpoint keeps a
# full model in memory.
_MODEL_CACHE: OrderedDict[tuple[str, int, int, str], PolicyValueModel] = OrderedDict()
_MODEL_CACHE_SIZE = 4
_MODEL_CACHE_LOCK = threading.Lock()


def clear_model_cache() -> None:
    """Forget every model loaded through `load_model`."""
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE.clear()


@torch.no_grad()
def load_model(
    model: Path | str | None = None,
    device: torch.device | None = None,
    *,
    use_cache: bool = True,
) -> PolicyValueModel:
    """
    Load the Neural Network model

    Args:
        model (Path | str | None, optional): the path to the model to load. Defaults to None.
            If None, loads the default model from the models directory (v3.pt).
            If a string, it is assumed to be the name of the model and is loaded from the models directory.
            If a Path, it is assumed to be the path to the model and is loaded from the given path.
        device (torch.device | None, optional): the device to load the model onto.
            If None, loads to CPU. Use CUDA when available for GPU inference.
        use_cache (bool, optional): reuse a model already loaded from the same
            unchanged file onto the same device. Defaults to True. The cached
            model is shared between callers and kept in eval mode, so it must
            only be used for inference; pass False to get a private copy
            (e.g. to train or modify it).

    Raises:
        FileNotFoundError: if the model file does not exist
        ValueError: if a string model name could point outside models/

    Returns:
        PolicyValueModel: the loaded model
    """
    if isinstance(model, Path):
        path = model
    elif isinstance(model, str):
        path = model_path_for_name(model)
    else:
        path = model_path_for_name(DEFAULT_MODEL_NAME)

    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found: '{path.name}'. "
            "Ensure the model is present in the models/ directory."
        )

    if device is None:
        device = (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )

    if not use_cache:
        return _load_checkpoint(path, device)

    stat = path.stat()
    key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size, str(device))
    with _MODEL_CACHE_LOCK:
        cached = _MODEL_CACHE.get(key)
        if cached is not None:
            _MODEL_CACHE.move_to_end(key)
            return cached

        checkpoint_model = _load_checkpoint(path, device)
        checkpoint_model.eval()
        _MODEL_CACHE[key] = checkpoint_model
        while len(_MODEL_CACHE) > _MODEL_CACHE_SIZE:
            _MODEL_CACHE.popitem(last=False)
        return checkpoint_model


def _load_checkpoint(path: Path, device: torch.device) -> PolicyValueModel:
    """
    Read a checkpoint file into a fresh model on `device`. The architecture
    comes from the checkpoint's `model_config` (absent means v1), and the board
    size it was trained on from `board_size` (absent means 19).
    """
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    checkpoint_model = build_model(checkpoint.get("model_config"))
    checkpoint_model.load_state_dict(checkpoint["model_state_dict"])
    checkpoint_model.trained_board_size = int(checkpoint.get("board_size", BOARD_SIZE))
    return checkpoint_model.to(device)


@torch.no_grad()
def pick_moves_mcts(
    board: Board,
    to_play: Player,
    model: PolicyValueModel | Path | str | None = None,
    **kwargs: Any,
) -> tuple[list[tuple[int, int]], list[int]]:
    """
    Pick the next best move given the board, model, device, and temperature using the MCTS algorithm

    Args:
        board (Board): the current board state
        to_play (Player): the player to play
        model (PolicyValueModel | Path | str | None, optional): the model, or the path to the
            model to load. Defaults to None. A PolicyValueModel is used as-is.
            If None, loads the default model from the models directory (v3.pt).
            If a string, it is assumed to be the name of the model and is loaded from the models directory.
            If a Path, it is assumed to be the path to the model and is loaded from the given path.
        **kwargs: additional keyword arguments

    Returns:
        tuple[list[tuple[int, int]], list[int]]: the top moves and visits
    """
    from lucidtree.mcts.search import MCTS

    kw = dict(kwargs)
    stats_out = kw.pop("stats_out", None)
    move_temperature = float(kw.pop("move_temperature", 0.0) or 0.0)

    mcts = MCTS(model=model, **kw)
    root = mcts.run(board=board, to_play=to_play, **kw)

    if stats_out is not None:
        stats_out["simulations_run"] = mcts.simulations_run

    select_by = kwargs.get("select_by", "visit_count")
    include_visits = kwargs.get("include_visits", False)
    include_top_moves = kwargs.get("include_top_moves", 1)
    top_moves, visits = MCTS.pick_best_move_position(
        root,
        select_by=select_by,
        include_top_moves=include_top_moves,
        include_visits=include_visits,
    )

    if move_temperature > 0.0:
        # Sample the move to play from the root visits (outside the search, so
        # the search itself is unchanged). The rest keep their ranking.
        legal_actions = np.flatnonzero(root.legal_mask)
        legal_visits = root.N[legal_actions].astype(np.float64)
        if legal_visits.sum() > 0:
            chosen = int(
                legal_actions[sample_move_index(legal_visits, move_temperature)]
            )
            top_moves = _put_first(
                index_to_row_col(chosen, board.size), top_moves, include_top_moves
            )
            if include_visits:
                visits = [
                    int(root.N[row_col_to_index(*m, board.size)]) for m in top_moves
                ]
    return top_moves, visits


def sample_move_index(weights: np.ndarray, temperature: float) -> int:
    """
    Draw an index with probability proportional to ``weights ** (1 / temperature)``.

    Uses numpy's global RNG, so a request with ``params.seed`` (which reseeds
    it) draws the same move every time, and one without draws a fresh one.

    Args:
        weights (np.ndarray): non-negative weights with a positive sum
        temperature (float): must be > 0; 1 = proportional, lower = greedier

    Returns:
        int: the drawn index
    """
    weights = np.asarray(weights, dtype=np.float64)
    # weights ** (1 / T), scaled first so large counts cannot overflow.
    weights = (weights / weights.max()) ** (1.0 / temperature)
    return int(np.random.choice(weights.size, p=weights / weights.sum()))


def _put_first(
    move: tuple[int, int], top_moves: list[tuple[int, int]], limit: int
) -> list[tuple[int, int]]:
    """`move` followed by the other top moves, at most `limit` in all."""
    return ([move] + [m for m in top_moves if m != move])[:limit]


def _nn_move_is_playable(board: Board, idx: int) -> bool:
    if idx == pass_index(board.size):
        return True
    move_pos = index_to_row_col(idx, board.size)
    return (
        board.move_is_valid(
            Move(move_pos[0], move_pos[1], board.get_current_player().get_color())
        )
        and board.get_move_at_position(move_pos).is_empty()
    )


@torch.no_grad()
def pick_moves_nn(
    model: PolicyValueModel,
    board: Board,
    **kwargs: Any,
) -> list[tuple[int, int]]:
    """
    Pick the next best move given the board, model, device, and temperature

    Args:
        model (PolicyValueModel): the model to use
        board (Board): the current board state
        **kwargs: additional keyword arguments

    Returns:
        list[tuple[int, int]]: the top moves
    """
    kw = dict(kwargs)
    device = kw.pop("device", None)
    temperature = kw.pop("temperature", 0.0)
    move_temperature = float(kw.pop("move_temperature", 0.0) or 0.0)
    include_top_moves = kw.pop("include_top_moves", 1)

    if device is None:
        device = (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )

    probs, _ = get_policy_value(model, board, device=device, temperature=temperature)
    order = torch.argsort(probs, descending=True).tolist()

    top_moves = []
    for idx in order:
        if _nn_move_is_playable(board, idx):
            top_moves.append(index_to_row_col(idx, board.size))

        if len(top_moves) >= include_top_moves:
            break

    if move_temperature > 0.0:
        # Sample the move to play from the policy at move_temperature, skipping
        # illegal points. The rest keep their ranking.
        weights = probs.detach().cpu().double().numpy().copy()
        if temperature > 0.0:
            # Undo the display temperature: probs ** T is the unscaled policy.
            weights = weights**temperature
        while weights.sum() > 0:
            idx = sample_move_index(weights, move_temperature)
            if _nn_move_is_playable(board, idx):
                chosen = index_to_row_col(idx, board.size)
                top_moves = _put_first(chosen, top_moves, include_top_moves)
                break
            weights[idx] = 0.0

    return top_moves


def pick_moves_minimax(
    board: Board, to_play: Player, **kwargs: Any
) -> list[tuple[int, int]]:
    """Pick the next best move given the board, model, device, and temperature using the Minimax algorithm

    Args:
        board (Board): the current board state
        to_play (Player): the player to play
        **kwargs: additional keyword arguments

    Returns:
        tuple[int, int]: the move
    """
    kw = dict(kwargs)
    stats_out = kw.pop("stats_out", None)
    depth = kw.pop("depth", 3)
    use_alpha_beta = kw.pop("use_alpha_beta", True)
    max_time_ms = kw.pop("max_time_ms", None)
    komi = kw.pop("komi", KOMI)
    rules = kw.pop("rules", RULES)
    include_top_moves = kw.pop("include_top_moves", 1)

    deadline = None
    if max_time_ms is not None and float(max_time_ms) > 0:
        deadline = time.perf_counter() + float(max_time_ms) / 1000.0

    top_moves = next_best_moves(
        board,
        to_play.get_color() == WHITE_COLOR,
        depth=depth,
        use_alpha_beta=use_alpha_beta,
        komi=komi,
        rules=rules,
        deadline=deadline,
        stats_out=stats_out,
        include_top_moves=include_top_moves,
    )
    return top_moves


@torch.no_grad()
def get_policy_value(
    model: PolicyValueModel,
    board: Board,
    *,
    device: torch.device,
    temperature: float = 0.0,
) -> tuple[torch.Tensor, float]:
    """
    Get the policy and value from the model

    Args:
        model (PolicyValueModel): the model to use
        board (Board): the current board state
        device (torch.device): device for model and input tensors
        temperature (float): softmax temperature; <= 0 uses unscaled logits
    """
    model.eval()
    model = model.to(device)

    x = encode_for_model(model, board)
    x = x.unsqueeze(0).to(device)
    x = x.float()

    policy_logits, value = model(x)
    logits = policy_logits[0]

    if temperature <= 0.0:
        probs = torch.softmax(logits, dim=0)
    else:
        probs = torch.softmax(logits / temperature, dim=0)
    value = value.item()

    return probs, value
