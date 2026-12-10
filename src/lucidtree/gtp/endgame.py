"""
Endgame judgement for the GTP play path: which moves are pointless, and when
to pass.

The search cannot be relied on to pass. ``Node.Q`` is 0.0 for unvisited
actions, so once the side to move is winning (every visited move has Q close
to +1) the pass action, whose prior is around 1%, is never visited, and both
engines keep filling their own territory until the board is full. The search
is pinned by the golden master, so this module decides about passing from the
search's result instead, without touching the search.

An empty region bordered by one colour only is *settled* when the group
around it is alive by a simple test: it has two such eye regions, or one of at
least ``LARGE_EYE_SPACE`` points. Then a move is

- *pointless* for the owner (filling its own territory or eye), and for the
  opponent when the region is narrow (every empty point touches an owner
  stone, so there is no room for eyes) and the move captures nothing;
- an *invasion* for the opponent when the region is roomy.

A single small eye is never settled, since a move there may be what decides
life or death.

``NetworkPicker`` (with ``pass_when_settled``) keeps the search's choice unless
it is pointless. Then it plays the best ordinary move (visits, then prior), or
an invasion the search gave a real share of visits, and otherwise passes. None
of this runs inside the search, and the default Board scoring is unchanged.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from lucidtree.constants import BLACK_COLOR, EMPTY_COLOR, WHITE_COLOR
from lucidtree.go.board import Board

Point = tuple[int, int]


# A group with a single eye region at least this large is treated as alive.
LARGE_EYE_SPACE = 7


@dataclass
class Region:
    """A maximal connected set of empty points."""

    points: list[Point]
    border_colors: set[int] = field(default_factory=set)
    # Indices (into the chain list) of the chains touching the region.
    border_chains: set[int] = field(default_factory=set)
    # True if some point has no stone among its on-board neighbours: there is
    # room inside the region for a group to make eyes.
    has_interior: bool = False


def _neighbors(row: int, col: int, size: int) -> list[Point]:
    out = []
    if row > 0:
        out.append((row - 1, col))
    if row + 1 < size:
        out.append((row + 1, col))
    if col > 0:
        out.append((row, col - 1))
    if col + 1 < size:
        out.append((row, col + 1))
    return out


def board_colors(board: Board) -> list[list[int]]:
    """The board as a grid of BLACK_COLOR / WHITE_COLOR / EMPTY_COLOR."""
    return [[move.color for move in row] for row in board.state]


def _flood(
    grid: list[list[int]], color: int
) -> tuple[list[list[Point]], list[list[int]]]:
    """Connected components of the points of `color`, and a point -> index grid."""
    size = len(grid)
    index_of = [[-1] * size for _ in range(size)]
    components: list[list[Point]] = []
    for row in range(size):
        for col in range(size):
            if grid[row][col] != color or index_of[row][col] != -1:
                continue
            index = len(components)
            index_of[row][col] = index
            component = []
            stack = [(row, col)]
            while stack:
                r, c = stack.pop()
                component.append((r, c))
                for nr, nc in _neighbors(r, c, size):
                    if grid[nr][nc] == color and index_of[nr][nc] == -1:
                        index_of[nr][nc] = index
                        stack.append((nr, nc))
            components.append(component)
    return components, index_of


@dataclass
class Analysis:
    """Chains, empty regions and which regions are safe territory."""

    grid: list[list[int]]
    chains: list[list[Point]]
    chain_color: list[int]
    regions: list[Region]
    region_of: list[list[int]]
    # Region indices bordered by one colour only, whose bordering groups are
    # alive: filling them changes nothing.
    settled: set[int]


def analyze(board: Board) -> Analysis:
    """Split the board into chains and empty regions, and find settled regions."""
    grid = board_colors(board)
    size = len(grid)
    chains: list[list[Point]] = []
    chain_color: list[int] = []
    chain_of = [[-1] * size for _ in range(size)]
    for color in (BLACK_COLOR, WHITE_COLOR):
        components, index_of = _flood(grid, color)
        offset = len(chains)
        chains.extend(components)
        chain_color.extend([color] * len(components))
        for row in range(size):
            for col in range(size):
                if index_of[row][col] != -1:
                    chain_of[row][col] = index_of[row][col] + offset

    points, region_of = _flood(grid, EMPTY_COLOR)
    regions: list[Region] = []
    for component in points:
        region = Region(points=component)
        for r, c in component:
            touches_stone = False
            for nr, nc in _neighbors(r, c, size):
                if grid[nr][nc] != EMPTY_COLOR:
                    touches_stone = True
                    region.border_colors.add(grid[nr][nc])
                    region.border_chains.add(chain_of[nr][nc])
            if not touches_stone:
                region.has_interior = True
        regions.append(region)

    # Eye regions: bordered by one colour only. Chains sharing an eye region
    # form one group (union-find over chains).
    parent = list(range(len(chains)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    eye_regions = [
        index for index, region in enumerate(regions) if len(region.border_colors) == 1
    ]
    for index in eye_regions:
        border = list(regions[index].border_chains)
        for chain in border[1:]:
            parent[find(chain)] = find(border[0])
    group_eyes: dict[int, list[int]] = {}
    for index in eye_regions:
        root = find(next(iter(regions[index].border_chains)))
        group_eyes.setdefault(root, []).append(index)

    def group_alive(root: int) -> bool:
        eyes = group_eyes.get(root, [])
        return len(eyes) >= 2 or any(
            len(regions[eye].points) >= LARGE_EYE_SPACE for eye in eyes
        )

    settled = {
        index
        for index in eye_regions
        if group_alive(find(next(iter(regions[index].border_chains))))
    }
    return Analysis(grid, chains, chain_color, regions, region_of, settled)


def chain_liberties(grid: list[list[int]], row: int, col: int) -> set[Point]:
    """The liberties of the chain containing the stone at (row, col)."""
    size = len(grid)
    color = grid[row][col]
    seen = {(row, col)}
    stack = [(row, col)]
    liberties: set[Point] = set()
    while stack:
        r, c = stack.pop()
        for nr, nc in _neighbors(r, c, size):
            neighbor = grid[nr][nc]
            if neighbor == EMPTY_COLOR:
                liberties.add((nr, nc))
            elif neighbor == color and (nr, nc) not in seen:
                seen.add((nr, nc))
                stack.append((nr, nc))
    return liberties


def _captures(grid: list[list[int]], point: Point, color: int) -> bool:
    """True if `color` playing at `point` captures an opponent chain."""
    size = len(grid)
    for nr, nc in _neighbors(*point, size):
        if grid[nr][nc] == -color and chain_liberties(grid, nr, nc) == {point}:
            return True
    return False


@dataclass
class MoveClasses:
    """Empty points the side to move should not play, by reason."""

    # Pointless: own settled territory, or a narrow settled opponent region.
    pointless: set[Point]
    # Inside a roomy settled opponent region: a long-shot invasion, worth
    # playing only if the search clearly wants it.
    invasion: set[Point]


def classify_points(board: Board, color: int) -> MoveClasses:
    """Sort the empty points `color` should not normally play (see module doc)."""
    analysis = analyze(board)
    grid = analysis.grid
    classes = MoveClasses(pointless=set(), invasion=set())
    for index in analysis.settled:
        region = analysis.regions[index]
        if region.border_colors == {color}:
            classes.pointless.update(region.points)
        elif region.has_interior:
            classes.invasion.update(region.points)
        else:
            classes.pointless.update(
                point for point in region.points if not _captures(grid, point, color)
            )
    return classes


def pointless_points(board: Board, color: int) -> set[Point]:
    """The empty points where a `color` stone would be pointless (see module doc)."""
    return classify_points(board, color).pointless


def position_key(board: Board) -> bytes:
    """The stones on the board (not the side to move) as a hashable key."""
    return bytes(move.color + 1 for row in board.state for move in row)


def previous_positions(board: Board) -> set[bytes]:
    """
    Every whole-board position the game has passed through, the current one
    included, rebuilt by walking the move history backwards.
    """
    size = board.size
    grid = bytearray(position_key(board))
    seen = {bytes(grid)}
    for entry in reversed(board._move_history):
        if entry["type"] != "place":
            continue
        row, col = entry["position"]
        grid[row * size + col] = EMPTY_COLOR + 1
        for (r, c), color in entry["captures"]:
            grid[r * size + c] = color + 1
        seen.add(bytes(grid))
    return seen


def single_captures(board: Board) -> Counter[frozenset[Point]]:
    """
    How often each pair of points has seen a one-stone capture: a stone played
    on one capturing a lone stone on the other. A ko fight retakes the same
    pair back and forth, so its count is the number of captures in that ko.
    """
    counts: Counter[frozenset[Point]] = Counter()
    for entry in board._move_history:
        if entry["type"] == "place" and len(entry["captures"]) == 1:
            counts[frozenset((entry["position"], entry["captures"][0][0]))] += 1
    return counts


@dataclass
class MoveOutcome:
    """What a move would do: the position it leaves, and its lone capture."""

    key: bytes
    single_capture: frozenset[Point] | None


def move_outcome(board: Board, point: Point, color: int) -> MoveOutcome:
    """Play `color` at `point` on a copy of `board` and report the result."""
    after = board.copy()
    after.place_move(point, color)
    captures = after._move_history[-1]["captures"]
    pair = frozenset((point, captures[0][0])) if len(captures) == 1 else None
    return MoveOutcome(position_key(after), pair)


def repeats_position(board: Board, point: Point, color: int, seen: set[bytes]) -> bool:
    """True if `color` playing at `point` recreates a position in `seen`."""
    return move_outcome(board, point, color).key in seen
