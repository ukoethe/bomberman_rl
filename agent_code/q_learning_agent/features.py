from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


FeatureState = tuple | None
FeatureExtractor = Callable[[dict | None], FeatureState]
NavigationData = tuple[
    dict[tuple[int, int], int],
    dict[tuple[int, int], int],
]


@dataclass(frozen=True)
class PotentialGuidanceContext:
    """Potential values already computed for one guided feature state."""

    hint_code: int
    current_potential: float | None
    direction_potentials: tuple[
        float | None,
        float | None,
        float | None,
        float | None,
    ]
    shortest_path_mask: tuple[int, int, int, int] = (
        0,
        0,
        0,
        0,
    )

BASELINE_FEATURE_VERSION = "task1_baseline_v1"
BFS_MASK_FEATURE_VERSION = "task1_bfs_mask_v1"
BFS_POTENTIAL_MASK_FEATURE_VERSION = (
    "task1_bfs_potential_mask_v1"
)
BFS_POTENTIAL_PRIORITY_FEATURE_VERSION = (
    "task1_bfs_potential_priority_v1"
)
BFS_POTENTIAL_PRIORITY_V2_FEATURE_VERSION = (
    "task1_bfs_potential_priority_v2"
)
BFS_POTENTIAL_TIE_BREAK_FEATURE_VERSION = (
    "task1_bfs_potential_tie_break_v1"
)
DEFAULT_FEATURE_VERSION = BASELINE_FEATURE_VERSION

COIN_POTENTIAL_DECAY = 0.95
POTENTIAL_OVERRIDE_RELATIVE_MARGIN = 0.05
POTENTIAL_CONFIDENCE_THRESHOLDS = (
    0.02,
    0.05,
    0.10,
)

# Categorical direction features use zero for "no signal" and the
# one-based direction index otherwise:
# 1 = UP, 2 = RIGHT, 3 = DOWN, 4 = LEFT.
NO_DIRECTION = 0

# The callback layer adds this private context field to a shallow copy of
# the visible game state. It is used only to suppress an immediate move
# back to the tile occupied in the preceding step.
PREVIOUS_AGENT_POSITION_KEY = "_previous_agent_position"
POTENTIAL_GUIDANCE_CONTEXT_KEY = "_potential_guidance_context"

# Direction order: UP, RIGHT, DOWN, LEFT.
NEIGHBOR_DIRECTIONS = (
    (0, -1),
    (1, 0),
    (0, 1),
    (-1, 0),
)


def baseline_features_v1(
    game_state: dict | None,
) -> FeatureState:
    """
    Convert the complete game state into a small, discrete state
    representation for tabular Q-learning.

    The state contains:
        - whether each neighboring tile is free
        - the horizontal and vertical direction of the nearest coin

    :param game_state: A dictionary describing the current game board.
    :return: A hashable tuple representing the state.

    This implementation is kept unchanged so that models trained with
    task1_baseline_v1 remain compatible.
    """
    if game_state is None:
        return None

    field = game_state["field"]

    # game_state["self"] has the structure:
    # (name, score, bomb_available, (x, y))
    x, y = game_state["self"][3]

    # Direction order: UP, RIGHT, DOWN, LEFT.
    neighbor_directions = [
        (0, -1),
        (1, 0),
        (0, 1),
        (-1, 0),
    ]

    free_neighbors = tuple(
        int(field[x + dx, y + dy] == 0)
        for dx, dy in neighbor_directions
    )

    coins = game_state["coins"]

    if coins:
        nearest_coin = min(
            coins,
            key=lambda coin: abs(coin[0] - x) + abs(coin[1] - y),
        )

        coin_x, coin_y = nearest_coin
        coin_direction_x = int(np.sign(coin_x - x))
        coin_direction_y = int(np.sign(coin_y - y))

    else:
        coin_direction_x = 0
        coin_direction_y = 0

    return (
        *free_neighbors,
        coin_direction_x,
        coin_direction_y,
    )


def _is_free_tile(
    field: np.ndarray,
    position: tuple[int, int],
) -> bool:
    """Return whether a board position exists and is walkable."""
    x, y = position

    return (
        0 <= x < field.shape[0]
        and 0 <= y < field.shape[1]
        and field[x, y] == 0
    )


def _navigation_data(
    x: int,
    y: int,
    field: np.ndarray,
) -> NavigationData:
    """Return distances and shortest first-step masks for all free tiles."""
    start_position = (x, y)
    distances = {
        start_position: 0,
    }
    first_step_masks = {
        start_position: 0,
    }
    queue = deque([start_position])

    while queue:
        current_position = queue.popleft()
        current_distance = distances[current_position]
        current_x, current_y = current_position

        for direction_index, (dx, dy) in enumerate(
            NEIGHBOR_DIRECTIONS
        ):
            next_position = (
                current_x + dx,
                current_y + dy,
            )

            if not _is_free_tile(field, next_position):
                continue

            next_distance = current_distance + 1

            if current_distance == 0:
                propagated_mask = 1 << direction_index
            else:
                propagated_mask = first_step_masks[
                    current_position
                ]

            if next_position not in distances:
                distances[next_position] = next_distance
                first_step_masks[next_position] = (
                    propagated_mask
                )
                queue.append(next_position)

            elif distances[next_position] == next_distance:
                merged_mask = (
                    first_step_masks[next_position]
                    | propagated_mask
                )

                if merged_mask != first_step_masks[next_position]:
                    first_step_masks[next_position] = merged_mask
                    queue.append(next_position)

    return distances, first_step_masks


def _shortest_path_mask_from_navigation_data(
    start_position: tuple[int, int],
    coins: list[tuple[int, int]],
    navigation_data: NavigationData,
) -> tuple[int, int, int, int]:
    """Derive the nearest-coin direction mask from one complete BFS."""
    coin_positions = {
        tuple(coin)
        for coin in coins
    }

    if (
        not coin_positions
        or start_position in coin_positions
    ):
        return (0, 0, 0, 0)

    distances, first_step_masks = navigation_data
    reachable_coins = [
        coin
        for coin in coin_positions
        if coin in distances
    ]

    if not reachable_coins:
        return (0, 0, 0, 0)

    nearest_coin_distance = min(
        distances[coin]
        for coin in reachable_coins
    )
    shortest_direction_mask = 0

    for coin in reachable_coins:
        if distances[coin] == nearest_coin_distance:
            shortest_direction_mask |= first_step_masks[coin]

    return tuple(
        int(
            shortest_direction_mask
            & (1 << direction_index)
            != 0
        )
        for direction_index in range(
            len(NEIGHBOR_DIRECTIONS)
        )
    )


def _shortest_path_direction_mask(
    x: int,
    y: int,
    field: np.ndarray,
    coins: list[tuple[int, int]],
) -> tuple[int, int, int, int]:
    """
    Return all first movements belonging to a shortest path to a coin.

    The returned mask uses the direction order:
        UP, RIGHT, DOWN, LEFT

    Multiple entries can be one when several first movements lead to
    an equally short path. This avoids selecting one shortest path
    through an arbitrary direction priority.

    A zero mask is returned when:
        - there are no coins
        - the agent currently stands on a coin
        - no coin is reachable
    """
    start_position = (x, y)
    coin_positions = {
        tuple(coin)
        for coin in coins
    }

    if (
        not coin_positions
        or start_position in coin_positions
    ):
        return (0, 0, 0, 0)

    distances = {
        start_position: 0,
    }

    # Each bit records one possible first movement:
    # bit 0 = UP, bit 1 = RIGHT,
    # bit 2 = DOWN, bit 3 = LEFT.
    first_step_masks = {
        start_position: 0,
    }

    queue = deque([start_position])

    nearest_coin_distance = None
    shortest_direction_mask = 0

    while queue:
        current_position = queue.popleft()
        current_distance = distances[current_position]

        if (
            nearest_coin_distance is not None
            and current_distance > nearest_coin_distance
        ):
            continue

        if current_position in coin_positions:
            if nearest_coin_distance is None:
                nearest_coin_distance = current_distance

            if current_distance == nearest_coin_distance:
                shortest_direction_mask |= first_step_masks[
                    current_position
                ]

            continue

        if (
            nearest_coin_distance is not None
            and current_distance >= nearest_coin_distance
        ):
            continue

        current_x, current_y = current_position

        for direction_index, (dx, dy) in enumerate(
            NEIGHBOR_DIRECTIONS
        ):
            next_position = (
                current_x + dx,
                current_y + dy,
            )

            if not _is_free_tile(field, next_position):
                continue

            next_distance = current_distance + 1

            if current_distance == 0:
                propagated_mask = 1 << direction_index
            else:
                propagated_mask = first_step_masks[
                    current_position
                ]

            if next_position not in distances:
                distances[next_position] = next_distance
                first_step_masks[next_position] = (
                    propagated_mask
                )
                queue.append(next_position)

            elif distances[next_position] == next_distance:
                merged_mask = (
                    first_step_masks[next_position]
                    | propagated_mask
                )

                if merged_mask != first_step_masks[next_position]:
                    first_step_masks[next_position] = merged_mask
                    queue.append(next_position)

    return tuple(
        int(
            shortest_direction_mask
            & (1 << direction_index)
            != 0
        )
        for direction_index in range(
            len(NEIGHBOR_DIRECTIONS)
        )
    )


def bfs_mask_features_v1(
    game_state: dict | None,
) -> FeatureState:
    """
    Build a path-aware state representation for Task 1.

    The state contains:
        - whether each neighboring tile is free
        - which first movements belong to a shortest path to the
          nearest reachable coin

    Both groups use the direction order:
        UP, RIGHT, DOWN, LEFT

    The resulting state therefore has the structure:
        (
            free_up,
            free_right,
            free_down,
            free_left,
            shortest_up,
            shortest_right,
            shortest_down,
            shortest_left,
        )

    Multiple shortest-path entries can be one simultaneously.
    The feature extractor therefore does not impose an arbitrary
    priority between equally short paths.
    """
    if game_state is None:
        return None

    field = game_state["field"]

    # game_state["self"] has the structure:
    # (name, score, bomb_available, (x, y))
    x, y = game_state["self"][3]

    free_neighbors = tuple(
        int(field[x + dx, y + dy] == 0)
        for dx, dy in NEIGHBOR_DIRECTIONS
    )

    shortest_path_mask = _shortest_path_direction_mask(
        x=x,
        y=y,
        field=field,
        coins=game_state["coins"],
    )

    return (
        *free_neighbors,
        *shortest_path_mask,
    )


def _coin_direction_potentials(
    x: int,
    y: int,
    field: np.ndarray,
    coins: list[tuple[int, int]],
    decay: float = COIN_POTENTIAL_DECAY,
    navigation_data: NavigationData | None = None,
) -> tuple[
    float | None,
    float | None,
    float | None,
    float | None,
]:
    """
    Return the discounted coin potential of every movement.

    For a valid first movement ``a``, the potential is

        sum(decay ** distance(successor(a), coin))

    over all reachable coins. Distances are shortest-path distances
    through free tiles, so walls are respected. Invalid movements are
    represented by ``None``.

    One breadth-first search from the current position is sufficient.
    In the orthogonal grid, moving to a neighbor changes the distance
    to every reachable coin by exactly one. A direction contained in
    a shortest path reduces that distance; every other valid direction
    increases it.
    """
    coin_positions = {
        tuple(coin)
        for coin in coins
    }

    if not coin_positions:
        return (None, None, None, None)

    if navigation_data is None:
        navigation_data = _navigation_data(
            x=x,
            y=y,
            field=field,
        )

    distances, first_step_masks = navigation_data

    reachable_coins = [
        coin
        for coin in coin_positions
        if coin in distances
    ]

    if not reachable_coins:
        return (None, None, None, None)

    direction_potentials: list[float | None] = [
        0.0
        if _is_free_tile(
            field,
            (x + dx, y + dy),
        )
        else None
        for dx, dy in NEIGHBOR_DIRECTIONS
    ]

    for coin in reachable_coins:
        coin_distance = distances[coin]
        shortest_first_steps = first_step_masks[coin]

        for direction_index, potential in enumerate(
            direction_potentials
        ):
            if potential is None:
                continue

            if coin_distance == 0:
                successor_distance = 1
            elif (
                shortest_first_steps
                & (1 << direction_index)
            ):
                successor_distance = coin_distance - 1
            else:
                successor_distance = coin_distance + 1

            direction_potentials[direction_index] += (
                decay ** successor_distance
            )

    valid_potentials = [
        potential
        for potential in direction_potentials
        if potential is not None
    ]

    if not valid_potentials:
        return (None, None, None, None)

    return tuple(direction_potentials)


def _coin_potential_direction_mask(
    x: int,
    y: int,
    field: np.ndarray,
    coins: list[tuple[int, int]],
    decay: float = COIN_POTENTIAL_DECAY,
    navigation_data: NavigationData | None = None,
) -> tuple[int, int, int, int]:
    """
    Return all movements with maximal discounted coin potential.

    This preserves the binary mask used by
    ``task1_bfs_potential_mask_v1`` while sharing the potential
    calculation with newer feature versions.
    """
    direction_potentials = _coin_direction_potentials(
        x=x,
        y=y,
        field=field,
        coins=coins,
        decay=decay,
        navigation_data=navigation_data,
    )
    valid_potentials = [
        potential
        for potential in direction_potentials
        if potential is not None
    ]

    if not valid_potentials:
        return (0, 0, 0, 0)

    best_potential = max(valid_potentials)

    return tuple(
        int(
            potential is not None
            and np.isclose(
                potential,
                best_potential,
                rtol=1e-12,
                atol=1e-12,
            )
        )
        for potential in direction_potentials
    )


def _potential_confidence_bucket(
    best_potential: float,
    alternative_potential: float,
) -> int:
    """Discretize the relative advantage over a relevant alternative."""
    relative_advantage = max(
        0.0,
        (
            best_potential
            - alternative_potential
        )
        / max(abs(best_potential), 1e-12),
    )

    for bucket, threshold in enumerate(
        POTENTIAL_CONFIDENCE_THRESHOLDS,
        start=1,
    ):
        if relative_advantage <= threshold:
            return bucket

    return len(POTENTIAL_CONFIDENCE_THRESHOLDS) + 1


def _potential_priority_features(
    shortest_path_mask: tuple[int, int, int, int],
    direction_potentials: tuple[
        float | None,
        float | None,
        float | None,
        float | None,
    ],
) -> tuple[int, int, int]:
    """
    Relate the global potential recommendation to the BFS guidance.

    The returned categorical features are:
        - the potential-recommended direction
        - a close BFS-compatible fallback direction
        - a confidence bucket for the recommendation

    Redundant recommendations are suppressed. A direction is encoded
    only when it breaks a BFS tie or recommends an override of BFS.
    Exact potential ties produce no recommendation, avoiding a fixed
    absolute direction priority.
    """
    valid_directions = [
        direction_index
        for direction_index, potential in enumerate(
            direction_potentials
        )
        if potential is not None
    ]
    bfs_directions = [
        direction_index
        for direction_index, is_shortest in enumerate(
            shortest_path_mask
        )
        if (
            is_shortest
            and direction_potentials[direction_index]
            is not None
        )
    ]

    if not valid_directions or not bfs_directions:
        return (NO_DIRECTION, NO_DIRECTION, 0)

    best_potential = max(
        direction_potentials[direction_index]
        for direction_index in valid_directions
    )
    best_directions = [
        direction_index
        for direction_index in valid_directions
        if np.isclose(
            direction_potentials[direction_index],
            best_potential,
            rtol=1e-12,
            atol=1e-12,
        )
    ]

    if len(best_directions) != 1:
        return (NO_DIRECTION, NO_DIRECTION, 0)

    best_direction = best_directions[0]
    best_direction_code = best_direction + 1

    best_bfs_potential = max(
        direction_potentials[direction_index]
        for direction_index in bfs_directions
    )
    best_bfs_directions = [
        direction_index
        for direction_index in bfs_directions
        if np.isclose(
            direction_potentials[direction_index],
            best_bfs_potential,
            rtol=1e-12,
            atol=1e-12,
        )
    ]

    if best_direction in bfs_directions:
        if len(bfs_directions) == 1:
            return (NO_DIRECTION, NO_DIRECTION, 0)

        alternative_potential = max(
            direction_potentials[direction_index]
            for direction_index in bfs_directions
            if direction_index != best_direction
        )
        confidence_bucket = _potential_confidence_bucket(
            best_potential=best_potential,
            alternative_potential=alternative_potential,
        )

        return (
            best_direction_code,
            NO_DIRECTION,
            confidence_bucket,
        )

    confidence_bucket = _potential_confidence_bucket(
        best_potential=best_potential,
        alternative_potential=best_bfs_potential,
    )
    fallback_direction = NO_DIRECTION

    if (
        len(bfs_directions) > 1
        and len(best_bfs_directions) == 1
        and confidence_bucket <= 3
    ):
        fallback_direction = best_bfs_directions[0] + 1

    return (
        best_direction_code,
        fallback_direction,
        confidence_bucket,
    )


def _current_coin_potential(
    coins: list[tuple[int, int]],
    navigation_data: NavigationData,
    decay: float = COIN_POTENTIAL_DECAY,
) -> float | None:
    """Return the discounted coin potential at the current position."""
    distances, _ = navigation_data
    reachable_distances = [
        distances[tuple(coin)]
        for coin in coins
        if tuple(coin) in distances
    ]

    if not reachable_distances:
        return None

    return sum(
        decay ** distance
        for distance in reachable_distances
    )


def _unique_best_direction(
    direction_indices: list[int],
    direction_potentials: tuple[
        float | None,
        float | None,
        float | None,
        float | None,
    ],
) -> int | None:
    """Return a unique potential maximum without absolute tie-breaking."""
    if not direction_indices:
        return None

    best_potential = max(
        direction_potentials[direction_index]
        for direction_index in direction_indices
    )
    best_directions = [
        direction_index
        for direction_index in direction_indices
        if np.isclose(
            direction_potentials[direction_index],
            best_potential,
            rtol=1e-12,
            atol=1e-12,
        )
    ]

    if len(best_directions) != 1:
        return None

    return best_directions[0]


def _potential_tie_break_direction(
    shortest_path_mask: tuple[int, int, int, int],
    direction_potentials: tuple[
        float | None,
        float | None,
        float | None,
        float | None,
    ],
) -> int:
    """Return a unique potential maximum inside a genuine BFS tie.

    Zero means that no tie-breaking information is available. The helper
    never recommends a direction outside the shortest-path mask and never
    changes a single-direction BFS recommendation.
    """
    bfs_directions = [
        direction_index
        for direction_index, is_shortest in enumerate(
            shortest_path_mask
        )
        if (
            is_shortest
            and direction_potentials[direction_index] is not None
        )
    ]

    if len(bfs_directions) <= 1:
        return NO_DIRECTION

    best_bfs_direction = _unique_best_direction(
        bfs_directions,
        direction_potentials,
    )

    if best_bfs_direction is None:
        return NO_DIRECTION

    return best_bfs_direction + 1


def _strong_potential_direction_v2(
    position: tuple[int, int],
    previous_position: tuple[int, int] | None,
    shortest_path_mask: tuple[int, int, int, int],
    direction_potentials: tuple[
        float | None,
        float | None,
        float | None,
        float | None,
    ],
    current_potential: float | None,
) -> int:
    """Return one optional potential hint while leaving policy choice learned.

    A unique potential maximum inside a non-trivial BFS mask is exposed as
    a tie-breaking hint. A direction outside the BFS mask is exposed only
    when it improves both the current potential and the best BFS successor
    by a relative margin. A direct return to the preceding tile is
    suppressed. The returned code never restricts or executes an action.
    """
    valid_directions = [
        direction_index
        for direction_index, potential in enumerate(
            direction_potentials
        )
        if potential is not None
    ]
    bfs_directions = [
        direction_index
        for direction_index, is_shortest in enumerate(
            shortest_path_mask
        )
        if (
            is_shortest
            and direction_potentials[direction_index] is not None
        )
    ]

    if not valid_directions or not bfs_directions:
        return NO_DIRECTION

    tie_break_hint = _potential_tie_break_direction(
        shortest_path_mask=shortest_path_mask,
        direction_potentials=direction_potentials,
    )

    best_direction = _unique_best_direction(
        valid_directions,
        direction_potentials,
    )

    if best_direction is None or best_direction in bfs_directions:
        return tie_break_hint

    candidate_potential = direction_potentials[best_direction]
    best_bfs_potential = max(
        direction_potentials[direction_index]
        for direction_index in bfs_directions
    )

    if (
        current_potential is None
        or candidate_potential <= current_potential
    ):
        return tie_break_hint

    relative_bfs_advantage = (
        candidate_potential - best_bfs_potential
    ) / max(abs(best_bfs_potential), 1e-12)

    if (
        relative_bfs_advantage
        < POTENTIAL_OVERRIDE_RELATIVE_MARGIN
    ):
        return tie_break_hint

    dx, dy = NEIGHBOR_DIRECTIONS[best_direction]
    candidate_position = (
        position[0] + dx,
        position[1] + dy,
    )

    if (
        previous_position is not None
        and candidate_position == tuple(previous_position)
    ):
        return tie_break_hint

    return best_direction + 1


def bfs_potential_mask_features_v1(
    game_state: dict | None,
) -> FeatureState:
    """
    Add global coin-distribution information to the BFS features.

    The state contains three four-direction masks, each ordered as
    UP, RIGHT, DOWN, LEFT:

        - free neighboring movements
        - movements on a shortest path to the nearest reachable coin
        - movements with maximal discounted potential over all coins

    The resulting state has twelve binary entries. Ties in either
    path-based mask remain represented explicitly.
    """
    if game_state is None:
        return None

    field = game_state["field"]
    x, y = game_state["self"][3]

    free_neighbors = tuple(
        int(field[x + dx, y + dy] == 0)
        for dx, dy in NEIGHBOR_DIRECTIONS
    )
    navigation_data = _navigation_data(
        x=x,
        y=y,
        field=field,
    )
    shortest_path_mask = _shortest_path_mask_from_navigation_data(
        start_position=(x, y),
        coins=game_state["coins"],
        navigation_data=navigation_data,
    )
    potential_mask = _coin_potential_direction_mask(
        x=x,
        y=y,
        field=field,
        coins=game_state["coins"],
        navigation_data=navigation_data,
    )

    return (
        *free_neighbors,
        *shortest_path_mask,
        *potential_mask,
    )


def bfs_potential_priority_features_v1(
    game_state: dict | None,
) -> FeatureState:
    """
    Add a compact, confidence-aware global potential recommendation.

    The first eight entries are unchanged from
    ``task1_bfs_mask_v1``. Three categorical entries are appended:

        - potential direction: 0 = none, 1..4 = UP/RIGHT/DOWN/LEFT
        - close BFS fallback: 0 = none, 1..4 = UP/RIGHT/DOWN/LEFT
        - confidence: 0 = none, 1..4 = increasing relative advantage

    The potential direction can break a tie between shortest BFS
    movements or recommend a globally favorable override. A fallback
    is included only for a close override when BFS offers multiple
    shortest movements. Redundant recommendations and exact ties are
    suppressed to limit unnecessary state-space fragmentation.
    """
    if game_state is None:
        return None

    field = game_state["field"]
    x, y = game_state["self"][3]

    free_neighbors = tuple(
        int(field[x + dx, y + dy] == 0)
        for dx, dy in NEIGHBOR_DIRECTIONS
    )
    navigation_data = _navigation_data(
        x=x,
        y=y,
        field=field,
    )
    shortest_path_mask = _shortest_path_mask_from_navigation_data(
        start_position=(x, y),
        coins=game_state["coins"],
        navigation_data=navigation_data,
    )
    direction_potentials = _coin_direction_potentials(
        x=x,
        y=y,
        field=field,
        coins=game_state["coins"],
        navigation_data=navigation_data,
    )
    (
        potential_direction,
        fallback_direction,
        confidence_bucket,
    ) = _potential_priority_features(
        shortest_path_mask=shortest_path_mask,
        direction_potentials=direction_potentials,
    )

    return (
        *free_neighbors,
        *shortest_path_mask,
        potential_direction,
        fallback_direction,
        confidence_bucket,
    )


def bfs_potential_priority_features_v2(
    game_state: dict | None,
) -> FeatureState:
    """Add one gated global-potential hint to the BFS representation.

    The first eight entries remain identical to ``task1_bfs_mask_v1``.
    The ninth entry is a categorical direction code:

        - 0: no sufficiently informative potential hint
        - 1..4: UP, RIGHT, DOWN, LEFT

    Within a multi-direction BFS mask, the hint identifies a unique
    potential maximum. A direction outside the BFS mask is exposed only
    when it raises the potential relative to the current tile, exceeds the
    best BFS successor by the configured margin, and does not immediately
    return to the preceding tile. This value is state information only;
    the Q-policy retains all actions and learns whether to follow it.
    """
    if game_state is None:
        return None

    field = game_state["field"]
    x, y = game_state["self"][3]
    previous_position = game_state.get(
        PREVIOUS_AGENT_POSITION_KEY
    )

    free_neighbors = tuple(
        int(field[x + dx, y + dy] == 0)
        for dx, dy in NEIGHBOR_DIRECTIONS
    )
    navigation_data = _navigation_data(
        x=x,
        y=y,
        field=field,
    )
    shortest_path_mask = _shortest_path_mask_from_navigation_data(
        start_position=(x, y),
        coins=game_state["coins"],
        navigation_data=navigation_data,
    )
    direction_potentials = _coin_direction_potentials(
        x=x,
        y=y,
        field=field,
        coins=game_state["coins"],
        navigation_data=navigation_data,
    )
    current_potential = _current_coin_potential(
        coins=game_state["coins"],
        navigation_data=navigation_data,
    )
    strong_potential_direction = _strong_potential_direction_v2(
        position=(x, y),
        previous_position=previous_position,
        shortest_path_mask=shortest_path_mask,
        direction_potentials=direction_potentials,
        current_potential=current_potential,
    )

    if POTENTIAL_GUIDANCE_CONTEXT_KEY in game_state:
        game_state[POTENTIAL_GUIDANCE_CONTEXT_KEY] = (
            PotentialGuidanceContext(
                hint_code=strong_potential_direction,
                current_potential=current_potential,
                direction_potentials=direction_potentials,
                shortest_path_mask=shortest_path_mask,
            )
        )

    return (
        *free_neighbors,
        *shortest_path_mask,
        strong_potential_direction,
    )


def bfs_potential_tie_break_features_v1(
    game_state: dict | None,
) -> FeatureState:
    """Add a potential recommendation only for genuine BFS ties.

    The first eight entries are identical to ``task1_bfs_mask_v1``.
    The ninth entry is categorical:

        - 0: no unique tie-break recommendation
        - 1..4: UP, RIGHT, DOWN, LEFT

    A non-zero value is possible only when at least two movements lie on
    shortest paths to the nearest reachable coin and exactly one of those
    movements maximizes the discounted all-coin potential. Directions
    outside the BFS mask are never exposed by this feature.
    """
    if game_state is None:
        return None

    field = game_state["field"]
    x, y = game_state["self"][3]

    free_neighbors = tuple(
        int(field[x + dx, y + dy] == 0)
        for dx, dy in NEIGHBOR_DIRECTIONS
    )
    navigation_data = _navigation_data(
        x=x,
        y=y,
        field=field,
    )
    shortest_path_mask = _shortest_path_mask_from_navigation_data(
        start_position=(x, y),
        coins=game_state["coins"],
        navigation_data=navigation_data,
    )
    direction_potentials = _coin_direction_potentials(
        x=x,
        y=y,
        field=field,
        coins=game_state["coins"],
        navigation_data=navigation_data,
    )
    tie_break_direction = _potential_tie_break_direction(
        shortest_path_mask=shortest_path_mask,
        direction_potentials=direction_potentials,
    )

    if POTENTIAL_GUIDANCE_CONTEXT_KEY in game_state:
        game_state[POTENTIAL_GUIDANCE_CONTEXT_KEY] = (
            PotentialGuidanceContext(
                hint_code=tie_break_direction,
                current_potential=_current_coin_potential(
                    coins=game_state["coins"],
                    navigation_data=navigation_data,
                ),
                direction_potentials=direction_potentials,
                shortest_path_mask=shortest_path_mask,
            )
        )

    return (
        *free_neighbors,
        *shortest_path_mask,
        tie_break_direction,
    )


FEATURE_EXTRACTORS: dict[str, FeatureExtractor] = {
    BASELINE_FEATURE_VERSION: baseline_features_v1,
    BFS_MASK_FEATURE_VERSION: bfs_mask_features_v1,
    BFS_POTENTIAL_MASK_FEATURE_VERSION: (
        bfs_potential_mask_features_v1
    ),
    BFS_POTENTIAL_PRIORITY_FEATURE_VERSION: (
        bfs_potential_priority_features_v1
    ),
    BFS_POTENTIAL_PRIORITY_V2_FEATURE_VERSION: (
        bfs_potential_priority_features_v2
    ),
    BFS_POTENTIAL_TIE_BREAK_FEATURE_VERSION: (
        bfs_potential_tie_break_features_v1
    ),
}


def get_feature_extractor(
    feature_version: str,
) -> FeatureExtractor:
    """
    Return the feature extractor registered for one feature version.
    """
    try:
        return FEATURE_EXTRACTORS[feature_version]

    except KeyError as error:
        available_versions = ", ".join(
            sorted(FEATURE_EXTRACTORS)
        )

        raise ValueError(
            f"Unknown feature version {feature_version!r}. "
            f"Available versions: {available_versions}."
        ) from error
