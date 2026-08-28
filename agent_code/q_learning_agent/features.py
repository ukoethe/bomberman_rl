from collections import deque
from collections.abc import Callable

import numpy as np


FeatureState = tuple | None
FeatureExtractor = Callable[[dict | None], FeatureState]

BASELINE_FEATURE_VERSION = "task1_baseline_v1"
BFS_MASK_FEATURE_VERSION = "task1_bfs_mask_v1"
BFS_POTENTIAL_MASK_FEATURE_VERSION = (
    "task1_bfs_potential_mask_v1"
)
DEFAULT_FEATURE_VERSION = BASELINE_FEATURE_VERSION

COIN_POTENTIAL_DECAY = 0.95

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


def _coin_potential_direction_mask(
    x: int,
    y: int,
    field: np.ndarray,
    coins: list[tuple[int, int]],
    decay: float = COIN_POTENTIAL_DECAY,
) -> tuple[int, int, int, int]:
    """
    Return all movements with maximal discounted coin potential.

    For a valid first movement ``a``, the potential is

        sum(decay ** distance(successor(a), coin))

    over all reachable coins. Distances are shortest-path distances
    through free tiles, so walls are respected. Multiple directions
    are marked when their potentials are equal within numerical
    tolerance; no fixed direction priority is introduced.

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
        return (0, 0, 0, 0)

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

    reachable_coins = [
        coin
        for coin in coin_positions
        if coin in distances
    ]

    if not reachable_coins:
        return (0, 0, 0, 0)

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
    shortest_path_mask = _shortest_path_direction_mask(
        x=x,
        y=y,
        field=field,
        coins=game_state["coins"],
    )
    potential_mask = _coin_potential_direction_mask(
        x=x,
        y=y,
        field=field,
        coins=game_state["coins"],
    )

    return (
        *free_neighbors,
        *shortest_path_mask,
        *potential_mask,
    )


FEATURE_EXTRACTORS: dict[str, FeatureExtractor] = {
    BASELINE_FEATURE_VERSION: baseline_features_v1,
    BFS_MASK_FEATURE_VERSION: bfs_mask_features_v1,
    BFS_POTENTIAL_MASK_FEATURE_VERSION: (
        bfs_potential_mask_features_v1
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