from collections.abc import Callable

import numpy as np


FeatureState = tuple | None
FeatureExtractor = Callable[[dict | None], FeatureState]

BASELINE_FEATURE_VERSION = "task1_baseline_v1"
DEFAULT_FEATURE_VERSION = BASELINE_FEATURE_VERSION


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


FEATURE_EXTRACTORS: dict[str, FeatureExtractor] = {
    BASELINE_FEATURE_VERSION: baseline_features_v1,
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