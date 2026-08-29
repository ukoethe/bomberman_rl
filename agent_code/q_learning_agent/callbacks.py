import os
from collections import OrderedDict

from .features import (
    BFS_POTENTIAL_PRIORITY_V2_FEATURE_VERSION,
    BFS_POTENTIAL_TIE_BREAK_FEATURE_VERSION,
    DEFAULT_FEATURE_VERSION,
    FeatureState,
    POTENTIAL_GUIDANCE_CONTEXT_KEY,
    PREVIOUS_AGENT_POSITION_KEY,
    get_feature_extractor,
)
from .model_io import load_checkpoint
import random

import numpy as np


ACTIONS = ['UP', 'RIGHT', 'DOWN', 'LEFT', 'WAIT', 'BOMB']

# In task 1, only movement actions and wait are useful (in case agents spawns on coin).
TASK_1_ACTIONS = ['UP', 'RIGHT', 'DOWN', 'LEFT', 'WAIT']

TASK_1_ACTION_INDICES = tuple(
    ACTIONS.index(action) for action in TASK_1_ACTIONS
)

FEATURE_CACHE_SIZE = 3
_FEATURE_CACHE_MISS = object()


def clear_feature_cache(self) -> None:
    """Clear all feature tuples retained for the current round."""
    self.feature_cache = OrderedDict()
    self.feature_cache_round = None


def clear_feature_context(self) -> None:
    """Clear cached features and position history at a round boundary."""
    clear_feature_cache(self)
    self.feature_context_round = None
    self.last_observed_position = None
    self.last_action_features = None
    self.latest_potential_guidance_context = None
    self.last_action_potential_guidance_context = None


def _ensure_feature_round(self, game_state: dict) -> None:
    """Initialize feature context for the state's round when necessary."""
    round_number = game_state.get("round")

    if getattr(self, "feature_context_round", None) == round_number:
        return

    clear_feature_context(self)
    self.feature_context_round = round_number
    self.feature_cache_round = round_number


def observe_feature_state(
    self,
    game_state: dict,
) -> tuple[int, int] | None:
    """Return the preceding tile and retain the current visible position."""
    _ensure_feature_round(self, game_state)
    previous_position = self.last_observed_position
    self.last_observed_position = tuple(
        game_state["self"][3]
    )

    return previous_position


def _freeze_cache_value(value):
    """Convert visible game-state data into an exact hashable snapshot."""
    if isinstance(value, np.ndarray):
        return (
            "numpy",
            value.shape,
            value.dtype.str,
            value.tobytes(),
        )

    if isinstance(value, dict):
        return tuple(
            (
                key,
                _freeze_cache_value(item),
            )
            for key, item in sorted(value.items())
        )

    if isinstance(value, (list, tuple)):
        return tuple(
            _freeze_cache_value(item)
            for item in value
        )

    if isinstance(value, np.generic):
        return value.item()

    return value


def _feature_cache_key(
    game_state: dict,
    previous_position: tuple[int, int] | None,
) -> tuple:
    """Describe feature inputs while ignoring time labels.

    The explicit previous-position context keeps history-sensitive v2
    states distinct. Excluding round and step still permits safe reuse
    of a post-action state as the next pre-action state.
    """
    visible_snapshot = tuple(
        (key, _freeze_cache_value(value))
        for key, value in sorted(game_state.items())
        if (
            key not in {"round", "step"}
            and key != PREVIOUS_AGENT_POSITION_KEY
        )
    )

    return (
        visible_snapshot,
        previous_position,
    )


def extract_features(
    self,
    game_state: dict | None,
    previous_position: tuple[int, int] | None = None,
) -> FeatureState:
    """Return an immutable feature tuple, reusing repeated state snapshots."""
    if game_state is None:
        return None

    try:
        round_number = game_state["round"]
    except KeyError:
        return self.feature_extractor(game_state)

    if not hasattr(self, "feature_cache"):
        clear_feature_context(self)

    if self.feature_cache_round != round_number:
        _ensure_feature_round(self, game_state)

    cache_key = _feature_cache_key(
        game_state,
        previous_position,
    )
    cached_entry = self.feature_cache.pop(
        cache_key,
        _FEATURE_CACHE_MISS,
    )

    if cached_entry is not _FEATURE_CACHE_MISS:
        cached_features, cached_guidance_context = cached_entry
        self.feature_cache[cache_key] = cached_entry
        self.latest_potential_guidance_context = (
            cached_guidance_context
        )
        return cached_features

    contextual_game_state = dict(game_state)
    contextual_game_state[
        PREVIOUS_AGENT_POSITION_KEY
    ] = previous_position
    contextual_game_state[POTENTIAL_GUIDANCE_CONTEXT_KEY] = None
    features = self.feature_extractor(contextual_game_state)
    guidance_context = contextual_game_state[
        POTENTIAL_GUIDANCE_CONTEXT_KEY
    ]
    self.latest_potential_guidance_context = guidance_context
    self.feature_cache[cache_key] = (
        features,
        guidance_context,
    )

    while len(self.feature_cache) > FEATURE_CACHE_SIZE:
        self.feature_cache.popitem(last=False)

    return features


def setup(self):
    """
    Setup your code. This is called once when loading each agent.
    Make sure that you prepare everything such that act(...) can be called.

    When in training mode, the separate `setup_training` in train.py is called
    after this method. This separation allows you to share your trained agent
    with other students, without revealing your training code.

    Our Q-learning model is a dictionary that maps discrete game states
    to one Q-value for each possible action.

    :param self: This object is passed to all callbacks and you can set arbitrary values.
    """

    # Allow experiments to use a separate model file
    # for every independent training run.
    self.model_file = os.environ.get(
        "BOMBERMAN_MODEL_FILE",
        "my-saved-model.pt",
    )

    self.logger.info(
        f"Using model file '{self.model_file}'."
    )

    # Use a separate reproducible random-number generator for the agent.
    self.agent_seed = int(
        os.environ.get("BOMBERMAN_AGENT_SEED", "0")
    )
    self.random_generator = random.Random(self.agent_seed)

    self.logger.info(
        f"Using agent random seed {self.agent_seed}."
    )

    configured_feature_version = os.environ.get(
        "BOMBERMAN_FEATURE_VERSION"
    )

    if self.train:
        # Training uses the explicitly configured feature version,
        # or the default version if none was provided.
        self.feature_version = (
            configured_feature_version
            or DEFAULT_FEATURE_VERSION
        )
        self.feature_extractor = get_feature_extractor(
            self.feature_version
        )

        self.logger.info(
            f"Training with feature version "
            f"{self.feature_version!r}."
        )
        self.logger.info("Setting up Q-table from scratch.")

        self.model = {}
        self.checkpoint_metadata = {}

    elif os.path.isfile(self.model_file):
        self.logger.info("Loading Q-table from saved state.")

        (
            self.model,
            self.checkpoint_metadata,
            self.feature_version,
            legacy_checkpoint,
        ) = load_checkpoint(
            file_path=self.model_file,
            expected_action_order=tuple(ACTIONS),
            expected_feature_version=(
                configured_feature_version
            ),
            legacy_feature_version=(
                DEFAULT_FEATURE_VERSION
            ),
        )

        self.feature_extractor = get_feature_extractor(
            self.feature_version
        )

        if legacy_checkpoint:
            self.logger.warning(
                "Loaded a legacy Q-table and assigned feature "
                f"version {self.feature_version!r}."
            )
        else:
            self.logger.info(
                f"Loaded checkpoint with feature version "
                f"{self.feature_version!r}."
            )

    else:
        raise FileNotFoundError(
            f"Cannot evaluate agent because model file "
            f"'{self.model_file}' does not exist."
        )

    clear_feature_context(self)

def act(self, game_state: dict) -> str:
    """
    Your agent should parse the input, think, and take a decision.
    When not in training mode, the maximum execution time for this method is 0.5s.

    :param self: The same object that is passed to all of your callbacks.
    :param game_state: The dictionary that describes everything on the board.
    :return: The action to take as a string.
    """
    # todo Exploration vs exploitation
    previous_position = observe_feature_state(self, game_state)
    state = extract_features(
        self,
        game_state,
        previous_position=previous_position,
    )
    self.last_action_features = state
    self.last_action_potential_guidance_context = (
        self.latest_potential_guidance_context
    )

    # Add previously unseen states to the Q-table.
    if state not in self.model:
        self.model[state] = np.zeros(len(ACTIONS), dtype=float)

    # Exploration: choose one of the task-1 actions randomly.
    exploring = (
        self.train
        and self.random_generator.random() < self.epsilon
    )

    if exploring:
        self.logger.debug("Choosing a random task-1 action.")
        chosen_action = self.random_generator.choice(
            TASK_1_ACTIONS
        )

    else:
        # Exploitation: query the current Q-values of this state.
        self.logger.debug("Querying Q-table for action.")
        q_values = self.model[state]

        # WAIT and BOMB are excluded during task 1.
        task_1_q_values = q_values[list(TASK_1_ACTION_INDICES)]
        maximum_q_value = np.max(task_1_q_values)

        # Resolve equal maximum Q-values randomly.
        best_local_indices = np.flatnonzero(
            np.isclose(task_1_q_values, maximum_q_value)
        )
        chosen_local_index = self.random_generator.choice(
            best_local_indices.tolist()
        )
        chosen_action = TASK_1_ACTIONS[chosen_local_index]

    if (
        self.train
        and self.feature_version
        in {
            BFS_POTENTIAL_PRIORITY_V2_FEATURE_VERSION,
            BFS_POTENTIAL_TIE_BREAK_FEATURE_VERSION,
        }
        and state is not None
        and hasattr(self, "round_potential_hint_diagnostics")
    ):
        hint_code = state[-1]

        if hint_code != 0:
            diagnostics = self.round_potential_hint_diagnostics
            followed_hint = (
                chosen_action == TASK_1_ACTIONS[hint_code - 1]
            )
            hint_is_bfs_tie_break = bool(
                state[4 + hint_code - 1]
            )
            hint_kind = (
                "tie_break"
                if hint_is_bfs_tie_break
                else "outside_bfs"
            )

            diagnostics["available"] += 1
            diagnostics[f"{hint_kind}_available"] += 1

            if followed_hint:
                diagnostics["followed"] += 1
                diagnostics[f"{hint_kind}_followed"] += 1

            if not exploring:
                diagnostics["exploitation_available"] += 1
                diagnostics[
                    f"{hint_kind}_exploitation_available"
                ] += 1

                if followed_hint:
                    diagnostics["exploitation_followed"] += 1
                    diagnostics[
                        f"{hint_kind}_exploitation_followed"
                    ] += 1

    return chosen_action
