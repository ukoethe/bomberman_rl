import os
from .features import (
    DEFAULT_FEATURE_VERSION,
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

def act(self, game_state: dict) -> str:
    """
    Your agent should parse the input, think, and take a decision.
    When not in training mode, the maximum execution time for this method is 0.5s.

    :param self: The same object that is passed to all of your callbacks.
    :param game_state: The dictionary that describes everything on the board.
    :return: The action to take as a string.
    """
    # todo Exploration vs exploitation
    state = self.feature_extractor(game_state)

    # Add previously unseen states to the Q-table.
    if state not in self.model:
        self.model[state] = np.zeros(len(ACTIONS), dtype=float)

    # Exploration: choose one of the task-1 actions randomly.
    if self.train and self.random_generator.random() < self.epsilon:
        self.logger.debug("Choosing a random task-1 action.")
        return self.random_generator.choice(TASK_1_ACTIONS)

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

    return TASK_1_ACTIONS[chosen_local_index]