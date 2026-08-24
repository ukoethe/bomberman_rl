import os
import pickle
import random

import numpy as np


ACTIONS = ['UP', 'RIGHT', 'DOWN', 'LEFT', 'WAIT', 'BOMB']

# In task 1, only movement actions are useful.
TASK_1_ACTIONS = ['UP', 'RIGHT', 'DOWN', 'LEFT']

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

    if self.train:
        self.logger.info("Setting up Q-table from scratch.")
        self.model = {}

    elif os.path.isfile(self.model_file):
        self.logger.info("Loading Q-table from saved state.")
        with open(self.model_file, "rb") as file:
            self.model = pickle.load(file)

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
    state = state_to_features(game_state)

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

def state_to_features(game_state: dict) -> tuple | None:
    """
    Convert the complete game state into a small, discrete state
    representation for tabular Q-learning.

    The state contains:
        - whether each neighboring tile is free
        - the horizontal and vertical direction of the nearest coin

    :param game_state: A dictionary describing the current game board.
    :return: A hashable tuple representing the state.
    """
    # This is the state before the game begins and after it ends.
    if game_state is None:
        return None

    field = game_state["field"]

    # game_state["self"] has the structure:
    # (name, score, bomb_available, (x, y))
    x, y = game_state["self"][3]

    # Direction order corresponds to the first four entries in ACTIONS:
    # UP, RIGHT, DOWN, LEFT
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
