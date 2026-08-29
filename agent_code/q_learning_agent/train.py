from collections import namedtuple, deque
import os
import numpy as np
from typing import List

from .callbacks import (
    ACTIONS,
    TASK_1_ACTION_INDICES,
    clear_feature_context,
    extract_features,
)
from .exploration_schedules import (
    DEFAULT_EXPLORATION_VERSION,
    get_exploration_parameters,
)
from .learning_rates import (
    DEFAULT_LEARNING_RATE_VERSION,
    get_learning_rate_function,
    get_learning_rate_parameters,
)
from .model_io import save_checkpoint
from .rewards import (
    DEFAULT_REWARD_VERSION,
    RewardResult,
    get_reward_function,
)

# This is only an example!
Transition = namedtuple('Transition',
                        ('state', 'action', 'next_state', 'reward'))

# Hyper parameters -- DO modify
TRANSITION_HISTORY_SIZE = 3  # keep only ... last transitions
RECORD_ENEMY_TRANSITIONS = 1.0  # record enemy transitions with probability ...

# Q-learning discount factor.
GAMMA = 0.95

# Version of the per-round training telemetry returned to the framework.
TRAINING_METRICS_SCHEMA_VERSION = 1


def reset_round_metrics(self) -> None:
    """Start the compact telemetry counters for one training round."""
    self.round_epsilon_start = self.epsilon
    self.round_q_table_states_start = len(self.model)
    self.round_updated_pairs_start = len(
        self.updated_state_action_pairs
    )

    self.round_return = 0.0
    self.round_q_updates = 0
    self.round_td_error_abs_sum = 0.0
    self.round_td_error_squared_sum = 0.0
    self.round_td_error_abs_max = 0.0
    self.round_reward_components = {}
    self.round_potential_hint_diagnostics = {
        "available": 0,
        "followed": 0,
        "exploitation_available": 0,
        "exploitation_followed": 0,
        "tie_break_available": 0,
        "tie_break_followed": 0,
        "tie_break_exploitation_available": 0,
        "tie_break_exploitation_followed": 0,
        "outside_bfs_available": 0,
        "outside_bfs_followed": 0,
        "outside_bfs_exploitation_available": 0,
        "outside_bfs_exploitation_followed": 0,
    }


def record_reward_result(
    self,
    reward_result: RewardResult,
) -> None:
    """Add one reward result to the current round's telemetry."""
    self.round_return += reward_result.total

    for event, reward in reward_result.contributions:
        component = self.round_reward_components.setdefault(
            event,
            {
                "count": 0,
                "reward_sum": 0.0,
            },
        )

        component["count"] += 1
        component["reward_sum"] += reward


def record_td_error(
    self,
    td_error: float | None,
) -> None:
    """Add one completed Q-update to the current round's telemetry."""
    if td_error is None:
        return

    absolute_td_error = abs(td_error)

    self.round_q_updates += 1
    self.round_td_error_abs_sum += absolute_td_error
    self.round_td_error_squared_sum += td_error ** 2
    self.round_td_error_abs_max = max(
        self.round_td_error_abs_max,
        absolute_td_error,
    )


def build_training_metrics(self) -> dict:
    """Build one JSON-compatible summary of the completed round."""
    reward_components = {
        event: {
            "count": int(component["count"]),
            "reward_sum": float(component["reward_sum"]),
        }
        for event, component in sorted(
            self.round_reward_components.items()
        )
    }

    return {
        "schema_version": TRAINING_METRICS_SCHEMA_VERSION,
        "round": int(self.rounds_completed),
        "undiscounted_return": float(self.round_return),
        "epsilon_start": float(self.round_epsilon_start),
        "epsilon_end": float(self.epsilon),
        "q_updates": int(self.round_q_updates),
        "td_error_abs_sum": float(
            self.round_td_error_abs_sum
        ),
        "td_error_squared_sum": float(
            self.round_td_error_squared_sum
        ),
        "td_error_abs_max": float(
            self.round_td_error_abs_max
        ),
        "q_table_states": int(len(self.model)),
        "new_q_table_states": int(
            len(self.model) - self.round_q_table_states_start
        ),
        "updated_state_action_pairs": int(
            len(self.updated_state_action_pairs)
        ),
        "new_updated_state_action_pairs": int(
            len(self.updated_state_action_pairs)
            - self.round_updated_pairs_start
        ),
        "potential_hint_diagnostics": dict(
            self.round_potential_hint_diagnostics
        ),
        "reward_components": reward_components,
    }


def setup_training(self):
    """
    Initialise self for training purpose.

    This is called after `setup` in callbacks.py.

    :param self: This object is passed to all callbacks and you can set arbitrary values.
    """
    # Example: Setup an array that will note transition tuples
    # (s, a, r, s')
    self.transitions = deque(maxlen=TRANSITION_HISTORY_SIZE)

    configured_exploration_version = os.environ.get(
        "BOMBERMAN_EXPLORATION_VERSION"
    )
    self.exploration_version = (
        configured_exploration_version
        or DEFAULT_EXPLORATION_VERSION
    )
    self.exploration_parameters = get_exploration_parameters(
        self.exploration_version
    )
    self.epsilon_start = float(
        self.exploration_parameters["epsilon_start"]
    )
    self.epsilon_min = float(
        self.exploration_parameters["epsilon_min"]
    )
    self.epsilon_decay = float(
        self.exploration_parameters["epsilon_decay"]
    )

    # Start training with the configured exploration probability.
    self.epsilon = self.epsilon_start
    self.rounds_completed = 0
    self.updated_state_action_pairs = set()
    self.state_action_update_counts = {}

    self.logger.info(
        f"Training with exploration version "
        f"{self.exploration_version!r}."
    )

    configured_learning_rate_version = os.environ.get(
        "BOMBERMAN_LEARNING_RATE_VERSION"
    )

    self.learning_rate_version = (
        configured_learning_rate_version
        or DEFAULT_LEARNING_RATE_VERSION
    )
    self.learning_rate_function = get_learning_rate_function(
        self.learning_rate_version
    )

    self.logger.info(
        f"Training with learning-rate version "
        f"{self.learning_rate_version!r}."
    )

    configured_reward_version = os.environ.get(
        "BOMBERMAN_REWARD_VERSION"
    )

    self.reward_version = (
        configured_reward_version
        or DEFAULT_REWARD_VERSION
    )
    self.reward_function = get_reward_function(
        self.reward_version
    )

    reset_round_metrics(self)

    self.logger.info(
        f"Training with reward version "
        f"{self.reward_version!r}."
    )

def update_q_table(
    self,
    transition: Transition,
) -> float | None:
    """
    Perform one tabular Q-learning update.

    :param self: The agent object shared by all callbacks.
    :param transition: A tuple containing
        (state, action, next_state, reward).
    """
    state, action, next_state, reward = transition

    if state is None:
        return None

    if state not in self.model:
        self.model[state] = np.zeros(
            len(ACTIONS),
            dtype=float,
        )

    action_index = ACTIONS.index(action)
    current_q_value = self.model[state][action_index]

    state_action_pair = (
        state,
        action_index,
    )
    self.updated_state_action_pairs.add(state_action_pair)

    visit_count = (
        self.state_action_update_counts.get(state_action_pair, 0)
        + 1
    )
    self.state_action_update_counts[state_action_pair] = visit_count
    learning_rate = self.learning_rate_function(visit_count)

    if next_state is None:
        td_target = reward

    else:
        if next_state not in self.model:
            self.model[next_state] = np.zeros(
                len(ACTIONS),
                dtype=float,
            )

        next_q_values = self.model[next_state][
            list(TASK_1_ACTION_INDICES)
        ]

        td_target = reward + GAMMA * np.max(next_q_values)

    td_error = td_target - current_q_value

    self.model[state][action_index] += (
        learning_rate * td_error
    )

    return float(td_error)

def game_events_occurred(self, old_game_state: dict, self_action: str, new_game_state: dict, events: List[str]):
    """
    Called once per step to allow intermediate rewards based on game events.

    When this method is called, self.events will contain a list of all game
    events relevant to your agent that occurred during the previous step. Consult
    settings.py to see what events are tracked. You can hand out rewards to your
    agent based on these events and your knowledge of the (new) game state.

    This is *one* of the places where you could update your agent.

    :param self: This object is passed to all callbacks and you can set arbitrary values.
    :param old_game_state: The state that was passed to the last call of `act`.
    :param self_action: The action that you took.
    :param new_game_state: The state the agent is in now.
    :param events: The events that occurred when going from  `old_game_state` to `new_game_state`
    """
    self.logger.debug(f'Encountered game event(s) {", ".join(map(repr, events))} in step {new_game_state["step"]}')

    # state_to_features is defined in callbacks.py
    # Convert the framework data into one Q-learning transition.
    reward_result = calculate_reward(
        self,
        old_game_state,
        self_action,
        new_game_state,
        events,
    )

    record_reward_result(self, reward_result)

    transition = Transition(
        state=self.last_action_features,
        action=self_action,
        next_state=extract_features(
            self,
            new_game_state,
            previous_position=tuple(
                old_game_state["self"][3]
            ),
        ),
        reward=reward_result.total,
    )
    # Keep the transition for debugging and possible later extensions.
    self.transitions.append(transition)

    # Perform the one-step Q-learning update immediately.
    td_error = update_q_table(self, transition)
    record_td_error(self, td_error)


def end_of_round(
    self,
    last_game_state: dict,
    last_action: str,
    events: List[str],
) -> dict:
    """Learn from the terminal transition and return round telemetry."""
    self.logger.debug(
        f'Encountered event(s) '
        f'{", ".join(map(repr, events))} in final step'
    )

    reward_result = calculate_reward(
        self,
        last_game_state,
        last_action,
        None,
        events,
    )
    record_reward_result(self, reward_result)

    final_transition = Transition(
        state=self.last_action_features,
        action=last_action,
        next_state=None,
        reward=reward_result.total,
    )

    self.transitions.append(final_transition)

    td_error = update_q_table(
        self,
        final_transition,
    )
    record_td_error(self, td_error)
    clear_feature_context(self)

    self.epsilon = max(
        self.epsilon_min,
        self.epsilon * self.epsilon_decay,
    )

    self.rounds_completed += 1

    self.logger.info(
        f"End of round {self.rounds_completed}: "
        f"epsilon={self.epsilon:.4f}, "
        f"known_states={len(self.model)}"
    )

    save_checkpoint(
        file_path=self.model_file,
        q_table=self.model,
        feature_version=self.feature_version,
        action_order=tuple(ACTIONS),
        training_metadata={
            "reward_version": self.reward_version,
            "agent_seed": self.agent_seed,
            "rounds_completed": self.rounds_completed,
            # Retain the historical field as the initial learning rate.
            "alpha": self.learning_rate_function(1),
            "learning_rate_version": self.learning_rate_version,
            "learning_rate_parameters": (
                get_learning_rate_parameters(
                    self.learning_rate_version
                )
            ),
            "gamma": GAMMA,
            "exploration_version": self.exploration_version,
            "exploration_parameters": dict(
                self.exploration_parameters
            ),
            "epsilon_start": self.epsilon_start,
            "epsilon_min": self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,
            "epsilon_current": self.epsilon,
        },
    )

    training_metrics = build_training_metrics(self)
    reset_round_metrics(self)

    return training_metrics


def calculate_reward(
    self,
    old_game_state: dict | None,
    action: str | None,
    new_game_state: dict | None,
    events: List[str],
) -> RewardResult:
    """
    Calculate one versioned reward and retain its contributions.
    """
    reward_result = self.reward_function(
        old_game_state,
        action,
        new_game_state,
        list(events),
        getattr(
            self,
            "last_action_potential_guidance_context",
            None,
        ),
    )

    self.logger.debug(
        f"Awarded {reward_result.total} for events "
        f"{', '.join(event for event, _ in reward_result.contributions)}"
    )

    return reward_result
