from collections import namedtuple, deque
import numpy as np
from typing import List

import events as e
from .callbacks import ACTIONS, TASK_1_ACTION_INDICES
from .model_io import save_checkpoint

# This is only an example!
Transition = namedtuple('Transition',
                        ('state', 'action', 'next_state', 'reward'))

# Hyper parameters -- DO modify
TRANSITION_HISTORY_SIZE = 3  # keep only ... last transitions
RECORD_ENEMY_TRANSITIONS = 1.0  # record enemy transitions with probability ...

# Q-learning hyperparameters for the first baseline.
ALPHA = 0.1
GAMMA = 0.95

# Parameters of the epsilon-greedy behavior policy.
EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.995

REWARD_VERSION = "task1_baseline_v1"

# Events
PLACEHOLDER_EVENT = "PLACEHOLDER"


def setup_training(self):
    """
    Initialise self for training purpose.

    This is called after `setup` in callbacks.py.

    :param self: This object is passed to all callbacks and you can set arbitrary values.
    """
    # Example: Setup an array that will note transition tuples
    # (s, a, r, s')
    self.transitions = deque(maxlen=TRANSITION_HISTORY_SIZE)

    # Start training with full exploration
    self.epsilon = EPSILON_START
    self.rounds_completed = 0

def update_q_table(self, transition: Transition) -> None:
    """
    Perform one tabular Q-learning update.

    :param self: The agent object shared by all callbacks.
    :param transition: A tuple containing (state, action, next_state, reward).
    """
    state, action, next_state, reward = transition

    if state is None:
        return

    # Ensure that the current state exists in the Q-table.
    if state not in self.model:
        self.model[state] = np.zeros(len(ACTIONS), dtype=float)

    action_index = ACTIONS.index(action)
    current_q_value = self.model[state][action_index]

    if next_state is None:
        # No future reward is available after a terminal transition.
        td_target = reward
    else:
        # The next state may not have been visited before.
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

    self.model[state][action_index] += ALPHA * td_error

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

    # Idea: Add your own events to hand out rewards
    #if ...:
        #events.append(PLACEHOLDER_EVENT)

    # state_to_features is defined in callbacks.py
   # Convert the framework data into one Q-learning transition.
    transition = Transition(
        state=self.feature_extractor(old_game_state),
        action=self_action,
        next_state=self.feature_extractor(new_game_state),
        reward=reward_from_events(self, events),
    )

    # Keep the transition for debugging and possible later extensions.
    self.transitions.append(transition)

    # Perform the one-step Q-learning update immediately.
    update_q_table(self, transition)


def end_of_round(self, last_game_state: dict, last_action: str, events: List[str]):
    """
    Called at the end of each game or when the agent died to hand out final rewards.
    This replaces game_events_occurred in this round.

    This is similar to game_events_occurred. self.events will contain all events that
    occurred during your agent's final step.

    This is *one* of the places where you could update your agent.
    This is also a good place to store an agent that you updated.

    :param self: The same object that is passed to all of your callbacks.
    """
    self.logger.debug(f'Encountered event(s) {", ".join(map(repr, events))} in final step')

    # The final transition has no successor state.
    final_transition = Transition(
        state=self.feature_extractor(last_game_state),
        action=last_action,
        next_state=None,
        reward=reward_from_events(self, events),
    )

    self.transitions.append(final_transition)

    # Learn from the final transition of the episode.
    update_q_table(self, final_transition)

    # Reduce exploration for the next round.
    self.epsilon = max(
        EPSILON_MIN,
        self.epsilon * EPSILON_DECAY,
    )

    self.rounds_completed += 1

    self.logger.info(
        f"End of round {self.rounds_completed}: "
        f"epsilon={self.epsilon:.4f}, "
        f"known_states={len(self.model)}"
    )

    # Store the updated Q-table.
    save_checkpoint(
        file_path=self.model_file,
        q_table=self.model,
        feature_version=self.feature_version,
        action_order=tuple(ACTIONS),
        training_metadata={
            "reward_version": REWARD_VERSION,
            "agent_seed": self.agent_seed,
            "rounds_completed": self.rounds_completed,
            "alpha": ALPHA,
            "gamma": GAMMA,
            "epsilon_start": EPSILON_START,
            "epsilon_min": EPSILON_MIN,
            "epsilon_decay": EPSILON_DECAY,
            "epsilon_current": self.epsilon,
        },
    )


def reward_from_events(self, events: List[str]) -> float:
    """
    Calculate the learning reward from the events of one transition.

    Several events can occur during the same step. Their individual
    rewards are therefore added together.

    :param self: The agent object shared by all callbacks.
    :param events: Events caused during the previous game step.
    :return: The total reward of the transition.
    """
    game_rewards = {
        e.COIN_COLLECTED: 1.0,
        e.INVALID_ACTION: -0.2,
        e.MOVED_UP: -0.01,
        e.MOVED_RIGHT: -0.01,
        e.MOVED_DOWN: -0.01,
        e.MOVED_LEFT: -0.01,
    }

    reward_sum = 0.0

    for event in events:
        reward_sum += game_rewards.get(event, 0.0)

    self.logger.debug(
        f"Awarded {reward_sum} for events {', '.join(events)}"
    )

    return reward_sum
