from collections.abc import Callable
from dataclasses import dataclass

import events as e


@dataclass(frozen=True)
class RewardResult:
    """Reward and its individual event contributions."""

    total: float
    contributions: tuple[tuple[str, float], ...]


RewardFunction = Callable[
    [dict | None, str | None, dict | None, list[str]],
    RewardResult,
]

BASELINE_REWARD_VERSION = "task1_baseline_v1"
WAIT_REWARD_VERSION = "task1_wait_v1"
DEFAULT_REWARD_VERSION = WAIT_REWARD_VERSION

# Example name for a custom event. Reward versions may append arbitrary
# event strings, so new shaping events do not require framework changes.
PLACEHOLDER_EVENT = "PLACEHOLDER"

TASK1_BASELINE_EVENT_REWARDS = {
    e.COIN_COLLECTED: 1.0,
    e.INVALID_ACTION: -0.2,
    e.MOVED_UP: -0.01,
    e.MOVED_RIGHT: -0.01,
    e.MOVED_DOWN: -0.01,
    e.MOVED_LEFT: -0.01,
    # PLACEHOLDER_EVENT: 0.5,
}
TASK1_WAIT_EVENT_REWARDS = {
    **TASK1_BASELINE_EVENT_REWARDS,
    e.WAITED: -0.02,
}

def score_events(
    events: list[str],
    reward_values: dict[str, float],
) -> RewardResult:
    """Score all event occurrences and preserve their contributions."""
    contributions = tuple(
        (event, float(reward_values.get(event, 0.0)))
        for event in events
    )

    return RewardResult(
        total=float(sum(value for _, value in contributions)),
        contributions=contributions,
    )


def task1_baseline_rewards_v1(
    old_game_state: dict | None,
    action: str | None,
    new_game_state: dict | None,
    events: list[str],
) -> RewardResult:
    """Return the original Task 1 baseline reward."""
    reward_events = list(events)

    # Custom events can be created here from states and actions:
    # if ...:
    #     reward_events.append(PLACEHOLDER_EVENT)

    return score_events(
        reward_events,
        TASK1_BASELINE_EVENT_REWARDS,
    )

def task1_wait_rewards_v1(
    old_game_state: dict | None,
    action: str | None,
    new_game_state: dict | None,
    events: list[str],
) -> RewardResult:
    """Return the Task 1 reward including a small waiting cost."""
    return score_events(
        list(events),
        TASK1_WAIT_EVENT_REWARDS,
    )


REWARD_FUNCTIONS: dict[str, RewardFunction] = {
    BASELINE_REWARD_VERSION: task1_baseline_rewards_v1,
    WAIT_REWARD_VERSION: task1_wait_rewards_v1,
}


def get_reward_function(
    reward_version: str,
) -> RewardFunction:
    """Return the reward function registered for one version."""
    try:
        return REWARD_FUNCTIONS[reward_version]

    except KeyError as error:
        available_versions = ", ".join(
            sorted(REWARD_FUNCTIONS)
        )

        raise ValueError(
            f"Unknown reward version {reward_version!r}. "
            f"Available versions: {available_versions}."
        ) from error