from collections.abc import Callable
from dataclasses import dataclass
import math

import events as e

from .features import NO_DIRECTION, PotentialGuidanceContext


@dataclass(frozen=True)
class RewardResult:
    """Reward and its individual event contributions."""

    total: float
    contributions: tuple[tuple[str, float], ...]


RewardFunction = Callable[
    [
        dict | None,
        str | None,
        dict | None,
        list[str],
        PotentialGuidanceContext | None,
    ],
    RewardResult,
]

BASELINE_REWARD_VERSION = "task1_baseline_v1"
WAIT_REWARD_VERSION = "task1_wait_v1"
POTENTIAL_GUIDANCE_REWARD_VERSION = (
    "task1_potential_guidance_v1"
)
BFS_POTENTIAL_GUIDANCE_REWARD_VERSION = (
    "task1_bfs_potential_guidance_v2"
)
DEFAULT_REWARD_VERSION = WAIT_REWARD_VERSION

# Example name for a custom event. Reward versions may append arbitrary
# event strings, so new shaping events do not require framework changes.
PLACEHOLDER_EVENT = "PLACEHOLDER"
FOLLOWED_POTENTIAL_HINT = "FOLLOWED_POTENTIAL_HINT"
MOVED_AGAINST_POTENTIAL = "MOVED_AGAINST_POTENTIAL"
FOLLOWED_BFS_DIRECTION = "FOLLOWED_BFS_DIRECTION"
MOVED_OUTSIDE_GUIDANCE = "MOVED_OUTSIDE_GUIDANCE"
FOLLOWED_POTENTIAL_TIE_BREAK = (
    "FOLLOWED_POTENTIAL_TIE_BREAK"
)
FOLLOWED_POTENTIAL_OVERRIDE = "FOLLOWED_POTENTIAL_OVERRIDE"

POTENTIAL_GUIDANCE_REWARD = 0.01
BFS_GUIDANCE_REWARD = 0.005
POTENTIAL_TIE_BREAK_REWARD = 0.005
POTENTIAL_OVERRIDE_REWARD = 0.02

MOVEMENT_DIRECTION_INDICES = {
    "UP": 0,
    "RIGHT": 1,
    "DOWN": 2,
    "LEFT": 3,
}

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
TASK1_POTENTIAL_GUIDANCE_EVENT_REWARDS = {
    **TASK1_WAIT_EVENT_REWARDS,
    FOLLOWED_POTENTIAL_HINT: POTENTIAL_GUIDANCE_REWARD,
    MOVED_AGAINST_POTENTIAL: -POTENTIAL_GUIDANCE_REWARD,
}
TASK1_BFS_POTENTIAL_GUIDANCE_EVENT_REWARDS = {
    **TASK1_WAIT_EVENT_REWARDS,
    FOLLOWED_BFS_DIRECTION: BFS_GUIDANCE_REWARD,
    MOVED_OUTSIDE_GUIDANCE: -BFS_GUIDANCE_REWARD,
    FOLLOWED_POTENTIAL_TIE_BREAK: POTENTIAL_TIE_BREAK_REWARD,
    FOLLOWED_POTENTIAL_OVERRIDE: POTENTIAL_OVERRIDE_REWARD,
    MOVED_AGAINST_POTENTIAL: -POTENTIAL_GUIDANCE_REWARD,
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
    guidance_context: PotentialGuidanceContext | None = None,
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
    guidance_context: PotentialGuidanceContext | None = None,
) -> RewardResult:
    """Return the Task 1 reward including a small waiting cost."""
    return score_events(
        list(events),
        TASK1_WAIT_EVENT_REWARDS,
    )


def _potential_guidance_event(
    action: str | None,
    events: list[str],
    guidance_context: PotentialGuidanceContext | None,
) -> str | None:
    """Return one balanced shaping event for a V2 potential hint.

    The cached context contains the exact hint and potential values
    that was visible when the action was selected. Following it earns a
    reward equal to one movement cost. An alternative movement is only
    penalized when it lowers the old state's coin potential; alternative
    movements that preserve or improve the potential remain neutral.

    The old coin set is used for both positions. Consequently, collecting
    a coin cannot look like a potential regression merely because the coin
    is absent from the successor state.
    """
    if (
        action not in MOVEMENT_DIRECTION_INDICES
        or e.INVALID_ACTION in events
        or guidance_context is None
    ):
        return None

    hint_code = guidance_context.hint_code

    if hint_code == NO_DIRECTION:
        return None

    direction_index = MOVEMENT_DIRECTION_INDICES[action]

    if direction_index == hint_code - 1:
        return FOLLOWED_POTENTIAL_HINT

    current_potential = guidance_context.current_potential
    chosen_potential = guidance_context.direction_potentials[
        direction_index
    ]

    if (
        current_potential is not None
        and chosen_potential is not None
        and chosen_potential < current_potential
        and not math.isclose(
            chosen_potential,
            current_potential,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
    ):
        return MOVED_AGAINST_POTENTIAL

    return None


def task1_potential_guidance_rewards_v1(
    old_game_state: dict | None,
    action: str | None,
    new_game_state: dict | None,
    events: list[str],
    guidance_context: PotentialGuidanceContext | None = None,
) -> RewardResult:
    """Add small, balanced guidance rewards to ``task1_wait_v1``."""
    reward_events = list(events)
    guidance_event = _potential_guidance_event(
        action=action,
        events=reward_events,
        guidance_context=guidance_context,
    )

    if guidance_event is not None:
        reward_events.append(guidance_event)

    return score_events(
        reward_events,
        TASK1_POTENTIAL_GUIDANCE_EVENT_REWARDS,
    )


def _hierarchical_guidance_events(
    action: str | None,
    events: list[str],
    guidance_context: PotentialGuidanceContext | None,
) -> tuple[str, ...]:
    """Return balanced BFS and potential events for one movement.

    Every valid shortest-path movement receives a small dense reward.
    A valid movement outside the BFS mask is penalized unless it is the
    explicitly gated V2 override. Following a potential tie-break keeps
    the same total shaping reward as V1, while following an outside-BFS
    override receives a stronger, separately measurable signal.

    BFS movements are never classified as potential regressions. This
    prevents the global heuristic from contradicting the reliable local
    shortest-path guidance. An unapproved outside-BFS movement can receive
    both the navigation penalty and the potential-regression penalty.
    """
    if (
        action not in MOVEMENT_DIRECTION_INDICES
        or e.INVALID_ACTION in events
        or guidance_context is None
    ):
        return ()

    direction_index = MOVEMENT_DIRECTION_INDICES[action]
    shortest_path_mask = guidance_context.shortest_path_mask

    if not any(shortest_path_mask):
        return ()

    hint_code = guidance_context.hint_code
    hint_index = (
        hint_code - 1
        if hint_code != NO_DIRECTION
        else None
    )
    follows_hint = direction_index == hint_index
    hint_is_bfs = (
        hint_index is not None
        and bool(shortest_path_mask[hint_index])
    )
    follows_override = follows_hint and not hint_is_bfs
    follows_bfs = bool(shortest_path_mask[direction_index])

    guidance_events: list[str] = []

    if follows_bfs:
        guidance_events.append(FOLLOWED_BFS_DIRECTION)

        if follows_hint and hint_is_bfs:
            guidance_events.append(
                FOLLOWED_POTENTIAL_TIE_BREAK
            )

        return tuple(guidance_events)

    if follows_override:
        guidance_events.append(FOLLOWED_POTENTIAL_OVERRIDE)
        return tuple(guidance_events)

    guidance_events.append(MOVED_OUTSIDE_GUIDANCE)

    current_potential = guidance_context.current_potential
    chosen_potential = guidance_context.direction_potentials[
        direction_index
    ]

    if (
        current_potential is not None
        and chosen_potential is not None
        and chosen_potential < current_potential
        and not math.isclose(
            chosen_potential,
            current_potential,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
    ):
        guidance_events.append(MOVED_AGAINST_POTENTIAL)

    return tuple(guidance_events)


def task1_bfs_potential_guidance_rewards_v2(
    old_game_state: dict | None,
    action: str | None,
    new_game_state: dict | None,
    events: list[str],
    guidance_context: PotentialGuidanceContext | None = None,
) -> RewardResult:
    """Combine dense BFS guidance with gated potential recommendations."""
    reward_events = list(events)
    reward_events.extend(
        _hierarchical_guidance_events(
            action=action,
            events=reward_events,
            guidance_context=guidance_context,
        )
    )

    return score_events(
        reward_events,
        TASK1_BFS_POTENTIAL_GUIDANCE_EVENT_REWARDS,
    )


REWARD_FUNCTIONS: dict[str, RewardFunction] = {
    BASELINE_REWARD_VERSION: task1_baseline_rewards_v1,
    WAIT_REWARD_VERSION: task1_wait_rewards_v1,
    POTENTIAL_GUIDANCE_REWARD_VERSION: (
        task1_potential_guidance_rewards_v1
    ),
    BFS_POTENTIAL_GUIDANCE_REWARD_VERSION: (
        task1_bfs_potential_guidance_rewards_v2
    ),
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
