"""Versioned epsilon schedules for the training behavior policy."""

from math import nextafter


STANDARD_EXPLORATION_VERSION = "task1_epsilon_standard_v1"
SLOW_3000_EXPLORATION_VERSION = "task1_epsilon_3000_v1"
DEFAULT_EXPLORATION_VERSION = STANDARD_EXPLORATION_VERSION

EPSILON_START = 1.0
EPSILON_MIN = 0.05
STANDARD_EPSILON_DECAY = 0.995
SLOW_DECAY_ROUNDS = 3000
SLOW_3000_EPSILON_DECAY = nextafter(
    (EPSILON_MIN / EPSILON_START)
    ** (1.0 / SLOW_DECAY_ROUNDS),
    0.0,
)


EXPLORATION_PARAMETERS: dict[str, dict[str, float | int | str]] = {
    STANDARD_EXPLORATION_VERSION: {
        "schedule": "multiplicative_epsilon_decay",
        "epsilon_start": EPSILON_START,
        "epsilon_min": EPSILON_MIN,
        "epsilon_decay": STANDARD_EPSILON_DECAY,
    },
    SLOW_3000_EXPLORATION_VERSION: {
        "schedule": "multiplicative_epsilon_decay",
        "epsilon_start": EPSILON_START,
        "epsilon_min": EPSILON_MIN,
        "epsilon_decay": SLOW_3000_EPSILON_DECAY,
        "rounds_to_minimum": SLOW_DECAY_ROUNDS,
    },
}


def get_exploration_parameters(
    exploration_version: str,
) -> dict[str, float | int | str]:
    """Return a copy of one registered exploration schedule."""
    try:
        return dict(EXPLORATION_PARAMETERS[exploration_version])

    except KeyError as error:
        available_versions = ", ".join(
            sorted(EXPLORATION_PARAMETERS)
        )

        raise ValueError(
            f"Unknown exploration version {exploration_version!r}. "
            f"Available versions: {available_versions}."
        ) from error
