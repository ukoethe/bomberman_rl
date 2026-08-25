"""Run controlled multi-seed experiments for Task 1."""

from argparse import ArgumentParser
import json
from pathlib import Path
import re
import os
import subprocess
import sys

TASK_1_ACTION_ORDER = (
    "UP",
    "RIGHT",
    "DOWN",
    "LEFT",
    "WAIT",
    "BOMB",
)


def parse_arguments():
    """Read the experiment configuration path from the command line."""
    parser = ArgumentParser(
        description="Run a controlled Task 1 multi-seed experiment."
    )
    parser.add_argument(
        "config",
        type=Path,
        help="Path to the experiment JSON configuration.",
    )
    return parser.parse_args()


def load_configuration(file_path: Path) -> dict:
    """Load one experiment configuration."""
    try:
        with file_path.open("r", encoding="utf-8") as file:
            configuration = json.load(file)
    except FileNotFoundError as error:
        raise ValueError(
            f"Configuration file does not exist: {file_path}"
        ) from error
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Configuration file is not valid JSON: {error}"
        ) from error

    if not isinstance(configuration, dict):
        raise ValueError("The top-level JSON value must be an object.")

    return configuration


def require_section(configuration: dict, name: str) -> dict:
    """Return a required configuration section."""
    section = configuration.get(name)

    if not isinstance(section, dict):
        raise ValueError(f"'{name}' must be a JSON object.")

    return section


def require_non_empty_string(configuration: dict, name: str) -> str:
    """Return a required non-empty string."""
    value = configuration.get(name)

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{name}' must be a non-empty string.")

    return value


def require_positive_integer(configuration: dict, name: str) -> int:
    """Return a required positive integer."""
    value = configuration.get(name)

    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value <= 0
    ):
        raise ValueError(f"'{name}' must be a positive integer.")

    return value


def require_seed_list(configuration: dict, name: str) -> tuple[int, ...]:
    """Return a non-empty list of unique, non-negative seeds."""
    seeds = configuration.get(name)

    if not isinstance(seeds, list) or not seeds:
        raise ValueError(f"'{name}' must be a non-empty list.")

    for seed in seeds:
        if (
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or seed < 0
        ):
            raise ValueError(
                f"Every seed in '{name}' must be a non-negative integer."
            )

    if len(seeds) != len(set(seeds)):
        raise ValueError(f"'{name}' must not contain duplicate seeds.")

    return tuple(seeds)


def validate_configuration(configuration: dict) -> None:
    """Validate the parts required for a controlled experiment."""
    experiment_name = require_non_empty_string(
        configuration, "experiment_name"
    )

    if re.fullmatch(r"[A-Za-z0-9._-]+", experiment_name) is None:
        raise ValueError(
            "'experiment_name' may only contain letters, numbers, "
            "dots, underscores, and hyphens."
        )

    require_non_empty_string(configuration, "agent")
    require_non_empty_string(configuration, "scenario")
    require_non_empty_string(configuration, "feature_version")
    require_non_empty_string(configuration, "reward_version")

    description = configuration.get("description", "")
    if not isinstance(description, str):
        raise ValueError("'description' must be a string.")

    training = require_section(configuration, "training")
    evaluation = require_section(configuration, "evaluation")

    require_positive_integer(training, "rounds")
    training_seeds = require_seed_list(training, "seeds")

    require_non_empty_string(evaluation, "seed_set")
    require_positive_integer(evaluation, "rounds_per_seed")
    evaluation_seeds = require_seed_list(evaluation, "seeds")

    overlapping_seeds = set(training_seeds) & set(evaluation_seeds)
    if overlapping_seeds:
        raise ValueError(
            "Training and evaluation seeds must be disjoint. "
            f"Overlap: {sorted(overlapping_seeds)}"
        )


def print_experiment_plan(configuration: dict) -> None:
    """Print the work that the runner will perform later."""
    training = configuration["training"]
    evaluation = configuration["evaluation"]

    number_of_models = len(training["seeds"])
    evaluations_per_model = len(evaluation["seeds"])

    total_training_rounds = number_of_models * training["rounds"]
    total_evaluation_runs = number_of_models * evaluations_per_model
    total_evaluation_rounds = (
        total_evaluation_runs * evaluation["rounds_per_seed"]
    )

    print("Configuration valid.")
    print(f"Experiment: {configuration['experiment_name']}")
    print(
        f"Agent and scenario: "
        f"{configuration['agent']} / {configuration['scenario']}"
    )
    print(f"Feature version: {configuration['feature_version']}")
    print(f"Reward version: {configuration['reward_version']}")
    print(f"Training models: {number_of_models}")
    print(f"Total training rounds: {total_training_rounds}")
    print(f"Evaluations per model: {evaluations_per_model}")
    print(f"Total evaluation runs: {total_evaluation_runs}")
    print(f"Total evaluation rounds: {total_evaluation_rounds}")

def get_clean_git_commit(repository_root: Path) -> str:
    """Return the current commit and require a clean repository."""
    try:
        status_result = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repository_root,
            capture_output=True,
            text=True,
            check=True,
        )

        commit_result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository_root,
            capture_output=True,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            "Could not determine the Git state."
        ) from error

    if status_result.stdout.strip():
        raise RuntimeError(
            "The repository contains uncommitted changes. "
            "Commit them before running a controlled experiment."
        )

    return commit_result.stdout.strip()

def build_experiment_index(
    configuration: dict,
    git_commit: str,
) -> dict:
    """Build the machine-readable index of experiment artifacts."""
    runs = []

    for training_seed in configuration["training"]["seeds"]:
        evaluations = []

        for evaluation_seed in configuration["evaluation"]["seeds"]:
            evaluations.append(
                {
                    "evaluation_seed": evaluation_seed,
                    "results": (
                        f"evaluation/train_seed_{training_seed}/"
                        f"eval_seed_{evaluation_seed}.json"
                    ),
                }
            )

        runs.append(
            {
                "training_seed": training_seed,
                "model": f"models/train_seed_{training_seed}.pt",
                "training_results": (
                    f"training/train_seed_{training_seed}.json"
                ),
                "evaluations": evaluations,
            }
        )

    return {
        "status": "running",
        "git_commit": git_commit,
        "configuration": configuration,
        "runs": runs,
    }


def write_experiment_index(
    experiment_directory: Path,
    experiment_index: dict,
) -> None:
    """Write the experiment index atomically."""
    index_file = experiment_directory / "experiment.json"
    temporary_file = experiment_directory / "experiment.json.tmp"

    with temporary_file.open("w", encoding="utf-8") as file:
        json.dump(
            experiment_index,
            file,
            indent=4,
            sort_keys=True,
        )

    temporary_file.replace(index_file)

def prepare_experiment_directory(
    repository_root: Path,
    experiment_name: str,
) -> Path:
    """Create a new directory for one complete experiment."""
    experiment_directory = (
        repository_root
        / "results"
        / "task1"
        / "experiments"
        / experiment_name
    )

    if experiment_directory.exists():
        raise ValueError(
            f"Experiment directory already exists: "
            f"{experiment_directory}\n"
            "Choose a new experiment name to avoid overwriting results."
        )

    (experiment_directory / "models").mkdir(parents=True)
    (experiment_directory / "training").mkdir()
    (experiment_directory / "evaluation").mkdir()
    (experiment_directory / "logs").mkdir()

    return experiment_directory

def verify_training_checkpoint(
    model_file: Path,
    configuration: dict,
    training_seed: int,
    repository_root: Path,
) -> None:
    """Verify that a trained checkpoint matches its experiment config."""
    repository_root_string = str(repository_root)

    if repository_root_string not in sys.path:
        sys.path.insert(0, repository_root_string)

    from agent_code.q_learning_agent.model_io import load_checkpoint

    q_table, metadata, feature_version, is_legacy = load_checkpoint(
        file_path=str(model_file),
        expected_action_order=TASK_1_ACTION_ORDER,
        expected_feature_version=configuration["feature_version"],
    )

    if is_legacy:
        raise RuntimeError(
            f"Training produced an unexpected legacy model: {model_file}"
        )

    reward_version = metadata.get("reward_version")
    if reward_version != configuration["reward_version"]:
        raise RuntimeError(
            "Reward-version mismatch:\n"
            f"  configured: {configuration['reward_version']}\n"
            f"  checkpoint: {reward_version}"
        )

    saved_agent_seed = metadata.get("agent_seed")
    if saved_agent_seed != training_seed:
        raise RuntimeError(
            "Agent-seed mismatch:\n"
            f"  configured: {training_seed}\n"
            f"  checkpoint: {saved_agent_seed}"
        )

    configured_rounds = configuration["training"]["rounds"]
    completed_rounds = metadata.get("rounds_completed")

    if completed_rounds != configured_rounds:
        raise RuntimeError(
            "Training-round mismatch:\n"
            f"  configured: {configured_rounds}\n"
            f"  checkpoint: {completed_rounds}"
        )

    print(
        "Checkpoint verified: "
        f"{len(q_table)} states, "
        f"feature={feature_version}, "
        f"reward={reward_version}, "
        f"seed={saved_agent_seed}, "
        f"rounds={completed_rounds}"
    )

def run_training_runs(
    configuration: dict,
    repository_root: Path,
    experiment_directory: Path,
) -> None:
    """Train one independent model for every configured training seed."""
    training = configuration["training"]
    training_seeds = training["seeds"]

    for run_number, seed in enumerate(training_seeds, start=1):
        model_file = (
            experiment_directory
            / "models"
            / f"train_seed_{seed}.pt"
        )
        statistics_file = (
            experiment_directory
            / "training"
            / f"train_seed_{seed}.json"
        )
        log_directory = (
            experiment_directory
            / "logs"
            / f"train_seed_{seed}"
        )
        log_directory.mkdir()

        environment = os.environ.copy()
        environment["BOMBERMAN_AGENT_SEED"] = str(seed)
        environment["BOMBERMAN_MODEL_FILE"] = str(model_file)
        environment["BOMBERMAN_FEATURE_VERSION"] = configuration[
            "feature_version"
        ]

        command = [
            sys.executable,
            str(repository_root / "main.py"),
            "play",
            "--agents",
            configuration["agent"],
            "--train",
            "1",
            "--scenario",
            configuration["scenario"],
            "--n-rounds",
            str(training["rounds"]),
            "--seed",
            str(seed),
            "--no-gui",
            "--save-stats",
            str(statistics_file),
            "--log-dir",
            str(log_directory),
        ]

        print()
        print(
            f"Training run {run_number}/{len(training_seeds)} "
            f"with seed {seed}"
        )
        print(f"Model: {model_file}")

        try:
            subprocess.run(
                command,
                cwd=repository_root,
                env=environment,
                check=True,
            )
        except subprocess.CalledProcessError as error:
            raise RuntimeError(
                f"Training failed for seed {seed}."
            ) from error

        if not model_file.is_file():
            raise RuntimeError(
                f"Training finished without creating model: {model_file}"
            )

        if not statistics_file.is_file():
            raise RuntimeError(
                "Training finished without creating statistics: "
                f"{statistics_file}"
            )

        verify_training_checkpoint(
            model_file=model_file,
            configuration=configuration,
            training_seed=seed,
            repository_root=repository_root,
        )

        print(f"Training seed {seed} completed successfully.")

def run_evaluation_runs(
    configuration: dict,
    repository_root: Path,
    experiment_directory: Path,
) -> None:
    """Evaluate every trained model on every evaluation seed."""
    training_seeds = configuration["training"]["seeds"]
    evaluation = configuration["evaluation"]
    evaluation_seeds = evaluation["seeds"]

    total_runs = len(training_seeds) * len(evaluation_seeds)
    run_number = 0

    for training_seed in training_seeds:
        model_file = (
            experiment_directory
            / "models"
            / f"train_seed_{training_seed}.pt"
        )

        if not model_file.is_file():
            raise RuntimeError(
                f"Cannot evaluate missing model: {model_file}"
            )

        model_evaluation_directory = (
            experiment_directory
            / "evaluation"
            / f"train_seed_{training_seed}"
        )
        model_evaluation_directory.mkdir()

        for evaluation_seed in evaluation_seeds:
            run_number += 1

            statistics_file = (
                model_evaluation_directory
                / f"eval_seed_{evaluation_seed}.json"
            )

            log_directory = (
                experiment_directory
                / "logs"
                / f"train_seed_{training_seed}"
                / f"eval_seed_{evaluation_seed}"
            )
            log_directory.mkdir(parents=True)

            environment = os.environ.copy()
            environment["BOMBERMAN_AGENT_SEED"] = str(evaluation_seed)
            environment["BOMBERMAN_MODEL_FILE"] = str(model_file)
            environment["BOMBERMAN_FEATURE_VERSION"] = configuration[
                "feature_version"
            ]

            command = [
                sys.executable,
                str(repository_root / "main.py"),
                "play",
                "--agents",
                configuration["agent"],
                "--train",
                "0",
                "--scenario",
                configuration["scenario"],
                "--n-rounds",
                str(evaluation["rounds_per_seed"]),
                "--seed",
                str(evaluation_seed),
                "--no-gui",
                "--save-stats",
                str(statistics_file),
                "--log-dir",
                str(log_directory),
            ]

            print()
            print(
                f"Evaluation run {run_number}/{total_runs}: "
                f"training seed {training_seed}, "
                f"evaluation seed {evaluation_seed}"
            )

            try:
                subprocess.run(
                    command,
                    cwd=repository_root,
                    env=environment,
                    check=True,
                )
            except subprocess.CalledProcessError as error:
                raise RuntimeError(
                    "Evaluation failed for "
                    f"training seed {training_seed} and "
                    f"evaluation seed {evaluation_seed}."
                ) from error

            if not statistics_file.is_file():
                raise RuntimeError(
                    "Evaluation finished without creating statistics: "
                    f"{statistics_file}"
                )

            print("Evaluation completed successfully.")

def main():
    args = parse_arguments()

    experiment_directory = None
    experiment_index = None

    try:
        configuration = load_configuration(args.config)
        validate_configuration(configuration)
        print_experiment_plan(configuration)

        repository_root = Path(__file__).resolve().parents[2]
        git_commit = get_clean_git_commit(repository_root)

        print(f"Git commit: {git_commit}")

        experiment_directory = prepare_experiment_directory(
            repository_root,
            configuration["experiment_name"],
        )

        experiment_index = build_experiment_index(
            configuration,
            git_commit,
        )
        write_experiment_index(
            experiment_directory,
            experiment_index,
        )

        run_training_runs(
            configuration,
            repository_root,
            experiment_directory,
        )

        run_evaluation_runs(
            configuration,
            repository_root,
            experiment_directory,
        )

        experiment_index["status"] = "completed"
        write_experiment_index(
            experiment_directory,
            experiment_index,
        )

    except (ValueError, RuntimeError) as error:
        if experiment_directory is not None and experiment_index is not None:
            experiment_index["status"] = "failed"
            write_experiment_index(
                experiment_directory,
                experiment_index,
            )

        raise SystemExit(f"Experiment failed: {error}")

    print()
    print("All training and evaluation runs completed successfully.")
    print(f"Experiment directory: {experiment_directory}")

if __name__ == "__main__":
    main()