"""DQN training, validation, checkpoint loading, and reward logging."""

import copy
import json
import shutil
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from tqdm.auto import tqdm

from dqn import PendingRewardDQN
from rollout import run_episode
from simulator import CapacityTrace, StreamingEnv
from utils import load_trace, read_split, save_json, trace_path, weights_path


class TrainingEnv(gym.Env):
    """Visit every training trace once per shuffled cycle."""

    def __init__(self, cfg):
        self.cfg = cfg

        self.traces = [
            load_trace(cfg, trace_path(cfg, name))
            for name in read_split(cfg)["train"]
        ]

        if not self.traces:
            raise ValueError("The training split contains no traces.")

        probe = StreamingEnv(
            self.traces[0],
            **cfg["environment"],
        )

        self.action_space = probe.action_space
        self.observation_space = probe.observation_space
        self.trace_order = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        if seed is not None:
            self.trace_order = []

        if not self.trace_order:
            self.trace_order = list(
                self.np_random.permutation(len(self.traces))
            )

        trace_index = self.trace_order.pop()

        self.current = StreamingEnv(
            self.traces[trace_index],
            **self.cfg["environment"],
        )

        episode_seed = int(self.np_random.integers(2**31))

        return self.current.reset(seed=episode_seed)

    def step(self, action):
        return self.current.step(action)


def validation_score(model, cfg):
    names = cfg["data"]["validation_names"]
    seeds = cfg["data"].get(
        "validation_frame_seeds", [9100]
    )

    if not names or not seeds:
        raise ValueError(
            "Validation requires at least one trace and seed."
        )

    scores = []
    tasks = [
        (name, seed)
        for name in names
        for seed in seeds
    ]

    with tqdm(
        total=len(tasks),
        desc="Validation episodes",
        leave=False,
    ) as progress:
        for name, frame_seed in tasks:
            progress.set_postfix_str(
                f"{name}, seed={frame_seed}",
                refresh=True,
            )

            trace = load_trace(cfg, trace_path(cfg, name))

            result = run_episode(
                trace, "DQN", cfg, frame_seed, model
            )

            decisions = int(
                np.floor(
                    trace.duration
                    / cfg["environment"]["decision_seconds"]
                    + 1e-8
                )
            )

            scores.append(
                result["total_reward"] / decisions
            )
            progress.update(1)

    return float(np.mean(scores))


class TrainingCallback(BaseCallback):
    """Save learning histories and print validation results."""

    def __init__(self, cfg, output):
        super().__init__()

        self.cfg = cfg
        self.output = output

        self.history = []
        self.best = -np.inf

        self.current_episode_length = 0
        self.episode_lengths = []
        self.episode_end_steps = []
        self.training_history = []
        self.logged_episodes = 0

    def save_training_rewards(self):
        """Record only completed episodes with finalized rewards."""

        rewards = self.model.finalized_episode_rewards

        if len(rewards) <= self.logged_episodes:
            return

        for index in range(self.logged_episodes, len(rewards)):
            decisions = self.episode_lengths[index]
            total_reward = float(rewards[index])

            self.training_history.append({
                "episode": index + 1,
                "training_step": self.episode_end_steps[index],
                "decisions": decisions,
                "total_reward": total_reward,
                "reward_per_decision": total_reward / decisions,
            })

        save_json(
            self.output / "training_episode_history.json",
            self.training_history,
        )

        # Retain totals for compatibility with earlier plotting code.
        save_json(
            self.output / "training_rewards.json",
            [float(reward) for reward in rewards],
        )

        self.logged_episodes = len(rewards)

    def validate(self):
        score = validation_score(self.model, self.cfg)
        improved = score > self.best

        if improved:
            self.best = score
            self.model.save(self.output / "best")

        self.history.append({
            "steps": self.num_timesteps,
            "reward_per_decision": score,
        })

        save_json(
            self.output / "validation.json",
            self.history,
        )

        if len(self.history) == 1:
            tqdm.write(
                "\n"
                f"{'Validation':>10}  "
                f"{'Steps':>10}  "
                f"{'Episodes':>8}  "
                f"{'Val reward':>11}  "
                f"{'Best reward':>11}  "
                f"{'Checkpoint':>10}"
            )
            tqdm.write("-" * 72)

        status = "Saved" if improved else "-"

        tqdm.write(
            f"{len(self.history):>10}  "
            f"{self.num_timesteps:>10,}  "
            f"{self.logged_episodes:>8}  "
            f"{score:>11.4f}  "
            f"{self.best:>11.4f}  "
            f"{status:>10}"
        )

    def _on_step(self):
        self.current_episode_length += 1

        if bool(self.locals["dones"][0]):
            self.episode_lengths.append(
                self.current_episode_length
            )
            self.episode_end_steps.append(
                self.num_timesteps
            )
            self.current_episode_length = 0

        # SB3 calls this before inserting the current transition.
        # A just-completed episode is logged on the next callback.
        self.save_training_rewards()

        if (
            self.num_timesteps
            % self.cfg["training"]["save_every"]
            == 0
        ):
            self.model.save(self.output / "last")

        if (
            self.num_timesteps
            % self.cfg["training"]["validate_every"]
            == 0
        ):
            self.validate()
            
        if self.num_timesteps % 5_000 == 0:
            print(
                f"Training: {self.num_timesteps:,} / "
                f"{self.cfg['training']['steps']:,} decisions",
                flush=True,
            )

        return True

    def _on_training_end(self):
        # Flush an episode completed on the final training step.
        self.save_training_rewards()
        self.model.save(self.output / "last")

        if (
            not self.history
            or self.history[-1]["steps"] != self.num_timesteps
        ):
            self.validate()


LEGACY_ENVIRONMENT = {
    "encoder_tau_up_seconds": 0.,
    "encoder_tau_down_seconds": 0.,
    "loss_packet_bytes": 0,
}


def load_model(cfg, seed=None, checkpoint="best"):
    """Load weights and verify simulator compatibility."""

    seed = cfg["seed"] if seed is None else seed

    if checkpoint not in ("best", "last"):
        raise ValueError(
            "checkpoint must be 'best' or 'last'."
        )

    folder = weights_path(cfg, seed)
    path = folder / f"{checkpoint}.zip"

    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path.resolve()}\n"
            "Select an existing experiment or train a new model."
        )

    settings_path = folder / "settings.json"

    if not settings_path.is_file():
        raise FileNotFoundError(
            f"Missing checkpoint settings: {settings_path}"
        )

    saved = json.loads(settings_path.read_text())

    # Checkpoints trained before encoder lag and radio loss were added.
    saved_environment = {**LEGACY_ENVIRONMENT, **saved["environment"]}
    configured = {**LEGACY_ENVIRONMENT, **cfg["environment"]}

    if saved_environment != configured:
        raise ValueError(
            "The configured simulator settings differ from "
            "this checkpoint's settings.json."
        )

    model = PendingRewardDQN.load(
        path,
        device=cfg["device"],
    )

    probe = StreamingEnv(
        CapacityTrace((10e6, 10e6)),
        **cfg["environment"],
    )

    if (
        model.observation_space.shape
        != probe.observation_space.shape
        or model.action_space.n != probe.action_space.n
    ):
        raise ValueError(
            "Checkpoint observation or action dimensions "
            "do not match the simulator."
        )

    model.project_checkpoint = str(path.resolve())
    model.project_seed = seed

    return model


def train(cfg, seed=None, overwrite=False):
    """Train from scratch and return the best validation model."""

    settings = copy.deepcopy(cfg)

    seed = settings["seed"] if seed is None else seed
    settings["seed"] = seed

    for key in ("steps", "validate_every", "save_every"):
        value = settings["training"][key]

        if not isinstance(value, int) or value < 1:
            raise ValueError(
                f"training.{key} must be a positive integer."
            )

    # Check data before creating or replacing an experiment folder.
    env = TrainingEnv(settings)

    for name in settings["data"]["validation_names"]:
        load_trace(settings, trace_path(settings, name))

    output = weights_path(settings, seed)

    if output.exists() and any(output.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"{output} already contains a run.\n"
                "Choose another experiment name, or explicitly "
                "call train(cfg, overwrite=True)."
            )

        shutil.rmtree(output)

    output.mkdir(parents=True, exist_ok=True)

    with (output / "run.txt").open("x") as handle:
        handle.write("Training from scratch")

    save_json(output / "settings.json", settings)

    torch.set_num_threads(settings["torch_threads"])

    model = PendingRewardDQN(
        "MlpPolicy",
        env,
        seed=seed,
        device=settings["device"],
        **settings["dqn"],
    )

    callback = TrainingCallback(settings, output)

    model.learn(
        total_timesteps=settings["training"]["steps"],
        callback=callback,
        progress_bar=settings["training"]["progress_bar"],
    )

    save_json(
        output / "training.json",
        {
            "steps": model.num_timesteps,
            "gradient_updates": model._n_updates,
            "completed_episodes": len(
                model.finalized_episode_rewards
            ),
            "finalized_transitions": (
                model.finalized_transition_count
            ),
            "pending_at_stop": len(
                model.pending_collector.pending
            ),
        },
    )

    print("\nTraining complete.")
    print("Weights:", output.resolve())
    print("Best validation reward:", f"{callback.best:.4f}")

    return load_model(
        settings,
        seed=seed,
        checkpoint="best",
    )