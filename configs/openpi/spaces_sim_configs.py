"""openpi training configs for the SPACES simulation test bed (``spaces.sim``).

One pi05 config per simulated target robot. Each trains on a LeRobot dataset that
``python -m spaces.sim.convert`` exports (``scripts/cei_to_lerobot.py --schema full
--episode_unit camera``), or that ``scripts/cei_to_lerobot.py`` writes from
``spaces.sim.record``'s target-robot demonstrations:

    exterior_image_1_left   video   (480, 640, 3)   one exterior view per episode
    state                   float32 (N,)            the target robot's joint state
    actions                 float32 (N,)            absolute joint targets
    task                    str                     the task prompt

The recipe is the one the simulation results were trained with: pi05_base, absolute joint
targets normalised by the training set's quantiles (no delta actions), 20k steps at batch
32, learning rate 2e-5 after a 500-step warmup with cosine decay to 1e-6, AdamW with the
gradient norm clipped at 1.0, no EMA.

Registering with openpi (checked against openpi commit
215abfb217dbac7d5f1273282331b9b1866c0479): copy this file to
``<openpi>/src/openpi/training/spaces_sim_configs.py``, and in
``<openpi>/src/openpi/training/config.py`` add, right before the line
``_CONFIGS_DICT = {config.name: config for config in _CONFIGS}``::

    from openpi.training import spaces_sim_configs as _spaces_sim_configs  # noqa: E402
    _CONFIGS = [*_CONFIGS, *_spaces_sim_configs.get_configs()]

Each config's ``repo_id`` is the target robot's name, the dataset directory relative to
``$HF_LEROBOT_HOME``: with ``HF_LEROBOT_HOME=data/lerobot_<name>`` (the export root),
``ur7e_xhand`` resolves to ``data/lerobot_<name>/ur7e_xhand``.

Base weights: ``SPACES_PI05_BASE_PARAMS`` (default ``gs://openpi-assets/checkpoints/pi05_base/params``)
for ``scripts/train.py``; for ``scripts/train_pytorch.py``, ``SPACES_PI05_PYTORCH_WEIGHTS`` names the
base checkpoint converted to PyTorch.
"""

from collections.abc import Sequence
import dataclasses
import os

import numpy as np

from openpi.models import pi0_config
import openpi.training.config as _config
from openpi.training import optimizer as _optimizer
from openpi.training import weight_loaders
import openpi.transforms as _transforms

# Simulated target robot (= the dataset directory, repo_id) -> (config name, joint-state size).
#   ur7e_xhand               6 arm + 12 hand joints
#   franka_robotiq           7 arm joints + the gripper's opening
#   xarm7_dex3-1             7 arm + 7 hand joints
#   h1_2_inspire             7 arm joints + the hand's 6 actuated joints
#   tidybot_leaphand         7 Gen3 joints + 16 LEAP Hand joints (base parked)
#   tidybot_leaphand_mobile  base x, y, yaw + 7 Gen3 + 16 LEAP Hand joints
SIM_TARGETS = {
    "ur7e_xhand": ("spaces_pi05_simpp_ur7e_xhand_absq", 18),
    "franka_robotiq": ("spaces_pi05_simpp_franka_robotiq_absq", 8),
    "xarm7_dex3-1": ("spaces_pi05_simpp_xarm7_dex3_1_absq", 14),
    "h1_2_inspire": ("spaces_pi05_simpp_h1_2_inspire_absq", 13),
    "tidybot_leaphand": ("spaces_pi05_simpp_tidybot_leaphand_absq", 23),
    "tidybot_leaphand_mobile": ("spaces_pi05_simpp_tidybot_leaphand_mobile_absq", 26),
}


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:                      # CHW -> HWC
        image = np.transpose(image, (1, 2, 0))
    return image


@dataclasses.dataclass(frozen=True)
class CeiInputs(_transforms.DataTransformFn):
    """Dataset -> model: one exterior view, the robot's joint state.

    Not padded here: openpi's PadStatesAndActions runs after Normalize, so the padding stays
    at exactly 0 under quantile normalisation. pi05 has three camera slots; the two without a
    view are masked off rather than filled with a copy of the one view.
    """

    def __call__(self, data: dict) -> dict:
        image = _parse_image(data["image"])
        out = {
            "state": np.asarray(data["state"]),
            "image": {
                "base_0_rgb": image,
                "left_wrist_0_rgb": np.zeros_like(image),
                "right_wrist_0_rgb": np.zeros_like(image),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.False_,
                "right_wrist_0_rgb": np.False_,
            },
        }
        if "actions" in data:
            out["actions"] = np.asarray(data["actions"])
        if "prompt" in data:
            out["prompt"] = data["prompt"]
        return out


@dataclasses.dataclass(frozen=True)
class CeiOutputs(_transforms.DataTransformFn):
    """Model -> robot: the action chunk trimmed to the robot's own joint count."""

    action_dim: int

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, : self.action_dim])}


@dataclasses.dataclass(frozen=True)
class CeiDataConfig(_config.DataConfigFactory):
    """A CEI LeRobot export (--schema full, --episode_unit camera); absolute joint targets."""

    robot_dim: int = 18                 # the robot's joint-state size
    image_key: str = "exterior_image_1_left"
    state_key: str = "state"
    action_key: str = "actions"

    def create(self, assets_dirs, model_config) -> _config.DataConfig:
        repack = _transforms.Group(inputs=[
            _transforms.RepackTransform({
                "image": self.image_key,
                "state": self.state_key,
                "actions": self.action_key,
                "prompt": "prompt",
            })
        ])
        data_transforms = _transforms.Group(
            inputs=[CeiInputs()],
            outputs=[CeiOutputs(action_dim=self.robot_dim)],
        )
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack,
            data_transforms=data_transforms,
            model_transforms=_config.ModelTransformFactory()(model_config),
        )


def _base_params() -> str:
    return os.environ.get("SPACES_PI05_BASE_PARAMS", "gs://openpi-assets/checkpoints/pi05_base/params")


def sim_config(name: str, repo_id: str, robot_dim: int) -> _config.TrainConfig:
    return _config.TrainConfig(
        name=name,
        model=pi0_config.Pi0Config(pi05=True, action_dim=32, action_horizon=16),
        data=CeiDataConfig(
            repo_id=repo_id,
            robot_dim=robot_dim,
            base_config=_config.DataConfig(prompt_from_task=True, use_quantile_norm=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_base_params()),
        pytorch_weight_path=os.environ.get("SPACES_PI05_PYTORCH_WEIGHTS") or None,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500, peak_lr=2e-5, decay_steps=20_000, decay_lr=1e-6),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=None,
        num_train_steps=20_000,
        batch_size=32,
        num_workers=2,
        save_interval=1000,
        keep_period=5000,
        log_interval=10,
        seed=42,
        wandb_enabled=False,
    )


def get_configs() -> Sequence[_config.TrainConfig]:
    return [sim_config(name, repo_id, dim) for repo_id, (name, dim) in SIM_TARGETS.items()]
