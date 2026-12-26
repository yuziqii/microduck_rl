"""Feetech HD-1910 task variants and 3-stage VelStand training configs.

Route A (local 2-teacher distillation, no XL330 W&B dependency):
  1. Walk expert:    Mjlab-Velocity-Flat-Backlash-MicroDuck-HD1910
                     (bilateral symmetry + fine yaw tracking → straight gait)
  2. StandUp expert: Mjlab-StandUp-Flat-Backlash-MicroDuck-HD1910
                     (bilateral symmetry + full ground-state recovery curriculum)
  3. VelStand:       Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910
                     (local Walk anchor + StandUp teacher via HD1910_WALK_CKPT /
                     HD1910_STAND_CKPT, or pure from-scratch when unset)
"""

from __future__ import annotations

import dataclasses
import math
import os
from copy import deepcopy

from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import RewardTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg

from mjlab_microduck import layout as _layout
from mjlab_microduck.actuator.feetech_bam import FeetechBamActuatorCfg
from mjlab_microduck.robot.microduck_constants import (
    MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG,
    MICRODUCK_BACKLASH_ROBOT_CFG,
    MICRODUCK_WALK_BACKLASH_ROBOT_CFG,
)
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.backlash import make_backlash_variant
from mjlab_microduck.tasks.distill import default_bc_cfg
from mjlab_microduck.tasks.microduck_standup_env_cfg import (
    MicroduckStandUpRlCfg,
    make_microduck_standup_env_cfg,
)
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    MicroduckRlCfg,
    make_microduck_velocity_env_cfg,
)
from mjlab_microduck.tasks.microduck_velstand_env_cfg import (
    MicroduckVelStandRlCfg,
    SIT_JOINT_OVERRIDES,
    TEACHER_MASK_COLS,
    TEACHER_MASK_TILT_DEG,
    make_microduck_velstand_env_cfg,
)
from mjlab_microduck.tasks.symmetry import SYMMETRY_CFG

# Local checkpoint env vars for Stage 3 (VelStand) dual-teacher distillation.
WALK_CKPT_ENV = "HD1910_WALK_CKPT"
STAND_CKPT_ENV = "HD1910_STAND_CKPT"

# Fine yaw tracking added alongside stock track_angular_velocity to eliminate
# straight-line drift without killing gradients at large angular errors.
# Keep weight modest (0.5) and boost linear-velocity tracking (3.5, std=0.25)
# so standing still never beats walking at low speeds (0.15-0.25 m/s) once
# action_rate_l2 (-1.0) and full head_pose_range (±2.96 rad) curricula ramp up.
HD1910_YAW_FINE_STD = 0.35
HD1910_YAW_FINE_WEIGHT = 0.5
HD1910_LIN_VEL_STD = 0.25
HD1910_LIN_VEL_WEIGHT = 3.5

# Moderate wide-spawn rates for VelStand recovery robustness without starving walk.
HD1910_WIDE_JOINT_RANDOM_PROB = 0.35
HD1910_WIDE_JOINT_RANGE_FRAC = 0.85
HD1910_WIDE_SO3_PROB = 0.15
HD1910_WIDE_SIT_PROB = 0.05


def make_hd1910_robot_cfg(base_robot_cfg: EntityCfg) -> EntityCfg:
    """Clone an EntityCfg with Feetech HD-1910 BAM M6 actuators."""
    act = FeetechBamActuatorCfg()
    art = dataclasses.replace(
        base_robot_cfg.articulation,
        actuators=(act,),
    )
    return dataclasses.replace(base_robot_cfg, articulation=art)


HD1910_WALK_BACKLASH_ROBOT_CFG = make_hd1910_robot_cfg(MICRODUCK_WALK_BACKLASH_ROBOT_CFG)
HD1910_BACKLASH_ROBOT_CFG = make_hd1910_robot_cfg(MICRODUCK_BACKLASH_ROBOT_CFG)
HD1910_ALLCOLLISIONS_BACKLASH_ROBOT_CFG = make_hd1910_robot_cfg(
    MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG
)


def _strip_asymmetric_head_dr(cfg: ManagerBasedRlEnvCfg) -> None:
    """Remove right-leg link ``yaw2roll_2`` mistakenly listed in HEAD_BODY_NAMES."""
    ev = cfg.events.get("randomize_head_com")
    if ev is None:
        return
    ac = ev.params.get("asset_cfg")
    if ac is not None and getattr(ac, "body_names", None):
        cleaned = tuple(b for b in ac.body_names if b != "yaw2roll_2")
        if cleaned != tuple(ac.body_names):
            ac = deepcopy(ac)
            ac.body_names = cleaned
            ev.params["asset_cfg"] = ac


def make_hd1910_variant(
    cfg: ManagerBasedRlEnvCfg,
    robot_cfg: EntityCfg = HD1910_BACKLASH_ROBOT_CFG,
    *,
    backlash: bool = True,
) -> ManagerBasedRlEnvCfg:
    """Convert any microduck env cfg to HD-1910 BAM M6 (optionally with backlash)."""
    if backlash:
        cfg = make_backlash_variant(cfg, robot_cfg)
    else:
        cfg.scene.entities = {**cfg.scene.entities, "robot": robot_cfg}
    _strip_asymmetric_head_dr(cfg)
    return cfg


def _with_symmetry(
    rl_cfg: RslRlOnPolicyRunnerCfg,
    *,
    experiment_name: str,
    run_name: str,
    max_iterations: int | None = None,
    enable_symmetry: bool = True,
) -> RslRlOnPolicyRunnerCfg:
    """Clone an RL runner cfg with HD-1910 naming and optional bilateral symmetry."""
    cfg = deepcopy(rl_cfg)
    cfg.experiment_name = experiment_name
    cfg.run_name = run_name
    if max_iterations is not None:
        cfg.max_iterations = max_iterations
    if enable_symmetry and hasattr(cfg.algorithm, "symmetry_cfg"):
        cfg.algorithm.symmetry_cfg = deepcopy(SYMMETRY_CFG)
    return cfg


def _add_fine_yaw_tracking(cfg: ManagerBasedRlEnvCfg) -> None:
    """Tune lin-vel tracking (no low-speed deadzone) + add modest fine yaw term."""
    tw = cfg.commands.get("twist")
    if tw is not None and hasattr(tw, "turn_in_place_min_frac"):
        tw.turn_in_place_min_frac = 0.2
    lin = cfg.rewards.get("track_linear_velocity")
    if lin is not None:
        lin = deepcopy(lin)
        lin.weight = HD1910_LIN_VEL_WEIGHT
        lin.params["std"] = HD1910_LIN_VEL_STD
        cfg.rewards["track_linear_velocity"] = lin
    ang = cfg.rewards.get("track_angular_velocity")
    cmd_name = ang.params["command_name"] if ang is not None else "twist"
    cfg.rewards["track_yaw_fine"] = RewardTermCfg(
        func=microduck_mdp.track_yaw_rate_fine,
        weight=HD1910_YAW_FINE_WEIGHT,
        params={"std": HD1910_YAW_FINE_STD, "command_name": cmd_name},
    )


# ── Stage 1: HD-1910 Walk expert (straight, symmetric, backlash-robust) ──────


def make_hd1910_velocity_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_velocity_env_cfg(play=play, rough=rough)
    cfg = make_hd1910_variant(cfg, HD1910_WALK_BACKLASH_ROBOT_CFG, backlash=True)
    _add_fine_yaw_tracking(cfg)
    return cfg


MicroduckVelocityHd1910RlCfg = _with_symmetry(
    MicroduckRlCfg,
    experiment_name="velocity_hd1910",
    run_name="velocity_hd1910",
    max_iterations=4_000,
    enable_symmetry=True,
)


# ── Stage 2: HD-1910 StandUp expert (prone/supine/side/sit recovery + pose) ──


def make_hd1910_standup_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_standup_env_cfg(play=play, rough=rough)
    cfg = make_hd1910_variant(cfg, HD1910_BACKLASH_ROBOT_CFG, backlash=True)
    return cfg


MicroduckStandUpHd1910RlCfg = _with_symmetry(
    MicroduckStandUpRlCfg,
    experiment_name="standup_hd1910",
    run_name="standup_hd1910",
    max_iterations=4_000,
    enable_symmetry=True,
)


# ── Stage 3: HD-1910 VelStand (local dual-teacher BC + PPO + symmetry) ───────


def _local_teacher_paths() -> tuple[str | None, str | None]:
    walk = os.environ.get(WALK_CKPT_ENV, "").strip() or None
    stand = os.environ.get(STAND_CKPT_ENV, "").strip() or None
    return walk, stand


def make_hd1910_velstand_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_velstand_env_cfg(play=play, rough=rough)
    cfg = make_hd1910_variant(
        cfg, HD1910_ALLCOLLISIONS_BACKLASH_ROBOT_CFG, backlash=True
    )
    _add_fine_yaw_tracking(cfg)

    # Broaden fallen spawns (random joint poses, arbitrary SO(3) falls, sit)
    # so the policy does not freeze on non-HOME post-fall leg configurations.
    prone = cfg.events.get("random_prone_init")
    if prone is not None:
        prone.params.update(
            {
                "joint_random_prob": HD1910_WIDE_JOINT_RANDOM_PROB,
                "joint_range_frac": HD1910_WIDE_JOINT_RANGE_FRAC,
                "so3_prob": HD1910_WIDE_SO3_PROB,
                "sit_prob": HD1910_WIDE_SIT_PROB,
                "sit_params": {
                    "sitting_joint_overrides": SIT_JOINT_OVERRIDES,
                    "sitting_joint_noise_std": 0.15,
                    "sitting_tilt_max": math.radians(20),
                    "sitting_z_min": 0.06,
                    "sitting_z_max": 0.09,
                },
            }
        )
    return cfg


def make_hd1910_velstand_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    """Build VelStand RL cfg wired to local HD-1910 Walk/StandUp checkpoints.

    Never references upstream XL330 W&B runs or HF bundles. When neither
    ``HD1910_WALK_CKPT`` nor ``HD1910_STAND_CKPT`` is set, disables BC cleanly.
    """
    walk_ckpt, stand_ckpt = _local_teacher_paths()
    cfg = _with_symmetry(
        MicroduckVelStandRlCfg,
        experiment_name="velstand_hd1910",
        run_name="velstand_hd1910",
        max_iterations=3_000,
        enable_symmetry=True,
    )
    if walk_ckpt or stand_ckpt:
        bc = {
            **default_bc_cfg(),
            "wandb_run_path": None,
            "checkpoint_name": None,
            "hf_checkpoint": None,
            "checkpoint_path": stand_ckpt,
            "anchor_wandb_run_path": None,
            "anchor_checkpoint_name": None,
            "anchor_hf_checkpoint": None,
            "anchor_checkpoint_path": walk_ckpt,
            "exclude_mouth": False,
            "max_teacher_head_yaw": None,
            "anchor_yaw_remap": None,
            "body_slice": _layout.OBS["body_pose"],
            "expert_mask_cols": TEACHER_MASK_COLS,
            "expert_mask_tilt_deg": TEACHER_MASK_TILT_DEG,
        }
        cfg.algorithm.bc_cfg = bc
    else:
        cfg.algorithm.bc_cfg = None
    return cfg


MicroduckVelStandHd1910RlCfg = make_hd1910_velstand_rl_cfg()
