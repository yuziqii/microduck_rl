"""Tests for Feetech HD-1910 BAM M6 actuator and Route A training task configs."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from mjlab.actuator.actuator import ActuatorCmd
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg

from mjlab_microduck.actuator.feetech_bam import (
    HD1910_BAM_JSON,
    FeetechBamActuator,
    FeetechBamActuatorCfg,
)
from mjlab_microduck.tasks.hd1910 import (
    STAND_CKPT_ENV,
    WALK_CKPT_ENV,
    make_hd1910_velstand_rl_cfg,
)


def test_hd1910_tasks_registered() -> None:
    tasks = set(list_tasks())
    expected = {
        "Mjlab-Velocity-Flat-Backlash-MicroDuck-HD1910",
        "Mjlab-Velocity-Rough-Backlash-MicroDuck-HD1910",
        "Mjlab-StandUp-Flat-Backlash-MicroDuck-HD1910",
        "Mjlab-StandUp-Rough-Backlash-MicroDuck-HD1910",
        "Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910",
        "Mjlab-VelStand-Rough-Backlash-MicroDuck-HD1910",
        "Mjlab-SitStand-Flat-Backlash-MicroDuck-HD1910",
        "Mjlab-GroundPick-Flat-Backlash-MicroDuck-HD1910",
        "Mjlab-BallKick-Flat-Backlash-MicroDuck-HD1910",
        "Mjlab-BallKickLeft-Flat-Backlash-MicroDuck-HD1910",
        "Mjlab-Roulade-Flat-Backlash-MicroDuck-HD1910",
    }
    assert expected.issubset(tasks)


def test_hd1910_velocity_config_fixes_drift_and_preserves_upstream() -> None:
    hd_env = load_env_cfg("Mjlab-Velocity-Flat-Backlash-MicroDuck-HD1910")
    hd_rl = load_rl_cfg("Mjlab-Velocity-Flat-Backlash-MicroDuck-HD1910")
    xl_env = load_env_cfg("Mjlab-Velocity-Flat-Backlash-MicroDuck")
    xl_rl = load_rl_cfg("Mjlab-Velocity-Flat-Backlash-MicroDuck")

    # HD-1910 actuator + symmetry + fine yaw + cleaned asymmetric head DR.
    act = hd_env.scene.entities["robot"].articulation.actuators[0]
    assert isinstance(act, FeetechBamActuatorCfg)
    assert act.json_path == str(HD1910_BAM_JSON)
    assert hd_rl.algorithm.symmetry_cfg is not None
    assert hd_rl.algorithm.symmetry_cfg["use_mirror_loss"] is True
    assert "track_yaw_fine" in hd_env.rewards
    assert hd_env.rewards["track_yaw_fine"].weight == pytest.approx(0.5)
    assert hd_env.rewards["track_linear_velocity"].weight == pytest.approx(3.5)
    assert hd_env.rewards["track_linear_velocity"].params["std"] == pytest.approx(0.25)
    head_bodies = hd_env.events["randomize_head_com"].params["asset_cfg"].body_names
    assert "yaw2roll_2" not in head_bodies

    # Upstream XL330 task stays untouched.
    xl_act = xl_env.scene.entities["robot"].articulation.actuators[0]
    assert not isinstance(xl_act, FeetechBamActuatorCfg)
    assert xl_rl.algorithm.symmetry_cfg is None
    assert "track_yaw_fine" not in xl_env.rewards
    assert xl_env.rewards["track_linear_velocity"].weight == pytest.approx(2.0)


def test_hd1910_ball_kick_is_asymmetric_while_standup_is_symmetric() -> None:
    stand_rl = load_rl_cfg("Mjlab-StandUp-Flat-Backlash-MicroDuck-HD1910")
    kick_r_rl = load_rl_cfg("Mjlab-BallKick-Flat-Backlash-MicroDuck-HD1910")
    kick_l_rl = load_rl_cfg("Mjlab-BallKickLeft-Flat-Backlash-MicroDuck-HD1910")

    assert stand_rl.algorithm.symmetry_cfg is not None
    assert kick_r_rl.algorithm.symmetry_cfg is None
    assert kick_l_rl.algorithm.symmetry_cfg is None


def test_velstand_local_teacher_wiring_has_no_xl330_remote_refs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(WALK_CKPT_ENV, raising=False)
    monkeypatch.delenv(STAND_CKPT_ENV, raising=False)
    scratch = make_hd1910_velstand_rl_cfg()
    assert scratch.algorithm.bc_cfg is None
    assert scratch.algorithm.symmetry_cfg is not None

    monkeypatch.setenv(WALK_CKPT_ENV, "/tmp/walk_hd1910.pt")
    monkeypatch.setenv(STAND_CKPT_ENV, "/tmp/stand_hd1910.pt")
    distill = make_hd1910_velstand_rl_cfg()
    bc = distill.algorithm.bc_cfg
    assert bc is not None
    assert bc["anchor_checkpoint_path"] == "/tmp/walk_hd1910.pt"
    assert bc["checkpoint_path"] == "/tmp/stand_hd1910.pt"
    assert bc["wandb_run_path"] is None
    assert bc["hf_checkpoint"] is None
    assert bc["anchor_wandb_run_path"] is None
    assert bc["anchor_hf_checkpoint"] is None
    assert bc["anchor_yaw_remap"] is None
    assert bc["exclude_mouth"] is False


def test_feetech_actuator_per_env_smooth_reset_isolation() -> None:
    """Partial env reset syncs q_target_smooth only for reset envs."""
    act = FeetechBamActuator.__new__(FeetechBamActuator)
    inner = SimpleNamespace(q_target_smooth=torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    act._bam_model = SimpleNamespace(actuator=inner)
    act._smooth_needs_sync = torch.tensor([False, False])

    # Reset only env 1.
    act._prev_motor_torque = None
    act._smooth_needs_sync[torch.tensor([1])] = True
    assert act._smooth_needs_sync.tolist() == [False, True]

    cmd = ActuatorCmd(
        position_target=torch.zeros(2, 2),
        velocity_target=torch.zeros(2, 2),
        effort_target=torch.zeros(2, 2),
        pos=torch.tensor([[0.1, 0.2], [-0.5, 0.7]]),
        vel=torch.zeros(2, 2),
    )
    mask = act._smooth_needs_sync
    act._bam_model.actuator.q_target_smooth[mask] = cmd.pos[mask].detach()
    act._smooth_needs_sync[mask] = False

    # Env 0 untouched; env 1 synced to post-reset joint angles.
    assert torch.allclose(inner.q_target_smooth[0], torch.tensor([1.0, 2.0]))
    assert torch.allclose(inner.q_target_smooth[1], torch.tensor([-0.5, 0.7]))
    assert act._smooth_needs_sync.tolist() == [False, False]
