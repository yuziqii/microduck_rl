"""Tests for Feetech HD-1910 BAM M6 CPU rehearsal in scripts/infer_policy.py."""

import importlib.util
from pathlib import Path

import mujoco
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ip():
    spec = importlib.util.spec_from_file_location(
        "infer_policy_hd1910", REPO / "scripts" / "infer_policy.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hd1910_bam_model_loads_feetech_m6(ip):
    m = ip.load_bam_model(ip.HD1910_KP_FW, 7.4, None, motor="hd1910")
    assert type(m.actuator).__name__ == "STS3215Actuator"
    assert np.isclose(m.kt.value, 0.6238, atol=1e-4)
    assert np.isclose(m.R.value, 4.9102, atol=1e-4)
    assert m.actuator.kp == ip.HD1910_KP_FW
    assert m.actuator.vin == 7.4


@pytest.mark.parametrize(
    "scene",
    [
        "src/mjlab_microduck/robot/microduck/scene.xml",
        "src/mjlab_microduck/robot/microduck/scene_backlash.xml",
    ],
)
def test_hd1910_bam_step_loop_runs(ip, scene):
    bam_model = ip.load_bam_model(ip.HD1910_KP_FW, 7.4, None, motor="hd1910")
    model, data, ctrl, names = ip.load_mujoco_with_bam(
        str(REPO / scene),
        bam_model,
        0.005,
        0.1,
        ip.HD1910_VIN_MIN,
        per_joint_motors=(),
        motor_label="hd1910",
    )
    assert len(names) == 15
    fj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
    qa = model.jnt_qposadr[fj]
    data.qpos[qa + 2] = 0.125
    data.qpos[qa + 3 : qa + 7] = [1, 0, 0, 0]
    jq = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    home = np.array([ip.DEFAULT_POSE_BY_NAME[n] for n in names])
    data.qpos[jq] = home
    ctrl.reset(data.qpos)
    ctrl.q_target[:] = home
    mujoco.mj_forward(model, data)

    dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    for _ in range(100):
        ctrl.update()
        mujoco.mj_step(model, data)

    assert not np.isnan(data.qpos).any()
    limit = model.actuator_forcerange[0, 1]
    assert (np.abs(data.ctrl) <= limit + 1e-9).all()
    assert (model.dof_frictionloss[dofs] > 0).all()
    assert np.allclose(model.dof_damping[dofs], ctrl.model.friction_viscous.value)


def test_hd1910_backlash_encoder_adds_play(ip):
    bam_model = ip.load_bam_model(ip.HD1910_KP_FW, 7.4, None, motor="hd1910")
    model, data, ctrl, _ = ip.load_mujoco_with_bam(
        str(REPO / "src/mjlab_microduck/robot/microduck/scene_backlash.xml"),
        bam_model,
        0.005,
        0.1,
        ip.HD1910_VIN_MIN,
        per_joint_motors=(),
        motor_label="hd1910",
    )
    bl_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "passive_left_hip_yaw_backlash")
    assert bl_id >= 0
    data.qpos[ctrl.qpos_indexes[0]] = 0.2
    data.qpos[model.jnt_qposadr[bl_id]] = 0.015
    ctrl.reset(data.qpos)
    assert np.isclose(ctrl.q_target[0], 0.215)
    assert np.isclose(ctrl.model.actuator.q_target_smooth[0], 0.215)
