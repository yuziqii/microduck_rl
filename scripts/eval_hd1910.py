"""Headless quantitative benchmark for Feetech HD-1910 ONNX policies.

Evaluates the two primary sim2real criteria on the HD-1910 BAM M6 backlash model:
  - ``walk``:  straight-line drift (|yaw| < 5 deg, |y| < 3 cm over 5 s) & yaw symmetry
  - ``getup``: recovery success rate and rise time from face-down/face-up/side/sit starts
  - ``all``:   both suites (for VelStand)

Examples:
    uv run --frozen scripts/eval_hd1910.py policies/hd1910/walk.onnx --mode walk
    uv run --frozen scripts/eval_hd1910.py policies/hd1910/stand.onnx --mode getup
    uv run --frozen scripts/eval_hd1910.py velstand_hd1910.onnx --mode all
"""

from __future__ import annotations

import argparse
import contextlib
import io
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

# Reuse the exact HD-1910 BAM M6 + backlash physics loader from infer_policy.py.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import infer_policy as ip  # noqa: E402

DEFAULT_SCENE = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "mjlab_microduck"
    / "robot"
    / "microduck"
    / "scene_allcollisions_backlash.xml"
)

# Pass thresholds.
STRAIGHT_MAX_YAW_DEG = 5.0
STRAIGHT_MAX_Y_CM = 3.0
STRAIGHT_MIN_DIST_FRAC = 0.50
TURN_MIN_RATE_FRAC = 0.40
GETUP_UP_TILT_DEG = 25.0
GETUP_UP_Z = 0.09
GETUP_HOLD_S = 0.30
GETUP_PASS_RATE = 0.90


def _quat_to_euler_zyx(q: np.ndarray) -> tuple[float, float, float]:
    """Return (roll, pitch, yaw) in radians from MuJoCo wxyz quaternion."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def _euler_to_quat(roll: float, pitch: float, yaw: float = 0.0) -> np.ndarray:
    """Convert ZYX Euler angles (rad) to MuJoCo wxyz quaternion."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )


def _tilt_deg(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    cos_t = max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))
    return math.degrees(math.acos(cos_t))


def _angle_diff_deg(a: float, b: float) -> float:
    d = (a - b + math.pi) % (2.0 * math.pi) - math.pi
    return math.degrees(d)


def _reset_sim(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    policy: ip.PolicyInference,
    bam_ctrl,
    *,
    z: float | None = None,
    quat: np.ndarray | None = None,
    joint_overrides: dict[str, float] | None = None,
    joint_noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> None:
    """Reset MuJoCo to HOME standing pose (matching infer_policy.py), plus BAM & delay."""
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, 0.125 if z is None else z]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0] if quat is None else quat
    for i, qpos_idx in enumerate(policy.joint_qpos_indices):
        data.qpos[qpos_idx] = policy.default_pose[i]
    mouth_j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "mouth")
    if mouth_j >= 0:
        data.qpos[model.jnt_qposadr[mouth_j]] = policy.mouth_cmd

    # Apply joint overrides / noise on servo joints only (keep backlash at 0).
    if joint_overrides:
        for jname, val in joint_overrides.items():
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid >= 0:
                data.qpos[model.jnt_qposadr[jid]] = val
    if joint_noise_std > 0.0 and rng is not None:
        for jid in range(model.njnt):
            if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                continue
            jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            if not jname or "backlash" in jname or "passive_" in jname:
                continue
            adr = model.jnt_qposadr[jid]
            lo, hi = model.jnt_range[jid]
            noisy = data.qpos[adr] + float(rng.normal(0.0, joint_noise_std))
            data.qpos[adr] = float(np.clip(noisy, lo, hi))

    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    if bam_ctrl is not None:
        bam_ctrl.reset(data.qpos)
    if policy.bam_delay is not None:
        policy.bam_delay.reset(data.qpos[bam_ctrl.qpos_indexes])

    policy.last_action = np.zeros_like(policy.last_action)
    policy.vel_cmd[:] = [0.0, 0.0, 0.0]
    policy._update_command()


def _step_control_tick(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    policy: ip.PolicyInference,
    decimation: int = 4,
) -> None:
    """Run one 50 Hz policy step (4 x 200 Hz MuJoCo substeps)."""
    action = policy.infer()
    policy.apply_action(action)
    for _ in range(decimation):
        if policy.bam_ctrl is not None:
            if policy.bam_delay is not None:
                policy.bam_delay.apply(policy.bam_ctrl)
            policy.bam_ctrl.update()
        mujoco.mj_step(model, data)


def _build_env(
    onnx_path: str, scene: str, vin: float, delay_lag: int, kp_fw: float
):
    with contextlib.redirect_stdout(io.StringIO()):
        bam_model = ip.load_bam_model(
            kp_fw, vin, None, motor="hd1910", bam_json=None
        )
        model, data, bam_ctrl, _ = ip.load_mujoco_with_bam(
            scene,
            bam_model,
            0.005,
            vin_drop_gain=0.1,
            vin_min=ip.HD1910_VIN_MIN,
            per_joint_motors=(),
            motor_label="hd1910",
        )
        policy = ip.PolicyInference(
            model,
            data,
            bam_ctrl=bam_ctrl,
            walking_onnx_path=onnx_path,
            action_scale=1.0,
            use_projected_gravity=True,
            new_cmd_obs=True,
        )
        if delay_lag > 0:
            policy.bam_delay = ip.BamCommandDelay(delay_lag, delay_lag)
            policy.bam_delay.reset(policy.full_targets(policy.default_pose))
    return model, data, bam_ctrl, policy


def eval_walk(model, data, bam_ctrl, policy, duration_s: float = 5.0) -> bool:
    print("\n=== Walk & Drift Benchmark (HD-1910 BAM M6 + Backlash) ===")
    print(f"{'Command':<18} {'dx(m)':>7} {'dy(cm)':>8} {'yaw(deg)':>9} {'fell':>6} {'status':>8}")
    print("-" * 62)

    straight_cases = [
        ("stand (0,0,0)", (0.0, 0.0, 0.0), False),
        ("fwd +0.15", (0.15, 0.0, 0.0), True),
        ("fwd +0.25", (0.25, 0.0, 0.0), True),
        ("back -0.15", (-0.15, 0.0, 0.0), True),
    ]
    all_ok = True
    for label, (vx, vy, wz), check_straight in straight_cases:
        _reset_sim(model, data, policy, bam_ctrl)
        # 0.5 s settle
        for _ in range(25):
            _step_control_tick(model, data, policy)
        x0, y0 = float(data.qpos[0]), float(data.qpos[1])
        _, _, yaw0 = _quat_to_euler_zyx(data.qpos[3:7])

        policy.vel_cmd[:] = [vx, vy, wz]
        policy._update_command()
        fell = False
        for _ in range(int(duration_s * 50)):
            _step_control_tick(model, data, policy)
            if _tilt_deg(data.qpos[3:7]) > 60.0 or data.qpos[2] < 0.06:
                fell = True
                break

        wx = float(data.qpos[0]) - x0
        wy = float(data.qpos[1]) - y0
        c0, s0 = math.cos(yaw0), math.sin(yaw0)
        dx = c0 * wx + s0 * wy
        dy_cm = (-s0 * wx + c0 * wy) * 100.0
        _, _, yaw1 = _quat_to_euler_zyx(data.qpos[3:7])
        dyaw = _angle_diff_deg(yaw1, yaw0)

        passed = not fell
        if check_straight:
            expected_dx = vx * duration_s
            moved_enough = (
                dx * (1.0 if expected_dx >= 0 else -1.0)
                >= abs(expected_dx) * STRAIGHT_MIN_DIST_FRAC
            )
            passed = (
                passed
                and moved_enough
                and abs(dyaw) < STRAIGHT_MAX_YAW_DEG
                and abs(dy_cm) < STRAIGHT_MAX_Y_CM
            )
        if not passed:
            all_ok = False
        status = "PASS" if passed else "FAIL"
        print(f"{label:<18} {dx:>+7.3f} {dy_cm:>+8.2f} {dyaw:>+9.2f} {str(fell):>6} {status:>8}")

    # In-place yaw symmetry test.
    print("\n--- In-Place Turn Symmetry (3.0 s each) ---")
    rates = {}
    for label, wz in (("turn_left +0.5", 0.5), ("turn_right -0.5", -0.5)):
        _reset_sim(model, data, policy, bam_ctrl)
        for _ in range(25):
            _step_control_tick(model, data, policy)
        policy.vel_cmd[:] = [0.0, 0.0, wz]
        policy._update_command()
        wz_hist = []
        fell = False
        for _ in range(150):
            _step_control_tick(model, data, policy)
            wz_hist.append(float(data.qvel[5]))
            if _tilt_deg(data.qpos[3:7]) > 60.0 or data.qpos[2] < 0.06:
                fell = True
                break
        avg_wz = float(np.mean(wz_hist[25:])) if len(wz_hist) > 25 else 0.0
        rates[label] = (avg_wz, fell)
        print(f"  {label:<16}: avg_wz = {avg_wz:+.3f} rad/s (fell={fell})")

    wl, fl = rates["turn_left +0.5"]
    wr, fr = rates["turn_right -0.5"]
    min_turn = 0.5 * TURN_MIN_RATE_FRAC
    if fl or fr or wl < min_turn or wr > -min_turn:
        all_ok = False
        if not fl and not fr and (wl < min_turn or wr > -min_turn):
            print(f"  [FAIL] turn rate below {min_turn:.2f} rad/s threshold (deadzone)")
    else:
        asym = abs(abs(wl) - abs(wr)) / max(abs(wl), abs(wr)) * 100.0
        print(f"  L/R turn asymmetry: {asym:.1f}%")
    return all_ok


def eval_getup(
    model, data, bam_ctrl, policy, trials: int = 3, timeout_s: float = 5.0
) -> bool:
    print(f"\n=== Get-Up Benchmark (trials/pose={trials}, timeout={timeout_s:.1f}s) ===")
    print(f"{'Start pose':<14} {'Success':>10} {'Rate':>8} {'Mean time(s)':>13}")
    print("-" * 50)

    sit_joints = {
        "left_hip_roll": 0.0,
        "left_hip_pitch": -0.4079,
        "left_knee": 1.35,
        "left_ankle": 0.0,
        "right_hip_roll": 0.0,
        "right_hip_pitch": 0.4079,
        "right_knee": -1.35,
        "right_ankle": 0.0,
    }
    poses = [
        ("face_down", 0.065, _euler_to_quat(0.0, math.pi / 2), None),
        ("face_up", 0.065, _euler_to_quat(0.0, -math.pi / 2), None),
        ("side_left", 0.065, _euler_to_quat(-math.pi / 2, 0.0), None),
        ("side_right", 0.065, _euler_to_quat(math.pi / 2, 0.0), None),
        ("deep_sit", 0.065, _euler_to_quat(0.0, 0.0), sit_joints),
    ]

    rng = np.random.default_rng(42)
    total_ok = 0
    total_n = 0
    hold_ticks = int(GETUP_HOLD_S * 50)
    max_ticks = int(timeout_s * 50)

    for name, z0, q0, j_ov in poses:
        ok = 0
        times = []
        for t in range(trials):
            noise = 0.0 if t == 0 else 0.35
            _reset_sim(
                model,
                data,
                policy,
                bam_ctrl,
                z=z0,
                quat=q0,
                joint_overrides=j_ov,
                joint_noise_std=noise,
                rng=rng,
            )
            # Let robot settle on the floor briefly before activating policy.
            for _ in range(40):
                mujoco.mj_step(model, data)
            if bam_ctrl is not None:
                bam_ctrl.reset(data.qpos)
            if policy.bam_delay is not None:
                policy.bam_delay.reset(data.qpos[bam_ctrl.qpos_indexes])

            up_streak = 0
            rise_time = None
            for tick in range(max_ticks):
                _step_control_tick(model, data, policy)
                is_up = (
                    _tilt_deg(data.qpos[3:7]) < GETUP_UP_TILT_DEG
                    and float(data.qpos[2]) > GETUP_UP_Z
                )
                up_streak = up_streak + 1 if is_up else 0
                if up_streak >= hold_ticks:
                    rise_time = (tick + 1) / 50.0
                    break
            if rise_time is not None:
                ok += 1
                times.append(rise_time)
            total_n += 1
        total_ok += ok
        rate = ok / trials
        mean_t = f"{np.mean(times):.2f}" if times else "-"
        print(f"{name:<14} {f'{ok}/{trials}':>10} {rate * 100:>7.1f}% {mean_t:>13}")

    overall = total_ok / max(1, total_n)
    status = "PASS" if overall >= GETUP_PASS_RATE else "FAIL"
    print("-" * 50)
    print(f"Overall get-up: {total_ok}/{total_n} ({overall * 100:.1f}%)  [{status}]")
    return overall >= GETUP_PASS_RATE


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantitative HD-1910 ONNX evaluator.")
    parser.add_argument("onnx", help="Path to ONNX policy file (61D or 65D).")
    parser.add_argument(
        "--mode", choices=("walk", "getup", "all"), default="all", help="Suite to run."
    )
    parser.add_argument(
        "--scene", default=str(DEFAULT_SCENE), help="MuJoCo scene XML path."
    )
    parser.add_argument("--vin", type=float, default=7.6, help="Supply voltage (V).")
    parser.add_argument(
        "--kp-fw",
        type=float,
        default=ip.HD1910_KP_FW,
        help="HD-1910 firmware P gain (5=walk/velstand, 4=firmware standing_gain_ratio 0.8).",
    )
    parser.add_argument(
        "--delay", type=int, default=4, help="Command delay in 200 Hz substeps."
    )
    parser.add_argument(
        "--trials", type=int, default=3, help="Trials per start pose in getup mode."
    )
    parser.add_argument(
        "--duration", type=float, default=5.0, help="Seconds per straight-walk test."
    )
    args = parser.parse_args()

    model, data, bam_ctrl, policy = _build_env(
        args.onnx, args.scene, args.vin, args.delay, args.kp_fw
    )
    ok = True
    if args.mode in ("walk", "all"):
        ok = eval_walk(model, data, bam_ctrl, policy, duration_s=args.duration) and ok
    if args.mode in ("getup", "all"):
        ok = eval_getup(model, data, bam_ctrl, policy, trials=args.trials) and ok

    print(f"\nFINAL VERDICT: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
