"""Build the G1 contact-scheduled IK template.

The new template retains source swing shape with flat-sole G1 IK and a
periodic stance schedule. It is not dynamically validated G1 expert motion.
"""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from g1_guard_common import DEFAULT_Q, LEG_NAMES

ROOT = Path(__file__).resolve().parents[2]


def contact_reference(source, model, data, qids, limits, names, args):
    """Build a periodic, flat-sole IK template; retain measured swing shape.

    The source supplies swing-height shape, not G1 joint angles. Stance feet
    move backwards at the commanded speed in the pelvis frame. This enforces
    kinematic contact consistency for a pelvis translating at that speed.
    It does not establish dynamic feasibility or replace captured G1 motion.
    """
    from scipy.optimize import least_squares
    from scipy.signal import find_peaks, savgol_filter

    frames = np.asarray(source["Frames"], dtype=np.float64)
    source_dt = float(source["FrameDuration"])
    gap = frames[:, 48] - frames[:, 51]
    smooth = savgol_filter(gap, 9, 3)
    peaks, _ = find_peaks(smooth, prominence=0.08, distance=max(1, int(0.5 / source_dt)))
    shapes = []
    u = np.linspace(0.0, 1.0, 101)
    for peak in peaks:
        lo, hi = peak, peak
        while lo > 0 and smooth[lo] > 0.012:
            lo -= 1
        while hi < len(smooth) - 1 and smooth[hi] > 0.012:
            hi += 1
        if lo > 0 and hi < len(smooth) - 1 and 4 <= hi - lo <= 40:
            height = np.maximum(smooth[lo:hi + 1], 0.0)
            height -= np.linspace(height[0], height[-1], len(height))
            if height.max() > 0.04:
                shapes.append(np.interp(u, np.linspace(0, 1, len(height)), height / height.max()))
    if len(shapes) < 3:
        raise ValueError("Source contains too few identifiable complete swing phases")
    source_shape = np.maximum(np.mean(shapes, axis=0), 0.0)
    # Fit only a bounded timing skew to the measured average. Directly
    # interpolating mocap height retains small ripples that amplify at IK.
    envelope = np.sin(np.pi * u) ** 2
    basis = envelope * (2 * u - 1)
    skew = float(np.clip(np.dot(source_shape - envelope, basis) / np.dot(basis, basis), -0.35, 0.35))
    shape = envelope * (1 + skew * (2 * u - 1))
    shape /= shape.max()
    shape[0] = shape[-1] = 0.0

    feet_ids = [model.body(name).id for name in ("left_ankle_roll_link", "right_ankle_roll_link")]
    mujoco.mj_forward(model, data)
    nominal = data.xpos[feet_ids].copy()
    # Keep bend in the stance knee across the whole stride. Extending the
    # default high stand pose to the stride endpoints approaches a singularity.
    nominal[:, 2] = 0.035 - args.base_height
    n = 100
    dt = args.cycle / n
    phases = np.arange(n) / n
    foot_targets = np.repeat(nominal[None], n, axis=0)
    swing = np.zeros((n, 2), dtype=bool)
    stride = args.speed * args.cycle * (1.0 - args.air_ratio)
    for side in range(2):
        phase = (phases + 0.5 * side) % 1.0
        swing[:, side] = phase < args.air_ratio
        for i, p in enumerate(phase):
            if p < args.air_ratio:
                t = p / args.air_ratio
                # Cubic Hermite swing has the same -speed endpoint velocity
                # as stance, avoiding a target velocity jump at touchdown.
                h00, h10 = 2*t**3 - 3*t*t + 1, t**3 - 2*t*t + t
                h01, h11 = -2*t**3 + 3*t*t, t**3 - t*t
                tangent = -args.speed * args.cycle * args.air_ratio
                x = h00 * (-stride / 2) + h10 * tangent + h01 * (stride / 2) + h11 * tangent
                foot_targets[i, side, 2] += args.clearance * np.interp(t, u, shape)
            else:
                x = stride / 2 - args.speed * args.cycle * (p - args.air_ratio)
            foot_targets[i, side, 0] += x
    # Shift the pelvis toward the support leg; foot separation stays constant.
    pelvis_y = -0.025 * np.sin(2 * np.pi * phases)
    foot_targets[:, :, 1] -= pelvis_y[:, None]
    seed = data.qpos[qids].copy()
    previous = seed.copy()
    q, feet, rotations, errors = [], [], [], []
    lo, hi = limits[:, 0] + 0.02, limits[:, 1] - 0.02
    for target in foot_targets:
        def residual(angles):
            data.qpos[qids] = angles
            mujoco.mj_forward(model, data)
            pos = (data.xpos[feet_ids] - target).ravel() / 0.005
            # Full sole orientation, including yaw; flat soles are required
            # throughout stance, without importing TienKung ankle offsets.
            rot = (data.xmat[feet_ids].reshape(2, 3, 3) - np.eye(3)).ravel() / 0.06
            return np.r_[pos, rot, 0.10 * (angles - previous), 0.03 * (angles - seed)]
        fit = least_squares(residual, np.clip(previous, lo + 1e-6, hi - 1e-6),
                            bounds=(lo, hi), max_nfev=80, ftol=1e-8, xtol=1e-8, gtol=1e-8)
        data.qpos[qids] = fit.x
        mujoco.mj_forward(model, data)
        q.append(fit.x.copy())
        feet.append(data.xpos[feet_ids].copy())
        rotations.append(data.xmat[feet_ids].reshape(2, 3, 3).copy())
        errors.append(np.linalg.norm(data.xpos[feet_ids] - target, axis=1))
        previous = fit.x.copy()
    q, feet, rotations, errors = map(np.asarray, (q, feet, rotations, errors))
    dq = (np.roll(q, -1, axis=0) - np.roll(q, 1, axis=0)) / (2 * dt)
    foot_vel = (np.roll(feet, -1, axis=0) - np.roll(feet, 1, axis=0)) / (2 * dt)
    stance = ~swing
    max_error = float(errors.max())
    sole_tilt = np.arccos(np.clip(rotations[:, :, 2, 2], -1, 1))
    root_vel = np.zeros((n, 3))
    root_vel[:, 0] = args.speed
    root_vel[:, 1] = (np.roll(pelvis_y, -1) - np.roll(pelvis_y, 1)) / (2 * dt)
    stance_slip = np.linalg.norm(foot_vel + root_vel[:, None, :], axis=2)[stance]
    if max_error > 0.005 or sole_tilt[stance].max() > np.deg2rad(3) or abs(dq).max() > 12:
        raise ValueError(f"IK quality check failed: position error {max_error:.4f}m, max speed {abs(dq).max():.2f}rad/s")
    result = np.zeros((n + 1, 52))
    result[:n, 8:20], result[:n, 28:40] = q, dq
    result[:n, 46:52] = feet.reshape(n, 6)
    result[-1] = result[0]
    report = {
        "method": "source swing-shape + periodic contact schedule + bounded G1 flat-sole IK",
        "source_complete_swings": len(shapes), "frames": len(result), "dt": dt,
        "cycle_s": args.cycle, "air_ratio": args.air_ratio, "command_speed_m_s": args.speed,
        "clearance_m": args.clearance, "g1_leg_joint_order": names,
        "base_height_m": args.base_height, "source_swing_timing_skew": skew,
        "max_foot_target_error_m": max_error,
        "max_stance_sole_tilt_deg": float(np.rad2deg(sole_tilt[stance].max())),
        "stance_world_foot_speed_rms_m_s": float(np.sqrt(np.mean(stance_slip**2))),
        "joint_speed_abs_p99_rad_s": float(np.quantile(abs(dq), .99)),
        "joint_speed_abs_max_rad_s": float(abs(dq).max()),
        "periodic_endpoint_error": float(abs(result[0] - result[-1]).max()),
        "limitation": "Kinematic template only; no centroidal dynamics optimization, torque feasibility proof or G1 mocap.",
    }
    return result, dt, report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT / "legged_lab/envs/tienkung/datasets/motion_amp_expert/walk.txt")
    p.add_argument("--output-dir", type=Path, default=ROOT / "legged_lab/assets/g1_29dof")
    p.add_argument("--method", choices=["contact_ik"], default="contact_ik")
    p.add_argument("--speed", type=float, default=0.5)
    p.add_argument("--cycle", type=float, default=0.85)
    p.add_argument("--air-ratio", type=float, default=0.38)
    p.add_argument("--clearance", type=float, default=0.055)
    p.add_argument("--base-height", type=float, default=0.75)
    args = p.parse_args()
    if not (0 < args.speed <= 0.7 and 0.6 <= args.cycle <= 1.2 and 0.2 <= args.air_ratio <= 0.45 and 0.02 <= args.clearance <= 0.10 and 0.68 <= args.base_height <= 0.78):
        p.error("Invalid reference speed/cycle/air-ratio/clearance")
    source = json.loads(args.source.read_text())
    frames = np.asarray(source["Frames"], dtype=np.float64)
    dt = float(source["FrameDuration"])
    if frames.ndim != 2 or frames.shape[1] != 52 or not np.isfinite(frames).all() or dt <= 0:
        raise ValueError("Expected finite 52-value AMP source frames")
    model = mujoco.MjModel.from_xml_path(str(args.output_dir / "g1_29dof.xml"))
    data = mujoco.MjData(model)
    for name, q in DEFAULT_Q.items():
        data.qpos[model.jnt_qposadr[model.joint(name).id]] = q
    data.qpos[:3] = 0.0
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    names = LEG_NAMES["right"] + LEG_NAMES["left"]
    jids = np.array([model.joint(name).id for name in names])
    qids = model.jnt_qposadr[jids]
    limits = model.jnt_range[jids]
    if args.method == "contact_ik":
        result, dt, report = contact_reference(source, model, data, qids, limits, names, args)
        out = {k: v for k, v in source.items() if k != "Frames"}
        out.update(FrameDuration=dt, Frames=result.tolist())
        target = args.output_dir / "walk_g1_contact.txt"
        target.write_text(json.dumps(out, allow_nan=False))
        report.update(source=str(args.source), source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                      reference_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
        (args.output_dir / "contact_reference_report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        print(f"[INFO] G1 contact IK reference: {target}")
        return


if __name__ == "__main__":
    main()
