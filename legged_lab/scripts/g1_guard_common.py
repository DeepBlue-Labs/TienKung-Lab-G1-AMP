"""G1 29-DoF layout shared by training, reference generation and MuJoCo."""

LEG_SUFFIXES = ("hip_roll", "hip_pitch", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
LEG_NAMES = {side: [f"{side}_{part}_joint" for part in LEG_SUFFIXES] for side in ("left", "right")}
ARM_NAMES = {
    side: [f"{side}_{part}_joint" for part in (
        "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
        "wrist_roll", "wrist_pitch", "wrist_yaw",
    )] for side in ("left", "right")
}
GUARD_POSE = {
    f"{side}_{part}_joint": value
    for side, sign in (("left", 1.0), ("right", -1.0))
    for part, value in (
        ("shoulder_pitch", -0.60), ("shoulder_roll", 0.20 * sign),
        ("shoulder_yaw", 0.0), ("elbow", -0.80),
        ("wrist_roll", 0.0), ("wrist_pitch", 0.0), ("wrist_yaw", 0.0),
    )
}
DEFAULT_Q = {
    **{name: 0.0 for side in LEG_NAMES.values() for name in side},
    **{f"{side}_{part}_joint": value for side in ("left", "right")
       for part, value in (("hip_pitch", -0.20), ("knee", 0.42), ("ankle_pitch", -0.22))},
    "waist_yaw_joint": 0.0, "waist_roll_joint": 0.0, "waist_pitch_joint": 0.0,
    **GUARD_POSE,
}


def ankle_balance_offsets(gravity, angular_velocity, config):
    """Bounded ankle pitch/roll corrections in radians, shared by both simulators."""
    kp, kd = config["kp"], config["kd"]
    pitch = kp * gravity[..., 0] + kd * angular_velocity[..., 1]
    roll = -kp * gravity[..., 1] + kd * angular_velocity[..., 0]
    return (pitch.clip(-config["pitch_cap"], config["pitch_cap"]),
            roll.clip(-config["roll_cap"], config["roll_cap"]))


def load_checkpoint(path, device="cpu"):
    """Restricted loading of the repository's tensor + NumPy Normalizer checkpoint."""
    import numpy as np
    import torch
    from rsl_rl.utils.utils import Normalizer

    allowed = [Normalizer, np.ndarray, np.dtype, np.core.multiarray._reconstruct,
               np.core.multiarray.scalar, type(np.dtype("float64")), type(np.dtype("float32"))]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location=device, weights_only=True)
