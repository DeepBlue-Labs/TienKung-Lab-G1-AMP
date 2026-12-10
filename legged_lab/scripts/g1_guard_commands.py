"""Shared v7 command limits and sampling, without dependencies on Isaac Sim."""

import math

import torch

COMMAND_KEYS = ("lin_vel_x", "lin_vel_y", "ang_vel_z")
MAT_PROFILES = ("v8", "v9")
VARIABLE_COMMAND_PROFILES = ("v7", *MAT_PROFILES)
DEFAULT_RANGES = ((-0.20, 0.60), (-0.20, 0.20), (-0.45, 0.45))
MAT_RANGES = ((-0.10, 0.50), (-0.10, 0.10), (-0.25, 0.25))
ANCHOR = (0.50, 0.0, 0.0)
DEADBAND = (0.03, 0.03, 0.06)


def make_v7_settings(ranges=None, height=None, force=None):
    ranges = DEFAULT_RANGES if ranges is None else ranges
    ranges = [[float(lo), float(hi)] for lo, hi in ranges]
    if len(ranges) != 3 or any(not all(map(math.isfinite, bound)) or not bound[0] <= 0 <= bound[1]
                               for bound in ranges):
        raise ValueError("Each v7 command interval must be finite, ordered, and include zero")
    if not ranges[0][0] <= ANCHOR[0] <= ranges[0][1]:
        raise ValueError("The v7 x range must include the v6 bootstrap speed of 0.5 m/s")
    height = 0.008 if height is None else float(height)
    force = 12.0 if force is None else float(force)
    if not 0 <= height <= 0.02 or not 0 <= force <= 25.0:
        raise ValueError("Expected terrain amplitude 0..0.02 m and push force 0..25 N")
    return {"ranges": ranges, "terrain_amplitude_m": height, "push_force_n": force,
            "push_duration_s": 0.12, "push_interval_s": [8.0, 12.0],
            "hold_s": [3.0, 6.0], "mix_ramp_updates": 200,
            "anchor": list(ANCHOR), "deadband": list(DEADBAND)}


def make_mat_settings():
    return make_v7_settings(MAT_RANGES, height=0.0, force=5.0)


def sample_v7_commands(bounds, draws, modes, extra_stop_fraction=0.0):
    """Map uniform draws to stop, single-axis and combined targets."""
    modes = (modes - extra_stop_fraction) / (1.0 - extra_stop_fraction)
    command = bounds[:, 0] + draws * (bounds[:, 1] - bounds[:, 0])
    single = torch.stack(((modes >= 0.12) & (modes < 0.27),
                          (modes >= 0.27) & (modes < 0.39),
                          (modes >= 0.39) & (modes < 0.51)), dim=1)
    command = command * (single | (modes[:, None] >= 0.51))
    return torch.where(command.abs() >= command.new_tensor(DEADBAND), command, 0.0)


def mid_speed_schedule(env_ids, command_count, settings, random_command, use_sample, short_hold):
    """Keep both starting leg phases in each of eight equal-sized groups."""
    group = (env_ids // 2) % 8
    direct = (group >= 1) & (group <= 3)
    downshift = group == 4
    first = command_count == 1  # Isaac increments this before resampling.
    medium = use_sample & (direct | (downshift & ~first))
    other = use_sample & (group >= 5)
    lo, hi = settings["mid_speed_range"]
    straight = torch.zeros_like(random_command)
    straight[:, 0].uniform_(lo, hi)
    anchor = random_command.new_tensor(settings["anchor"])
    command = torch.where(other[:, None], random_command, anchor)
    command = torch.where(medium[:, None], straight, command)
    hold = torch.where(medium, settings["long_episode_s"], short_hold)
    hold = torch.where(downshift & first & use_sample, settings["lead_in_s"], hold)
    return command, hold


def fixed_v7_command(values, settings):
    """Validate a requested test command and apply the same deadband as training."""
    if any(not math.isfinite(v) or not lo <= v <= hi
           for v, (lo, hi) in zip(values, settings["ranges"], strict=True)):
        raise ValueError(f"Command {values} is outside saved v7 ranges {settings['ranges']}")
    return tuple(v if abs(v) >= deadband else 0.0 for v, deadband in zip(values, DEADBAND))
