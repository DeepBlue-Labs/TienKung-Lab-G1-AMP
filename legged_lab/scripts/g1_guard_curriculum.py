"""Performance-gated G1 skill curriculum; no simulation or Torch dependency."""

from collections import deque
import copy
import math

REVISION = "performance_gates_1"
LOAD_TRANSFER_REVISION = "load_transfer_gates_1"
STAGE_NAMES = ("supported_lift", "alternating_steps", "forward_walk")
STAGE_WEIGHTS = (
    dict(window_velocity_tracking=1.0, effective_single_support=1.0,
         effective_step=0.15, effective_step_progress=0.0,
         stationary_with_walk_command=0.05),
    dict(window_velocity_tracking=2.5, effective_single_support=0.6,
         effective_step=0.20, effective_step_progress=0.15,
         stationary_with_walk_command=0.10),
    dict(window_velocity_tracking=4.0, effective_single_support=0.2,
         effective_step=0.10, effective_step_progress=0.30,
         stationary_with_walk_command=0.15),
)
COST_SCALES = (0.35, 0.60, 1.0)
TERMINATION_WEIGHTS = (-150.0, -200.0, -250.0)
LOAD_TRANSFER_WEIGHTS = (
    dict(window_velocity_tracking=0.8, phase_unloading=3.0, effective_single_support=1.5,
         effective_step=0.18, effective_step_progress=0.0, stationary_with_walk_command=0.05),
    dict(window_velocity_tracking=2.5, phase_unloading=1.5, effective_single_support=0.9,
         effective_step=0.25, effective_step_progress=0.20, stationary_with_walk_command=0.10),
    dict(window_velocity_tracking=4.0, phase_unloading=0.6, effective_single_support=0.4,
         effective_step=0.10, effective_step_progress=0.35, stationary_with_walk_command=0.15),
)
LOAD_TRANSFER_TERMINATION_WEIGHTS = (-65.0, -125.0, -200.0)
METRIC_KEYS = ("phase_support", "alternating_rate", "velocity", "upright", "fall_rate")


def make_curriculum_config(command_speed=0.5, amp_mode="after-walking", amp_max_mix=0.05, *, revision=REVISION):
    if amp_mode not in ("off", "after-walking"):
        raise ValueError("Unknown AMP curriculum mode")
    if not math.isfinite(command_speed) or command_speed <= 0:
        raise ValueError("The walking target must be positive and finite")
    if not math.isfinite(amp_max_mix) or not 0 <= amp_max_mix <= 0.1:
        raise ValueError("AMP mixture must be between 0 and 0.1")
    if revision not in (REVISION, LOAD_TRANSFER_REVISION):
        raise ValueError(f"Unknown curriculum revision: {revision}")
    return dict(revision=revision, command_speed=float(command_speed),
                amp_mode=amp_mode, amp_max_mix=float(amp_max_mix),
                window=50, minimum_stage_updates=[100, 150], amp_ramp_updates=200)


class G1Curriculum:
    """Advance only after sustained measured skills, never by time alone.

    Metrics are stochastic rollout averages, not a deterministic walking
    certification. Falls and touchdowns are events per environment per second.
    Command speed remains constant throughout; reward emphasis alone changes.
    """

    def __init__(self, config):
        self.config = copy.deepcopy(config)
        expected = make_curriculum_config(config["command_speed"], config["amp_mode"], config["amp_max_mix"],
                                          revision=config["revision"])
        if self.config != expected:
            raise ValueError("Unsupported curriculum configuration")
        self.stage = 0
        self.stage_updates = 0
        self.total_updates = 0
        self.amp_eligible_updates = 0
        self.amp_mix = 0.0
        self.history = deque(maxlen=self.config["window"])

    @property
    def weights(self):
        return dict((LOAD_TRANSFER_WEIGHTS if self.load_transfer else STAGE_WEIGHTS)[self.stage])

    @property
    def load_transfer(self):
        return self.config["revision"] == LOAD_TRANSFER_REVISION

    @property
    def termination_weight(self):
        weights = LOAD_TRANSFER_TERMINATION_WEIGHTS if self.load_transfer else TERMINATION_WEIGHTS
        return weights[self.stage]

    def means(self):
        if not self.history:
            return {}
        return {key: sum(row[key] for row in self.history) / len(self.history) for key in METRIC_KEYS}

    def observe(self, metrics):
        row = {key: float(metrics[key]) for key in METRIC_KEYS}
        if not all(math.isfinite(value) for value in row.values()):
            raise FloatingPointError("Non-finite curriculum metrics")
        if not 0 <= row["phase_support"] <= 1.00001 or not 0 <= row["upright"] <= 1.00001:
            raise ValueError("Invalid curriculum support/upright fraction")
        if row["fall_rate"] < 0 or row["alternating_rate"] < 0:
            raise ValueError("Negative event rate")
        self.history.append(row)
        self.stage_updates += 1
        self.total_updates += 1
        means = self.means()
        enough = len(self.history) == self.history.maxlen
        stable = enough and means["upright"] >= 0.90 and means["fall_rate"] <= 0.03
        promote = False
        if self.stage == 0:
            lift_min, rate_min = (0.035, 0.25) if self.load_transfer else (0.08, 0.20)
            promote = (self.stage_updates >= self.config["minimum_stage_updates"][0] and stable
                       and means["phase_support"] >= lift_min and means["alternating_rate"] >= rate_min)
        elif self.stage == 1:
            lift_min, rate_min, progress = (0.06, 0.55, 0.30) if self.load_transfer else (0.12, 0.60, 0.20)
            promote = (self.stage_updates >= self.config["minimum_stage_updates"][1] and stable
                       and means["fall_rate"] <= 0.02 and means["phase_support"] >= lift_min
                       and means["alternating_rate"] >= rate_min
                       and means["velocity"] >= progress * self.config["command_speed"])
        if promote:
            self.stage += 1
            self.stage_updates = 0
            self.history.clear()
            self.amp_eligible_updates = 0
            self.amp_mix = 0.0
        else:
            walking = (self.stage == 2 and enough and means["upright"] >= 0.95
                       and means["fall_rate"] <= 0.01 and means["alternating_rate"] >= 0.80
                       and means["velocity"] >= 0.70 * self.config["command_speed"])
            if self.config["amp_mode"] == "after-walking" and walking:
                self.amp_eligible_updates += 1
                self.amp_mix = self.config["amp_max_mix"] * min(
                    1.0, self.amp_eligible_updates / self.config["amp_ramp_updates"])
            else:
                # A failing walk must not be constrained by the unvalidated IK prior.
                self.amp_eligible_updates = 0
                self.amp_mix = 0.0
        return promote

    def state_dict(self):
        return dict(config=copy.deepcopy(self.config), stage=self.stage,
                    stage_updates=self.stage_updates, total_updates=self.total_updates,
                    amp_eligible_updates=self.amp_eligible_updates, amp_mix=self.amp_mix,
                    history=[dict(row) for row in self.history])

    def load_state_dict(self, saved):
        if saved.get("config") != self.config:
            raise ValueError("Saved curriculum configuration differs")
        for key in ("stage", "stage_updates", "total_updates", "amp_eligible_updates"):
            value = saved.get(key)
            if type(value) is not int or value < 0:
                raise ValueError(f"Invalid saved curriculum {key}")
        if saved["stage"] not in (0, 1, 2):
            raise ValueError("Invalid saved curriculum stage")
        if saved["stage_updates"] > saved["total_updates"]:
            raise ValueError("Stage updates exceed total updates")
        if (saved["stage"] != 2 or self.config["amp_mode"] == "off") and saved["amp_eligible_updates"]:
            raise ValueError("AMP counter is active before permitted walking")
        rows = saved.get("history")
        if not isinstance(rows, list) or len(rows) > self.config["window"]:
            raise ValueError("Invalid saved curriculum history")
        if len(rows) > saved["stage_updates"]:
            raise ValueError("Curriculum history exceeds stage updates")
        for row in rows:
            if set(row) != set(METRIC_KEYS) or not all(math.isfinite(float(row[key])) for key in METRIC_KEYS):
                raise ValueError("Invalid saved curriculum metrics")
            if not 0 <= row["phase_support"] <= 1.00001 or not 0 <= row["upright"] <= 1.00001:
                raise ValueError("Invalid saved curriculum fractions")
            if row["fall_rate"] < 0 or row["alternating_rate"] < 0:
                raise ValueError("Invalid saved curriculum event rates")
        count = saved["amp_eligible_updates"]
        expected = (self.config["amp_max_mix"] * min(1.0, count / self.config["amp_ramp_updates"])
                    if self.config["amp_mode"] == "after-walking" and saved["stage"] == 2 else 0.0)
        if not math.isfinite(saved.get("amp_mix", float("nan"))) or abs(saved["amp_mix"] - expected) > 1e-10:
            raise ValueError("Inconsistent saved AMP curriculum mixture")
        for key in ("stage", "stage_updates", "total_updates", "amp_eligible_updates", "amp_mix"):
            setattr(self, key, saved[key])
        self.history = deque((dict(row) for row in rows), maxlen=self.config["window"])
