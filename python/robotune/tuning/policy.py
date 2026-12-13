# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Operator limits on tuning (config section `tuning:`), applied to every parameter change, experiment and search,
whether it comes from an AI agent, a search or a script. Values can differ per mode: {sim: .., hardware: ..}."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple

from .params import SPEC, Params, get_value, key_label


def _pick(v, hardware: bool):
    if isinstance(v, dict):
        return v["hardware" if hardware else "sim"]
    return v


@dataclass
class TuningPolicy:
    hardware: bool = False
    gain_range: Tuple[float, float] = (0.1, 4.0)    # kp/kd allowed as a factor of the robot profile value
    max_rel_change: Optional[float] = None          # largest relative change of one value in one step (None = any)
    max_amplitude_deg: float = 45.0                 # experiment excitation amplitude
    max_speed: float = 1.0                          # experiment speed fraction of the joint limits
    max_trials: int = 300                           # per search
    auto_rollback: bool = True                      # a fault during an experiment restores the last good parameters
    auto_recover: bool = True                       # sim: recover from that fault and continue

    @classmethod
    def from_config(cls, cfg: Optional[dict], hardware: bool) -> "TuningPolicy":
        c = cfg or {}
        e = c.get("experiment") or {}
        gr = _pick(c.get("gain_range", {"sim": [0.1, 4.0], "hardware": [0.5, 2.0]}), hardware)
        mrc = _pick(c.get("max_rel_change"), hardware)  # off by default: the bounds limit the values
        p = cls(hardware=hardware, gain_range=(float(gr[0]), float(gr[1])),
                max_rel_change=None if mrc is None else float(mrc),
                max_amplitude_deg=float(_pick(e.get("max_amplitude_deg", 45.0), hardware)),
                max_speed=float(_pick(e.get("max_speed", 1.0), hardware)),
                max_trials=int(_pick(c.get("max_trials", 300), hardware)),
                auto_rollback=bool(_pick(c.get("auto_rollback", True), hardware)),
                auto_recover=bool(_pick(c.get("auto_recover", {"sim": True, "hardware": False}), hardware)))
        p.validate()
        return p

    def validate(self):
        lo, hi = self.gain_range
        if not 0 < lo <= 1 <= hi:
            raise ValueError("tuning.gain_range must be [lo, hi] with 0 < lo <= 1 <= hi")
        if self.max_rel_change is not None and not self.max_rel_change > 0:
            raise ValueError("tuning.max_rel_change must be > 0 or null")
        if not 0 < self.max_speed <= 1:
            raise ValueError("tuning.experiment.max_speed must be in (0, 1]")
        if self.max_amplitude_deg <= 0 or self.max_trials < 1:
            raise ValueError("tuning.experiment.max_amplitude_deg and tuning.max_trials must be positive")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["gain_range"] = list(self.gain_range)
        return d

    # ------------------------------------------------------------------ bounds
    def bounds(self, name: str, joint: Optional[int], profile: Params) -> Tuple[float, float]:
        """Allowed [lo, hi] for one value: hard bounds, narrowed by the gain range (kp/kd) and by the profile
        speed limits (limits.* can only go down)."""
        spec = SPEC[name]
        lo, hi = spec.lo, spec.hi
        base = get_value(profile, name, joint)
        if spec.relative_to_profile and base > 0:
            lo, hi = max(lo, base * self.gain_range[0]), min(hi, base * self.gain_range[1])
        if spec.group == "limits":
            hi = min(hi, base)
        return lo, hi

    def check(self, old: Params, new: Params, profile: Params, step_limit: bool = True) -> List[str]:
        """Problems with going from `old` to `new` (empty = allowed). step_limit=False skips max_rel_change, for
        search candidates: they lie inside a search space that was checked against these bounds and confirmed."""
        problems = []
        for name, v in new.items():
            spec = SPEC[name]
            n = len(v) if isinstance(v, list) else 1
            for j in range(n):
                jj = j if spec.per_joint else None
                x = get_value(new, name, jj)
                x0 = get_value(old, name, jj)
                if abs(x - x0) <= 1e-12:
                    continue
                lo, hi = self.bounds(name, jj, profile)
                key = key_label(name, jj)
                if not lo - 1e-9 <= x <= hi + 1e-9:
                    problems.append(f"{key} = {x:g} is outside the allowed range [{lo:.4g}, {hi:.4g}] {spec.unit}"
                                    " (tuning policy)")
                elif step_limit and self.max_rel_change is not None and x0 != 0 and abs(x - x0) / abs(x0) > self.max_rel_change + 1e-9:
                    problems.append(f"{key}: {x0:g} -> {x:g} is a {abs(x - x0) / abs(x0) * 100:.0f}% change; "
                                    f"the policy allows {self.max_rel_change * 100:.0f}% per step on "
                                    f"{'hardware' if self.hardware else 'this setup'}: at most "
                                    f"{x0 - abs(x0) * self.max_rel_change:.4g} .. {x0 + abs(x0) * self.max_rel_change:.4g} "
                                    "in this step")
        return problems
