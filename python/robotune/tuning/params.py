# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""The tuning surface: which control parameters can change at run time, their units, hard bounds and meaning.

Parameter values are plain JSON: a float, or a list with one float per joint. A change can address a whole
parameter ("control.kp": [..] or a scalar for every joint) or one joint ("control.kp[2]": 150, joints from 1).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

Value = Union[float, List[float]]
Params = Dict[str, Value]

_KEY = re.compile(r"^([a-z_]+\.[a-z_]+)(?:\[(\d+)\])?$")


@dataclass(frozen=True)
class ParamSpec:
    name: str
    group: str               # gains | feedforward | integrator | friction | teach | limits
    per_joint: bool
    lo: float                # hard bounds (the C++ core clamps or refuses outside them)
    hi: float
    unit: str
    description: str
    relative_to_profile: bool = False  # policy bounds (gain_range) apply relative to the robot profile value
    log_scale: bool = False            # natural search scale

    def to_dict(self) -> dict:
        return {"name": self.name, "group": self.group, "per_joint": self.per_joint, "lo": self.lo, "hi": self.hi,
                "unit": self.unit, "description": self.description}


SPECS: List[ParamSpec] = [
    ParamSpec("control.kp", "gains", True, 0.0, 400.0, "N*m/rad",
              "position stiffness sent to the joint driver. Higher: tighter tracking, less sag; too high: "
              "oscillation and noise", True, True),
    ParamSpec("control.kd", "gains", True, 0.0, 10.0, "N*m*s/rad",
              "velocity damping sent to the joint driver. Higher: less overshoot; too high: chatter / buzzing",
              True, True),
    ParamSpec("control.gravity_ratio", "feedforward", False, 0.0, 1.5, "-",
              "scale on the model gravity torque (1 = full compensation)"),
    ParamSpec("control.inertia_ff_ratio", "feedforward", False, 0.0, 1.5, "-",
              "scale on the inertial + Coriolis feed-forward M(q)a + C(q,v)v of the reference"),
    ParamSpec("control.friction_ff_ratio", "feedforward", False, 0.0, 1.5, "-",
              "scale on the Coulomb friction feed-forward along the reference velocity"),
    ParamSpec("control.tau_ff_max", "feedforward", True, 0.0, 100.0, "N*m", "clamp on the total feed-forward torque"),
    ParamSpec("control.lead_limit", "feedforward", False, 0.005, 0.5, "rad",
              "max distance between the commanded and the measured position (bounds the PD torque to kp*lead)"),
    ParamSpec("control.ki", "integrator", False, 0.0, 20.0, "1/s",
              "hold integrator gain (removes the static error left by friction / model error; 0 = off)"),
    ParamSpec("control.integral_limit_nm", "integrator", False, 0.0, 10.0, "N*m", "hold integrator torque limit"),
    ParamSpec("control.integral_settle_s", "integrator", False, 0.0, 3.0, "s",
              "time at rest before the integrator starts"),
    ParamSpec("friction.coulomb", "friction", True, 0.0, 5.0, "N*m",
              "Coulomb friction model per joint (used by the friction feed-forward and teach mode)"),
    ParamSpec("friction.viscous", "friction", True, 0.0, 5.0, "N*m*s/rad", "viscous friction model per joint"),
    ParamSpec("friction.v_eps", "friction", False, 0.001, 0.5, "rad/s", "tanh smoothing velocity of the friction model"),
    ParamSpec("teach.kd_min", "teach", True, 0.0, 5.0, "N*m*s/rad", "teach-mode damping at high hand speed"),
    ParamSpec("teach.kd_max", "teach", True, 0.0, 10.0, "N*m*s/rad", "teach-mode damping at rest (stops drift)"),
    ParamSpec("teach.v_ref", "teach", False, 0.01, 5.0, "rad/s", "speed at which teach damping is halfway"),
    ParamSpec("teach.kd_alpha", "teach", False, 0.01, 1.0, "-", "smoothing of the teach damping (1 = none)"),
    ParamSpec("teach.friction_comp_ratio", "teach", False, 0.0, 1.5, "-",
              "share of the friction model compensated in teach mode (too high: the arm drifts by itself)"),
    ParamSpec("limits.joint_vel", "limits", True, 0.001, 10.0, "rad/s",
              "joint speed limit for planned motion (can only be lowered below the robot profile)"),
    ParamSpec("limits.joint_acc", "limits", True, 0.001, 50.0, "rad/s^2",
              "joint acceleration limit (can only be lowered below the robot profile)"),
    ParamSpec("limits.joint_jerk", "limits", True, 0.001, 500.0, "rad/s^3",
              "joint jerk limit (can only be lowered below the robot profile)"),
]
SPEC: Dict[str, ParamSpec] = {s.name: s for s in SPECS}


class ParamError(ValueError):
    pass


def parse_key(key: str, dof: int) -> Tuple[ParamSpec, Optional[int]]:
    """'control.kp' -> (spec, None); 'control.kp[2]' -> (spec, 1) (0-based joint index)."""
    m = _KEY.match(key.strip())
    if not m or m.group(1) not in SPEC:
        raise ParamError(f"unknown parameter '{key}'. Known: {', '.join(SPEC)}")
    spec = SPEC[m.group(1)]
    if m.group(2) is None:
        return spec, None
    if not spec.per_joint:
        raise ParamError(f"{spec.name} is one value for the whole arm; drop the [joint] index")
    j = int(m.group(2))
    if not 1 <= j <= dof:
        raise ParamError(f"{key}: joints are numbered 1..{dof}")
    return spec, j - 1


def key_label(name: str, joint: Optional[int]) -> str:
    """joint is 0-based."""
    return name if joint is None else f"{name}[{joint + 1}]"


def normalise(params: Params, dof: int) -> Params:
    """Floats rounded to 6 significant digits, per-joint values as lists of length dof."""
    out: Params = {}
    for name, v in params.items():
        spec = SPEC.get(name)
        if spec is None:
            continue
        if spec.per_joint:
            vals = [float(v)] * dof if isinstance(v, (int, float)) else [float(x) for x in v]
            out[name] = [_round(x) for x in vals]
        else:
            out[name] = _round(float(v[0] if isinstance(v, list) else v))
    return out


def apply_changes(current: Params, changes: Dict[str, Value], dof: int) -> Params:
    """New full parameter set: `current` with `changes` applied. Raises ParamError on bad keys/shapes/values."""
    new = {k: (list(v) if isinstance(v, list) else v) for k, v in current.items()}
    if not changes:
        raise ParamError("no changes given")
    for key, val in changes.items():
        spec, j = parse_key(key, dof)
        if j is not None:
            new[spec.name][j] = _num(key, val)
        elif spec.per_joint:
            if isinstance(val, (list, tuple)):
                if len(val) != dof:
                    raise ParamError(f"{key} needs {dof} values (one per joint), got {len(val)}")
                new[spec.name] = [_num(key, x) for x in val]
            else:
                new[spec.name] = [_num(key, val)] * dof
        else:
            if isinstance(val, (list, tuple)):
                raise ParamError(f"{key} takes a single number")
            new[spec.name] = _num(key, val)
    return normalise(new, dof)


def check_hard_bounds(params: Params) -> List[str]:
    problems = []
    for name, v in params.items():
        spec = SPEC[name]
        vals = v if isinstance(v, list) else [v]
        for j, x in enumerate(vals):
            if not spec.lo <= x <= spec.hi:
                problems.append(f"{key_label(name, j if spec.per_joint else None)} = {x:g} is outside "
                                f"[{spec.lo:g}, {spec.hi:g}] {spec.unit}")
    return problems


def diff(a: Params, b: Params) -> List[dict]:
    """Entries that differ between a and b: [{key, old, new, change_pct}]."""
    out = []
    for name in SPEC:
        if name not in a or name not in b:
            continue
        va, vb = a[name], b[name]
        if isinstance(va, list):
            for j, (x, y) in enumerate(zip(va, vb)):
                if not _close(x, y):
                    out.append(_entry(key_label(name, j), x, y))
        elif not _close(va, vb):
            out.append(_entry(name, va, vb))
    return out


def flat(params: Params) -> Dict[str, float]:
    """{'control.kp[1]': .., 'control.ki': ..}"""
    out = {}
    for name, v in params.items():
        if isinstance(v, list):
            for j, x in enumerate(v):
                out[key_label(name, j)] = x
        else:
            out[name] = v
    return out


def get_value(params: Params, name: str, joint: Optional[int]) -> float:
    v = params[name]
    return float(v[joint]) if isinstance(v, list) else float(v)


def _entry(key, old, new) -> dict:
    e = {"key": key, "old": old, "new": new}
    if old:
        e["change_pct"] = round((new - old) / abs(old) * 100.0, 1)
    return e


def _num(key, v) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ParamError(f"{key}: '{v}' is not a number") from None
    if not math.isfinite(x):
        raise ParamError(f"{key} must be finite")
    return x


def _round(x: float) -> float:
    return float(f"{x:.6g}")


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))
