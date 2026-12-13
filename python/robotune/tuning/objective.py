# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Turning an experiment analysis into one number to minimise.

cost = sum over the experiment's joints of sum_k weight_k * metric_k  (+ FAULT_COST if the run failed)

Built-in objectives (weights put the metrics on comparable scales):
  tracking   follow the reference closely while moving, settle fast, little overshoot, no chatter
  settling   point-to-point: settle fast with no overshoot and no static error
  smooth     quiet and gentle: low chatter and torque, acceptable tracking
Custom weights: {"track_rms_mrad": 1, "overshoot_pct": 0.5, ...} using metric names from analyze().
"""
from __future__ import annotations

from typing import Dict, Optional, Union

FAULT_COST = 1e4
MISSING_PENALTY = 100.0  # a weighted metric that the analysis could not compute (e.g. no step found)

OBJECTIVES: Dict[str, Dict[str, float]] = {
    "tracking": {"track_rms_moving_mrad": 1.0, "track_max_mrad": 0.2, "overshoot_pct": 0.5, "settle_ms": 0.01,
                 "rest_vel_noise_mrad_s": 0.05},
    "settling": {"settle_ms": 0.02, "overshoot_pct": 1.0, "oscillations": 2.0, "rest_err_rms_mrad": 2.0},
    "smooth": {"track_rms_moving_mrad": 0.5, "rest_vel_noise_mrad_s": 0.2, "tau_rms_nm": 1.0, "overshoot_pct": 0.3},
}
# metrics a hold experiment produces (no motion): used when the objective's metrics do not apply
HOLD_OBJECTIVE = {"rest_err_rms_mrad": 1.0, "rest_vel_noise_mrad_s": 0.2, "rest_osc_amp_mrad": 1.0}


def resolve(objective: Union[None, str, Dict[str, float]]) -> Dict[str, float]:
    if objective is None:
        return dict(OBJECTIVES["tracking"])
    if isinstance(objective, str):
        if objective not in OBJECTIVES:
            raise ValueError(f"unknown objective '{objective}'. Built-in: {', '.join(OBJECTIVES)}; or pass weights")
        return dict(OBJECTIVES[objective])
    w = {str(k): float(v) for k, v in objective.items()}
    if not w:
        raise ValueError("objective weights are empty")
    return w


def cost(analysis: dict, objective: Union[None, str, Dict[str, float]] = None, ok: bool = True,
         kind: Optional[str] = None) -> dict:
    """{"cost": float, "terms": {joint: {metric: weighted value}}}"""
    w = HOLD_OBJECTIVE if kind == "hold" and not isinstance(objective, dict) else resolve(objective)
    total, terms = 0.0, {}
    for jk, m in (analysis.get("joints") or {}).items():
        t = {}
        for k, wk in w.items():
            v = m.get(k)
            if v is None:
                # rest_osc_amp missing means no oscillation was found: that is the best case
                t[k] = 0.0 if k.startswith("rest_osc") else MISSING_PENALTY * wk
            else:
                t[k] = abs(float(v)) * wk
        terms[jk] = {k: round(v, 4) for k, v in t.items()}
        total += sum(t.values())
    if not ok or analysis.get("faults"):
        total += FAULT_COST
    return {"cost": round(total, 4), "terms": terms}
