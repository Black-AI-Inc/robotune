# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Features of a control-loop log, so an engineer or an LLM can reason about tuning without reading raw samples.

Per joint:
  * tracking error (whole run / while the reference moves), step-response features after each move (overshoot,
    settling time, oscillation count, final error),
  * steady state at rest (static error, velocity noise = chatter, torque the PD loop adds on top of the
    feed-forward = model mismatch, oscillation frequency from an FFT),
  * torque use and feed-forward clipping; gain/phase at the excitation frequency for sine experiments.
Plus faults seen in the log and plain-language observations with the parameter most likely responsible.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np

from .data import STATES, LogData

ENABLED = (STATES.index("ENABLED"), STATES.index("MOVING"))
FAULT = (STATES.index("DAMPING"), STATES.index("ERROR"))
MOVE_VEL = 1e-4          # rad/s: reference considered moving
MIN_TRAVEL = np.radians(0.5)
POST_WINDOW_S = 2.0
REST_AFTER_S = 0.5       # rest window starts this long after a move ends

UNITS = {"err": "mrad (1 mrad = 0.0573 deg)", "time": "ms", "torque": "N*m", "velocity_noise": "mrad/s",
         "overshoot": "% of the move", "frequency": "Hz"}


def _runs(mask: np.ndarray) -> List[tuple]:
    """[(start, end_exclusive)] of True runs."""
    if not mask.any():
        return []
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _r(x, n=3):
    return None if x is None or not np.isfinite(x) else float(round(float(x), n))


def _dominant_freq(x: np.ndarray, rate: float) -> tuple:
    """(frequency Hz, amplitude) of the strongest component above 0.5 Hz."""
    if len(x) < 32 or rate <= 0:
        return None, 0.0
    x = x - np.mean(x)
    w = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * w)) * 2.0 / np.sum(w)
    f = np.fft.rfftfreq(len(x), 1.0 / rate)
    m = f >= 0.5
    if not m.any():
        return None, 0.0
    i = np.argmax(spec[m])
    return float(f[m][i]), float(spec[m][i])


def _sine_fit(t: np.ndarray, x: np.ndarray, f: float) -> complex:
    """Complex amplitude of x at frequency f (least squares on sin/cos + offset)."""
    a = np.column_stack([np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t), np.ones_like(t)])
    c, *_ = np.linalg.lstsq(a, x, rcond=None)
    return complex(c[0], c[1])


def analyze(log: LogData, joints: Optional[Sequence[int]] = None, params: Optional[dict] = None,
            experiment: Optional[dict] = None) -> dict:
    """Feature summary of a log. joints: 1-based (default: the joints the experiment excited, else all).
    params: tuning parameters in effect (default: the log's metadata)."""
    params = params or log.meta.get("params") or {}
    experiment = experiment or log.meta.get("experiment") or {}
    if joints is None:
        joints = experiment.get("joints") or list(range(1, log.dof + 1))
    rate = log.rate_hz
    enabled = np.isin(log.state, ENABLED)
    out = {"duration_s": _r(log.duration, 2), "samples": len(log), "rate_hz": _r(rate, 1), "units": UNITS,
           "faults": _faults(log), "joints": {}, "observations": []}
    if not enabled.any():
        out["observations"].append("the arm was never enabled during this log: nothing to analyse")
        return out
    names = log.meta.get("joint_names") or []
    tau_ff_max = params.get("control.tau_ff_max")
    for j in joints:
        i = j - 1
        if not 0 <= i < log.dof:
            raise ValueError(f"joints are numbered 1..{log.dof}")
        m = _joint_metrics(log, i, enabled, rate, tau_ff_max, experiment)
        if i < len(names):
            m["name"] = names[i]
        out["joints"][f"j{j}"] = m
        out["observations"] += [f"J{j}: {o}" for o in _observe(m, params, i)]
    if out["faults"]:
        out["observations"].insert(0, "fault(s) during the log: " + "; ".join(
            f"{f['state']} at {f['t_s']} s" for f in out["faults"]) + " - results after the fault are not representative")
    missing = (log.meta.get("imported") or {}).get("missing") or []
    if missing:
        out["missing_signals"] = missing
        out["observations"].append(f"imported log without {', '.join(missing)}: the metrics that need them are "
                                   "null and not judged")
    if not out["observations"]:
        out["observations"].append("no problems detected on the analysed joints")
    return out


def _faults(log: LogData) -> List[dict]:
    f = np.isin(log.state, FAULT)
    return [{"t_s": _r(log.t[a], 3), "state": STATES[log.state[a]], "duration_s": _r(log.t[b - 1] - log.t[a], 3)}
            for a, b in _runs(f)]


def _joint_metrics(log: LogData, i: int, enabled: np.ndarray, rate: float, tau_ff_max, experiment: dict) -> dict:
    t = log.t
    e = log.err[:, i]
    q, qr, dq, dqr = log.q[:, i], log.q_ref[:, i], log.dq[:, i], log.dq_ref[:, i]
    tau, tff = log.tau[:, i], log.tau_ff[:, i]
    tpd = tau - tff
    m: Dict[str, object] = {}
    ee = e[enabled]
    m["track_rms_mrad"] = _r(np.sqrt(np.mean(ee ** 2)) * 1e3)
    m["track_max_mrad"] = _r(np.max(np.abs(ee)) * 1e3)
    moving = enabled & (np.abs(dqr) > MOVE_VEL)
    if moving.any():
        m["track_rms_moving_mrad"] = _r(np.sqrt(np.mean(e[moving] ** 2)) * 1e3)
        m["tau_pd_rms_moving_nm"] = _r(np.sqrt(np.mean(tpd[moving] ** 2)))
    m["tau_rms_nm"] = _r(np.sqrt(np.mean(tau[enabled] ** 2)))
    m["tau_max_nm"] = _r(np.max(np.abs(tau[enabled])))
    if tau_ff_max is not None and np.isfinite(tff[enabled]).all():  # imported logs may have no feed-forward
        lim = float(tau_ff_max[i] if isinstance(tau_ff_max, list) else tau_ff_max)
        if lim > 0:
            m["ff_clipped_pct"] = _r(np.mean(np.abs(tff[enabled]) >= 0.98 * lim) * 100, 2)

    # ---- step responses: each move of the reference, then the window after it stops
    gap = max(1, int(0.02 * rate)) if rate > 0 else 1
    mv = np.abs(dqr) > MOVE_VEL
    runs = _runs(mv)
    merged: List[list] = []
    for a, b in runs:
        if merged and a - merged[-1][1] <= gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    steps = []
    for k, (a, b) in enumerate(merged):
        b = min(b, len(t) - 1)
        travel = qr[b] - qr[max(a - 1, 0)]
        if abs(travel) < MIN_TRAVEL:
            continue
        nxt = merged[k + 1][0] if k + 1 < len(merged) else len(t)
        w = np.arange(b, nxt)
        w = w[(t[w] - t[b] <= POST_WINDOW_S) & enabled[w]]
        if len(w) < 3:
            continue
        sgn = np.sign(travel)
        start_q = qr[max(a - 1, 0)]
        target = qr[b]
        rise_ms = _rise_time_ms(t, q, enabled, a, int(w[-1]), start_q, sgn, abs(travel))
        over = max(0.0, float(np.max(sgn * (q[w] - target))))
        end_short = max(0.0, float(sgn * (target - q[w[-1]])))
        band = max(0.02 * abs(travel), 1e-3)
        outside = np.abs(q[w] - target) > band
        settled = not outside[-1]
        settle = (t[w][np.flatnonzero(outside)[-1]] - t[b]) if outside.any() else 0.0
        ew = q[w] - target
        big = ew[np.abs(ew) > band / 2]
        crossings = int(np.sum(np.diff(np.sign(big)) != 0)) if len(big) > 1 else 0
        ring_f = None
        if crossings >= 2 and len(w) >= 12:
            f_dom, amp_dom = _dominant_freq(ew, rate)
            if f_dom is not None and amp_dom >= band / 4:
                ring_f = _r(f_dom, 2)
        steps.append({"t_s": _r(t[a], 3), "travel_deg": _r(np.degrees(travel), 2),
                      "direction": "+" if sgn > 0 else "-", "rise_ms": rise_ms,
                      "overshoot_pct": _r(over / abs(travel) * 100, 2),
                      "undershoot_pct": _r(end_short / abs(travel) * 100, 2),
                      "settle_ms": _r(settle * 1e3, 0), "settled": bool(settled),
                      "oscillations": crossings // 2, "ringing_hz": ring_f,
                      "end_err_mrad": _r(abs(q[w[-1]] - target) * 1e3)})
    if steps:
        m["steps"] = steps
        m["overshoot_pct"] = max(s["overshoot_pct"] for s in steps)
        m["undershoot_pct"] = max(s["undershoot_pct"] for s in steps)
        m["settle_ms"] = max(s["settle_ms"] for s in steps)
        rises = [s["rise_ms"] for s in steps if s["rise_ms"] is not None]
        if rises:
            m["rise_ms"] = max(rises)
        m["oscillations"] = max(s["oscillations"] for s in steps)
        m["unsettled_steps"] = sum(1 for s in steps if not s["settled"])

    # ---- rest: enabled, reference still, at least REST_AFTER_S after a move
    still = enabled & ~mv
    last_move_t = np.maximum.accumulate(np.where(mv, t, -np.inf))
    rest = still & (t - last_move_t >= REST_AFTER_S)
    if rest.sum() >= max(10, int(0.2 * rate)):
        m["rest_err_mean_mrad"] = _r(np.mean(e[rest]) * 1e3)
        m["rest_err_rms_mrad"] = _r(np.sqrt(np.mean(e[rest] ** 2)) * 1e3)
        m["rest_vel_noise_mrad_s"] = _r(np.std(dq[rest]) * 1e3)
        m["rest_tau_pd_mean_nm"] = _r(np.mean(tpd[rest]))
        m["rest_tau_noise_nm"] = _r(np.std(np.diff(tau[rest])) / np.sqrt(2) if rest.sum() > 2 else 0.0)
        longest = max(_runs(rest), key=lambda r: r[1] - r[0])
        f, amp = _dominant_freq(e[longest[0]:longest[1]], rate)
        if f is not None and amp * 1e3 >= 0.2:
            m["rest_osc_hz"] = _r(f, 2)
            m["rest_osc_amp_mrad"] = _r(amp * 1e3)

    # ---- sine experiments: gain and phase of q relative to q_ref at the excitation frequency
    if experiment.get("kind") == "sine" and experiment.get("freq_hz") and moving.any():
        f = float(experiment["freq_hz"])
        ar = _sine_fit(t[moving], qr[moving], f)
        aq = _sine_fit(t[moving], q[moving], f)
        if abs(ar) > 1e-6:
            h = aq / ar
            m["sine"] = {"freq_hz": f, "gain_db": _r(20 * np.log10(max(abs(h), 1e-9)), 2),
                         "phase_lag_deg": _r(-np.degrees(np.angle(h)), 2)}
    m["diagnosis"] = _diagnose(m, steps, len(log.t) > 0 and bool(np.isin(log.state, FAULT).any()))
    return m


def _rise_time_ms(t: np.ndarray, q: np.ndarray, enabled: np.ndarray, a: int, end_idx: int, start_q: float,
                  sgn: float, abs_travel: float) -> Optional[float]:
    seg = np.arange(a, end_idx + 1)
    seg = seg[enabled[seg]]
    if len(seg) < 2 or abs_travel <= 0:
        return None
    prog = sgn * (q[seg] - start_q)
    i10 = np.flatnonzero(prog >= 0.1 * abs_travel)
    if not len(i10):
        return None
    i90 = np.flatnonzero(prog[i10[0]:] >= 0.9 * abs_travel)
    if not len(i90):
        return None
    return _r(max(0.0, float(t[seg[i10[0] + i90[0]]] - t[seg[i10[0]]])) * 1e3, 0)


def _damping_ratio(overshoot_pct: Optional[float], steps: List[dict]) -> Optional[float]:
    if not steps or overshoot_pct is None:
        return None
    if 0.5 < overshoot_pct < 100.0:
        ln_r = math.log(overshoot_pct / 100.0)
        return _r(-ln_r / math.sqrt(math.pi ** 2 + ln_r ** 2), 2)
    if overshoot_pct <= 0.5 and all(s["settled"] for s in steps):
        return 1.0
    return None


def _asymmetry(steps: List[dict]) -> Optional[dict]:
    pos = [s for s in steps if s["direction"] == "+"]
    neg = [s for s in steps if s["direction"] == "-"]
    if not pos or not neg:
        return None
    ov_p, ov_n = max(s["overshoot_pct"] for s in pos), max(s["overshoot_pct"] for s in neg)
    un_p, un_n = max(s["undershoot_pct"] for s in pos), max(s["undershoot_pct"] for s in neg)
    st_p, st_n = max(s["settle_ms"] for s in pos), max(s["settle_ms"] for s in neg)
    if abs(ov_p - ov_n) > 5.0 or abs(un_p - un_n) > 5.0 or abs(st_p - st_n) > max(150.0, 0.35 * max(st_p, st_n)):
        return {"pos_overshoot_pct": ov_p, "neg_overshoot_pct": ov_n,
                "pos_settle_ms": st_p, "neg_settle_ms": st_n}
    return None


def _diagnose(m: dict, steps: List[dict], faulted: bool) -> dict:
    ov, un, osc = m.get("overshoot_pct"), m.get("undershoot_pct"), m.get("oscillations")
    has_ov = bool(ov is not None and ov > 2.0)
    has_un = bool(un is not None and un > 2.0 and not has_ov)
    has_ring = bool(osc is not None and osc >= 2)
    ring_freqs = [s["ringing_hz"] for s in steps if s.get("ringing_hz") is not None]
    rest_osc = bool(m.get("rest_osc_amp_mrad") is not None and m["rest_osc_amp_mrad"] > 1.0)
    chatter = bool(m.get("rest_vel_noise_mrad_s") is not None and m["rest_vel_noise_mrad_s"] > 20)
    ff_sat = bool((m.get("ff_clipped_pct") or 0) > 1)
    mismatch = bool(m.get("rest_tau_pd_mean_nm") is not None and abs(m["rest_tau_pd_mean_nm"]) > 0.3)
    asym = _asymmetry(steps)
    re = abs(m["rest_err_mean_mrad"]) if m.get("rest_err_mean_mrad") is not None else 0.0
    if faulted:
        regime = "faulted"
    elif ff_sat:
        regime = "saturated"
    elif (ov is not None and ov > 10.0) or has_ring:
        regime = "underdamped"
    elif chatter:
        regime = "chatter"
    elif rest_osc:
        regime = "oscillatory_at_rest"
    elif has_ov:
        regime = "underdamped"
    elif has_un or (m.get("unsettled_steps") and re > 2.0):
        regime = "stiction" if re > 2.0 else "overdamped"
    elif (m.get("settle_ms") or 0) > 400 or m.get("unsettled_steps"):
        regime = "overdamped"
    elif re > 2.0:
        regime = "steady_state_offset"
    else:
        regime = "well_damped"
    return {
        "regime": regime,
        "overshoot": has_ov,
        "undershoot": has_un,
        "ringing": has_ring,
        "ringing_hz": max(ring_freqs) if ring_freqs else None,
        "damping_ratio": _damping_ratio(ov, steps),
        "rest_oscillation": rest_osc,
        "chatter": chatter,
        "ff_saturation": ff_sat,
        "model_mismatch": mismatch,
        "direction_asymmetry": asym is not None,
    }


def _observe(m: dict, params: dict, i: int) -> List[str]:
    """Heuristic findings with the parameter to look at (index i, 0-based)."""
    j = i + 1
    obs = []
    ov, un, osc = m.get("overshoot_pct"), m.get("undershoot_pct"), m.get("oscillations")
    diag = m.get("diagnosis") or {}
    zeta = diag.get("damping_ratio")
    ztxt = f", zeta~{zeta:g}" if zeta is not None and zeta < 0.99 else ""
    if ov is not None and ov > 10:
        obs.append(f"overshoot {ov:g}% of the move{ztxt}: underdamped - raise control.kd[{j}] or lower control.kp[{j}]")
    elif osc is not None and osc >= 2:
        hz = f" at {diag['ringing_hz']:g} Hz" if diag.get("ringing_hz") else ""
        obs.append(f"rings {osc} times{hz} after a move: raise control.kd[{j}]")
    if un is not None and un > 2.0 and (ov or 0) <= 2.0:
        obs.append(f"falls short by {un:g}% (undershoot / stiction): raise control.kp[{j}], control.ki, or friction.coulomb[{j}]")
    if m.get("settle_ms") is not None and m["settle_ms"] > 400 and (ov or 0) < 2:
        obs.append(f"slow settling ({m['settle_ms']:g} ms) without overshoot: raise control.kp[{j}] "
                   "(or control.ki for the last milliradians)")
    if m.get("unsettled_steps"):
        obs.append(f"{m['unsettled_steps']} move(s) did not settle within {POST_WINDOW_S:g} s")
    asym = _asymmetry(m.get("steps") or [])
    if asym is not None:
        obs.append(f"asymmetric +/- response (pos overshoot {asym['pos_overshoot_pct']:g}% vs neg "
                   f"{asym['neg_overshoot_pct']:g}%): check gravity compensation or payload")
    if m.get("rest_osc_amp_mrad") is not None and m["rest_osc_amp_mrad"] > 1.0:
        obs.append(f"sustained oscillation at rest, {m['rest_osc_hz']:g} Hz / {m['rest_osc_amp_mrad']:g} mrad: "
                   f"lower control.kp[{j}] or control.ki, or raise control.kd[{j}]")
    re = m.get("rest_err_mean_mrad")
    if re is not None and abs(re) > 2.0:
        ki = params.get("control.ki")
        hint = "control.ki is 0: enable the hold integrator" if ki == 0 else \
            "raise control.ki, or fix the gravity / friction model"
        obs.append(f"static error at rest {re:g} mrad: {hint}")
    pd = m.get("rest_tau_pd_mean_nm")
    if pd is not None and abs(pd) > 0.3:
        obs.append(f"the PD loop supplies {pd:g} N*m at rest on top of the feed-forward: the model is off here "
                   "(check payload, control.gravity_ratio, friction.coulomb)")
    vn = m.get("rest_vel_noise_mrad_s")
    if vn is not None and vn > 20:
        kp, kd = _pv(params, "control.kp", i), _pv(params, "control.kd", i)
        if kp and kd is not None and kd < 0.03 * kp ** 0.5 * 3:
            hint = f"damping is low for this stiffness: raise control.kd[{j}]"
        else:
            hint = f"lower control.kd[{j}] (noise amplification) or control.kp[{j}]"
        obs.append(f"velocity noise at rest {vn:g} mrad/s (chatter / limit cycle): {hint}")
    if (m.get("ff_clipped_pct") or 0) > 1:
        obs.append(f"feed-forward clipped {m['ff_clipped_pct']:g}% of the time: raise control.tau_ff_max[{j}] or "
                   "lower the ratios")
    s = m.get("sine")
    if s and s["gain_db"] is not None and s["gain_db"] > 1.0:
        obs.append(f"resonant at {s['freq_hz']:g} Hz (gain {s['gain_db']:g} dB): raise control.kd[{j}]")
    elif s and s["phase_lag_deg"] is not None and s["phase_lag_deg"] > 20:
        obs.append(f"phase lag {s['phase_lag_deg']:g} deg at {s['freq_hz']:g} Hz: raise control.kp[{j}] or "
                   "control.inertia_ff_ratio")
    return obs


def _pv(params: dict, name: str, i: int):
    v = params.get(name)
    if v is None:
        return None
    return float(v[i] if isinstance(v, list) else v)


def compare(a: dict, b: dict) -> dict:
    """Metric changes between two analyze() results: {joint: {metric: {a, b, delta, better}}}.
    Lower is better for every scalar metric except none (errors, times, noise, overshoot)."""
    out = {}
    for jk in sorted(set(a.get("joints", {})) & set(b.get("joints", {}))):
        ma, mb = a["joints"][jk], b["joints"][jk]
        rows = {}
        for k in ma:
            if k in mb and isinstance(ma[k], (int, float)) and isinstance(mb[k], (int, float)) \
                    and not isinstance(ma[k], bool):
                va, vb = float(ma[k]), float(mb[k])
                better = None
                if abs(vb) != abs(va):
                    better = "b" if abs(vb) < abs(va) else "a"
                rows[k] = {"a": va, "b": vb, "delta": _r(vb - va, 4), "better": better}
        out[jk] = rows
    return out
