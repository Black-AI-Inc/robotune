# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Import control-loop logs from other tools: any CSV / TSV with a time column and, per joint, the measured and
the reference position (plus velocity, torque, feed-forward, gains when present).

    log, report = read_csv("plotjuggler_export.csv")             # columns recognised from their names
    log, report = read_csv("log.csv", mapping={"t": "time_ms", "q": ["a1", "a2"], "q_ref": ["c1", "c2"]})
    analyze(log)

Column names are split into words; a quantity word (q, pos, position, angle | dq, vel, velocity |
tau, torque, effort | kp), an optional qualifier (ref, des, target, cmd, setpoint, goal | ff, feedforward |
err, error) and a joint (a number such as 2 in q2 / joint2_pos / j2, or a joint name shared by the columns) give
each column its role. Typical names that work: q1, q_ref1, joint2_pos, j3_target, tau_ff_4, Joint1Position,
/joint_states/joint_2/position, /arm_controller/state/reference/joint_2/positions.

What is not in the log stays missing (NaN) and the analysis skips the metrics that need it, rather than
guessing: measured velocity is NOT derived from positions (differentiating a noisy measurement would invent
chatter). The reference velocity is derived from the reference, which the analysis needs to find the moves.
"""
from __future__ import annotations

import csv
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .data import MOTIONS, SIGNALS, STATES, LogData

ROLES = SIGNALS + ("err",)  # err: q_ref - q, used for the reference when there is no reference column

_QTY = {"q": "q", "pos": "q", "position": "q", "positions": "q", "angle": "q", "angles": "q", "theta": "q",
        "dq": "dq", "vel": "dq", "velocity": "dq", "velocities": "dq", "speed": "dq", "omega": "dq",
        "tau": "tau", "torque": "tau", "torques": "tau", "effort": "tau", "efforts": "tau", "trq": "tau",
        "kp": "kp", "stiffness": "kp"}
_COMPOUND = {"qref": ("q", "ref"), "qdes": ("q", "ref"), "qcmd": ("q", "ref"), "qtarget": ("q", "ref"),
             "dqref": ("dq", "ref"), "dqdes": ("dq", "ref"), "dqcmd": ("dq", "ref"),
             "tauff": ("tau", "ff"), "tauref": ("tau", "cmd"), "taucmd": ("tau", "cmd"), "qerr": ("q", "err")}
_REF = {"ref", "reference", "des", "desired", "target", "cmd", "command", "commanded", "setpoint", "sp", "goal",
        "demand", "references"}
_FF = {"ff", "feedforward"}
_ERR = {"err", "error", "errors"}
_UNIT = {"rad", "deg", "degree", "degrees", "rads", "degs", "radps", "degps", "nm", "s", "sec", "ms", "us", "ns"}
_NOISE = {"joint", "joints", "jnt", "j", "states", "state", "data", "msg", "actual", "act", "measured", "meas",
          "feedback", "fb", "cur", "value", "val", "motor", "axis", "the", "of"}
_TIME = {"t", "time", "timestamp", "stamp", "times", "sec", "secs", "seconds", "header"}
_TIME_SCALE = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}


class LogImportError(ValueError):
    """The file cannot be read as a control-loop log; the message says what is missing and how to map it."""


def _words(name: str) -> List[str]:
    s = re.sub(r"([a-z])([A-Z])", r"\1_\2", name.strip())
    out = []
    for w in re.split(r"[^A-Za-z0-9]+", s.lower()):
        out += [x for x in re.split(r"(\d+)", w) if x]
    return out


def _classify(name: str) -> Optional[dict]:
    """{role, joint (int | tuple of words | None), unit} or None when the column is not a joint signal."""
    words = _words(name)
    qty = qual = None
    unit = None
    rest = []
    for w in words:
        if w in _COMPOUND:
            qty, q2 = _COMPOUND[w]
            qual = qual or q2
        elif w in _QTY and qty is None:
            qty = _QTY[w]
        elif w in _REF:
            qual = qual or "ref"
        elif w in _FF:
            qual = "ff"
        elif w in _ERR:
            qual = "err"
        elif w in _UNIT:
            unit = unit or w
        elif w not in _NOISE:
            rest.append(w)
    if qty is None and qual == "ref" and not set(words) & {"cmd", "command", "commanded", "demand"}:
        qty = "q"  # j3_target, setpoint_2: a bare target is a position target
    if qty is None:
        return None
    role = {("q", None): "q", ("q", "ref"): "q_ref", ("q", "err"): "err", ("dq", None): "dq",
            ("dq", "ref"): "dq_ref", ("tau", None): "tau", ("tau", "ff"): "tau_ff"}.get((qty, qual))
    if qty == "kp":
        role = "kp"
    if role is None:
        return None  # e.g. a commanded torque or a velocity error: not used
    digits = [w for w in rest if w.isdigit()]
    words_left = tuple(w for w in rest if not w.isdigit())
    return {"role": role, "num": int(digits[-1]) if digits else None, "words": words_left, "unit": unit}


def _sniff(path: Path) -> Tuple[List[str], str]:
    with path.open(newline="", encoding="utf-8-sig", errors="replace") as f:
        head = f.read(65536)
    if not head.strip():
        raise LogImportError(f"{path} is empty")
    first = head.splitlines()[0]
    delim = max([",", "\t", ";", " "], key=lambda d: first.count(d))
    if first.count(delim) == 0:
        raise LogImportError(f"{path}: cannot find the column separator in the first line")
    header = next(csv.reader([first], delimiter=delim, skipinitialspace=True))
    return [h.strip() for h in header], delim


def _detect(header: Sequence[str]) -> Tuple[Optional[str], Dict[str, Dict[object, str]], List[str], dict]:
    """(time column, {role: {joint key: column}}, ignored columns, units seen)"""
    tcol = None
    cls = {}
    ignored = []
    for h in header:
        w = _words(h)
        if tcol is None and (h.strip() in ("__time", "%time") or (w and set(w) <= _TIME | set(_TIME_SCALE))
                             and set(w) & _TIME):
            tcol = h
            continue
        c = _classify(h)
        if c is None:
            ignored.append(h)
        else:
            cls[h] = c
    q_cols = [h for h, c in cls.items() if c["role"] == "q"]
    numeric = any(cls[h]["num"] is not None for h in q_cols)
    roles: Dict[str, Dict[object, str]] = {}
    if numeric:
        for h, c in cls.items():
            key = c["num"]
            if key is None and len(q_cols) == 1:
                key = cls[q_cols[0]]["num"]  # one joint: q1 with plain 'torque', 'setpoint'
            if key is None:
                ignored.append(h)
                continue
            roles.setdefault(c["role"], {})
            if key in roles[c["role"]]:
                raise LogImportError(f"columns '{roles[c['role']][key]}' and '{h}' both look like {c['role']} of "
                                     f"joint {key}: give a mapping")
            roles[c["role"]][key] = h
    else:
        # joints by name: the words that differ between the position columns
        common = set.intersection(*[set(cls[h]["words"]) for h in q_cols]) if len(q_cols) > 1 else set()
        names = {h: tuple(w for w in cls[h]["words"] if w not in common) for h in q_cols}
        if len(q_cols) > 1 and len(set(names.values())) != len(q_cols):
            raise LogImportError("cannot tell the joints of the position columns apart "
                                 f"({', '.join(q_cols)}): give a mapping")
        joint_names = list(names.values())
        for h, c in cls.items():
            if c["role"] == "q":
                key = names[h]
            else:
                found = [n for n in joint_names if _contains(c["words"], n)]
                if len(joint_names) == 1:
                    found = joint_names
                if not found:
                    ignored.append(h)
                    continue
                key = max(found, key=len)
            roles.setdefault(c["role"], {})
            if key in roles[c["role"]]:
                raise LogImportError(f"columns '{roles[c['role']][key]}' and '{h}' both look like {c['role']} of "
                                     f"joint {'_'.join(key) or '1'}: give a mapping")
            roles[c["role"]][key] = h
    units = {c["role"]: c["unit"] for c in cls.values() if c["unit"]}
    if tcol:
        tu = [w for w in _words(tcol) if w in _TIME_SCALE]
        if tu:
            units["t"] = tu[-1]
    return tcol, roles, ignored, units


def _contains(words: Tuple[str, ...], name: Tuple[str, ...]) -> bool:
    if not name:
        return False
    n = len(name)
    return any(words[i:i + n] == name for i in range(len(words) - n + 1))


def _interp(t: np.ndarray, x: np.ndarray, col: str) -> np.ndarray:
    """Fill empty cells (merged topics at different rates) by interpolation over time."""
    ok = np.isfinite(x)
    if ok.all():
        return x
    if ok.sum() < 2:
        raise LogImportError(f"column '{col}' has fewer than 2 numeric values")
    return np.interp(t, t[ok], x[ok])


def read_csv(path, mapping: Optional[Dict[str, object]] = None, angles: str = "auto", time_unit: str = "auto",
             rate_hz: Optional[float] = None) -> Tuple[LogData, dict]:
    """Read a CSV / TSV control-loop log from another tool. Returns (LogData, report); the report says which column
    became which signal, the units used, what was derived and what is missing. Check it.

    mapping: replaces the name-based detection. {"t": "time", "q": [col per joint], "q_ref": [...], "dq": [...],
        "dq_ref": [...], "tau": [...], "tau_ff": [...], "kp": [...], "err": [...]} (lists in joint order; "q" and
        "q_ref" or "err" are required; "t" is detected when left out).
    angles: "rad", "deg" or "auto" (a deg / rad word in the column names, else degrees when a position exceeds
        6.8 in magnitude). Applies to positions and velocities.
    time_unit: "s", "ms", "us", "ns" or "auto" (a unit word in the time column's name, else from the spacing).
    rate_hz: for a file without a time column: the sample rate.
    """
    path = Path(path)
    if not path.exists():
        raise LogImportError(f"no file {path}")
    header, delim = _sniff(path)
    if header[:3] == ["t", "state", "motion"] and not mapping:  # already a robotune log
        log = LogData.load(path)
        return log, {"source": str(path), "rows": len(log.t), "format": "robotune", "joints": log.dof,
                     "missing": [], "derived": []}
    if mapping:
        cols = {}
        for role, v in mapping.items():
            if role != "t" and role not in ROLES:
                raise LogImportError(f"unknown signal '{role}' in the mapping. Known: t, {', '.join(ROLES)}")
            vs = [v] if isinstance(v, str) else list(v)
            missing = [c for c in vs if c not in header]
            if missing:
                raise LogImportError(f"no column(s) {missing} in {path.name}. Columns: {', '.join(header)}")
            cols[role] = vs
        tcol = cols.pop("t", [None])[0]
        if tcol is None:
            tcol, _, _, _ = _detect([h for h in header if not any(h in v for v in cols.values())])
        if "q" not in cols:
            raise LogImportError("the mapping needs 'q': the measured position column of each joint")
        n = len(cols["q"])
        for role, v in cols.items():
            if len(v) != n:
                raise LogImportError(f"mapping '{role}' has {len(v)} columns, 'q' has {n}: one per joint")
        roles = {role: dict(enumerate(v)) for role, v in cols.items()}
        joint_keys = list(range(n))
        used = {c for v in cols.values() for c in v} | ({tcol} if tcol else set())
        ignored = [h for h in header if h not in used]
        units = {}
    else:
        tcol, roles, ignored, units = _detect(header)
        if "q" not in roles:
            raise LogImportError(f"no measured position columns found in {path.name} (columns: {', '.join(header)}). "
                                 "Name them like q1, joint1_pos, or give a mapping {'q': [...], 'q_ref': [...]}")
        joint_keys = list(roles["q"])  # file order for named joints
        if all(isinstance(k, int) for k in joint_keys):
            joint_keys.sort()
    if "q_ref" not in roles and "err" not in roles:
        found = {r: list(v.values()) for r, v in roles.items()}
        raise LogImportError(f"no reference position (setpoint / target / error) columns found in {path.name}: the "
                             f"tracking analysis needs one per joint. Recognised: {found}. Unrecognised: {ignored}. "
                             "Give a mapping, e.g. {'q_ref': ['target1', 'target2', ...]}")

    raw = np.genfromtxt(path, delimiter=None if delim == " " else delim, skip_header=1, dtype=float,
                        invalid_raise=False, ndmin=2, usecols=None)
    if raw.size == 0:
        raise LogImportError(f"{path} has no numeric rows")
    if raw.shape[1] < len(header):
        raw = np.pad(raw, ((0, 0), (0, len(header) - raw.shape[1])), constant_values=np.nan)
    col = {h: raw[:, i] for i, h in enumerate(header)}

    # ---- time
    report: dict = {"source": str(path), "rows": int(raw.shape[0])}
    if tcol is not None:
        t = col[tcol].astype(float)
        keep = np.isfinite(t)
        if keep.sum() < 2:
            raise LogImportError(f"time column '{tcol}' has fewer than 2 numeric values")
        unit = time_unit if time_unit != "auto" else units.get("t")
        dts = np.diff(np.unique(t[keep]))
        dt = float(np.median(dts)) if len(dts) else 0.0
        how = "named" if unit else "from the sample spacing"
        if not unit:
            unit = "ns" if dt >= 1e5 else "us" if dt >= 100 else "ms" if dt >= 0.5 else "s"
        if unit not in _TIME_SCALE:
            raise LogImportError(f"time_unit must be one of {list(_TIME_SCALE)} or auto")
        t = t * _TIME_SCALE[unit]
        report["time"] = {"column": tcol, "unit": unit, "unit_detected": how if time_unit == "auto" else "given"}
    else:
        if not rate_hz:
            raise LogImportError(f"no time column found in {path.name} (columns: {', '.join(header)}): name it "
                                 "t / time / timestamp, map it as {'t': '<column>'}, or give rate_hz")
        t = np.arange(raw.shape[0]) / float(rate_hz)
        keep = np.ones(len(t), bool)
        report["time"] = {"column": None, "rate_hz": float(rate_hz)}
    order = np.argsort(t[keep], kind="stable")
    rows = np.flatnonzero(keep)[order]
    t = t[rows]
    t = t - t[0]
    if t[-1] <= 0:
        raise LogImportError("the log spans no time")

    # ---- signals
    n = len(joint_keys)
    sig: Dict[str, np.ndarray] = {}
    mapped: Dict[str, List[Optional[str]]] = {}
    for role in ROLES:
        if role not in roles:
            continue
        arr = np.full((len(t), n), np.nan)
        names = []
        for k, key in enumerate(joint_keys):
            c = roles[role].get(key)
            names.append(c)
            if c is not None:
                arr[:, k] = _interp(t, col[c][rows].astype(float), c)
        if np.isnan(arr).all(axis=0).any() and role in ("q", "q_ref"):
            lost = [_label(joint_keys[k]) for k in range(n) if np.isnan(arr[:, k]).all()]
            raise LogImportError(f"no {role} column for joint(s) {lost}: give a mapping")
        sig[role] = arr
        mapped[role] = names
    derived = []
    if "q_ref" not in sig:
        sig["q_ref"] = sig["q"] + sig["err"]
        derived.append("q_ref (q + err)")

    # ---- angle unit
    hint = units.get("q") or units.get("q_ref")
    if angles == "auto":
        if hint in ("deg", "degree", "degrees", "degs"):
            angles, how = "deg", "named"
        elif hint in ("rad", "rads"):
            angles, how = "rad", "named"
        else:
            big = float(np.nanmax(np.abs(sig["q"])))
            angles = "deg" if big > 6.8 else "rad"
            how = (f"positions reach {big:.3g}, too large for radians" if angles == "deg" else
                   f"assumed: positions stay within {big:.3g} - pass angles='deg' if they are degrees")
    elif angles in ("rad", "deg"):
        how = "given"
    else:
        raise LogImportError("angles must be 'rad', 'deg' or 'auto'")
    if angles == "deg":
        for r in ("q", "q_ref", "dq", "dq_ref"):
            if r in sig:
                sig[r] = np.radians(sig[r])
    report["angles"] = {"unit": angles, "how": how}

    if "dq_ref" not in sig:
        sig["dq_ref"] = np.gradient(sig["q_ref"], t, axis=0)
        derived.append("dq_ref (from q_ref)")
    missing = [s for s in SIGNALS if s not in sig]
    for s in missing:
        sig[s] = np.full((len(t), n), np.nan)
    labels = [_label(k) for k in joint_keys]
    report.update({"joints": labels, "columns": {r: v for r, v in mapped.items()}, "derived": derived,
                   "missing": missing, "ignored": ignored,
                   "rate_hz": round(float((len(t) - 1) / t[-1]), 1)})
    meta = {"name": path.stem, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "mode": "imported", "dof": n,
            "joint_names": labels, "imported": report}
    enabled = STATES.index("ENABLED")
    log = LogData(t=t, state=np.full(len(t), enabled), motion=np.full(len(t), MOTIONS.index("NONE")),
                  gripper_width=np.full(len(t), np.nan), meta=meta, **{s: sig[s] for s in SIGNALS})
    return log, report


def _label(key) -> str:
    if key is None:
        return "1"
    if isinstance(key, tuple):
        return "_".join(key) or "1"
    return str(key)


def import_csv(path, directory, name: Optional[str] = None, **kw) -> Tuple[str, LogData, dict]:
    """read_csv, then store the result in a sessions directory as <name>.csv + .json (never overwriting), so
    it can be analysed, compared and plotted like a recording. Returns (session name, log, report)."""
    log, report = read_csv(path, **kw)
    directory = Path(directory)
    name = name or Path(path).stem
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).lstrip(".") or "imported"
    base, k = name, 2
    while (directory / f"{name}.csv").exists():
        name, k = f"{base}-{k}", k + 1
    log.meta["name"] = name
    log.save(directory / f"{name}.csv")
    return name, log, report
