# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Diagnostic plotting for control-loop logs: annotated multi-panel PNGs and standalone interactive HTML."""
from __future__ import annotations

import html
import io
import json
from typing import Dict, List, Optional, Sequence

import numpy as np

from .analysis import FAULT, _runs, analyze, compare
from .data import STATES, LogData


def _resolve_joints(log: LogData, joints: Optional[Sequence[int]], default_limit: Optional[int] = None) -> List[int]:
    if joints is None:
        exp = (log.meta.get("experiment") or {}).get("joints")
        if exp:
            out = [int(j) for j in exp]
        else:
            n = min(log.dof, default_limit) if default_limit else log.dof
            out = list(range(1, n + 1))
    else:
        out = [int(j) for j in joints]
    if not out or len(out) > 8:
        raise ValueError("give 1-8 joints")
    for j in out:
        if not 1 <= j <= log.dof:
            raise ValueError(f"joints are numbered 1..{log.dof}")
    return out


def _finite_arr(a: np.ndarray) -> bool:
    return bool(np.isfinite(a).any())


def _safe_list(arr: np.ndarray, scale: float = 1.0, digits: int = 4) -> List[Optional[float]]:
    out: List[Optional[float]] = []
    for x in arr:
        v = float(x) * scale
        out.append(round(v, digits) if np.isfinite(v) else None)
    return out


def _mark_faults(ax, log: LogData):
    mask = np.isin(log.state, FAULT)
    for a, b in _runs(mask):
        t0, t1 = float(log.t[a]), float(log.t[max(b - 1, a)])
        if t1 > t0:
            ax.axvspan(t0, t1, color="#dc2626", alpha=0.12)
        ax.axvline(t0, color="#dc2626", ls="--", lw=1.0, alpha=0.8)


def _plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover
        raise ValueError("matplotlib is required for PNG plots (pip install matplotlib)") from e
    return plt


def plot_png(log: LogData, signals: Optional[Sequence[str]] = None, joints: Optional[Sequence[int]] = None,
             t0: Optional[float] = None, t1: Optional[float] = None) -> bytes:
    """Render an annotated PNG figure: multi-panel PID view for default signals, or custom signal subplots."""
    plt = _plt()
    d = log.slice(t0, t1)
    js = _resolve_joints(d, joints)
    sigs = list(signals) if signals is not None else ["q", "q_ref"]
    custom = signals is not None and sigs != ["q", "q_ref"]
    if custom:
        fig, axes = plt.subplots(len(js), 1, figsize=(8.5, 2.3 * len(js)), sharex=True, squeeze=False)
        for ax, j in zip(axes[:, 0], js):
            for s in sigs:
                y = d.signal(s)[:, j - 1]
                ang = s in ("q", "q_ref", "dq", "dq_ref", "err")
                ax.plot(d.t, np.degrees(y) if ang else y, label=s + (" (deg)" if ang else ""), lw=1.2)
            _mark_faults(ax, d)
            ax.set_ylabel(f"J{j}")
            ax.grid(alpha=0.25)
            ax.legend(loc="upper right", fontsize=7)
        axes[-1, 0].set_xlabel("t (s)")
        fig.suptitle(f"{d.meta.get('name', '')}  rev {d.meta.get('revision', '?')}", fontsize=9)
        return _save_png(plt, fig)

    analysis = analyze(d, js)
    has_tau = any(_finite_arr(d.tau[:, j - 1]) for j in js)
    has_dq = any(_finite_arr(d.dq[:, j - 1]) for j in js)
    if len(js) <= 2:
        rows = 3 if (has_tau or has_dq) else 2
        cols = len(js)
        fig, axes = plt.subplots(rows, cols, figsize=(5.8 * cols + 1.4, 2.25 * rows + 0.6), sharex=True, squeeze=False)
        for col, j in enumerate(js):
            i = j - 1
            m = analysis["joints"][f"j{j}"]
            diag = m.get("diagnosis") or {}
            ax_q, ax_e = axes[0, col], axes[1, col]
            q_deg, qr_deg = np.degrees(d.q[:, i]), np.degrees(d.q_ref[:, i])
            ax_q.plot(d.t, qr_deg, "k--", lw=1.0, alpha=0.7, label="q_ref")
            ax_q.plot(d.t, q_deg, color="#2563eb", lw=1.4, label="q")
            for st in m.get("steps") or []:
                idx_after = np.flatnonzero(d.t >= st["t_s"])
                if len(idx_after) and abs(st["travel_deg"]) > 0:
                    tgt_deg = float(qr_deg[min(idx_after[0] + int(0.05 * max(d.rate_hz, 1)), len(qr_deg) - 1)])
                    band_deg = max(0.02 * abs(st["travel_deg"]), 0.06)
                    ax_q.axhspan(tgt_deg - band_deg, tgt_deg + band_deg, color="#2563eb", alpha=0.06)
            if diag.get("overshoot") and len(d.t):
                # Highlight worst overshoot deviation when reference is settled while enabled.
                mv = np.abs(d.dq_ref[:, i]) > 1e-4
                post = np.flatnonzero(~mv & np.isin(d.state, (2, 3)))
                if len(post):
                    pk = post[int(np.argmax(np.abs(d.err[post, i])))]
                    ax_q.plot(d.t[pk], q_deg[pk], "o", color="#ea580c", ms=4.5, label=f"overshoot {m['overshoot_pct']}%")
            _mark_faults(ax_q, d)
            regime = diag.get("regime", "")
            ax_q.set_title(f"J{j} [{regime}]" if regime else f"J{j}", fontsize=9.5)
            ax_q.set_ylabel("angle (deg)")
            ax_q.grid(alpha=0.25)
            ax_q.legend(loc="upper right", fontsize=7)

            ax_e.plot(d.t, d.err[:, i] * 1e3, color="#ea580c", lw=1.2, label="err")
            ax_e.axhline(0, color="k", lw=0.6, alpha=0.5)
            _mark_faults(ax_e, d)
            ax_e.set_ylabel("err (mrad)")
            ax_e.grid(alpha=0.25)

            if rows == 3:
                ax_t = axes[2, col]
                if _finite_arr(d.tau[:, i]):
                    ax_t.plot(d.t, d.tau[:, i], color="#0f766e", lw=1.2, label="tau")
                    if _finite_arr(d.tau_ff[:, i]):
                        ax_t.plot(d.t, d.tau_ff[:, i], color="#6b7280", ls="--", lw=1.0, label="tau_ff")
                        ax_t.plot(d.t, d.tau_pd[:, i], color="#7c3aed", lw=1.0, alpha=0.85, label="tau_pd")
                    ax_t.set_ylabel("torque (N*m)")
                else:
                    if _finite_arr(d.dq_ref[:, i]):
                        ax_t.plot(d.t, np.degrees(d.dq_ref[:, i]), "k--", lw=0.9, label="dq_ref")
                    ax_t.plot(d.t, np.degrees(d.dq[:, i]), color="#0f766e", lw=1.2, label="dq")
                    ax_t.set_ylabel("vel (deg/s)")
                _mark_faults(ax_t, d)
                ax_t.grid(alpha=0.25)
                ax_t.legend(loc="upper right", fontsize=7)
            axes[-1, col].set_xlabel("t (s)")
    else:
        fig, axes = plt.subplots(len(js), 2, figsize=(10.5, 2.0 * len(js) + 0.5), sharex=True, squeeze=False)
        for row, j in enumerate(js):
            i = j - 1
            axes[row, 0].plot(d.t, np.degrees(d.q_ref[:, i]), "k--", lw=0.9, label="q_ref")
            axes[row, 0].plot(d.t, np.degrees(d.q[:, i]), color="#2563eb", lw=1.2, label="q")
            axes[row, 0].set_ylabel(f"J{j} (deg)")
            axes[row, 1].plot(d.t, d.err[:, i] * 1e3, color="#ea580c", lw=1.1, label="err (mrad)")
            axes[row, 1].axhline(0, color="k", lw=0.5, alpha=0.5)
            for ax in axes[row]:
                _mark_faults(ax, d)
                ax.grid(alpha=0.25)
                ax.legend(loc="upper right", fontsize=7)
        axes[-1, 0].set_xlabel("t (s)")
        axes[-1, 1].set_xlabel("t (s)")
    fig.suptitle(f"{d.meta.get('name', '')}  rev {d.meta.get('revision', '?')}", fontsize=9.5)
    return _save_png(plt, fig)


def plot_compare_png(log_a: LogData, log_b: LogData, joints: Optional[Sequence[int]] = None,
                     label_a: Optional[str] = None, label_b: Optional[str] = None,
                     t0: Optional[float] = None, t1: Optional[float] = None) -> bytes:
    """Render a before/after overlay PNG comparing two logs across Position and Tracking Error."""
    plt = _plt()
    da, db = log_a.slice(t0, t1), log_b.slice(t0, t1)
    js = _resolve_joints(db, joints)
    la = label_a or str(da.meta.get("name") or f"rev {da.meta.get('revision', 'A')}")
    lb = label_b or str(db.meta.get("name") or f"rev {db.meta.get('revision', 'B')}")
    ra, rb = analyze(da, js), analyze(db, js)
    cmp = compare(ra, rb)
    fig, axes = plt.subplots(2, len(js), figsize=(5.5 * len(js) + 1.4, 4.6), sharex=True, squeeze=False)
    for col, j in enumerate(js):
        i = j - 1
        ax_q, ax_e = axes[0, col], axes[1, col]
        ax_q.plot(db.t, np.degrees(db.q_ref[:, i]), "k--", lw=0.9, alpha=0.7, label="q_ref")
        ax_q.plot(da.t, np.degrees(da.q[:, i]), color="#9ca3af", lw=1.3, label=la)
        ax_q.plot(db.t, np.degrees(db.q[:, i]), color="#2563eb", lw=1.5, label=lb)
        ax_e.plot(da.t, da.err[:, i] * 1e3, color="#9ca3af", lw=1.2, label=la)
        ax_e.plot(db.t, db.err[:, i] * 1e3, color="#2563eb", lw=1.4, label=lb)
        ax_e.axhline(0, color="k", lw=0.5, alpha=0.5)
        rms = (cmp.get(f"j{j}") or {}).get("track_rms_mrad")
        t_txt = f"J{j} (RMS {rms['a']:g} -> {rms['b']:g} mrad)" if rms else f"J{j}"
        ax_q.set_title(t_txt, fontsize=9)
        ax_q.set_ylabel("angle (deg)")
        ax_e.set_ylabel("err (mrad)")
        ax_e.set_xlabel("t (s)")
        for ax in (ax_q, ax_e):
            _mark_faults(ax, db)
            ax.grid(alpha=0.25)
            ax.legend(loc="upper right", fontsize=7)
    fig.suptitle(f"Comparison: {la} vs {lb}", fontsize=9.5)
    return _save_png(plt, fig)


def _save_png(plt, fig) -> bytes:
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    return buf.getvalue()


def _pack_log(log: LogData, joints: List[int]) -> dict:
    d = log.downsample(1000)
    out: Dict[str, object] = {
        "t": _safe_list(d.t, 1.0, 4),
        "faults": [{"t0": float(d.t[a]), "t1": float(d.t[max(b - 1, a)]), "state": STATES[d.state[a]]}
                   for a, b in _runs(np.isin(d.state, FAULT))],
        "joints": {},
    }
    for j in joints:
        i = j - 1
        jd: Dict[str, object] = {
            "q": _safe_list(d.q[:, i], 180.0 / np.pi),
            "q_ref": _safe_list(d.q_ref[:, i], 180.0 / np.pi),
            "err": _safe_list(d.err[:, i], 1e3),
        }
        if _finite_arr(d.dq[:, i]):
            jd["dq"] = _safe_list(d.dq[:, i], 180.0 / np.pi)
            if _finite_arr(d.dq_ref[:, i]):
                jd["dq_ref"] = _safe_list(d.dq_ref[:, i], 180.0 / np.pi)
        if _finite_arr(d.tau[:, i]):
            jd["tau"] = _safe_list(d.tau[:, i])
            if _finite_arr(d.tau_ff[:, i]):
                jd["tau_ff"] = _safe_list(d.tau_ff[:, i])
                jd["tau_pd"] = _safe_list(d.tau_pd[:, i])
        out["joints"][str(j)] = jd  # type: ignore[index]
    return out


def render_html(log: LogData, analysis: Optional[dict] = None, joints: Optional[Sequence[int]] = None,
                compare_log: Optional[LogData] = None, compare_analysis: Optional[dict] = None,
                title: Optional[str] = None, label_a: Optional[str] = None,
                label_b: Optional[str] = None) -> str:
    """Build a self-contained, zero-dependency interactive HTML diagnostic report for a log (or comparison)."""
    js = _resolve_joints(log, joints)
    a = analysis or analyze(log, js)
    b_ana = (compare_analysis or analyze(compare_log, js)) if compare_log is not None else None
    ttl = html.escape(title or str(log.meta.get("name") or "robotune log"))
    payload = {
        "joints": js,
        "analysis": a,
        "compare_analysis": b_ana,
        "label_a": label_a or str(log.meta.get("name") or "session"),
        "label_b": label_b or (str(compare_log.meta.get("name") or "compare") if compare_log is not None else None),
        "primary": _pack_log(log, js),
        "secondary": _pack_log(compare_log, js) if compare_log is not None else None,
    }
    blob = json.dumps(payload, allow_nan=False).replace("</", "<\\/")
    return _HTML_TEMPLATE.replace("__TITLE__", ttl).replace("__DATA__", blob)


_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>__TITLE__ — robotune</title>
<style>
  :root { --bg:#faf9f6; --card:#fff; --ink:#18181b; --muted:#71717a; --line:#e4e4e7; --blue:#2563eb; --orange:#ea580c; --teal:#0f766e; --violet:#7c3aed; --red:#dc2626; }
  * { box-sizing:border-box; }
  body { margin:0; padding:20px 24px 36px; background:var(--bg); color:var(--ink); font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }
  .wrap { max-width:1180px; margin:0 auto; }
  header { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; margin-bottom:14px; }
  h1 { font-size:19px; margin:0; font-weight:700; }
  .meta { color:var(--muted); font-size:12.5px; margin-top:2px; }
  .controls { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
  button { background:var(--card); border:1px solid #d4d4d8; border-radius:8px; padding:6px 11px; font-size:12.5px; font-weight:600; cursor:pointer; color:var(--ink); }
  button.active { background:var(--blue); color:#fff; border-color:var(--blue); }
  .summary { display:grid; grid-template-columns:1.1fr 1.3fr; gap:12px; margin-bottom:14px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 14px; }
  .badges { display:flex; flex-wrap:wrap; gap:6px; margin-bottom:8px; }
  .pill { font-size:11.5px; font-weight:700; padding:2px 8px; border-radius:999px; background:#eff6ff; color:#1d4ed8; }
  .pill.warn { background:#fff7ed; color:#c2410c; }
  .pill.ok { background:#ecfdf5; color:#047857; }
  .pill.err { background:#fef2f2; color:#b91c1c; }
  .metrics { display:grid; grid-template-columns:repeat(auto-fill,minmax(130px,1fr)); gap:8px; }
  .metric .k { color:var(--muted); font-size:11px; }
  .metric .v { font-weight:700; font-size:13.5px; font-variant-numeric:tabular-nums; }
  ul.obs { margin:0; padding-left:18px; font-size:12.8px; color:#3f3f46; }
  .plots { display:flex; flex-direction:column; gap:10px; }
  .plot-card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:10px 12px; position:relative; }
  .plot-head { display:flex; justify-content:space-between; align-items:center; font-size:12px; margin-bottom:4px; }
  .plot-title { font-weight:700; }
  .readout { font-family:"SF Mono",Menlo,monospace; font-size:11.5px; color:var(--muted); }
  canvas { width:100%; height:170px; display:block; cursor:crosshair; }
  @media (max-width:800px) { .summary { grid-template-columns:1fr; } }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>__TITLE__</h1>
      <div class="meta" id="meta"></div>
    </div>
    <div class="controls" id="controls"></div>
  </header>
  <div class="summary">
    <div class="card"><div class="badges" id="badges"></div><div class="metrics" id="metrics"></div></div>
    <div class="card"><div style="font-weight:700;font-size:12.5px;margin-bottom:6px">Diagnostics &amp; Observations</div><ul class="obs" id="obs"></ul></div>
  </div>
  <div class="plots" id="plots"></div>
</div>
<script>
const D = __DATA__;
let curJoint = D.joints[0];
let xRange = null;
let hoverX = null;
let dragStart = null;

function fmt(v, d=2) { return v === null || v === undefined ? "-" : Number(v).toFixed(d); }
function interp(xs, ys, x) {
  if (!xs.length) return null;
  let lo = 0, hi = xs.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (xs[m] <= x) lo = m; else hi = m; }
  return ys[lo];
}
function renderMeta() {
  const a = D.analysis;
  const f = (a.faults || []).length ? `${a.faults.length} fault(s)` : "no faults";
  const cmp = D.secondary ? ` vs ${D.label_b}` : "";
  document.getElementById("meta").textContent = `${D.label_a}${cmp} · ${a.duration_s}s · ${a.samples} samples @ ${a.rate_hz} Hz · ${f}`;
}
function renderControls() {
  const c = document.getElementById("controls");
  c.innerHTML = "";
  D.joints.forEach(j => {
    const b = document.createElement("button");
    b.textContent = "J" + j;
    if (j === curJoint) b.className = "active";
    b.onclick = () => { curJoint = j; renderAll(); };
    c.appendChild(b);
  });
  const r = document.createElement("button");
  r.textContent = "Reset Zoom";
  r.onclick = () => { xRange = null; drawPlots(); };
  c.appendChild(r);
}
function renderSummary() {
  const m = D.analysis.joints["j" + curJoint] || {};
  const diag = m.diagnosis || {};
  const badges = document.getElementById("badges");
  badges.innerHTML = "";
  const addPill = (txt, cls="") => { const s = document.createElement("span"); s.className = "pill " + cls; s.textContent = txt; badges.appendChild(s); };
  const r = diag.regime || "unknown";
  addPill(r, r === "well_damped" ? "ok" : (r === "faulted" || r === "chatter" || r === "saturated" ? "err" : "warn"));
  if (diag.damping_ratio !== null && diag.damping_ratio !== undefined) addPill(`zeta~${diag.damping_ratio}`);
  if (diag.ringing_hz) addPill(`ringing ${diag.ringing_hz} Hz`, "warn");
  if (diag.direction_asymmetry) addPill("+/- asymmetric", "warn");
  if (diag.model_mismatch) addPill("model mismatch", "warn");

  const items = [
    ["Track RMS (moving)", m.track_rms_moving_mrad ?? m.track_rms_mrad, "mrad"],
    ["Track Max", m.track_max_mrad, "mrad"],
    ["Overshoot", m.overshoot_pct, "%"],
    ["Undershoot", m.undershoot_pct, "%"],
    ["Rise Time", m.rise_ms, "ms"],
    ["Settle Time", m.settle_ms, "ms"],
    ["Oscillations", m.oscillations, ""],
    ["Rest Err", m.rest_err_mean_mrad, "mrad"],
    ["Rest Noise", m.rest_vel_noise_mrad_s, "mrad/s"],
    ["Rest PD", m.rest_tau_pd_mean_nm, "N*m"],
  ];
  const mb = D.compare_analysis ? ((D.compare_analysis.joints || {})["j" + curJoint] || {}) : null;
  document.getElementById("metrics").innerHTML = items.filter(([,v]) => v !== undefined && v !== null).map(([k, v, u]) => {
    const kMap = {"Track RMS (moving)": m.track_rms_moving_mrad != null ? "track_rms_moving_mrad" : "track_rms_mrad","Track Max":"track_max_mrad","Overshoot":"overshoot_pct","Undershoot":"undershoot_pct","Rise Time":"rise_ms","Settle Time":"settle_ms","Oscillations":"oscillations","Rest Err":"rest_err_mean_mrad","Rest Noise":"rest_vel_noise_mrad_s","Rest PD":"rest_tau_pd_mean_nm"}[k];
    const vb = mb ? mb[kMap] : null;
    const valTxt = vb !== undefined && vb !== null ? `${v} -> ${vb} ${u}` : `${v} ${u}`;
    return `<div class="metric"><div class="k">${k}</div><div class="v">${valTxt}</div></div>`;
  }).join("");
  const obs = (D.analysis.observations || []).filter(o => !o.startsWith("J") || o.startsWith("J" + curJoint + ":"));
  document.getElementById("obs").innerHTML = obs.map(o => `<li>${o.replace(/</g, "&lt;")}</li>`).join("") || "<li>No observations</li>";
}
function activeSpecs() {
  const ja = D.primary.joints[String(curJoint)] || {};
  const jb = D.secondary ? (D.secondary.joints[String(curJoint)] || {}) : null;
  const specs = [
    { id: "pos", title: "Position (deg)", series: [
      { label: "q_ref", log: D.primary, arr: ja.q_ref, color: "#18181b", dash: [4,3] },
      { label: D.label_a, log: D.primary, arr: ja.q, color: jb ? "#9ca3af" : "#2563eb" },
      ...(jb ? [{ label: D.label_b, log: D.secondary, arr: jb.q, color: "#2563eb" }] : [])
    ]},
    { id: "err", title: "Tracking Error (mrad)", zero: true, series: [
      { label: D.label_a, log: D.primary, arr: ja.err, color: jb ? "#9ca3af" : "#ea580c" },
      ...(jb ? [{ label: D.label_b, log: D.secondary, arr: jb.err, color: "#2563eb" }] : [])
    ]},
  ];
  if (ja.dq) specs.push({ id: "vel", title: "Velocity (deg/s)", zero: true, series: [
    ...(ja.dq_ref ? [{ label: "dq_ref", log: D.primary, arr: ja.dq_ref, color: "#18181b", dash: [4,3] }] : []),
    { label: "dq", log: D.primary, arr: ja.dq, color: "#0f766e" }
  ]});
  if (ja.tau) specs.push({ id: "tau", title: "Torque (N*m)", zero: true, series: [
    { label: "tau", log: D.primary, arr: ja.tau, color: "#0f766e" },
    ...(ja.tau_ff ? [{ label: "tau_ff", log: D.primary, arr: ja.tau_ff, color: "#6b7280", dash: [4,3] },
                     { label: "tau_pd", log: D.primary, arr: ja.tau_pd, color: "#7c3aed" }] : [])
  ]});
  return specs;
}
function drawPlots() {
  const specs = activeSpecs();
  const host = document.getElementById("plots");
  if (host.dataset.key !== `${curJoint}:${specs.map(s=>s.id).join(",")}`) {
    host.dataset.key = `${curJoint}:${specs.map(s=>s.id).join(",")}`;
    host.innerHTML = specs.map(s => `<div class="plot-card"><div class="plot-head"><span class="plot-title">${s.title}</span><span class="readout" id="ro-${s.id}"></span></div><canvas id="cv-${s.id}"></canvas></div>`).join("");
    specs.forEach(s => bindCanvas(document.getElementById("cv-" + s.id)));
  }
  const tAll = D.primary.t.concat(D.secondary ? D.secondary.t : []);
  const xmin = xRange ? xRange[0] : Math.min(...tAll), xmax = xRange ? xRange[1] : Math.max(...tAll, 1e-3);
  const pad = { l: 52, r: 14, t: 10, b: 22 };
  specs.forEach(s => {
    const cv = document.getElementById("cv-" + s.id);
    const dpr = window.devicePixelRatio || 1;
    const w = cv.clientWidth, h = cv.clientHeight;
    cv.width = w * dpr; cv.height = h * dpr;
    const ctx = cv.getContext("2d");
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);
    let vals = [];
    s.series.forEach(sr => sr.log.t.forEach((tx, idx) => { const y = sr.arr[idx]; if (tx >= xmin && tx <= xmax && y !== null) vals.push(y); }));
    if (s.zero) vals.push(0);
    if (!vals.length) vals = [-1, 1];
    let ymin = Math.min(...vals), ymax = Math.max(...vals);
    if (ymax - ymin < 1e-6) { ymin -= 1; ymax += 1; } else { const g = (ymax - ymin) * 0.08; ymin -= g; ymax += g; }
    const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
    const sx = x => pad.l + (x - xmin) / Math.max(xmax - xmin, 1e-6) * pw;
    const sy = y => pad.t + (1 - (y - ymin) / (ymax - ymin)) * ph;
    ctx.strokeStyle = "#f4f4f5"; ctx.lineWidth = 1;
    for (let k = 0; k <= 4; k++) { const yy = pad.t + ph * k / 4; ctx.beginPath(); ctx.moveTo(pad.l, yy); ctx.lineTo(w - pad.r, yy); ctx.stroke(); }
    ctx.fillStyle = "#71717a"; ctx.font = "11px monospace"; ctx.textAlign = "right";
    for (let k = 0; k <= 4; k++) { const v = ymax - (ymax - ymin) * k / 4; ctx.fillText(fmt(v, Math.abs(ymax - ymin) < 5 ? 2 : 1), pad.l - 6, pad.t + ph * k / 4 + 4); }
    ctx.textAlign = "center";
    for (let k = 0; k <= 5; k++) { const tv = xmin + (xmax - xmin) * k / 5; ctx.fillText(fmt(tv, 2) + "s", sx(tv), h - 5); }
    if (s.zero && ymin <= 0 && ymax >= 0) { ctx.strokeStyle = "#d4d4d8"; ctx.beginPath(); ctx.moveTo(pad.l, sy(0)); ctx.lineTo(w - pad.r, sy(0)); ctx.stroke(); }
    (D.primary.faults || []).forEach(f => {
      ctx.fillStyle = "rgba(220,38,38,0.12)";
      ctx.fillRect(sx(Math.max(f.t0, xmin)), pad.t, Math.max(2, sx(Math.min(f.t1, xmax)) - sx(Math.max(f.t0, xmin))), ph);
    });
    s.series.forEach(sr => {
      ctx.save(); ctx.strokeStyle = sr.color; ctx.lineWidth = 1.6; if (sr.dash) ctx.setLineDash(sr.dash);
      ctx.beginPath(); let open = false;
      sr.log.t.forEach((tx, idx) => {
        const y = sr.arr[idx];
        if (tx < xmin || tx > xmax || y === null) { open = false; return; }
        if (!open) { ctx.moveTo(sx(tx), sy(y)); open = true; } else ctx.lineTo(sx(tx), sy(y));
      });
      ctx.stroke(); ctx.restore();
    });
    const ro = document.getElementById("ro-" + s.id);
    if (hoverX !== null && hoverX >= xmin && hoverX <= xmax) {
      ctx.strokeStyle = "#a1a1aa"; ctx.setLineDash([2,2]); ctx.beginPath(); ctx.moveTo(sx(hoverX), pad.t); ctx.lineTo(sx(hoverX), pad.t + ph); ctx.stroke(); ctx.setLineDash([]);
      ro.textContent = `t=${fmt(hoverX,3)}s  ` + s.series.map(sr => `${sr.label}=${fmt(interp(sr.log.t, sr.arr, hoverX), 2)}`).join("  ");
    } else {
      ro.textContent = s.series.map(sr => sr.label).join(" · ");
    }
    if (dragStart !== null && hoverX !== null) {
      const a = Math.min(dragStart, hoverX), b = Math.max(dragStart, hoverX);
      ctx.fillStyle = "rgba(37,99,235,0.12)"; ctx.fillRect(sx(a), pad.t, sx(b) - sx(a), ph);
    }
  });
}
function bindCanvas(cv) {
  const xAt = ev => {
    const rect = cv.getBoundingClientRect();
    const tAll = D.primary.t;
    const xmin = xRange ? xRange[0] : (tAll[0] ?? 0), xmax = xRange ? xRange[1] : (tAll[tAll.length - 1] ?? 1);
    return xmin + Math.max(0, Math.min(1, (ev.clientX - rect.left - 52) / Math.max(rect.width - 66, 1))) * (xmax - xmin);
  };
  cv.onmousemove = ev => { hoverX = xAt(ev); drawPlots(); };
  cv.onmouseleave = () => { hoverX = null; dragStart = null; drawPlots(); };
  cv.onmousedown = ev => { dragStart = xAt(ev); };
  cv.onmouseup = ev => { const end = xAt(ev); if (dragStart !== null && Math.abs(end - dragStart) > 0.02) xRange = [Math.min(dragStart, end), Math.max(dragStart, end)]; dragStart = null; drawPlots(); };
  cv.ondblclick = () => { xRange = null; drawPlots(); };
}
function renderAll() { renderMeta(); renderControls(); renderSummary(); drawPlots(); }
window.addEventListener("resize", drawPlots);
renderAll();
</script>
</body>
</html>
"""
