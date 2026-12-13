# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Docs figure: a parameter search on the simulator with real-arm imperfections (--sim-realistic), shown as the
J2 step response before / after and the best-cost curve.

    python tools/make_tuning_figure.py --out docs/img/tuning_search.png [--budget 16]
"""
import argparse
import tempfile
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from robotune import Arm  # noqa: E402
from robotune.tuning import Tuner  # noqa: E402
from robotune.tuning.experiments import REALISTIC_PAYLOAD, REALISTIC_SIM  # noqa: E402

EXP = {"kind": "step", "joints": [2], "amplitude_deg": 15, "hold_s": 1.0, "speed": 1.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/img/tuning_search.png")
    ap.add_argument("--budget", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    arm = Arm(sim=True, overrides={"sim": dict(REALISTIC_SIM)})
    arm.ConnectPort()
    arm.sim.set_true_payload(*REALISTIC_PAYLOAD)
    arm.EnableArm()
    time.sleep(0.8)
    tuner = Tuner(arm, data_dir=tempfile.mkdtemp())
    jid = tuner.start_search([{"param": "control.kp", "joint": 2, "lo": 100, "hi": 400},
                              {"param": "control.kd", "joint": 2, "lo": 0.3, "hi": 4.0},
                              {"param": "control.ki", "lo": 0.0, "hi": 6.0}], EXP, "tracking", args.budget,
                             "bayes", args.seed)
    s = tuner.wait_search(jid)
    trials = tuner.search_status(jid, last=1000)["last_trials"]
    base, best = trials[0], s["best"]
    lb, lt = tuner.recorder.load(base["session"]), tuner.recorder.load(best["session"])
    arm.DisconnectPort()

    blue, orange, grey = "#2563eb", "#ea580c", "#6b7280"
    fig = plt.figure(figsize=(11, 3.6), dpi=110)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.25, 1])
    ax1, ax2, ax3 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    for ax, log, name, c in ((ax1, lb, "baseline (profile gains)", grey), (ax1, lt, "after search", blue)):
        ax.plot(log.t, np.degrees(log.q[:, 1] - log.q_ref[0, 1]), color=c, lw=1.4, label=name)
    ax1.plot(lt.t, np.degrees(lt.q_ref[:, 1] - lt.q_ref[0, 1]), color="k", lw=0.8, ls="--", label="reference")
    ax1.set_title("J2 step response (deg)", fontsize=10)
    ax1.set_xlabel("t (s)")
    ax1.legend(fontsize=8, frameon=False)
    for log, c in ((lb, grey), (lt, blue)):
        ax2.plot(log.t, log.err[:, 1] * 1e3, color=c, lw=1.2)
    ax2.axhline(0, color="k", lw=0.5)
    ax2.set_title("J2 tracking error (mrad)", fontsize=10)
    ax2.set_xlabel("t (s)")
    costs = [t["cost"] for t in trials if t.get("cost") is not None]
    ax3.plot(range(len(costs)), costs, "o", color=grey, ms=4, label="trial")
    ax3.plot(range(len(costs)), np.minimum.accumulate(costs), color=orange, lw=2, label="best so far")
    ax3.set_title(f"search cost ({len(costs)} trials, bayes)", fontsize=10)
    ax3.set_xlabel("trial")
    ax3.set_yscale("log")
    ax3.legend(fontsize=8, frameon=False)
    for ax in (ax1, ax2, ax3):
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    ch = ", ".join(f"{k.split('.')[1]}={v:.3g}" for k, v in best["changes"].items())
    fig.suptitle(f"robotune: cost {base['cost']:.1f} -> {best['cost']:.1f} ({ch})", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(args.out)
    print(args.out, "baseline", base["cost"], "best", best)


if __name__ == "__main__":
    main()
