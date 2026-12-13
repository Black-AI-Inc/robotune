# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""robotune.tuning: parameter registry and policy, revision history, log analysis, experiments, automatic
rollback after a fault, search optimisers and the Tuner search loop (simulator)."""

import numpy as np
import pytest
import yaml

from robotune import Arm
from robotune.tuning import (LogData, LogImportError, ParamError, ParamStore, SearchSpace, Tuner, TuningError,
                             TuningPolicy, analyze, apply_changes, compare, cost, diff, import_csv,
                             make_optimizer, read_csv, render_html)
from robotune.tuning.params import SPECS, check_hard_bounds, normalise

FAST_STEP = {"kind": "step", "joints": [2], "amplitude_deg": 6, "hold_s": 0.6, "speed": 1.0}


# ---------------------------------------------------------------------------- pure functions
def _params(dof=3):
    return normalise({"control.kp": [100.0, 200.0, 100.0], "control.kd": 1.0, "control.ki": 1.5,
                      "limits.joint_vel": 0.6, "control.gravity_ratio": 1.0}, dof)


def test_params_changes_keys_and_diff():
    p = _params()
    q = apply_changes(p, {"control.kp[2]": 250, "control.kd": [0.5, 1.5, 2.0], "control.ki": 0.0}, 3)
    assert q["control.kp"] == [100.0, 250.0, 100.0] and q["control.kd"] == [0.5, 1.5, 2.0] and q["control.ki"] == 0
    keys = {d["key"] for d in diff(p, q)}
    assert keys == {"control.kp[2]", "control.kd[1]", "control.kd[2]", "control.kd[3]", "control.ki"}
    assert apply_changes(p, {"control.kd": 2.0}, 3)["control.kd"] == [2.0] * 3
    for bad in ({"control.kp[4]": 1}, {"control.ki[1]": 1}, {"nope.x": 1}, {"control.kd": [1, 2]},
                {"control.ki": "x"}, {"control.ki": [1.0]}, {}):
        with pytest.raises(ParamError):
            apply_changes(p, bad, 3)
    assert check_hard_bounds(apply_changes(p, {"control.kp[1]": 900}, 3))
    assert len({s.name for s in SPECS}) == len(SPECS)


def test_policy_gain_range_step_limit_and_speed_limits():
    prof = _params()
    sim = TuningPolicy.from_config({}, hardware=False)
    hw = TuningPolicy.from_config({}, hardware=True)
    assert sim.max_rel_change is None and hw.max_rel_change is None   # no step limit by default: bounds only
    assert hw.bounds("control.kp", 1, prof) == (100.0, 400.0)          # 0.5x .. 2x of the profile's 200
    assert sim.bounds("limits.joint_vel", 0, prof)[1] == pytest.approx(0.6)  # speed limits only go down
    new = apply_changes(prof, {"control.kp[2]": 300}, 3)
    assert sim.check(prof, new, prof) == [] and hw.check(prof, new, prof) == []
    hw = TuningPolicy.from_config({"max_rel_change": {"sim": None, "hardware": 0.3}}, hardware=True)
    msg = hw.check(prof, new, prof)[0]                                  # +50 % in one step, limit configured
    assert "per step" in msg and "at most 140 .. 260" in msg             # says what is allowed
    assert hw.check(prof, apply_changes(prof, {"control.kp[2]": 250}, 3), prof) == []
    assert hw.check(prof, new, prof, step_limit=False) == []             # search candidates: bounds only
    assert hw.check(prof, apply_changes(prof, {"control.kp[2]": 500}, 3), prof, step_limit=False)
    assert sim.check(prof, apply_changes(prof, {"limits.joint_vel": 1.0}, 3), prof)
    with pytest.raises(ValueError):
        TuningPolicy.from_config({"gain_range": [2, 3]}, False)


def test_store_history_tags_refs_and_persistence(tmp_path):
    s = ParamStore(tmp_path)
    a = s.commit(_params(), "startup")
    b = s.commit(apply_changes(_params(), {"control.ki": 0.5}, 3), "agent", "less integrator")
    s.attach_metrics(a.id, "step:j2", {"cost": 3.0})
    s.attach_metrics(b.id, "step:j2", {"cost": 2.0})
    s.tag(a.id, "baseline")
    assert s.resolve("head").id == b.id and s.resolve("head~1").id == a.id
    assert s.resolve("baseline").id == a.id and s.resolve("best:step:j2").id == b.id
    s.mark_faulted(b.id)
    assert s.resolve("best:step:j2").id == a.id and s.last_good().id == a.id
    s2 = ParamStore(tmp_path)                                           # reloaded from disk
    assert len(s2) == 2 and s2.head == b.id and s2.get(b.id).faulted and "baseline" in s2.get(0).tags
    with pytest.raises(KeyError):
        s2.resolve("nope")


def test_optimizers_find_a_quadratic_minimum():
    space = SearchSpace.from_list([{"param": "control.kp", "joint": 2, "lo": 50, "hi": 400},
                                   {"param": "control.ki", "lo": 0, "hi": 5}], dof=7)
    assert space.dims[0].log and not space.dims[1].log                  # gains default to a log scale
    target = np.array([0.7, 0.3])
    f = lambda x: float(np.sum((x - target) ** 2))                      # noqa: E731
    for method in ("bayes", "nelder_mead", "coordinate", "random"):
        o = make_optimizer(method, space, x0=np.full(2, 0.5), seed=3)
        first = o.ask()
        assert np.allclose(first, 0.5)                                  # the start point is always tried first
        for _ in range(30):
            x = o.ask()
            o.tell(x, f(x))
        assert o.best[1] < (0.02 if method != "random" else 0.1), method
    o = make_optimizer("bayes", space, seed=0)
    o.tell([0.7, 0.3], 0.0, external=True)                              # an LLM's own candidate
    assert o.best[1] == 0.0
    assert set(space.decode([0, 1])) == {"control.kp[2]", "control.ki"}
    with pytest.raises(ParamError):
        SearchSpace.from_list([{"param": "control.kp", "lo": 1, "hi": 2}], dof=7)   # per joint without joint


def test_analysis_of_a_synthetic_underdamped_step():
    """q follows a step of the reference with a decaying oscillation: overshoot, ringing and the hint to raise kd."""
    rate, dof = 200.0, 2
    t = np.arange(0, 4, 1 / rate)
    ref = np.where(t < 1.0, 0.0, 0.2)
    dref = np.zeros_like(t)
    dref[(t >= 0.98) & (t < 1.0)] = 10.0                               # the reference moves for 20 ms
    tt = np.clip(t - 1.0, 0, None)
    q = np.where(t < 1.0, 0.0, 0.2 * (1 - np.exp(-3 * tt) * np.cos(2 * np.pi * 3 * tt)))
    z = np.zeros((len(t), dof))
    log = LogData(t=t, state=np.full(len(t), 2), motion=np.zeros(len(t), int),
                  q=np.column_stack([q, z[:, 0]]), dq=np.column_stack([np.gradient(q, t), z[:, 0]]), tau=z.copy(),
                  q_ref=np.column_stack([ref, z[:, 0]]), dq_ref=np.column_stack([dref, z[:, 0]]), tau_ff=z.copy(),
                  kp=np.full((len(t), dof), 100.0), gripper_width=np.zeros(len(t)))
    a = analyze(log, [1], params={"control.kp": [100, 100], "control.kd": [1, 1], "control.ki": 1.0})
    m = a["joints"]["j1"]
    assert m["overshoot_pct"] > 30 and m["oscillations"] >= 2 and m["settle_ms"] > 500
    assert m["steps"][0]["rise_ms"] is not None
    assert m["diagnosis"]["regime"] == "underdamped" and m["diagnosis"]["overshoot"] and m["diagnosis"]["ringing"]
    assert 0.1 < m["diagnosis"]["damping_ratio"] < 0.3 and 2.0 < m["diagnosis"]["ringing_hz"] < 4.5
    assert any("underdamped" in o for o in a["observations"])
    assert cost(a, "settling")["cost"] > cost(a, {"overshoot_pct": 0.0, "track_rms_mrad": 0.0})["cost"]
    small = log.downsample(50)
    assert len(small) == 50 and np.max(np.abs(small.err)) == pytest.approx(np.max(np.abs(log.err)))
    tbl = log.table(["q", "err"], [1], max_points=40)
    assert set(tbl["columns"]) >= {"t", "q_j1", "err_j1", "state"} and tbl["units"]["q_j1"] == "deg"
    assert compare(a, a)["j1"]["overshoot_pct"]["delta"] == 0


def test_analysis_undershoot_asymmetry_and_html_visualization():
    rate, dof = 200.0, 1
    t = np.arange(0, 6, 1 / rate)
    ref = np.where(t < 0.5, 0.0, np.where(t < 3.0, 0.2, 0.0))
    dref = np.zeros_like(t)
    dref[(t >= 0.48) & (t < 0.5)] = 10.0
    dref[(t >= 2.98) & (t < 3.0)] = -10.0

    # Stiction / undershoot: +step stops 20% short and stays short
    q_stick = np.where(t < 0.5, 0.0, 0.16 * (1 - np.exp(-6 * np.clip(t - 0.5, 0, None))))
    z = np.zeros((len(t), dof))
    log_stick = LogData(t=t, state=np.full(len(t), 2), motion=np.zeros(len(t), int),
                        q=q_stick[:, None], dq=np.full((len(t), dof), np.nan), tau=z.copy(),
                        q_ref=ref[:, None], dq_ref=dref[:, None], tau_ff=np.full((len(t), dof), np.nan),
                        kp=np.full((len(t), dof), 100.0), gripper_width=z[:, 0], meta={"name": "s</script>"})
    a_stick = analyze(log_stick, [1])
    ms = a_stick["joints"]["j1"]
    assert ms["undershoot_pct"] > 15 and ms["diagnosis"]["undershoot"]
    assert ms["diagnosis"]["regime"] in ("stiction", "overdamped")
    assert any("undershoot" in o for o in a_stick["observations"])

    # Asymmetric +/- response: +step overshoots ~25%, -step settles cleanly
    tt1 = np.clip(t - 0.5, 0, None)
    tt2 = np.clip(t - 3.0, 0, None)
    q_asym = np.where(t < 0.5, 0.0,
                      np.where(t < 3.0, 0.2 * (1 - np.exp(-4 * tt1) * np.cos(2 * np.pi * 2.5 * tt1)),
                               0.2 * np.exp(-10 * tt2)))
    log_asym = LogData(t=t, state=np.full(len(t), 2), motion=np.zeros(len(t), int),
                       q=q_asym[:, None], dq=np.gradient(q_asym, t)[:, None], tau=z.copy(),
                       q_ref=ref[:, None], dq_ref=dref[:, None], tau_ff=z.copy(),
                       kp=np.full((len(t), dof), 100.0), gripper_width=z[:, 0])
    a_asym = analyze(log_asym, [1])
    assert a_asym["joints"]["j1"]["diagnosis"]["direction_asymmetry"]
    assert any("asymmetric" in o for o in a_asym["observations"])

    html_doc = render_html(log_stick, a_stick, [1], compare_log=log_asym, compare_analysis=a_asym)
    assert "<!doctype html>" in html_doc and "</script>" in html_doc
    assert "s<\\/script>" in html_doc and "NaN" not in html_doc and "vs" in html_doc

    mpl = pytest.importorskip("matplotlib")
    assert mpl is not None
    from robotune.tuning import plot_compare_png, plot_png
    assert plot_png(log_asym, joints=[1]).startswith(b"\x89PNG")
    assert plot_png(log_asym, signals=["err"], joints=[1]).startswith(b"\x89PNG")
    assert plot_compare_png(log_stick, log_asym, joints=[1]).startswith(b"\x89PNG")


def _write_csv(path, header, cols, fmt="%.17g"):
    np.savetxt(path, np.column_stack(cols), delimiter=",", header=",".join(header), comments="", fmt=fmt)
    return path


def test_import_external_logs(tmp_path):
    """Logs from other tools: columns recognised from their names, units detected, missing signals left null;
    the analysis of an import matches the analysis of the same data recorded natively."""
    t = np.arange(0, 3, 1 / 200.0)
    ref = np.where(t < 0.5, 0.0, 0.2)
    tt = np.clip(t - 0.5, 0, None)
    q = np.where(t < 0.5, 0.0, 0.2 * (1 - np.exp(-3 * tt) * np.cos(2 * np.pi * 3 * tt)))
    z = np.zeros_like(t)
    tau = 4.0 * (ref - q) + 1.0
    native = LogData(t=t, state=np.full(len(t), 2), motion=np.zeros(len(t), int), q=np.column_stack([q, z]),
                     dq=np.full((len(t), 2), np.nan), tau=np.column_stack([tau, z]), q_ref=np.column_stack([ref, z]),
                     dq_ref=np.gradient(np.column_stack([ref, z]), t, axis=0), tau_ff=np.full((len(t), 2), np.nan),
                     kp=np.full((len(t), 2), np.nan), gripper_width=np.full(len(t), np.nan))
    want = analyze(native)["joints"]["j1"]
    styles = {   # time column, per joint (position, reference, torque), angle factor, time factor + offset
        "numbered": ("time_ms", lambda j: (f"joint{j}_pos", f"j{j}_target", f"joint{j}_effort"), 1, 1e3, 0),
        "plotjuggler": ("__time", lambda j: (f"/joint_states/joint_{j}/position",
                                             f"/arm/state/reference/joint_{j}/positions",
                                             f"/joint_states/joint_{j}/effort"), 1, 1, 1.7e9),
        "named_deg": ("timestamp", lambda j: (f"{['Shoulder', 'Elbow'][j - 1]}Angle",
                                              f"{['Shoulder', 'Elbow'][j - 1]}Setpoint",
                                              f"{['Shoulder', 'Elbow'][j - 1]}Torque"), 180 / np.pi, 1e6, 0),
    }
    for name, (tcol, cols, k, ts, t0) in styles.items():
        header, data = [tcol], [t * ts + t0]
        for j, (x, r, f) in enumerate([(q, ref, tau), (z, z, z)], start=1):
            header += list(cols(j))
            data += [x * k, r * k, f]
        log, rep = read_csv(_write_csv(tmp_path / f"{name}.csv", header, data))
        assert rep["missing"] == ["dq", "tau_ff", "kp"] and rep["rate_hz"] == pytest.approx(200, abs=0.5), name
        assert log.t[-1] == pytest.approx(t[-1]) and rep["angles"]["unit"] == ("deg" if k != 1 else "rad"), name
        a = analyze(log)
        got = a["joints"]["j1"]
        for m in ("track_rms_mrad", "overshoot_pct", "settle_ms", "oscillations"):
            assert got[m] == pytest.approx(want[m], rel=1e-3), (name, m)
        assert got["rest_tau_pd_mean_nm"] is None and a["missing_signals"] == ["dq", "tau_ff", "kp"]
        assert any("imported log without dq" in o for o in a["observations"])
        assert not any("model" in o for o in a["observations"])          # no judgement on missing feed-forward
    assert rep["joints"] == ["shoulder", "elbow"] and rep["time"]["unit"] == "us"

    # stored as a session: loads natively, never overwrites, robotune's own logs pass through
    name, log, rep = import_csv(tmp_path / "numbered.csv", tmp_path / "sessions", name="old controller")
    assert name == "old_controller" and LogData.load(tmp_path / "sessions" / f"{name}.csv").meta["imported"]
    assert import_csv(tmp_path / "numbered.csv", tmp_path / "sessions", name="old controller")[0] == "old_controller-2"
    again, rep = read_csv(tmp_path / "sessions" / f"{name}.csv")
    assert rep["format"] == "robotune" and analyze(again)["joints"]["j1"]["overshoot_pct"] == \
        pytest.approx(want["overshoot_pct"], rel=1e-3)

    # explicit mapping, a tracking-error column instead of the reference, no time column
    p = _write_csv(tmp_path / "odd.csv", ["a", "b", "c"], [q, ref - q, z], fmt="%.9g")
    with pytest.raises(LogImportError, match="no measured position"):
        read_csv(p)
    with pytest.raises(LogImportError, match="no time column.*rate_hz"):
        read_csv(p, mapping={"q": ["a"], "err": ["b"]})
    log, rep = read_csv(p, mapping={"q": ["a"], "err": ["b"]}, rate_hz=200)
    assert rep["derived"][0].startswith("q_ref") and analyze(log)["joints"]["j1"]["overshoot_pct"] == \
        pytest.approx(want["overshoot_pct"], rel=1e-3)
    with pytest.raises(LogImportError, match="no column"):
        read_csv(p, mapping={"q": ["a"], "q_ref": ["nope"]})
    p = tmp_path / "excel.csv"                                          # UTF-8 BOM, one joint, plain names
    p.write_text("\ufeff" + _write_csv(tmp_path / "x.csv", ["time", "q1", "setpoint", "torque"], [t, q, ref, tau],
                                         fmt="%.9g").read_text())
    log, rep = read_csv(p, mapping={"t": "time", "q": ["q1"], "q_ref": ["setpoint"]})
    assert rep["time"]["column"] == "time" and log.dof == 1
    log, rep = read_csv(p)
    assert rep["columns"] == {"q": ["q1"], "tau": ["torque"], "q_ref": ["setpoint"]}
    p = _write_csv(tmp_path / "noref.csv", ["t", "q1", "q2"], [t, q, z])
    with pytest.raises(LogImportError, match="no reference position"):
        read_csv(p)


# ---------------------------------------------------------------------------- simulator
@pytest.fixture
def tuner(arm, tmp_path):
    return Tuner(arm, data_dir=tmp_path)


def test_arm_get_set_tuning_and_legacy_setters(arm):
    t = arm.GetTuning()
    assert len(t["control.kp"]) == arm.dof and "friction.coulomb" in t
    assert arm.SetTuning({"control.ki": 0.7, "friction.v_eps": 0.04})
    assert arm.GetTuning()["control.ki"] == pytest.approx(0.7)
    assert not arm.SetTuning({"control.kd": -1.0}) and "control.kd" in arm.last_error
    assert not arm.SetTuning({"bogus.key": 1.0})
    arm.SetJointPD(2, 180.0, 1.2)                                       # legacy setter keeps other tuning
    t2 = arm.GetTuning()
    assert t2["control.kp"][1] == 180.0 and t2["control.ki"] == pytest.approx(0.7)


def test_tuner_set_experiment_rollback_export(tuner, arm, tmp_path):
    r0 = tuner.store.head
    with pytest.raises(TuningError, match="allowed range"):
        tuner.set({"control.kp[2]": 2000})                              # outside the gain range
    base = tuner.experiment(FAST_STEP)
    assert base["ok"] and base["revision"] == r0 and base["cost"] > 0
    m = base["analysis"]["joints"]["j2"]
    assert {"track_rms_mrad", "overshoot_pct", "settle_ms", "rest_err_mean_mrad"} <= set(m)
    ch = tuner.set({"control.kd[2]": 2.5, "control.ki": 1.0}, note="more damping")
    assert ch["revision"] == r0 + 1 and {c["key"] for c in ch["changes"]} == {"control.kd[2]", "control.ki"}
    assert arm.GetTuning()["control.kd"][1] == pytest.approx(2.5)
    second = tuner.experiment(FAST_STEP)
    assert second["revision"] == r0 + 1
    hist = tuner.history(5)
    assert hist[0]["id"] == r0 + 1 and hist[0]["note"] == "more damping" and hist[0]["experiments"]
    rb = tuner.rollback(r0)
    assert rb["restored"] == r0 and rb["revision"] == r0 + 2
    assert arm.GetTuning()["control.kd"][1] == pytest.approx(tuner.store.get(r0).params["control.kd"][1])
    tuner.tag(r0 + 1, "damped")
    ex = tuner.export("damped")
    doc = yaml.safe_load(open(ex["path"]))
    assert doc["robots"][arm.robot]["control"]["kd"][1] == pytest.approx(2.5)
    a2 = Arm(config=ex["path"], sim=True)                               # the overlay loads as a config
    assert a2.GetTuning()["control.kd"][1] == pytest.approx(2.5)


def test_fault_during_experiment_rolls_back_and_recovers(tuner, arm):
    good = tuner.store.head
    # no gravity compensation and a very soft J4 (4.6 N*m of gravity, at most kp*lead = 2 N*m of PD torque):
    # the arm sags beyond the tracking-fault threshold
    tuner.set({"control.gravity_ratio": 0.0, "control.kp[4]": 20.0, "control.ki": 0.0}, note="bad on purpose")
    bad = tuner.store.head
    res = tuner.experiment({"kind": "hold", "hold_s": 2.0})
    assert not res["ok"] and "fault" in res["error"]
    assert tuner.store.get(bad).faulted
    assert res["rolled_back_to"] == good and res["recovered"]
    assert arm.GetTuning()["control.gravity_ratio"] == pytest.approx(1.0)
    assert arm.arm_state.value == "ENABLED"
    assert tuner.store.head == res["rollback_revision"]


def test_search_improves_and_applies_the_best(tuner, arm):
    # start from a deliberately soft J2 so there is something to gain
    tuner.set({"control.kp[2]": 60.0})
    with pytest.raises(TuningError, match="exceeds the allowed"):
        tuner.start_search([{"param": "control.kp", "joint": 2, "lo": 10, "hi": 900}], FAST_STEP, budget=3)
    jid = tuner.start_search([{"param": "control.kp", "joint": 2, "lo": 60, "hi": 400}], FAST_STEP,
                             budget=4, method="coordinate", seed=0)
    with pytest.raises(TuningError, match="search is running"):
        tuner.set({"control.ki": 1.0})
    s = tuner.wait_search(jid, timeout=240)
    assert s["status"] == "done", s
    assert s["trials_done"] == 4
    trials = tuner.search_status(jid, last=10)["last_trials"]
    assert trials[0]["changes"]["control.kp[2]"] == pytest.approx(60.0)   # baseline first
    assert s["best"]["cost"] <= trials[0]["cost"]
    assert s["best"]["changes"]["control.kp[2]"] > 60.0
    head = tuner.store.get(tuner.store.head)
    assert head.source.endswith(":best") and f"{jid}-best" in head.tags
    assert arm.GetTuning()["control.kp"][1] == pytest.approx(s["best"]["changes"]["control.kp[2]"])
    assert any(j["id"] == jid for j in tuner.list_searches())


def test_interactive_search_ask_tell(tuner, arm, tmp_path):
    space = [{"param": "control.kd", "joint": 2, "lo": 0.8, "hi": 3.0}]
    with pytest.raises(TuningError, match="exceeds the allowed"):
        tuner.suggest(space=[{"param": "control.kp", "joint": 2, "lo": 1, "hi": 9000}])
    with pytest.raises(TuningError, match="budget"):
        tuner.suggest(space=space, budget=10_000)
    s0 = tuner.suggest(space=space, experiment=FAST_STEP, method="nelder_mead", budget=4, apply=True)
    jid = s0["search_id"]
    assert s0["trial"] == 0 and s0["baseline"] and s0["revision"] == tuner.store.head   # baseline: nothing new
    assert s0["changes"]["control.kd[2]"] == pytest.approx(arm.GetTuning()["control.kd"][1])
    assert tuner.suggest(jid)["trial"] == 0                              # asking again: same candidate
    with pytest.raises(TuningError, match="no result"):
        tuner.report(jid, 0)                                             # not measured yet
    tuner.experiment(FAST_STEP)
    r0 = tuner.report(jid, 0)                                            # cost read from the experiment
    assert r0["ok"] and r0["cost"] > 0 and r0["cost_from"].startswith("experiment") and r0["best"]["n"] == 0
    with pytest.raises(TuningError, match="not the open suggestion"):
        tuner.report(jid, 0, cost=1.0)
    s1 = tuner.suggest(jid, apply=True)                                  # applied without the step limit
    assert s1["trial"] == 1 and s1["revision"] == tuner.store.head
    assert arm.GetTuning()["control.kd"][1] == pytest.approx(s1["changes"]["control.kd[2]"])
    assert tuner.store.get(s1["revision"]).source == f"search:{jid}"
    with pytest.raises(TuningError, match="does not run this candidate"):
        tuner.report(jid, 1, cost=1.0, revision=s0["revision"])
    # a server restart: a new Tuner rebuilds the optimiser from the saved trials
    t2 = Tuner(arm, data_dir=tmp_path)
    assert t2.suggest(jid)["changes"] == s1["changes"]
    t2.experiment(FAST_STEP)
    assert t2.report(jid, 1)["trials_done"] == 2
    with pytest.raises(TuningError, match="outside the search space"):
        t2.report(jid, changes={"control.kd[2]": 5.0}, cost=1.0)
    with pytest.raises(TuningError, match="not in the search space"):
        t2.report(jid, changes={"control.kp[2]": 150}, cost=1.0)
    own = t2.report(jid, changes={"control.kd[2]": 2.0}, cost=0.5, note="my guess")   # a point of my own
    assert own["trial"] == 2 and own["best"]["n"] == 2 and own["status"] == "running"
    s3 = t2.suggest(jid)
    assert Tuner(arm, data_dir=tmp_path).suggest(jid)["changes"] == s3["changes"]       # deterministic replay
    last = t2.report(jid, s3["trial"], cost=9.0)
    assert last["status"] == "done" and "set_params" in last["next_step"]
    with pytest.raises(TuningError, match="is done"):
        t2.suggest(jid)
    st = t2.search_status(jid, last=10)
    assert st["mode"] == "interactive" and [t["source"] for t in st["last_trials"]] == \
        ["suggested", "suggested", "own", "suggested"] and "x" not in st["last_trials"][0]
    # stop: closes the search and leaves the parameters alone
    jid2 = t2.suggest(space=space, budget=3)["search_id"]
    before = t2.current()
    assert t2.stop_search(jid2)["status"] == "stopped" and t2.current() == before
    assert {jid, jid2} <= {j["id"] for j in t2.list_searches()}


def test_experiment_refuses_unsafe_requests(tuner, arm):
    with pytest.raises(TuningError, match="amplitude_deg"):
        tuner.experiment({"kind": "step", "joints": [2], "amplitude_deg": 90})
    with pytest.raises(TuningError, match="numbered"):
        tuner.experiment({"kind": "step", "joints": [9]})
    with pytest.raises(TuningError, match="unknown experiment field"):
        tuner.experiment({"kind": "step", "bogus": 1})
    with pytest.raises(TuningError, match="sine peaks"):
        tuner.experiment({"kind": "sine", "joints": [1], "amplitude_deg": 40, "freq_hz": 5})
    tuner.path_check = lambda q0, q1: ["TCP below the table"]
    with pytest.raises(TuningError, match="rejected"):
        tuner.experiment(FAST_STEP)


def test_sine_experiment_reports_gain_and_phase(tuner):
    r = tuner.experiment({"kind": "sine", "joints": [4], "amplitude_deg": 5, "freq_hz": 1.0, "cycles": 2,
                          "hold_s": 0.3})
    assert r["ok"], r["error"]
    s = r["analysis"]["joints"]["j4"]["sine"]
    assert abs(s["gain_db"]) < 3 and -5 < s["phase_lag_deg"] < 45
