# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Tuner: versioned parameter changes, experiments, automatic rollback and background search on one arm.

    from robotune import Arm
    from robotune.tuning import Tuner, ExperimentSpec

    arm = Arm(sim=True); arm.ConnectPort(); arm.EnableArm()
    tuner = Tuner(arm)
    tuner.set({"control.kd[2]": 1.8}, note="less overshoot on J2")
    res = tuner.experiment(ExperimentSpec(kind="step", joints=[2], amplitude_deg=10))
    job = tuner.start_search([{"param": "control.kp", "joint": 2, "lo": 120, "hi": 300},
                              {"param": "control.kd", "joint": 2, "lo": 0.8, "hi": 3.0}],
                             experiment={"kind": "step", "joints": [2]}, budget=20)
    tuner.wait_search(job)
    tuner.rollback("head~3")         # history is never rewritten: this is a new revision

    # the same search step by step: the caller evaluates each candidate (MCP: search_suggest / search_report)
    s = tuner.suggest(space=[{"param": "control.kd", "joint": 2, "lo": 0.8, "hi": 3.0}],
                      experiment={"kind": "step", "joints": [2]}, budget=10, apply=True)
    tuner.experiment({"kind": "step", "joints": [2]})
    tuner.report(s["search_id"], s["trial"])     # cost from that experiment; then suggest(s["search_id"], ...)

Storage (per robot and per mode, so simulation and hardware results never mix):
    <data_dir>/tuning/<robot>/<sim|hardware>/history.json      revisions
                                            /sessions/*.csv|json  control-loop logs of every experiment
                                            /searches/*.json      search jobs and their trials
                                            /exports/*.yaml       parameter sets exported as config overlays
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import yaml

from ..types import ArmState
from . import objective as obj
from .data import Recorder
from .experiments import ExperimentError, ExperimentResult, ExperimentSpec, run_experiment
from .params import (SPECS, ParamError, Params, apply_changes, check_hard_bounds, diff, get_value, normalise,
                     parse_key)
from .policy import TuningPolicy
from .search import METHODS, SearchSpace, make_optimizer
from .store import ParamStore, Revision

log = logging.getLogger("robotune.tuning")
_SAFE = re.compile(r"[^A-Za-z0-9_\-]")


class TuningError(RuntimeError):
    """Refused or failed request; the message says why and what to do."""


def default_data_dir() -> Path:
    from ..agent.service import default_data_dir as d
    return d()


@dataclass
class SearchJob:
    id: str
    space: List[dict]
    experiment: dict
    objective: Union[str, dict]
    method: str
    budget: int
    apply_best: bool
    start_revision: int
    status: str = "running"         # running | done | stopped | failed
    message: str = ""
    trials: List[dict] = field(default_factory=list)
    best: Optional[dict] = None
    final_revision: Optional[int] = None
    started: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))
    finished: Optional[str] = None
    mode: str = "background"        # background (start_search) | interactive (ask/tell: suggest / report)
    seed: Optional[int] = None      # interactive: always set, so the optimiser can be rebuilt after a restart
    pending: Optional[dict] = None  # interactive: the suggested trial that has not been reported yet

    def summary(self, last: int = 5) -> dict:
        d = {k: getattr(self, k) for k in ("id", "mode", "status", "message", "method", "budget", "objective",
                                           "experiment", "space", "start_revision", "final_revision", "started",
                                           "finished")}
        d["trials_done"] = len(self.trials)
        d["best"] = self.best
        if self.mode == "interactive":
            d["pending"] = _public_trial(self.pending) if self.pending else None
        d["last_trials"] = [_public_trial(t) for t in self.trials[-last:]] if last else []
        costs = [t["cost"] for t in self.trials if t.get("cost") is not None]
        if costs:
            d["baseline_cost"] = self.trials[0].get("cost")
            d["best_so_far_curve"] = [round(float(c), 3) for c in np.minimum.accumulate(costs)][-20:]
        return d


def _public_trial(t: dict) -> dict:
    """A trial without the optimiser's internal fields (unit-cube point, ask order)."""
    return {k: v for k, v in t.items() if k not in ("x", "asked_at")}


class Tuner:
    def __init__(self, arm, data_dir: Optional[Path] = None, policy: Optional[TuningPolicy] = None,
                 path_check: Optional[Callable] = None, lock: Optional[threading.RLock] = None,
                 on_start: Optional[str] = None, record_startup: bool = True):
        """arm: a connected robotune.Arm. path_check(q_from, q_to) -> [problems]: optional callback run on every
        experiment move. lock: shared with other command sources
        (motion tools), so a tuning step and a motion never run at the same time. on_start: "profile" (default:
        keep the parameters the arm started with) or "head" (re-apply the newest revision of the history).
        record_startup: commit the start-up parameters as a revision when they differ from the history's head
        (False for read-only inspection of the history)."""
        self.arm = arm
        self.hardware = not arm.sim_mode
        tcfg = arm.config.get("tuning") or {}
        self.policy = policy or TuningPolicy.from_config(tcfg, self.hardware)
        root = Path(data_dir or tcfg.get("data_dir") or default_data_dir()).expanduser()
        robot = _SAFE.sub("_", arm.robot or "robot")
        self.dir = root / "tuning" / robot / ("hardware" if self.hardware else "sim")
        self.store = ParamStore(self.dir)
        self.recorder = Recorder(arm, self.dir / "sessions")
        self.searches_dir = self.dir / "searches"
        self.path_check = path_check
        self._lock = lock or threading.RLock()
        self.dof = arm.dof
        self.profile: Params = normalise(arm.GetTuning(), self.dof)  # bounds are relative to these
        self._jobs: Dict[str, SearchJob] = {}
        self._interactive: Dict[str, tuple] = {}  # search id -> (SearchSpace, Optimizer) of an ask/tell search
        self._ilock = threading.RLock()            # ask/tell bookkeeping (not held while the arm moves)
        self._job_thread: Optional[threading.Thread] = None
        self._cancel = threading.Event()
        self._busy = False
        on_start = on_start or tcfg.get("on_start", "profile")
        head = self.store.get(self.store.head) if self.store.head is not None else None
        if not record_startup:
            pass
        elif on_start == "head" and head is not None:
            self._apply(head.params)
            self.store.commit(head.params, "startup", f"re-applied revision {head.id} at start-up", parent=head.id)
        elif head is None or diff(head.params, self.profile):
            self.store.commit(self.profile, "startup", "parameters at start-up (robot profile + config)")

    # ------------------------------------------------------------------ queries
    @property
    def busy(self) -> bool:
        """An experiment or a search is running (motion commands from elsewhere should wait)."""
        return self._busy or self.searching

    @property
    def searching(self) -> bool:
        return self._job_thread is not None and self._job_thread.is_alive()

    @property
    def head(self) -> Optional[Revision]:
        return self.store.get(self.store.head) if self.store.head is not None else None

    def current(self) -> Params:
        return normalise(self.arm.GetTuning(), self.dof)

    def specs(self, group: Optional[str] = None) -> List[dict]:
        """Every tunable parameter with its meaning, unit, current value and the range the policy allows."""
        cur = self.current()
        out = []
        for s in SPECS:
            if group and s.group != group:
                continue
            d = s.to_dict()
            d["value"] = cur[s.name]
            if s.per_joint:
                d["allowed"] = [[round(x, 6) for x in self.policy.bounds(s.name, j, self.profile)]
                                for j in range(self.dof)]
            else:
                d["allowed"] = [round(x, 6) for x in self.policy.bounds(s.name, None, self.profile)]
            out.append(d)
        return out

    def params(self, ref=None) -> Params:
        return self.current() if ref is None else self.store.resolve(ref).params

    def history(self, limit: int = 20, source: Optional[str] = None) -> List[dict]:
        out = []
        for r in self.store.list(limit, source):
            parent = self.store.get(r.parent).params if r.parent is not None else None
            out.append(r.summary(parent))
        return out

    def diff(self, a, b="head") -> List[dict]:
        return diff(self.store.resolve(a).params, self.store.resolve(b).params)

    # ------------------------------------------------------------------ changes
    def set(self, changes: Dict[str, object], note: str = "", source: str = "user") -> dict:
        """Apply a parameter change as a new revision. changes: {"control.kp[2]": 180, "control.ki": 1.0, ...}."""
        self._no_search("change parameters")
        with self._lock:
            cur = self.current()
            try:
                new = apply_changes(cur, changes, self.dof)
            except ParamError as e:
                raise TuningError(str(e)) from None
            problems = check_hard_bounds(new) + self.policy.check(cur, new, self.profile)
            if problems:
                raise TuningError("refused: " + "; ".join(problems))
            d = diff(cur, new)
            if not d:
                return {"revision": self.store.head, "changes": [], "note": "nothing changed (same values)"}
            self._apply(new)
            r = self.store.commit(new, source, note)
            return {"revision": r.id, "parent": r.parent, "changes": d}

    def snapshot(self, note: str = "", source: str = "gui") -> dict:
        """Record what the arm runs now as a revision (for changes made outside the Tuner, e.g. the debugger's
        parameter fields or Arm.SetJointPD). Nothing is committed when it equals the head revision."""
        self._no_search("save parameters")
        with self._lock:
            cur = self.current()
            head = self.head
            d = diff(head.params, cur) if head is not None else []
            if head is not None and not d:
                return {"revision": head.id, "changes": [], "note": "same as the current revision"}
            r = self.store.commit(cur, source, note)
            return {"revision": r.id, "parent": r.parent, "changes": d}

    def rollback(self, ref, note: str = "") -> dict:
        """Re-apply the parameters of an earlier revision (id, tag, 'head~N', 'best:<experiment key>') as a new
        revision. The step-size limit does not apply (the target already ran on this arm); bounds still do."""
        self._no_search("roll back")
        with self._lock:
            target = self.store.resolve(ref)
            return self._restore(target, f"rollback:{target.id}", note or f"rollback to revision {target.id}")

    def tag(self, ref, name: str) -> dict:
        if not re.match(r"^[A-Za-z0-9_\-.]{1,48}$", name or ""):
            raise TuningError("tag names use letters, digits, '_', '-', '.' (max 48)")
        r = self.store.resolve(ref)
        self.store.tag(r.id, name)
        return {"revision": r.id, "tag": name}

    def export(self, ref="head", name: Optional[str] = None) -> dict:
        """Write a revision as a config overlay YAML (exports/<name>.yaml). Use it with --config / Arm(config=...),
        or paste its `robots:` section into ~/.config/robotune/robotune.yaml to make it the default."""
        r = self.store.resolve(ref)
        nested: Dict[str, dict] = {}
        for k, v in r.params.items():
            sec, key = k.split(".", 1)
            nested.setdefault(sec, {})[key] = v
        name = _SAFE.sub("_", name or f"rev{r.id}")
        doc = {"robots": {self.arm.robot: nested}}
        path = self.dir / "exports" / f"{name}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        text = (f"# robotune parameters: revision {r.id} ({r.source}: {r.note})\n"
                f"# robot {self.arm.robot}, {'hardware' if self.hardware else 'simulation'}, exported "
                f"{time.strftime('%Y-%m-%d %H:%M')}\n" + yaml.safe_dump(doc, sort_keys=False, default_flow_style=None))
        path.write_text(text)
        return {"revision": r.id, "path": str(path), "yaml": text}

    # ------------------------------------------------------------------ experiments
    def experiment(self, spec: Union[ExperimentSpec, dict], objective=None, name: Optional[str] = None,
                   cancel: Optional[threading.Event] = None) -> dict:
        """Run an experiment with the current parameters, attach its metrics and cost to the head revision.
        A fault marks the revision as faulted and (policy.auto_rollback) restores the last good parameters.
        cancel: set it to stop the experiment early (the arm finishes the current move and holds)."""
        self._no_search("run an experiment")
        return self._experiment(spec, objective, name, cancel)

    def _experiment(self, spec, objective=None, name=None, cancel=None) -> dict:
        try:
            spec = spec if isinstance(spec, ExperimentSpec) else ExperimentSpec.from_dict(spec)
        except (ExperimentError, TypeError) as e:
            raise TuningError(str(e)) from None
        with self._lock:
            self._busy = True
            try:
                return self._experiment_locked(spec, objective, name, cancel)
            finally:
                self._busy = False

    def _experiment_locked(self, spec: ExperimentSpec, objective, name, cancel) -> dict:
        head = self.store.head
        try:
            res = run_experiment(self.arm, self.recorder, spec, max_amplitude_deg=self.policy.max_amplitude_deg,
                                 max_speed=self.policy.max_speed, path_check=self.path_check, name=name,
                                 meta={"revision": head}, cancel=cancel)
        except ExperimentError as e:
            raise TuningError(str(e)) from None
        c = obj.cost(res.analysis, objective, res.ok, spec.kind)
        out = res.summary()
        out["revision"] = head
        out["objective"] = objective if objective is not None else ("hold" if spec.kind == "hold" else "tracking")
        out["cost"] = c["cost"]
        out["cost_terms"] = c["terms"]
        self.store.attach_metrics(head, spec.key(), {
            "session": res.session, "cost": c["cost"], "objective": out["objective"], "ok": res.ok,
            "joints": {jk: {k: v for k, v in m.items() if k != "steps"} for jk, m in res.analysis["joints"].items()}})
        if not res.ok and res.error != "cancelled":
            out.update(self._after_failure(res))
        return out

    def _after_failure(self, res: ExperimentResult) -> dict:
        info = {}
        st = self.arm.arm_state
        if st not in (ArmState.DAMPING, ArmState.ERROR):
            return info
        if "estop" in (self.arm.GetArmStatus().faults_str or ""):
            # stopped by the operator / agent (stop tool, E-stop): not the parameters' fault
            return {"stopped_by_operator": True,
                    "next_step": "the arm was stopped (soft hold); call recover to continue"}
        bad = self.store.head
        self.store.mark_faulted(bad)
        if self.policy.auto_rollback:
            good = self.store.last_good(bad)
            if good is not None and good.id != bad:
                r = self._restore(good, "auto-rollback", f"revision {bad} faulted during {res.spec.key()}")
                info["rolled_back_to"] = good.id
                info["rollback_revision"] = r["revision"]
        if self.policy.auto_recover:
            if st == ArmState.ERROR:
                self.arm.ResetFaults()
                time.sleep(0.2)
            info["recovered"] = bool(self.arm.Recover())
            if info["recovered"]:
                self._wait_enabled(5.0)
        else:
            info["next_step"] = ("the arm is holding softly after the fault: check it, then call recover "
                                 "(after reset_faults if the state is ERROR)")
        return info

    # ------------------------------------------------------------------ search
    def start_search(self, space: Sequence[dict], experiment: Union[dict, ExperimentSpec], objective=None,
                     budget: int = 20, method: str = "bayes", seed: Optional[int] = None, apply_best: bool = True,
                     initial_points: Optional[List[Dict[str, float]]] = None) -> str:
        """Start a background search; returns its id. Each trial applies a candidate (as a revision), runs the
        experiment and scores it. The current parameters are always the first trial. Afterwards the best
        candidate is applied and tagged (apply_best) or the starting parameters are restored."""
        if self._job_thread is not None and self._job_thread.is_alive():
            raise TuningError("a search is already running; stop it first or wait for it")
        if method not in METHODS:
            raise TuningError(f"method must be one of {METHODS}")
        sp = self._check_search(space, method, budget, objective, seed)
        espec = experiment if isinstance(experiment, ExperimentSpec) else ExperimentSpec.from_dict(experiment)
        if self.arm.arm_state != ArmState.ENABLED:
            raise TuningError(f"the arm must be ENABLED to search (state {self.arm.arm_state.value})")
        jid = time.strftime("s%Y%m%d-%H%M%S")
        job = SearchJob(jid, sp.to_list(), espec.to_dict(), objective or "tracking", method, int(budget), apply_best,
                        self.store.head)
        self._jobs[jid] = job
        self._cancel.clear()
        self._job_thread = threading.Thread(target=self._run_search, args=(job, sp, espec, objective, seed,
                                                                            initial_points or []),
                                            name=f"robotune-search-{jid}", daemon=True)
        self._job_thread.start()
        return jid

    def _check_search(self, space, method, budget, objective, seed) -> SearchSpace:
        """Validate a search request against the tuning policy; returns its space."""
        if method not in METHODS:
            raise TuningError(f"method must be one of {METHODS}")
        if not 1 <= int(budget) <= self.policy.max_trials:
            raise TuningError(f"budget must be in [1, {self.policy.max_trials}] (tuning policy)")
        try:
            sp = SearchSpace.from_list(space, self.dof)
        except (ParamError, KeyError, TypeError, ValueError) as e:
            raise TuningError(f"bad search space: {e}") from None
        problems = []
        for d in sp.dims:
            lo, hi = self.policy.bounds(d.param, d.joint, self.profile)
            if d.lo < lo - 1e-9 or d.hi > hi + 1e-9:
                problems.append(f"{d.key}: [{d.lo:g}, {d.hi:g}] exceeds the allowed [{lo:.4g}, {hi:.4g}]")
        if problems:
            raise TuningError("search space refused by the tuning policy: " + "; ".join(problems))
        try:
            obj.resolve(objective)
            make_optimizer(method, sp, seed=seed)  # fails early if e.g. optuna is missing
        except (ValueError, ImportError) as e:
            raise TuningError(str(e)) from None
        return sp

    # ------------------------------------------------------------------ ask / tell search
    def suggest(self, jid: Optional[str] = None, space: Optional[Sequence[dict]] = None,
                experiment: Union[dict, ExperimentSpec, None] = None, objective=None, method: str = "bayes",
                budget: int = 20, seed: Optional[int] = None, apply: bool = False, source: str = "agent") -> dict:
        """Ask an interactive (ask/tell) search for its next candidate. Without `jid` a new search over `space`
        is opened; trial 0 is always the current parameters. Nothing moves: the caller evaluates the candidate
        (e.g. apply=True, then experiment()) and reports the cost with report(). Asking again before reporting
        returns the same candidate. apply=True applies it as a revision (inside the search space, which was
        checked against the policy bounds; the per-step limit does not apply, as for background search trials).
        `experiment` (optional): when given, report() can read the cost from that experiment's result."""
        with self._ilock:
            if jid is None:
                if space is None:
                    raise TuningError("give the search space to start a search, or search_id to continue one")
                job = self._new_interactive(space, experiment, objective, method, budget, seed, source)
            else:
                if space is not None:
                    raise TuningError("the space of an existing search cannot change: omit it, or start a new "
                                      "search without search_id")
                job = self._job(jid)
            sp, opt = self._optimizer(job)
            if job.pending is None:
                if len(job.trials) >= job.budget:
                    raise TuningError(f"search {job.id} has used its budget of {job.budget} trials "
                                      f"(best: {job.best})")
                x = opt.ask()
                job.pending = {"n": self._next_n(job), "changes": sp.decode(x), "x": [float(v) for v in x],
                               "asked_at": len(job.trials)}
                self._save_job(job)
            pending = job.pending
        if apply and pending.get("revision") is None:
            rev = self._apply_candidate(job, pending)
            with self._ilock:
                if job.pending is pending:
                    pending["revision"] = rev
                    self._save_job(job)
        out = {"search_id": job.id, "trial": pending["n"], "changes": pending["changes"],
               "baseline": pending["n"] == 0, "applied": pending.get("revision") is not None,
               "revision": pending.get("revision"), "trials_done": len(job.trials), "budget": job.budget,
               "experiment": job.experiment or None, "objective": job.objective,
               "best": job.best}
        if job.experiment:
            how = ("run_experiment with the search's experiment, then search_report(search_id, trial) without a "
                   "cost: it is computed from that run with the search objective")
        else:
            how = "evaluate it, then search_report(search_id, trial, cost)"
        out["next_step"] = ("" if out["applied"] else "apply it (search_suggest apply=true) and ") + how
        return out

    def report(self, jid: str, trial: Optional[int] = None, cost: Optional[float] = None, revision=None,
               changes: Optional[Dict[str, float]] = None, note: str = "") -> dict:
        """Tell an interactive search the result of a trial. trial: the number search_suggest gave. Without
        `trial` the result is a point of the caller's own (given by `changes` or `revision`), added to what the
        optimiser knows. cost: lower is better; without it the cost is computed from the search experiment's
        result on the revision (the trial's applied revision, or `revision`) with the search objective."""
        with self._ilock:
            job = self._job(jid)
            if job.mode != "interactive":
                raise TuningError(f"search {job.id} runs in the background: it scores its own trials")
            if job.status != "running":
                raise TuningError(f"search {job.id} is {job.status}; start a new one")
            sp, opt = self._optimizer(job)
            rev = None
            if revision is not None:
                try:
                    rev = self.store.resolve(revision)
                except KeyError as e:
                    raise TuningError(str(e).strip('"')) from None
            if trial is not None:
                if changes is not None:
                    raise TuningError("give either trial (a suggested candidate) or changes (your own point)")
                p = job.pending
                if p is None or p["n"] != int(trial):
                    raise TuningError(f"trial {trial} is not the open suggestion of search {job.id} (open: "
                                      f"{p['n'] if p else 'none; call search_suggest'})")
                x, values = np.asarray(p["x"]), p["changes"]
                if rev is not None:
                    self._check_runs(rev, values)
                elif p.get("revision") is not None:
                    rev = self.store.get(p["revision"])
            else:
                if changes is None and rev is None:
                    raise TuningError("give trial (a suggested candidate), or changes / revision for a point of "
                                      "your own")
                x, values = self._own_point(job, sp, changes, rev)
            c, ok, session, cost_from = self._trial_cost(job, rev, cost)
            n = job.pending["n"] if trial is not None else self._next_n(job)
            t = {"n": n, "changes": values, "x": [float(v) for v in x], "cost": c, "ok": ok,
                 "revision": rev.id if rev is not None else None, "session": session,
                 "source": "suggested" if trial is not None else "own", "cost_from": cost_from}
            if note:
                t["note"] = note
            if trial is not None:
                t["asked_at"] = job.pending["asked_at"]
                job.pending = None
            opt.tell(x, c, external=trial is None)
            job.trials.append(t)
            if ok and (job.best is None or c < job.best["cost"]):
                job.best = {k: t[k] for k in ("n", "changes", "cost", "revision", "session")}
            if len(job.trials) >= job.budget:
                job.status, job.finished = "done", time.strftime("%Y-%m-%dT%H:%M:%S")
                job.message = "budget used up"
            self._save_job(job)
            out = {"search_id": job.id, "trial": n, "cost": c, "ok": ok, "cost_from": cost_from,
                   "status": job.status, "trials_done": len(job.trials), "budget": job.budget,
                   "baseline_cost": job.trials[0]["cost"] if job.trials else None, "best": job.best}
            if job.status == "done":
                out["next_step"] = self._end_hint(job)
            else:
                out["next_step"] = "search_suggest(search_id) for the next candidate"
            return out

    def _new_interactive(self, space, experiment, objective, method, budget, seed, source) -> SearchJob:
        if seed is None:
            seed = int(np.random.default_rng().integers(2 ** 31))
        sp = self._check_search(space, method, budget, objective, seed)
        espec = None
        if experiment is not None:
            try:
                espec = experiment if isinstance(experiment, ExperimentSpec) else ExperimentSpec.from_dict(experiment)
            except (ExperimentError, TypeError) as e:
                raise TuningError(str(e)) from None
        jid = base = time.strftime("a%Y%m%d-%H%M%S")
        k = 2
        while jid in self._jobs or (self.searches_dir / f"{jid}.json").exists():
            jid, k = f"{base}-{k}", k + 1
        job = SearchJob(jid, sp.to_list(), espec.to_dict() if espec else {}, objective or "tracking", method,
                        int(budget), False, self.store.head, mode="interactive", seed=seed)
        self._jobs[jid] = job
        self._save_job(job)
        return job

    def _optimizer(self, job: SearchJob):
        """(space, optimiser) of an open interactive search; rebuilt from the saved trials after a restart (the
        optimisers are deterministic for a given seed and order of asks and tells)."""
        if job.mode != "interactive":
            raise TuningError(f"search {job.id} runs in the background; use tune_status / tune_stop")
        if job.status != "running":
            raise TuningError(f"search {job.id} is {job.status}; start a new one")
        if job.id in self._interactive:
            return self._interactive[job.id]
        self._jobs[job.id] = job
        sp = SearchSpace.from_list(job.space, self.dof)
        opt = make_optimizer(job.method, sp, x0=sp.encode(self.store.get(job.start_revision).params), seed=job.seed)
        asks = {t["asked_at"]: t for t in job.trials if t.get("source") == "suggested"}
        for i, t in enumerate(job.trials):
            if i in asks:
                opt.ask()
            opt.tell(np.asarray(t["x"]), t["cost"], external=t.get("source") != "suggested")
        if job.pending is not None:
            opt.ask()
            opt._pending = np.asarray(job.pending["x"])  # tell() must see the point that was handed out
        self._interactive[job.id] = (sp, opt)
        return sp, opt

    @staticmethod
    def _next_n(job: SearchJob) -> int:
        ns = [t["n"] for t in job.trials] + ([job.pending["n"]] if job.pending else [])
        return max(ns) + 1 if ns else 0

    def _apply_candidate(self, job: SearchJob, pending: dict) -> int:
        self._no_search("apply a search candidate")
        with self._lock:
            cur = self.current()
            try:
                new = apply_changes(cur, pending["changes"], self.dof)
            except ParamError as e:
                raise TuningError(str(e)) from None
            problems = check_hard_bounds(new) + self.policy.check(cur, new, self.profile, step_limit=False)
            if problems:
                raise TuningError("refused: " + "; ".join(problems))
            if not diff(cur, new) and self.store.head is not None:
                return self.store.head  # the baseline: already running
            self._apply(new)
            n = pending["n"]
            r = self.store.commit(new, f"search:{job.id}", f"trial {n}" + (" (baseline)" if n == 0 else ""))
            return r.id

    def _check_runs(self, rev: Revision, values: Dict[str, float]):
        """Refuse a revision that does not run the candidate's values."""
        bad = []
        for key, v in values.items():
            spec, j = parse_key(key, self.dof)
            have = get_value(rev.params, spec.name, j)
            if abs(have - v) > 1e-5 * max(1.0, abs(v)):
                bad.append(f"{key} is {have:g}, the candidate is {v:g}")
        if bad:
            raise TuningError(f"revision {rev.id} does not run this candidate: " + "; ".join(bad))

    def _own_point(self, job: SearchJob, sp: SearchSpace, changes, rev: Optional[Revision]):
        if changes is not None and rev is not None:
            raise TuningError("give either changes or revision for a point of your own")
        if rev is not None:
            params = rev.params
        else:
            keys = {d.key for d in sp.dims}
            extra = set(changes) - keys
            if extra:
                raise TuningError(f"{', '.join(sorted(extra))} not in the search space ({', '.join(sorted(keys))})")
            try:
                params = apply_changes(self.store.get(job.start_revision).params, changes, self.dof)
            except ParamError as e:
                raise TuningError(str(e)) from None
        values, outside = {}, []
        for d in sp.dims:
            v = get_value(params, d.param, d.joint)
            values[d.key] = v
            if not d.lo - 1e-9 <= v <= d.hi + 1e-9:
                outside.append(f"{d.key} = {v:g} is outside [{d.lo:g}, {d.hi:g}]")
        if outside:
            raise TuningError("the point lies outside the search space: " + "; ".join(outside))
        return sp.encode(params), values

    def _trial_cost(self, job: SearchJob, rev: Optional[Revision], cost):
        """(cost, ok, session, where the cost came from)"""
        if cost is not None:
            c = float(cost)
            if not np.isfinite(c):
                raise TuningError("cost must be a finite number (lower is better)")
            return c, not (rev is not None and rev.faulted), None, "reported"
        if not job.experiment:
            raise TuningError("give the cost: this search was started without an experiment, so there is no "
                              "result to read it from")
        if rev is None:
            raise TuningError("give the cost, or the revision the experiment ran on (or apply the candidate with "
                              "search_suggest apply=true, then run the experiment)")
        espec = ExperimentSpec.from_dict(job.experiment)
        m = rev.metrics.get(espec.key())
        if not m or "joints" not in m:
            raise TuningError(f"revision {rev.id} has no result for the search experiment {espec.key()}: run "
                              f"run_experiment with {job.experiment} first, or give the cost")
        ok = bool(m.get("ok", True))
        c = obj.cost({"joints": m["joints"]}, job.objective, ok, espec.kind)["cost"]
        return c, ok, m.get("session"), f"experiment {espec.key()} on revision {rev.id}"

    def _end_hint(self, job: SearchJob) -> str:
        if job.best is None:
            return f"no trial succeeded; rollback to revision {job.start_revision} restores the start parameters"
        if job.best.get("revision") is None:
            return f"best: trial {job.best['n']} {job.best['changes']} (cost {job.best['cost']}); apply it with set_params"
        return (f"best: trial {job.best['n']} on revision {job.best['revision']} (cost {job.best['cost']}); apply it "
                f"with rollback(revision={job.best['revision']}) and tag it, or rollback to {job.start_revision} "
                "for the start parameters")

    def search_status(self, jid: Optional[str] = None, last: int = 5) -> dict:
        job = self._job(jid)
        return job.summary(last)

    def stop_search(self, jid: Optional[str] = None) -> dict:
        job = self._job(jid)
        if job.mode == "interactive":
            with self._ilock:
                if job.status == "running":
                    job.status, job.message = "stopped", "stopped on request"
                    job.pending, job.finished = None, time.strftime("%Y-%m-%dT%H:%M:%S")
                    self._interactive.pop(job.id, None)
                    self._save_job(job)
            d = job.summary(0)
            d["next_step"] = self._end_hint(job) + " (the parameters were left as they are)"
            return d
        if job.status == "running":
            self._cancel.set()
            if self._job_thread:
                self._job_thread.join(timeout=60)
        return job.summary(0)

    def wait_search(self, jid: Optional[str] = None, timeout: Optional[float] = None) -> dict:
        self._job(jid)
        if self._job_thread:
            self._job_thread.join(timeout)
        return self.search_status(jid)

    def list_searches(self) -> List[dict]:
        out = [{"id": j.id, "status": j.status, "trials": len(j.trials), "best_cost": (j.best or {}).get("cost"),
                "started": j.started} for j in self._jobs.values()]
        known = {j["id"] for j in out}
        if self.searches_dir.exists():
            for p in sorted(self.searches_dir.glob("*.json")):
                if p.stem not in known:
                    d = json.loads(p.read_text())
                    out.append({"id": d["id"], "status": d["status"], "trials": len(d.get("trials", [])),
                                "best_cost": (d.get("best") or {}).get("cost"), "started": d.get("started")})
        return sorted(out, key=lambda j: j["started"] or "", reverse=True)

    def _job(self, jid: Optional[str]) -> SearchJob:
        if jid is None:
            if not self._jobs:
                raise TuningError("no search has been started in this session")
            return list(self._jobs.values())[-1]
        if jid not in self._jobs:
            p = self.searches_dir / f"{jid}.json"
            if p.exists():
                d = json.loads(p.read_text())
                return SearchJob(**{k: d[k] for k in SearchJob.__dataclass_fields__ if k in d})
            raise TuningError(f"unknown search '{jid}'")
        return self._jobs[jid]

    def _run_search(self, job: SearchJob, sp: SearchSpace, espec: ExperimentSpec, objective, seed, initial_points):
        start = self.store.get(job.start_revision)
        opt = make_optimizer(job.method, sp, x0=sp.encode(start.params), seed=seed)
        try:
            queue = []
            for p in initial_points:
                try:
                    queue.append(sp.encode(apply_changes(start.params, p, self.dof)))
                except ParamError as e:
                    job.message = f"ignored an initial point: {e}"
            n = 0
            while n < job.budget and not self._cancel.is_set():
                external = bool(queue)
                x = queue.pop(0) if queue else opt.ask()
                trial = self._trial(job, n, sp, x, start, espec, objective)
                opt.tell(x, trial["cost"] if trial.get("cost") is not None else 1e12, external=external)
                n += 1
                if trial.get("stop"):
                    job.status, job.message = "stopped", trial["stop"]
                    break
            if job.status == "running":
                job.status = "stopped" if self._cancel.is_set() else "done"
                if self._cancel.is_set():
                    job.message = "stopped on request"
        except Exception as e:  # noqa: BLE001 - report, restore, never leave the arm on a trial's parameters
            log.exception("search %s failed", job.id)
            job.status, job.message = "failed", str(e)
        finally:
            self._finish(job, start)

    def _trial(self, job, n, sp, x, start: Revision, espec, objective) -> dict:
        changes = sp.decode(x)
        trial = {"n": n, "changes": changes}
        with self._lock:
            new = apply_changes(start.params, changes, self.dof)
            problems = check_hard_bounds(new)
            if problems:
                trial.update(cost=None, error="; ".join(problems))
                job.trials.append(trial)
                return trial
            self._apply(new)
            rev = self.store.commit(new, f"search:{job.id}", f"trial {n}" + (" (baseline)" if n == 0 else ""))
            trial["revision"] = rev.id
            try:
                res = self._experiment(espec, objective, name=f"{job.id}-t{n:03d}", cancel=self._cancel)
            except TuningError as e:
                trial.update(cost=None, error=str(e), stop=f"trial {n} could not run: {e}")
                job.trials.append(trial)
                return trial
            trial.update(cost=res["cost"], ok=res["ok"], session=res["session"], error=res.get("error"))
            if res.get("stopped_by_operator"):
                trial["stop"] = "stopped by the operator"
            elif not res["ok"] and res.get("error") != "cancelled":
                if self.arm.arm_state != ArmState.ENABLED and not res.get("recovered"):
                    trial["stop"] = f"trial {n} faulted and the arm was not recovered: {res.get('error')}"
                # a fault rolled back to the last good revision; continue from the start parameters
        job.trials.append(trial)
        if trial.get("cost") is not None and trial.get("ok") and (job.best is None or trial["cost"] < job.best["cost"]):
            job.best = {k: trial[k] for k in ("n", "changes", "cost", "revision", "session")}
        self._save_job(job)
        return trial

    def _finish(self, job: SearchJob, start: Revision):
        with self._lock:
            try:
                if job.apply_best and job.best is not None:
                    best = self.store.get(job.best["revision"])
                    r = self._restore(best, f"search:{job.id}:best",
                                      f"best of search {job.id}: cost {job.best['cost']} (baseline "
                                      f"{job.trials[0].get('cost') if job.trials else '?'})")
                    self.store.tag(r["revision"], f"{job.id}-best")
                else:
                    r = self._restore(start, f"search:{job.id}:restore", "search finished: start parameters restored")
                job.final_revision = r["revision"]
            except Exception as e:  # noqa: BLE001
                job.message = (job.message + "; " if job.message else "") + f"could not restore parameters: {e}"
            job.finished = time.strftime("%Y-%m-%dT%H:%M:%S")
            self._save_job(job)

    def _save_job(self, job: SearchJob):
        self.searches_dir.mkdir(parents=True, exist_ok=True)
        (self.searches_dir / f"{job.id}.json").write_text(json.dumps(job.__dict__, indent=1, default=str))

    # ------------------------------------------------------------------ helpers
    def _restore(self, target: Revision, source: str, note: str) -> dict:
        cur = self.current()
        problems = check_hard_bounds(target.params)
        if problems:
            raise TuningError("refused: " + "; ".join(problems))
        self._apply(target.params)
        r = self.store.commit(target.params, source, note)
        return {"revision": r.id, "restored": target.id, "changes": diff(cur, target.params)}

    def _apply(self, params: Params):
        if not self.arm.SetTuning(params):
            raise TuningError(f"the controller refused the parameters: {self.arm.last_error}")

    def _no_search(self, what: str):
        if self._job_thread is not None and self._job_thread.is_alive():
            raise TuningError(f"cannot {what} while a search is running (stop_search first)")

    def _wait_enabled(self, timeout: float):
        end = time.monotonic() + timeout
        while time.monotonic() < end and self.arm.arm_state != ArmState.ENABLED:
            time.sleep(0.05)
