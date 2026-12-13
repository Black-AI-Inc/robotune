# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""MCP tools for control-parameter tuning (toolset "tuning") and control-loop data (toolset "data").

Registered by robotune.agent.mcp_server.build_server. Everything goes through ArmService.tuner
(robotune.tuning.Tuner), which enforces TuningPolicy; the tools only translate units and errors.
"""
# NOTE: no `from __future__ import annotations` - the SDK evaluates tool signatures at runtime.
import io
import threading
from typing import Annotated, Any, Callable, Dict, List, Optional, Union

import anyio
from pydantic import BaseModel, Field

from mcp.server.mcpserver import Context, Image
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from ..tuning import OBJECTIVES, LogData, analyze, compare, import_csv
from ..tuning.data import DERIVED, SIGNALS
from ..tuning.search import METHODS
from .service import ArmService

TUNING_INSTRUCTIONS = """

Tuning workflow (toolsets "tuning" and "data"):
1. list_params once: every tunable parameter with unit, meaning, current value and the range you may use.
2. Measure before changing anything: run_experiment (e.g. kind="step" on the joint of interest). It returns
   features, not raw samples: tracking error, overshoot, settling time, oscillation, static error, chatter,
   model mismatch, plus plain-language observations naming the parameter to look at, and a cost (lower is better).
3. Change a few values with set_params (each call is a revision with a note), re-run the SAME experiment and
   compare the cost / features. rollback restores any earlier revision; param_history shows what was tried.
4. For more than a couple of values, let the built-in search do it: tune_start with a small space (2-4 values),
   the experiment and an objective, then poll tune_status. It applies the best result when done.
   To stay in the loop yourself, search step by step instead: search_suggest (space, experiment) gives the
   optimiser's next candidate; search_suggest(search_id, apply=true) applies it, run_experiment measures it and
   search_report(search_id, trial) feeds the result back. You can inspect every trial, stop at any point
   (tune_stop) and add points of your own (search_report with changes or revision).
5. get_signals / plot_session give the underlying curves when the features are not enough.
   import_log brings in a log recorded by another tool (CSV / TSV) as a session, e.g. to analyse the
   controller the arm ran before.
Units in features: errors in mrad (1 mrad = 0.0573 deg), times in ms, torques in N*m.
A fault during an experiment marks the revision as faulted and restores the last good parameters automatically."""

Signal = Annotated[str, Field(description="q | dq | tau | q_ref | dq_ref | tau_ff | kp | err (q_ref-q) | "
                                          "tau_pd (tau-tau_ff)")]
Joints = Annotated[Optional[List[int]], Field(description="joints, numbered from 1 (default: all / the excited ones)")]
Revision = Annotated[Union[int, str], Field(description="revision id, tag, 'head', 'head~N' or 'best:<experiment key>'")]
Objective = Annotated[Union[str, Dict[str, float], None],
                      Field(description=f"built-in {list(OBJECTIVES)} or weights {{metric: weight}} over the "
                                        "analysis metrics (default 'tracking')")]


class ParamChange(BaseModel):
    revision: int
    parent: Optional[int] = None
    changes: List[Dict[str, Any]]
    note: Optional[str] = None


class SpaceDim(BaseModel):
    param: str = Field(description="parameter name, e.g. control.kp")
    joint: Optional[int] = Field(None, description="joint (from 1) for per-joint parameters")
    joints: Optional[List[int]] = Field(None, description="several joints: one search dimension each")
    lo: float
    hi: float
    log: Optional[bool] = Field(None, description="search on a log scale (default: for gains)")


class Experiment(BaseModel):
    kind: str = Field("step", description="step | sine | hold | path")
    joints: List[int] = Field(default_factory=lambda: [1], description="joints to excite, from 1")
    amplitude_deg: float = Field(10.0, description="step size or sine amplitude (capped by the tuning policy)")
    speed: float = Field(0.5, gt=0, le=1, description="fraction of the joint speed limits (step / path)")
    hold_s: float = Field(1.0, ge=0, le=30, description="dwell after each move; duration for 'hold'")
    repeats: int = Field(1, ge=1, le=20)
    freq_hz: float = Field(0.5, description="sine frequency")
    cycles: float = Field(3.0, description="sine cycles")
    start: str = Field("current", description="current | rest: pose the experiment starts from")
    waypoints_deg: List[List[float]] = Field(default_factory=list, description="path: joint waypoints in degrees")


def register(mcp, service: ArmService, *, toolsets, read_only: bool, RO, ACT, MOVE, DATA):
    def _tuner():
        return service.tuner

    def tcall(fn, *a, **kw):
        try:
            return fn(*a, **kw)
        except (RuntimeError, KeyError, ValueError) as e:  # TuningError / AgentError are RuntimeErrors
            raise ToolError(str(e).strip('"')) from None

    def _log(session: str) -> LogData:
        return tcall(_tuner().recorder.load, session)

    # ================================================================== data
    if "data" in toolsets:
        if not read_only:
            @mcp.tool(title="Start recording", annotations=DATA)
            def record_start(name: Annotated[Optional[str], Field(description="session name")] = None) -> Dict[str, Any]:
                """Record the control loop (every cycle: q, dq, tau, references, feed-forward, gains) until
                record_stop. Use it to capture what happens during motions or manual operation."""
                t = _tuner()
                n = tcall(t.recorder.start, name, {"revision": t.store.head})
                return {"ok": True, "session": n}

            @mcp.tool(title="Stop recording", annotations=DATA)
            def record_stop(joints: Joints = None) -> Dict[str, Any]:
                """Stop the recording and return its feature analysis."""
                log = tcall(_tuner().recorder.stop)
                return {"session": log.meta.get("name"), "analysis": analyze(log, joints)}

            @mcp.tool(title="Import log", annotations=DATA)
            def import_log(
                path: Annotated[str, Field(description="CSV / TSV file on this machine, e.g. a PlotJuggler or "
                                                       "rosbag export or another controller's log")],
                name: Annotated[Optional[str], Field(description="session name (default: the file name)")] = None,
                mapping: Annotated[Optional[Dict[str, Union[str, List[str]]]], Field(
                    description="only when detection fails: {'t': col, 'q': [col per joint], 'q_ref': [...], "
                                "'dq', 'dq_ref', 'tau', 'tau_ff', 'kp' or 'err' (q_ref-q): [...]}")] = None,
                angles: Annotated[str, Field(description="rad | deg | auto")] = "auto",
                time_unit: Annotated[str, Field(description="s | ms | us | ns | auto")] = "auto",
                rate_hz: Annotated[Optional[float], Field(gt=0, description="sample rate, for a file without "
                                                                            "a time column")] = None,
                joints: Joints = None) -> Dict[str, Any]:
                """Import a control-loop log recorded by another tool as a session, then analyse it like a
                recording (analyze_session, compare_sessions, get_signals, plot_session all work on it).
                Columns are recognised from their names (q1, joint2_pos, j3_target, tau_ff_4,
                /joint_states/joint_2/position ...). Check the returned report: which column became which
                signal, the units, and what is missing (those metrics stay null). Joints are numbered from 1
                in the order of the report's 'joints'."""
                n, log, rep = tcall(import_csv, path, _tuner().recorder.dir, name, mapping=mapping, angles=angles,
                                    time_unit=time_unit, rate_hz=rate_hz)
                return {"session": n, "import": rep, "analysis": tcall(analyze, log, joints)}

        @mcp.tool(title="Recorded sessions", annotations=RO)
        def list_sessions(limit: Annotated[int, Field(ge=1, le=200)] = 20) -> List[Dict[str, Any]]:
            """Control-loop logs on disk (experiments, search trials, manual recordings), newest first."""
            return _tuner().recorder.list()[:limit]

        @mcp.tool(title="Analyze session", annotations=RO)
        def analyze_session(session: str, joints: Joints = None,
                            t0_s: Optional[float] = None, t1_s: Optional[float] = None) -> Dict[str, Any]:
            """Features of a recorded session (optionally a time window): tracking error, step response,
            rest behaviour, oscillation, model mismatch, faults and observations."""
            log = _log(session)
            if t0_s is not None or t1_s is not None:
                log = log.slice(t0_s, t1_s)
            return tcall(analyze, log, joints)

        @mcp.tool(title="Signal samples", annotations=RO)
        def get_signals(session: str, signals: List[Signal], joints: List[int],
                        t0_s: Optional[float] = None, t1_s: Optional[float] = None,
                        max_points: Annotated[int, Field(ge=10, le=2000)] = 150,
                        degrees: bool = True) -> Dict[str, Any]:
            """Downsampled raw signals of a session as columns (peaks of the tracking error are kept).
            Angles in degrees unless degrees=false. Prefer analyze_session; use this for details."""
            bad = [s for s in signals if s not in SIGNALS + DERIVED + ("gripper_width",)]
            if bad:
                raise ToolError(f"unknown signal(s) {bad}")
            return tcall(_log(session).table, signals, joints, max_points, t0_s, t1_s, degrees)

        @mcp.tool(title="Compare sessions", annotations=RO)
        def compare_sessions(a: str, b: str, joints: Joints = None) -> Dict[str, Any]:
            """Metric-by-metric comparison of two sessions (b relative to a; 'better' marks the lower value)."""
            la, lb = _log(a), _log(b)
            j = joints or (la.meta.get("experiment") or {}).get("joints")
            ra, rb = tcall(analyze, la, j), tcall(analyze, lb, j)
            return {"a": a, "b": b, "revision_a": la.meta.get("revision"), "revision_b": lb.meta.get("revision"),
                    "metrics": compare(ra, rb), "observations_a": ra["observations"],
                    "observations_b": rb["observations"]}

        @mcp.tool(title="Plot session", annotations=RO)
        def plot_session(session: str, joints: List[int],
                         signals: List[Signal] = ["q", "q_ref"],  # noqa: B006 - pydantic copies defaults
                         t0_s: Optional[float] = None, t1_s: Optional[float] = None) -> Image:
            """PNG plot of signals for the given joints (one panel per joint), for visual inspection."""
            return Image(data=tcall(_plot, _log(session), signals, joints, t0_s, t1_s), format="png")

    # ================================================================== tuning
    if "tuning" not in toolsets:
        return

    @mcp.tool(title="Tunable parameters", annotations=RO)
    def list_params(group: Annotated[Optional[str], Field(
            description="gains | feedforward | integrator | friction | teach | limits")] = None) -> Dict[str, Any]:
        """Every run-time tunable parameter: meaning, unit, current value and the range the tuning policy allows
        (per joint for per-joint parameters). Also the policy itself and the current revision."""
        t = _tuner()
        return {"revision": t.store.head, "policy": t.policy.to_dict(), "params": t.specs(group)}

    @mcp.tool(title="Parameter values", annotations=RO)
    def get_params(revision: Optional[Revision] = None) -> Dict[str, Any]:
        """Parameter values of a revision (default: what the arm runs now)."""
        t = _tuner()
        r = tcall(t.store.resolve, revision if revision is not None else "head")
        return {"revision": r.id, "params": r.params if revision is not None else t.current()}

    @mcp.tool(title="Parameter history", annotations=RO)
    def param_history(limit: Annotated[int, Field(ge=1, le=200)] = 15,
                      source: Annotated[Optional[str], Field(description="filter: agent | search | rollback | ...")] = None
                      ) -> List[Dict[str, Any]]:
        """Revisions, newest first: what changed versus the parent, why (note), where from, experiment costs,
        tags and whether the revision faulted."""
        return _tuner().history(limit, source)

    @mcp.tool(title="Parameter diff", annotations=RO)
    def param_diff(a: Revision, b: Revision = "head") -> List[Dict[str, Any]]:
        """Values that differ between two revisions."""
        return tcall(_tuner().diff, a, b)

    @mcp.tool(title="Search status", annotations=RO)
    def tune_status(search_id: Optional[str] = None,
                    last: Annotated[int, Field(ge=0, le=100)] = 5) -> Dict[str, Any]:
        """Progress of a search (default: the latest): trials done, best so far, recent trials, cost curve."""
        return tcall(_tuner().search_status, search_id, last)

    @mcp.tool(title="Searches", annotations=RO)
    def list_searches() -> List[Dict[str, Any]]:
        """Searches run on this robot and mode."""
        return _tuner().list_searches()

    if read_only:
        return

    @mcp.tool(title="Set parameters", annotations=ToolAnnotations(read_only_hint=False, destructive_hint=True,
                                                                   idempotent_hint=False, open_world_hint=False))
    def set_params(changes: Annotated[Dict[str, Union[float, List[float]]], Field(
                       description="{'control.kp[2]': 180, 'control.kd': [..one per joint..], 'control.ki': 1.0}")],
                   note: Annotated[str, Field(description="why (kept in the history)")] = "") -> ParamChange:
        """Change control parameters while the arm runs. Creates a revision. A value outside the range the
        policy allows (list_params 'allowed') is refused, and the error says that range."""
        r = tcall(_tuner().set, changes, note, "agent")
        return ParamChange(revision=r["revision"], parent=r.get("parent"), changes=r["changes"], note=r.get("note"))

    @mcp.tool(title="Roll back parameters", annotations=ToolAnnotations(read_only_hint=False, destructive_hint=True,
                                                                         idempotent_hint=False, open_world_hint=False))
    def rollback(revision: Revision, note: str = "") -> ParamChange:
        """Re-apply the parameters of an earlier revision (as a new revision; history is never rewritten)."""
        r = tcall(_tuner().rollback, revision, note)
        return ParamChange(revision=r["revision"], changes=r["changes"], note=f"restored revision {r['restored']}")

    @mcp.tool(title="Tag revision", annotations=DATA)
    def tag_revision(revision: Revision, tag: str) -> Dict[str, Any]:
        """Name a revision (e.g. 'good-j2'); tags can be used wherever a revision is expected."""
        return tcall(_tuner().tag, revision, tag)

    @mcp.tool(title="Export parameters", annotations=DATA)
    def export_params(revision: Revision = "head", name: Optional[str] = None) -> Dict[str, Any]:
        """Write a revision as a config overlay YAML for the operator (path + content). It is not applied to
        the robot's default configuration automatically."""
        return tcall(_tuner().export, revision, name)

    @mcp.tool(title="Run experiment", annotations=MOVE)
    async def run_experiment(ctx: Context, experiment: Experiment, objective: Objective = None) -> Dict[str, Any]:
        """Run a repeatable excitation with the current parameters and return its features, observations and
        cost (lower is better). The same experiment (same 'key') is comparable across revisions."""
        cancel = threading.Event()
        done = anyio.Event()
        result: Dict[str, Any] = {}

        def work():
            try:
                result["r"] = _tuner().experiment(experiment.model_dump(), objective, cancel=cancel)
            except Exception as e:  # noqa: BLE001
                result["e"] = e

        async def progress():
            k = 0
            while not done.is_set():
                await ctx.report_progress(k, None, "experiment running")
                k += 1
                with anyio.move_on_after(0.5):
                    await done.wait()

        try:
            async with anyio.create_task_group() as tg:
                tg.start_soon(progress)
                await anyio.to_thread.run_sync(work)
                done.set()
        except anyio.get_cancelled_exc_class():
            cancel.set()
            raise
        if "e" in result:
            e = result["e"]
            raise ToolError(str(e)) if isinstance(e, (RuntimeError, ValueError)) else e
        return result["r"]

    @mcp.tool(title="Start parameter search", annotations=MOVE)
    def tune_start(space: Annotated[List[SpaceDim], Field(min_length=1, max_length=12)], experiment: Experiment,
                   objective: Objective = None,
                   budget: Annotated[int, Field(ge=1, le=500, description="number of trials")] = 20,
                   method: Annotated[str, Field(description=f"{list(METHODS)}; bayes is a good default")] = "bayes",
                   seed: Optional[int] = None,
                   apply_best: Annotated[bool, Field(description="apply the best parameters at the end "
                                                                 "(else restore the start)")] = True,
                   initial_points: Annotated[Optional[List[Dict[str, float]]], Field(
                       description="your own candidates to try first, e.g. [{'control.kp[2]': 250}]")] = None
                   ) -> Dict[str, Any]:
        """Start a background search: each trial applies candidate parameters, runs the experiment and scores
        it. The current parameters are the first trial. Poll tune_status; tune_stop ends it early."""
        jid = tcall(_tuner().start_search, [d.model_dump(exclude_none=True) for d in space], experiment.model_dump(),
                    objective, budget, method, seed, apply_best, initial_points)
        return {"search_id": jid, "status": "running",
                "hint": "poll tune_status(search_id) every 10-30 s; motion tools are refused while it runs"}

    @mcp.tool(title="Stop search", annotations=ACT)
    def tune_stop(search_id: Optional[str] = None) -> Dict[str, Any]:
        """Stop a running search after the current trial; the best (or start) parameters are applied.
        An interactive search (search_suggest) is closed and the parameters are left as they are."""
        return tcall(_tuner().stop_search, search_id)

    @mcp.tool(title="Suggest search candidate", annotations=ToolAnnotations(
        read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=False))
    def search_suggest(search_id: Annotated[Optional[str], Field(
                           description="continue this search; omit (and give space) to start one")] = None,
                       space: Annotated[Optional[List[SpaceDim]], Field(
                           min_length=1, max_length=12, description="new search only")] = None,
                       experiment: Annotated[Optional[Experiment], Field(
                           description="new search only (optional): the experiment that scores a candidate; "
                                       "then search_report reads the cost from its result")] = None,
                       objective: Objective = None,
                       method: Annotated[str, Field(description=f"{list(METHODS)}; bayes is a good default")] = "bayes",
                       budget: Annotated[int, Field(ge=1, le=500, description="number of trials")] = 20,
                       seed: Optional[int] = None,
                       apply: Annotated[bool, Field(description="apply the candidate as a revision (no step "
                                                                "limit inside the search space)")] = False
                       ) -> Dict[str, Any]:
        """Step-by-step search: ask the built-in optimiser for its next candidate, evaluate it yourself, then
        search_report the result. Trial 0 is the current parameters. Nothing moves; asking again before
        reporting returns the same candidate. Typical loop: search_suggest(apply=true) -> run_experiment ->
        search_report(search_id, trial)."""
        if search_id is None and space is None:
            raise ToolError("give space (and optionally experiment) to start a search, or search_id to continue one")
        new = search_id is None
        if not new and (experiment is not None or objective is not None):
            raise ToolError("the experiment and objective are fixed when a search starts: omit them, or start a "
                            "new search without search_id")
        return tcall(_tuner().suggest, search_id, [d.model_dump(exclude_none=True) for d in space] if new else None,
                     experiment.model_dump() if new and experiment is not None else None,
                     objective if new else None, method, budget, seed, apply)

    @mcp.tool(title="Report search result", annotations=DATA)
    def search_report(search_id: str,
                      trial: Annotated[Optional[int], Field(
                          description="the trial number search_suggest gave; omit to add a point of your own "
                                      "(changes or revision)")] = None,
                      cost: Annotated[Optional[float], Field(
                          description="lower is better; omit to compute it from the search experiment's result "
                                      "on the trial's revision")] = None,
                      revision: Annotated[Optional[Revision], Field(
                          description="the revision the candidate ran on (default: the one search_suggest "
                                      "applied)")] = None,
                      changes: Annotated[Optional[Dict[str, float]], Field(
                          description="a point of your own inside the space, e.g. {'control.kd[2]': 2.0}")] = None,
                      note: str = "") -> Dict[str, Any]:
        """Tell a step-by-step search how a candidate did, so its next suggestion takes it into account.
        Returns the best trial so far; when the budget is used up, how to apply the best one."""
        return tcall(_tuner().report, search_id, trial, cost, revision, changes, note)

    # ------------------------------------------------------------------ resources / prompts
    @mcp.resource("robotune://tuning/params", name="tuning-params", title="Tunable parameters",
                  mime_type="application/json")
    def res_params() -> str:
        import json
        t = _tuner()
        return json.dumps({"revision": t.store.head, "params": t.specs()}, indent=1)

    @mcp.resource("robotune://tuning/history", name="tuning-history", title="Parameter history",
                  mime_type="application/json")
    def res_history() -> str:
        import json
        return json.dumps(_tuner().history(50), indent=1, default=str)

    @mcp.prompt(title="Tune a joint")
    def tune_joint(joint: int, goal: str = "track motions closely without overshoot or chatter") -> str:
        """Plan for tuning one joint's gains with measurements, history and the built-in search."""
        return (f"Tune joint {joint} of the robot arm. Goal: {goal}.\n"
                "1. get_state; enable_arm if IDLE. list_params to see current values and allowed ranges.\n"
                f"2. Baseline: run_experiment kind=step joints=[{joint}] amplitude_deg=10 (keep these settings for "
                "every comparison). Read the observations and the cost.\n"
                "3. If one observation clearly names a parameter, try one set_params step on it with a note, re-run "
                "the same experiment and compare. Undo with rollback if it got worse.\n"
                f"4. Then tune_start over control.kp and control.kd of joint {joint} (ranges inside list_params "
                "'allowed'), budget 15-25, method bayes, same experiment; poll tune_status until done.\n"
                "5. Verify the result once more with run_experiment, and also a kind=hold experiment for chatter.\n"
                "6. Report baseline vs final cost and features, the revision ids, and tag the final revision.")

    @mcp.prompt(title="Diagnose tracking")
    def diagnose_tracking(session: Optional[str] = None) -> str:
        """Find out why the arm tracks badly from a recorded session or a fresh measurement."""
        src = f"analyze_session session='{session}'" if session else \
            "run_experiment kind=step on each joint in turn (amplitude_deg 8)"
        return (f"Diagnose the arm's tracking. Start with {src}. For each joint list: tracking error, overshoot, "
                "settling, static error at rest, chatter and the PD torque at rest (model mismatch). Use "
                "get_signals or plot_session only where the features are ambiguous. Conclude with the likely "
                "causes (gains, feed-forward / payload model, friction model, integrator) and a short, prioritised "
                "list of set_params experiments to try. Do not change parameters unless the user asks.")


def _plot(log: LogData, signals: List[str], joints: List[int], t0, t1) -> bytes:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ValueError("plot_session needs matplotlib (pip install matplotlib)") from e
    import numpy as np
    d = log.slice(t0, t1)
    if not joints or len(joints) > 8:
        raise ValueError("give 1-8 joints")
    fig, axes = plt.subplots(len(joints), 1, figsize=(8, 2.2 * len(joints)), sharex=True, squeeze=False)
    for ax, j in zip(axes[:, 0], joints):
        if not 1 <= j <= d.dof:
            raise ValueError(f"joints are numbered 1..{d.dof}")
        for s in signals:
            y = d.signal(s)[:, j - 1]
            ang = s in ("q", "q_ref", "dq", "dq_ref", "err")
            ax.plot(d.t, np.degrees(y) if ang else y, label=s + (" (deg)" if ang else ""), lw=1)
        ax.set_ylabel(f"J{j}")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=7)
    axes[-1, 0].set_xlabel("t (s)")
    fig.suptitle(f"{log.meta.get('name', '')}  rev {log.meta.get('revision', '?')}", fontsize=9)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90)
    plt.close(fig)
    return buf.getvalue()
