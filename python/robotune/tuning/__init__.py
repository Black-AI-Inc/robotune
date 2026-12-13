# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Control-parameter tuning: data features, versioned parameters with rollback, experiments and search.

    params      the tunable surface (names, units, bounds, meaning)
    store       revision history (commit, tag, rollback, best per experiment)
    data        control-loop logs (record, load, slice, downsample)
    importer    logs from other tools (any CSV / TSV) as robotune sessions
    analysis    features of a log (tracking, step response, rest, oscillation, model mismatch) + observations
    experiments repeatable excitations: step, sine, hold, path
    objective   analysis -> cost
    search      ask/tell optimisers: bayes, nelder_mead, coordinate, random, optuna
    tuner       Tuner: all of the above on one arm, with the operator's TuningPolicy
"""
from .analysis import analyze, compare
from .data import LogData, Recorder
from .importer import LogImportError, import_csv, read_csv
from .experiments import ExperimentError, ExperimentSpec, run_experiment
from .objective import OBJECTIVES, cost
from .params import SPECS, ParamError, apply_changes, diff
from .policy import TuningPolicy
from .search import METHODS, SearchSpace, make_optimizer
from .store import ParamStore, Revision
from .tuner import SearchJob, Tuner, TuningError
from .visualize import plot_compare_png, plot_png, render_html

__all__ = ["analyze", "compare", "LogData", "Recorder", "LogImportError", "import_csv", "read_csv", "ExperimentError", "ExperimentSpec", "run_experiment",
           "OBJECTIVES", "cost", "SPECS", "ParamError", "apply_changes", "diff", "TuningPolicy", "METHODS",
           "SearchSpace", "make_optimizer", "ParamStore", "Revision", "SearchJob", "Tuner", "TuningError",
           "plot_png", "plot_compare_png", "render_html"]
