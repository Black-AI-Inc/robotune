# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Black-box search over control parameters, in an ask / tell form so any evaluator (simulator, real arm, or an
LLM proposing its own candidates) can drive it.

    space = SearchSpace.from_list([{"param": "control.kp", "joint": 2, "lo": 100, "hi": 300},
                                   {"param": "control.kd", "joint": 2, "lo": 0.5, "hi": 3}], dof=7)
    opt = make_optimizer("bayes", space, x0=space.encode(current_params), seed=0)
    for _ in range(20):
        x = opt.ask()                                # unit-cube point
        changes = space.decode(x)                    # {"control.kp[2]": 187.3, "control.kd[2]": 1.4}
        opt.tell(x, evaluate(changes))
    opt.best                                         # (x, cost)

Methods (numpy only; no extra dependency):
  bayes        Gaussian-process Bayesian optimisation (expected improvement). Best for 1-6 parameters and
               expensive trials (real hardware). Default.
  nelder_mead  Nelder-Mead simplex, bounded. Good local refinement from the current parameters.
  coordinate   Pattern search, one parameter at a time with a shrinking step. Transparent and safe: every
               trial changes one value by a known step from the best so far.
  random       Latin-hypercube random sampling. A baseline / first look at the landscape.
  optuna       TPE from Optuna (pip install optuna), if installed.
Every optimiser evaluates x0 (the current parameters) first, so a search never reports something worse than
where it started. Points evaluated elsewhere can be added with tell(x, cost, external=True).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .params import SPEC, Params, ParamError, get_value, key_label

METHODS = ("bayes", "nelder_mead", "coordinate", "random", "optuna")


@dataclass
class Dim:
    param: str
    joint: Optional[int]   # 0-based, None for whole-arm parameters
    lo: float
    hi: float
    log: bool = False

    @property
    def key(self) -> str:
        return key_label(self.param, self.joint)

    def to_dict(self) -> dict:
        return {"param": self.param, "joint": None if self.joint is None else self.joint + 1, "lo": self.lo,
                "hi": self.hi, "log": self.log}


class SearchSpace:
    def __init__(self, dims: List[Dim]):
        if not dims:
            raise ParamError("the search space is empty")
        keys = [d.key for d in dims]
        if len(set(keys)) != len(keys):
            raise ParamError("a parameter appears twice in the search space")
        self.dims = dims

    @classmethod
    def from_list(cls, items: Sequence[dict], dof: int) -> "SearchSpace":
        """items: {"param", "joint" (1-based, required for per-joint parameters unless "joints" is given),
        "joints" (list: one dimension per joint), "lo", "hi", "log"}"""
        dims = []
        for it in items:
            name = it.get("param") or it.get("name")
            if name not in SPEC:
                raise ParamError(f"unknown parameter '{name}'")
            spec = SPEC[name]
            joints = it.get("joints") or ([it["joint"]] if it.get("joint") is not None else [None])
            for j in joints:
                if spec.per_joint and j is None:
                    raise ParamError(f"{name} is per joint: give 'joint' (1..{dof}) or 'joints'")
                if not spec.per_joint and j is not None:
                    raise ParamError(f"{name} is one value for the whole arm: drop 'joint'")
                if j is not None and not 1 <= int(j) <= dof:
                    raise ParamError(f"joints are numbered 1..{dof}")
                lo, hi = float(it["lo"]), float(it["hi"])
                if not lo < hi:
                    raise ParamError(f"{name}: lo must be < hi")
                log = bool(it.get("log", spec.log_scale and lo > 0))
                dims.append(Dim(name, None if j is None else int(j) - 1, lo, hi, log and lo > 0))
        return cls(dims)

    @property
    def d(self) -> int:
        return len(self.dims)

    def to_list(self) -> List[dict]:
        return [d.to_dict() for d in self.dims]

    def encode(self, params: Params) -> np.ndarray:
        """Parameter values -> unit cube (clipped)."""
        x = []
        for d in self.dims:
            v = get_value(params, d.param, d.joint)
            if d.log:
                u = (math.log(max(v, 1e-12)) - math.log(d.lo)) / (math.log(d.hi) - math.log(d.lo))
            else:
                u = (v - d.lo) / (d.hi - d.lo)
            x.append(min(1.0, max(0.0, u)))
        return np.asarray(x)

    def decode(self, x: Sequence[float]) -> Dict[str, float]:
        """Unit cube -> {"control.kp[2]": value, ...}"""
        out = {}
        for d, u in zip(self.dims, np.clip(np.asarray(x, float), 0.0, 1.0)):
            v = math.exp(math.log(d.lo) + u * (math.log(d.hi) - math.log(d.lo))) if d.log else d.lo + u * (d.hi - d.lo)
            out[d.key] = float(f"{v:.6g}")
        return out


class Optimizer:
    """ask() -> unit-cube point; tell(x, cost). Lower cost is better."""

    def __init__(self, d: int, x0: Optional[np.ndarray] = None, seed: Optional[int] = None):
        self.d = d
        self.rng = np.random.default_rng(seed)
        self.x0 = np.full(d, 0.5) if x0 is None else np.clip(np.asarray(x0, float), 0, 1)
        self.X: List[np.ndarray] = []
        self.y: List[float] = []
        self._pending: Optional[np.ndarray] = None

    @property
    def best(self) -> Tuple[Optional[np.ndarray], float]:
        if not self.y:
            return None, math.inf
        i = int(np.argmin(self.y))
        return self.X[i], self.y[i]

    def ask(self) -> np.ndarray:
        if self._pending is None:
            self._pending = np.clip(self._next(), 0.0, 1.0)
        return self._pending.copy()

    def tell(self, x: Sequence[float], cost: float, external: bool = False):
        x = np.clip(np.asarray(x, float), 0.0, 1.0)
        cost = float(cost) if np.isfinite(cost) else 1e12
        self.X.append(x)
        self.y.append(cost)
        if not external:
            self._pending = None
            self._observe(x, cost)

    # subclasses
    def _next(self) -> np.ndarray:
        raise NotImplementedError

    def _observe(self, x: np.ndarray, cost: float):
        pass


class _GeneratorOptimizer(Optimizer):
    """Optimisers written as generators: `x = yield point` style, receiving the cost of each point."""

    def __init__(self, d, x0=None, seed=None):
        super().__init__(d, x0, seed)
        self._gen = self._run()
        self._next_x = next(self._gen)

    def _next(self):
        return self._next_x

    def _observe(self, x, cost):
        try:
            self._next_x = self._gen.send(cost)
        except StopIteration:  # converged: keep sampling around the best point
            bx, _ = self.best
            self._gen = iter(())
            self._next_x = np.clip(bx + self.rng.normal(0, 0.02, self.d), 0, 1)

    def _run(self) -> Iterator[np.ndarray]:
        raise NotImplementedError


class RandomSearch(Optimizer):
    def __init__(self, d, x0=None, seed=None, batch: int = 16):
        super().__init__(d, x0, seed)
        self._queue: List[np.ndarray] = [self.x0.copy()]
        self.batch = batch

    def _next(self):
        if not self._queue:
            n = self.batch  # Latin hypercube batch
            cut = (np.arange(n)[:, None] + self.rng.random((n, self.d))) / n
            for k in range(self.d):
                cut[:, k] = self.rng.permutation(cut[:, k])
            self._queue = list(cut)
        return self._queue.pop(0)


class CoordinateSearch(_GeneratorOptimizer):
    def __init__(self, d, x0=None, seed=None, step: float = 0.25, min_step: float = 0.01):
        self.step0, self.min_step = step, min_step
        super().__init__(d, x0, seed)

    def _run(self):
        best = self.x0.copy()
        fbest = yield best.copy()
        step = self.step0
        while step >= self.min_step:
            improved = False
            for k in range(self.d):
                for sgn in (1.0, -1.0):
                    x = best.copy()
                    x[k] = np.clip(x[k] + sgn * step, 0, 1)
                    if abs(x[k] - best[k]) < 1e-9:
                        continue
                    f = yield x
                    if f < fbest:
                        best, fbest, improved = x, f, True
                        break
            if not improved:
                step /= 2


class NelderMead(_GeneratorOptimizer):
    def __init__(self, d, x0=None, seed=None, initial: float = 0.15, tol: float = 1e-3):
        self.initial, self.tol = initial, tol
        super().__init__(d, x0, seed)

    def _run(self):
        d = self.d
        pts = [self.x0.copy()]
        for k in range(d):
            p = self.x0.copy()
            p[k] = p[k] + self.initial if p[k] + self.initial <= 1 else p[k] - self.initial
            pts.append(p)
        f = []
        for p in pts:
            f.append((yield p))
        pts, f = [np.asarray(p) for p in pts], list(f)
        while True:
            order = np.argsort(f)
            pts, f = [pts[i] for i in order], [f[i] for i in order]
            if max(np.max(np.abs(p - pts[0])) for p in pts[1:]) < self.tol:
                return
            c = np.mean(pts[:-1], axis=0)
            xr = np.clip(c + (c - pts[-1]), 0, 1)
            fr = yield xr
            if fr < f[0]:
                xe = np.clip(c + 2 * (c - pts[-1]), 0, 1)
                fe = yield xe
                pts[-1], f[-1] = (xe, fe) if fe < fr else (xr, fr)
            elif fr < f[-2]:
                pts[-1], f[-1] = xr, fr
            else:
                xc = np.clip(c + 0.5 * (pts[-1] - c), 0, 1)
                fc = yield xc
                if fc < f[-1]:
                    pts[-1], f[-1] = xc, fc
                else:  # shrink towards the best point
                    for i in range(1, len(pts)):
                        pts[i] = pts[0] + 0.5 * (pts[i] - pts[0])
                        f[i] = yield pts[i]


class BayesOpt(Optimizer):
    """GP regression (RBF kernel, lengthscale by marginal likelihood over a small grid) + expected improvement."""

    def __init__(self, d, x0=None, seed=None, n_init: Optional[int] = None):
        super().__init__(d, x0, seed)
        self.n_init = n_init or max(4, 2 * d)
        self._init = [self.x0.copy()]
        cut = (np.arange(self.n_init - 1)[:, None] + self.rng.random((self.n_init - 1, d))) / max(self.n_init - 1, 1)
        for k in range(d):
            cut[:, k] = self.rng.permutation(cut[:, k])
        self._init += list(cut)

    def _next(self):
        if len(self.y) < self.n_init and self._init:
            return self._init.pop(0)
        X = np.asarray(self.X)
        y = np.asarray(self.y)
        # robust scaling: failed trials (huge costs) would flatten the model
        cap = np.percentile(y, 90) + 1.0 if len(y) > 3 else np.max(y)
        y = np.minimum(y, cap)
        mu_y, sd_y = float(np.mean(y)), float(np.std(y)) or 1.0
        yn = (y - mu_y) / sd_y
        ls, K_inv, alpha = self._fit(X, yn)
        bx, _ = self.best
        cand = np.vstack([self.rng.random((2000, self.d)),
                          np.clip(bx + self.rng.normal(0, 0.05, (500, self.d)), 0, 1),
                          np.clip(bx + self.rng.normal(0, 0.15, (500, self.d)), 0, 1)])
        mu, sd = self._predict(X, K_inv, alpha, ls, cand)
        fbest = float(np.min(yn))
        z = (fbest - mu - 0.01) / sd
        ei = (fbest - mu - 0.01) * _norm_cdf(z) + sd * _norm_pdf(z)
        return cand[int(np.argmax(ei))]

    @staticmethod
    def _kernel(A, B, ls):
        d2 = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=-1)
        return np.exp(-0.5 * d2 / ls ** 2)

    def _fit(self, X, y):
        best = None
        noise = 1e-3
        for ls in (0.05, 0.1, 0.2, 0.35, 0.6, 1.0):
            K = self._kernel(X, X, ls) + noise * np.eye(len(X))
            try:
                L = np.linalg.cholesky(K)
            except np.linalg.LinAlgError:
                continue
            a = np.linalg.solve(L.T, np.linalg.solve(L, y))
            nll = 0.5 * y @ a + np.sum(np.log(np.diag(L)))
            if best is None or nll < best[0]:
                best = (nll, ls, L, a)
        if best is None:
            ls = 0.3
            K = self._kernel(X, X, ls) + 1e-2 * np.eye(len(X))
            L = np.linalg.cholesky(K)
            a = np.linalg.solve(L.T, np.linalg.solve(L, y))
            best = (0, ls, L, a)
        _, ls, L, a = best
        return ls, L, a

    def _predict(self, X, L, alpha, ls, C):
        Ks = self._kernel(C, X, ls)
        mu = Ks @ alpha
        v = np.linalg.solve(L, Ks.T)
        var = np.maximum(1.0 - np.sum(v ** 2, axis=0), 1e-9)
        return mu, np.sqrt(var)


class OptunaTPE(Optimizer):
    def __init__(self, d, x0=None, seed=None):
        super().__init__(d, x0, seed)
        try:
            import optuna
        except ImportError as e:
            raise ImportError("method 'optuna' needs Optuna: pip install optuna (or use method 'bayes')") from e
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        self._optuna = optuna
        self.study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=seed))
        self.study.enqueue_trial({f"x{k}": float(v) for k, v in enumerate(self.x0)})
        self._trial = None

    def _next(self):
        self._trial = self.study.ask()
        return np.asarray([self._trial.suggest_float(f"x{k}", 0.0, 1.0) for k in range(self.d)])

    def _observe(self, x, cost):
        if self._trial is not None:
            self.study.tell(self._trial, cost)
            self._trial = None

    def tell(self, x, cost, external=False):
        if external:
            dist = {f"x{k}": self._optuna.distributions.FloatDistribution(0.0, 1.0) for k in range(self.d)}
            self.study.add_trial(self._optuna.trial.create_trial(
                params={f"x{k}": float(v) for k, v in enumerate(np.clip(x, 0, 1))}, distributions=dist,
                value=float(cost)))
        super().tell(x, cost, external)


def _norm_pdf(z):
    return np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)


def _norm_cdf(z):
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2)))


def make_optimizer(method: str, space: SearchSpace, x0: Optional[np.ndarray] = None,
                   seed: Optional[int] = None) -> Optimizer:
    method = (method or "bayes").lower()
    cls = {"bayes": BayesOpt, "nelder_mead": NelderMead, "coordinate": CoordinateSearch, "random": RandomSearch,
           "optuna": OptunaTPE}.get(method)
    if cls is None:
        raise ValueError(f"unknown method '{method}'. Available: {', '.join(METHODS)}")
    return cls(space.d, x0, seed)
