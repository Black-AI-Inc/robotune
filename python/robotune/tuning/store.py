# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Versioned parameter history (like a tiny git for control parameters).

Every applied parameter set is an immutable revision with a parent, a note, where it came from (agent, search,
GUI, rollback, ...) and the metrics measured with it. Rolling back does not rewrite history: it applies an older
revision's parameters as a new revision. The history lives in one JSON file per robot and mode (sim / hardware),
so simulation results never mix with hardware results.
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .params import Params, diff


@dataclass
class Revision:
    id: int
    parent: Optional[int]
    time: str
    source: str              # startup | agent | user | gui | search:<id> | rollback:<id> | experiment-fault
    note: str
    params: Params
    metrics: Dict[str, dict] = field(default_factory=dict)  # experiment key -> {cost?, summary, session}
    tags: List[str] = field(default_factory=list)
    faulted: bool = False    # an experiment with these parameters ended in a fault

    def summary(self, parent_params: Optional[Params] = None) -> dict:
        d = {"id": self.id, "parent": self.parent, "time": self.time, "source": self.source, "note": self.note,
             "tags": list(self.tags), "faulted": self.faulted}
        if parent_params is not None:
            d["changes"] = diff(parent_params, self.params)
        if self.metrics:
            d["experiments"] = {k: {kk: vv for kk, vv in m.items() if kk in ("cost", "session", "score")}
                                for k, m in self.metrics.items()}
        return d


class ParamStore:
    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.file = self.dir / "history.json"
        self._lock = threading.RLock()
        self._revs: List[Revision] = []
        self.head: Optional[int] = None
        if self.file.exists():
            d = json.loads(self.file.read_text())
            self._revs = [Revision(**r) for r in d.get("revisions", [])]
            self.head = d.get("head")

    # ------------------------------------------------------------------ queries
    def __len__(self):
        return len(self._revs)

    def get(self, rev: int) -> Revision:
        with self._lock:
            if not 0 <= rev < len(self._revs):
                raise KeyError(f"no revision {rev} (history has 0..{len(self._revs) - 1})")
            return self._revs[rev]

    def resolve(self, ref) -> Revision:
        """Revision by id, tag name, 'head', 'head~N' or 'best:<experiment key>'."""
        with self._lock:
            if isinstance(ref, int) or (isinstance(ref, str) and ref.lstrip("-").isdigit()):
                return self.get(int(ref))
            ref = str(ref)
            if ref == "head" and self.head is not None:
                return self.get(self.head)
            if ref.startswith("head~") and self.head is not None:
                r = self.get(self.head)
                for _ in range(int(ref[5:] or 1)):
                    if r.parent is None:
                        break
                    r = self.get(r.parent)
                return r
            if ref.startswith("best:"):
                best = self.best(ref[5:])
                if best is None:
                    raise KeyError(f"no revision has a cost for experiment '{ref[5:]}'")
                return best
            for r in reversed(self._revs):
                if ref in r.tags:
                    return r
            raise KeyError(f"unknown revision or tag '{ref}'")

    def list(self, limit: int = 20, source: Optional[str] = None) -> List[Revision]:
        with self._lock:
            revs = [r for r in self._revs if source is None or r.source.startswith(source)]
            return revs[-limit:][::-1]

    def best(self, experiment_key: str) -> Optional[Revision]:
        with self._lock:
            scored = [r for r in self._revs if not r.faulted and "cost" in r.metrics.get(experiment_key, {})]
            return min(scored, key=lambda r: r.metrics[experiment_key]["cost"]) if scored else None

    def last_good(self, before: Optional[int] = None) -> Optional[Revision]:
        """Newest revision (up to `before`) that is not marked faulted, following parents from head."""
        with self._lock:
            rid = self.head if before is None else before
            while rid is not None:
                r = self._revs[rid]
                if not r.faulted:
                    return r
                rid = r.parent
            return None

    # ------------------------------------------------------------------ changes
    def commit(self, params: Params, source: str, note: str = "", parent: Optional[int] = None) -> Revision:
        with self._lock:
            r = Revision(id=len(self._revs), parent=self.head if parent is None else parent,
                         time=time.strftime("%Y-%m-%dT%H:%M:%S"), source=source, note=note, params=params)
            self._revs.append(r)
            self.head = r.id
            self._save()
            return r

    def attach_metrics(self, rev: int, experiment_key: str, metrics: dict):
        with self._lock:
            self.get(rev).metrics[experiment_key] = metrics
            self._save()

    def mark_faulted(self, rev: int, faulted: bool = True):
        with self._lock:
            self.get(rev).faulted = faulted
            self._save()

    def tag(self, rev: int, name: str):
        with self._lock:
            for r in self._revs:  # a tag names one revision
                if name in r.tags:
                    r.tags.remove(name)
            self.get(rev).tags.append(name)
            self._save()

    def _save(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"format": "robotune.history/1", "head": self.head,
                                   "revisions": [asdict(r) for r in self._revs]}, indent=1))
        os.replace(tmp, self.file)
