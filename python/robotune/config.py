# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Configuration loading: base defaults + robot profile + site file + your file + overrides.

Layers (later ones win):
  1. resources/robotune.yaml                 settings that apply to any arm
  2. the robot profile named by `robot:`  robots/<name>/robot.yaml (bundled), ~/.config/robotune/robots/<name>/robot.yaml,
                                          or a path to a profile file / directory
  3. ~/.config/robotune/robotune.yaml           site settings; its `robots: {<name>: {...}}` entries apply to that robot only
  4. `config`: a YAML path or dict (default: $ROBOTUNE_CONFIG); its `robots: {<name>: {...}}` entries apply to
     that robot only
  5. `overrides`
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import yaml

from . import _core

RESOURCES = Path(__file__).resolve().parent / "resources"
DEFAULT_CONFIG = RESOURCES / "robotune.yaml"
ROBOTS_DIR = RESOURCES / "robots"
DEFAULT_ROBOT = "unitree_r1_7a"
PATH_KEYS = ("model", "calibration_file")


def user_config_dir() -> Path:
    """$XDG_CONFIG_HOME/robotune (defaults to ~/.config/robotune)."""
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "robotune"


def user_config_path() -> Path:
    """Per-user site configuration (joint calibration, port, ...): $XDG_CONFIG_HOME/robotune/robotune.yaml."""
    return user_config_dir() / "robotune.yaml"


def _resolve_paths(d: dict, base: Path) -> dict:
    for key in PATH_KEYS:
        if d.get(key):
            p = Path(d[key]).expanduser()
            d[key] = str(p if p.is_absolute() else (base / p).resolve())
    return d


def _load_file(path: Path) -> dict:
    return _resolve_paths(yaml.safe_load(path.read_text()) or {}, path.parent)


def _deep_merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _to_plain(v):
    """numpy arrays / tuples -> lists so PyYAML can dump them."""
    if hasattr(v, "tolist"):
        return v.tolist()
    if isinstance(v, dict):
        return {k: _to_plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_to_plain(x) for x in v]
    return v


def find_robot_profile(robot: str) -> Path:
    """Profile file for a robot name or path. Looks in ~/.config/robotune/robots/, then the bundled profiles."""
    p = Path(str(robot)).expanduser()
    if p.suffix in (".yaml", ".yml") and p.is_file():
        return p.resolve()
    if p.is_dir() and (p / "robot.yaml").is_file():
        return (p / "robot.yaml").resolve()
    for root in (user_config_dir() / "robots", ROBOTS_DIR):
        f = root / str(robot) / "robot.yaml"
        if f.is_file():
            return f.resolve()
    raise FileNotFoundError(f"robot profile {robot!r} not found; available: {', '.join(list_robots()) or 'none'}")


def list_robots() -> List[str]:
    """Names of the bundled and user robot profiles."""
    names = set()
    for root in (ROBOTS_DIR, user_config_dir() / "robots"):
        if root.is_dir():
            names.update(d.name for d in root.iterdir() if (d / "robot.yaml").is_file())
    return sorted(names)


def load_robot_profile(robot: str) -> dict:
    """The profile as a dict, with model/calibration paths made absolute and `profile_dir` added."""
    f = find_robot_profile(robot)
    d = _load_file(f)
    d["profile_dir"] = str(f.parent)
    d.setdefault("robot", str(robot))
    return d


def load_config(config: Union[None, str, os.PathLike, Dict[str, Any]] = None,
                overrides: Optional[Dict[str, Any]] = None,
                robot: Optional[str] = None) -> Tuple["_core.Config", Dict[str, Any]]:
    """Returns (core config, merged dict). See the module docstring for the layers. `robot` picks the profile
    (it wins over every `robot:` key); $ROBOTUNE_CONFIG=none skips the site file."""
    base = _resolve_paths(yaml.safe_load(DEFAULT_CONFIG.read_text()), RESOURCES)
    env = os.environ.get("ROBOTUNE_CONFIG", "")
    site = {}
    if env.lower() != "none" and user_config_path().is_file():
        site = _load_file(user_config_path())
    if config is None and env and env.lower() != "none":
        config = env
    mine_dir = Path.cwd()
    if isinstance(config, (str, os.PathLike)):
        mine_dir = Path(config).expanduser().resolve().parent
        mine = _load_file(Path(config).expanduser().resolve())
    elif isinstance(config, dict):
        mine = _to_plain(config)
    elif config is None:
        mine = {}
    else:
        raise TypeError("config must be None, a path or a dict")
    ov = _to_plain(overrides or {})

    name = robot or ov.get("robot") or mine.get("robot") or site.get("robot") or base.get("robot") or DEFAULT_ROBOT
    profile = load_robot_profile(name)
    site_robots = site.pop("robots", None) or {}
    site_for_robot = site_robots.get(str(name)) or site_robots.get(Path(str(name)).stem) or {}
    if site_for_robot:
        site_for_robot = _resolve_paths(dict(site_for_robot), user_config_path().parent)
    mine_robots = mine.pop("robots", None) or {}  # e.g. a parameter set exported by robotune.tuning
    mine_for_robot = mine_robots.get(str(name)) or mine_robots.get(Path(str(name)).stem) or {}
    if mine_for_robot:
        mine_for_robot = _resolve_paths(dict(mine_for_robot), mine_dir)

    merged = base
    for layer in (profile, site, site_for_robot, mine, mine_for_robot, ov):
        merged = _deep_merge(merged, layer)
    merged["robot"] = str(name)
    merged.pop("robots", None)
    return _core.Config.from_yaml(yaml.safe_dump(merged), str(profile["profile_dir"])), merged
