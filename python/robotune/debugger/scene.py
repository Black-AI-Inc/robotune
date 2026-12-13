# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""URDF visual scene of the configured robot (arm + optional gripper): visuals and forward kinematics for display."""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import load_config
from ..transforms import make_pose


def _floats(s: Optional[str], n=3) -> np.ndarray:
    return np.array([float(v) for v in s.split()]) if s else np.zeros(n)


def _rot(axis: np.ndarray, angle: float) -> np.ndarray:
    a = axis / (np.linalg.norm(axis) + 1e-12)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = np.eye(4)
    t[:3, :3] = np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k
    return t


@dataclass
class Visual:
    mesh: Optional[Path]           # mesh file, or None for a primitive
    origin: np.ndarray
    rgba: Tuple[float, float, float, float]
    shape: Optional[tuple] = None  # ("cylinder", radius, length) | ("box", x, y, z) | ("sphere", radius)


@dataclass
class Joint:
    name: str
    type: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray
    lower: float = -math.pi
    upper: float = math.pi


@dataclass
class UrdfScene:
    root: str
    links: Dict[str, List[Visual]] = field(default_factory=dict)
    joints: Dict[str, Joint] = field(default_factory=dict)

    @classmethod
    def load(cls, urdf: Path, mesh_dir: Optional[Path] = None) -> "UrdfScene":
        """mesh_dir: where mesh files are looked up by name (default: relative to the URDF)."""
        tree = ET.parse(urdf).getroot()
        sc = cls(root="")
        children = set()
        for j in tree.findall("joint"):
            o = j.find("origin")
            lim = j.find("limit")
            ax = j.find("axis")
            jt = Joint(j.get("name"), j.get("type"), j.find("parent").get("link"), j.find("child").get("link"),
                       make_pose(_floats(o.get("xyz") if o is not None else None),
                                 _floats(o.get("rpy") if o is not None else None)),
                       _floats(ax.get("xyz")) if ax is not None else np.array([0.0, 0, 1]),
                       float(lim.get("lower", -math.pi)) if lim is not None else -math.pi,
                       float(lim.get("upper", math.pi)) if lim is not None else math.pi)
            sc.joints[jt.name] = jt
            children.add(jt.child)
        for link in tree.findall("link"):
            name = link.get("name")
            vis = []
            for v in link.findall("visual"):
                o = v.find("origin")
                col = v.find("material/color")
                rgba = tuple(float(x) for x in col.get("rgba").split()) if col is not None else (0.7, 0.7, 0.7, 1)
                origin = make_pose(_floats(o.get("xyz") if o is not None else None),
                                   _floats(o.get("rpy") if o is not None else None))
                m, g = v.find("geometry/mesh"), v.find("geometry")
                if m is not None:
                    fn = m.get("filename").replace("package://", "")
                    path = mesh_dir / Path(fn).name if mesh_dir is not None else (urdf.parent / fn).resolve()
                    vis.append(Visual(path, origin, rgba))
                elif g is not None and g.find("cylinder") is not None:
                    c = g.find("cylinder")
                    vis.append(Visual(None, origin, rgba, ("cylinder", float(c.get("radius")), float(c.get("length")))))
                elif g is not None and g.find("box") is not None:
                    vis.append(Visual(None, origin, rgba, ("box", *_floats(g.find("box").get("size")))))
                elif g is not None and g.find("sphere") is not None:
                    vis.append(Visual(None, origin, rgba, ("sphere", float(g.find("sphere").get("radius")))))
            sc.links[name] = vis
            if name not in children:
                sc.root = name
        return sc

    def fk(self, values: Dict[str, float], base: np.ndarray = np.eye(4)) -> Dict[str, np.ndarray]:
        """World pose of every link for the given joint values (missing joints = 0)."""
        poses = {self.root: base}
        pending = list(self.joints.values())
        while pending:
            rest = []
            for j in pending:
                if j.parent not in poses:
                    rest.append(j)
                    continue
                t = poses[j.parent] @ j.origin
                v = values.get(j.name, 0.0)
                if j.type in ("revolute", "continuous"):
                    t = t @ _rot(j.axis, v)
                elif j.type == "prismatic":
                    s = np.eye(4)
                    s[:3, 3] = j.axis / (np.linalg.norm(j.axis) + 1e-12) * v
                    t = t @ s
                poses[j.child] = t
            if len(rest) == len(pending):
                break
            pending = rest
        return poses

    def parent_joint(self, link: str) -> Optional[Joint]:
        for j in self.joints.values():
            if j.child == link:
                return j
        return None


class RobotScene:
    """Arm + optional gripper from the robot profile's `visual` section. Link keys are 'arm/<link>' and
    'grip/<link>'."""

    def __init__(self, cfg: Optional[dict] = None):
        if cfg is None:
            _, cfg = load_config()
        vis = cfg.get("visual") or {}
        pdir = Path(cfg.get("profile_dir", "."))
        if "urdf" not in vis:
            raise ValueError(f"robot profile {cfg.get('robot')!r} has no visual.urdf for the 3D view")
        self.arm = UrdfScene.load(pdir / vis["urdf"], pdir / vis["meshes"] if vis.get("meshes") else None)
        model_joints = [j["name"] for j in yaml_joints(cfg)]
        self.ARM_JOINTS = model_joints or [j.name for j in self.arm.joints.values() if j.type in ("revolute", "continuous")]
        self.flange = vis.get("flange_link") or self.arm.joints[self.ARM_JOINTS[-1]].child
        g = vis.get("gripper")
        self.grip = None
        self.prismatic: List[str] = []
        if g and cfg.get("gripper", {}).get("backend", "none") != "none" or (g and g.get("always")):
            self.grip = UrdfScene.load(pdir / g["urdf"], pdir / g["meshes"] if g.get("meshes") else None)
            self.prismatic = [j.name for j in self.grip.joints.values() if j.type == "prismatic"]
            self.mount = make_pose(g.get("mount_xyz", [0, 0, 0]), g.get("mount_rpy", [0, 0, 0]))
            self.finger_closed = float(g.get("finger_closed", 0.0))
            self.finger_per_width = float(g.get("finger_per_width", -0.5))
        self.dof = len(self.ARM_JOINTS)

    def visuals(self):
        for name, vis in self.arm.links.items():
            for v in vis:
                yield f"arm/{name}", v
        if self.grip is not None:
            for name, vis in self.grip.links.items():
                for v in vis:
                    yield f"grip/{name}", v

    def poses(self, q: Sequence[float], width: float = 0.07) -> Dict[str, np.ndarray]:
        arm = self.arm.fk({n: float(v) for n, v in zip(self.ARM_JOINTS, q)})
        out = {f"arm/{k}": v for k, v in arm.items()}
        if self.grip is not None:
            s = self.finger_closed + self.finger_per_width * max(0.0, float(width))
            grip = self.grip.fk({n: s for n in self.prismatic}, base=arm[self.flange] @ self.mount)
            out.update({f"grip/{k}": v for k, v in grip.items()})
        return out

    def joint_index_of(self, key: str) -> Optional[int]:
        """Arm joint (0-based) that moves the given link key; gripper links belong to the last joint."""
        if key.startswith("grip/"):
            return self.dof - 1
        j = self.arm.parent_joint(key.split("/", 1)[1])
        return self.ARM_JOINTS.index(j.name) if j is not None and j.name in self.ARM_JOINTS else None

    def joint_frame(self, q: Sequence[float], idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """(axis, pivot) of arm joint idx in the world for configuration q."""
        j = self.arm.joints[self.ARM_JOINTS[idx]]
        poses = self.arm.fk({n: float(v) for n, v in zip(self.ARM_JOINTS, q)})
        t = poses[j.parent] @ j.origin
        a = t[:3, :3] @ j.axis
        return a / (np.linalg.norm(a) + 1e-12), t[:3, 3]


def yaml_joints(cfg: dict) -> List[dict]:
    """Joint list of the model file named in the config (names in chain order)."""
    import yaml
    try:
        return list(yaml.safe_load(Path(cfg["model"]).read_text()).get("joints", []))
    except (OSError, KeyError, AttributeError):
        return []


def revolute_delta(axis: np.ndarray, pivot: np.ndarray, p0: np.ndarray, p1: np.ndarray, view_dir: np.ndarray) -> float:
    """Signed rotation about `axis` that takes p0 to p1 (both projected on the joint plane).
    When the view is edge-on to the plane, falls back to a screen-space linear mapping."""
    if abs(float(np.dot(view_dir, axis))) > 0.3:
        v0 = p0 - pivot - np.dot(p0 - pivot, axis) * axis
        v1 = p1 - pivot - np.dot(p1 - pivot, axis) * axis
        n0, n1 = np.linalg.norm(v0), np.linalg.norm(v1)
        if n0 < 1e-9 or n1 < 1e-9:
            return 0.0
        return float(math.atan2(np.dot(np.cross(v0, v1), axis), np.dot(v0, v1)))
    tangent = np.cross(axis, p0 - pivot)
    r = np.linalg.norm(p0 - pivot)
    if np.linalg.norm(tangent) < 1e-9 or r < 1e-6:
        return 0.0
    return float(np.dot(p1 - p0, tangent / np.linalg.norm(tangent)) / r)
