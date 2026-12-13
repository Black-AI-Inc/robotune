# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""3D URDF view (PyVistaQt): live robot, reference ghost, TCP frame, trace, target marker, joint dragging."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ..i18n import tr
from ..scene import RobotScene, revolute_delta
from ..theme import ThemeManager, palette

log = logging.getLogger("robotune.debugger")

try:
    import pyvista as pv
    from pyvistaqt import QtInteractor
    from vtkmodules.vtkRenderingCore import vtkCellPicker

    HAS_PYVISTA = True
except Exception as exc:  # pragma: no cover - optional dependency
    HAS_PYVISTA = False
    log.warning("pyvista/pyvistaqt unavailable: %s", exc)


class Viewer3D(QWidget):
    drag_target_changed = Signal(object)   # np.ndarray(dof): new drag target
    send_drag_requested = Signal(object)   # np.ndarray(dof): MoveJ to this target
    RENDER_PERIOD = 1 / 30

    def __init__(self, scene: RobotScene, lower: np.ndarray, upper: np.ndarray, parent=None):
        super().__init__(parent)
        self.scene = scene
        self.lower, self.upper = np.asarray(lower), np.asarray(upper)
        self.plotter = None
        self._actors: Dict[str, List] = {}        # key -> [(actor, visual origin)]
        self._ghost: Dict[str, List] = {}
        self._actor_key = {}
        self._mesh_cache = {}
        self._tcp_actors = []
        self._target_actors = []
        self._trace_actor = None
        self._path_actor = None
        self._last_render = 0.0
        self._q = np.zeros(scene.dof)
        self._width = 0.07
        self._drag_target: Optional[np.ndarray] = None
        self._drag_joint: Optional[int] = None
        self._drag_prev = None
        self._drag_depth = 0.0
        self._hover_key: Optional[str] = None
        self._init_ui()
        ThemeManager.instance().theme_changed.connect(lambda _: self.apply_theme())

    # ------------------------------------------------------------------ UI
    def _init_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        if not HAS_PYVISTA:
            lab = QLabel(tr("v3d.no_pyvista"))
            lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lay.addWidget(lab)
            return
        row = QHBoxLayout()
        row.setContentsMargins(6, 4, 6, 0)
        for key, fn in (("v3d.reset", self.reset_view), ("v3d.front", lambda: self._view("front")),
                        ("v3d.side", lambda: self._view("side")), ("v3d.top", lambda: self._view("top"))):
            b = QPushButton(tr(key))
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addSpacing(8)
        self.cb_ghost = QCheckBox(tr("v3d.ghost"))
        self.cb_ghost.setChecked(True)
        self.cb_tcp = QCheckBox(tr("v3d.tcp"))
        self.cb_tcp.setChecked(True)
        self.cb_trace = QCheckBox(tr("v3d.trace"))
        self.cb_trace.setChecked(True)
        for cb in (self.cb_ghost, self.cb_tcp, self.cb_trace):
            row.addWidget(cb)
        row.addStretch()
        lay.addLayout(row)
        row = QHBoxLayout()
        row.setContentsMargins(6, 0, 6, 0)
        self.btn_drag = QPushButton(tr("v3d.drag"))
        self.btn_drag.setCheckable(True)
        self.btn_drag.toggled.connect(self._on_drag_toggled)
        self.cb_live = QCheckBox(tr("v3d.live"))
        self.btn_send = QPushButton(tr("v3d.send"))
        self.btn_send.clicked.connect(lambda: self._drag_target is not None and
                                      self.send_drag_requested.emit(self._drag_target.copy()))
        self.btn_sync = QPushButton(tr("v3d.sync"))
        self.btn_sync.clicked.connect(self.sync_drag_to_robot)
        for w in (self.btn_drag, self.cb_live, self.btn_send, self.btn_sync):
            row.addWidget(w)
        row.addStretch()
        lay.addLayout(row)
        self.hint = QLabel("")
        self.hint.setObjectName("sub")
        self.hint.setWordWrap(True)
        self.hint.setContentsMargins(8, 0, 0, 0)
        lay.addWidget(self.hint)
        pv.global_theme.allow_empty_mesh = True
        self.plotter = QtInteractor(self, multi_samples=8)
        lay.addWidget(self.plotter, 1)
        self._set_drag_ui(False)

    def _set_drag_ui(self, on: bool):
        self.cb_live.setEnabled(on)
        self.btn_send.setEnabled(on)
        self.btn_sync.setEnabled(on)
        self.hint.setText(tr("v3d.hint") if on else "")

    # ------------------------------------------------------------------ model
    def initialize(self) -> bool:
        if self.plotter is None:
            return False
        p = palette()
        pl = self.plotter
        pl.set_background(p["scene_bottom"], top=p["scene_top"])
        for key, vis in self.scene.visuals():
            mesh = self._load_visual(vis)
            if mesh is None:
                continue
            color = p["link_base"] if key.endswith("base_link") and key.startswith("arm/") else (
                p["gripper"] if key.startswith("grip/") else p["link"])
            a = pl.add_mesh(mesh, color=color, smooth_shading=True, specular=0.35, specular_power=20,
                            ambient=0.15, diffuse=0.8)
            self._actors.setdefault(key, []).append((a, vis.origin))
            self._actor_key[a] = key
            g = pl.add_mesh(mesh, color=p["ghost"], opacity=0.18, pickable=False)
            self._ghost.setdefault(key, []).append((g, vis.origin))
        # ground grid and world axes
        grid = pv.Plane(center=(0, 0, 0), direction=(0, 0, 1), i_size=0.8, j_size=0.8, i_resolution=16, j_resolution=16)
        self._grid = pl.add_mesh(grid, style="wireframe", color=p["grid"], line_width=1, pickable=False, opacity=0.6)
        self._tcp_actors = self._make_frame(0.06, 3)
        self._target_actors = self._make_frame(0.045, 2, sphere=True)
        for a in self._target_actors:
            a.SetVisibility(False)
        pl.add_axes(line_width=2, labels_off=False)
        pl.remove_all_lights()
        for pos, inten in (((1.0, -1.0, 1.5), 0.8), ((-1.0, -0.5, 0.8), 0.35), ((0.0, 1.0, 1.0), 0.3)):
            pl.add_light(pv.Light(position=pos, focal_point=(0, 0, 0.2), intensity=inten))
        pl.add_light(pv.Light(light_type="headlight", intensity=0.25))
        self._picker = vtkCellPicker()
        self._picker.SetTolerance(0.002)
        pl.installEventFilter(self)
        pl.setMouseTracking(True)
        self.set_state(np.zeros(self.scene.dof), 0.07)
        self.reset_view()
        return True

    def _load_visual(self, vis):
        """Mesh file or URDF primitive (cylinder along z, box, sphere), cached."""
        key = vis.mesh if vis.mesh is not None else vis.shape
        mesh = self._mesh_cache.get(key)
        if mesh is not None:
            return mesh
        if vis.mesh is not None:
            if not Path(vis.mesh).is_file():
                return None
            mesh = pv.read(str(vis.mesh))
        elif vis.shape[0] == "cylinder":
            mesh = pv.Cylinder(center=(0, 0, 0), direction=(0, 0, 1), radius=vis.shape[1], height=vis.shape[2],
                               resolution=32)
        elif vis.shape[0] == "box":
            mesh = pv.Cube(x_length=vis.shape[1], y_length=vis.shape[2], z_length=vis.shape[3])
        else:
            mesh = pv.Sphere(radius=vis.shape[1])
        self._mesh_cache[key] = mesh
        return mesh

    def _make_frame(self, size, width, sphere=False):
        pl = self.plotter
        acts = []
        for d, c in (((1, 0, 0), "#f05252"), ((0, 1, 0), "#3ecf8e"), ((0, 0, 1), "#4f8cff")):
            acts.append(pl.add_mesh(pv.Line((0, 0, 0), tuple(size * np.array(d))), color=c, line_width=width + 2,
                                    pickable=False))
        if sphere:
            acts.append(pl.add_mesh(pv.Sphere(radius=0.008), color="#f5a524", pickable=False))
        return acts

    def apply_theme(self):
        if self.plotter is None or not self._actors:
            return
        p = palette()
        self.plotter.set_background(p["scene_bottom"], top=p["scene_top"])
        for key, lst in self._actors.items():
            color = p["link_base"] if key.endswith("base_link") and key.startswith("arm/") else (
                p["gripper"] if key.startswith("dex/") else p["link"])
            for a, _ in lst:
                a.prop.color = color
        for lst in self._ghost.values():
            for g, _ in lst:
                g.prop.color = p["ghost"]
        self._grid.prop.color = p["grid"]
        self.plotter.render()

    # ------------------------------------------------------------------ updates
    @staticmethod
    def _place(lst, poses, key):
        t = poses.get(key)
        if t is None:
            return
        for a, origin in lst:
            a.user_matrix = t @ origin

    def set_state(self, q, width, q_ref=None, width_ref=None, tcp=None, force=False):
        """Measured joints/width (solid), reference (ghost), TCP pose (frame)."""
        if self.plotter is None or not self._actors:
            return
        self._q = np.asarray(q, float)
        self._width = float(width)
        now = time.monotonic()
        if not force and now - self._last_render < self.RENDER_PERIOD:
            return
        self._last_render = now
        poses = self.scene.poses(self._q, self._width)
        for key, lst in self._actors.items():
            self._place(lst, poses, key)
        ghost_q = self._drag_target if self._drag_target is not None else q_ref
        show_ghost = ghost_q is not None and (self._drag_target is not None or self.cb_ghost.isChecked())
        if show_ghost:
            gp = self.scene.poses(np.asarray(ghost_q), self._width if width_ref is None else width_ref)
        for key, lst in self._ghost.items():
            for g, _ in lst:
                g.SetVisibility(bool(show_ghost))
            if show_ghost:
                self._place(lst, gp, key)
        vis_tcp = tcp is not None and self.cb_tcp.isChecked()
        for a in self._tcp_actors:
            a.SetVisibility(vis_tcp)
            if vis_tcp:
                a.user_matrix = np.asarray(tcp)
        self.plotter.render()

    def set_trace(self, points: Optional[np.ndarray]):
        if self.plotter is None:
            return
        if self._trace_actor is not None:
            self.plotter.remove_actor(self._trace_actor, render=False)
            self._trace_actor = None
        if points is not None and len(points) > 2 and self.cb_trace.isChecked():
            self._trace_actor = self.plotter.add_mesh(pv.lines_from_points(np.asarray(points)), color="#f5a524",
                                                      line_width=2, pickable=False)

    def set_path(self, points: Optional[np.ndarray]):
        """Static path overlay (e.g. a teach recording's TCP path)."""
        if self.plotter is None:
            return
        if self._path_actor is not None:
            self.plotter.remove_actor(self._path_actor, render=False)
            self._path_actor = None
        if points is not None and len(points) > 2:
            self._path_actor = self.plotter.add_mesh(pv.lines_from_points(np.asarray(points)), color="#b07cff",
                                                     line_width=3, pickable=False)
        self.plotter.render()

    def set_target_marker(self, pose: Optional[np.ndarray]):
        if self.plotter is None:
            return
        for a in self._target_actors:
            a.SetVisibility(pose is not None)
            if pose is not None:
                a.user_matrix = np.asarray(pose)
        self.plotter.render()

    # ------------------------------------------------------------------ camera
    def reset_view(self):
        if self.plotter is None:
            return
        self.plotter.camera_position = [(0.75, -0.85, 0.65), (0.0, -0.1, 0.18), (0, 0, 1)]
        self.plotter.render()

    def _view(self, which):
        pos = {"front": ((0.0, -1.3, 0.25), (0, 0, 1)), "side": ((1.3, -0.1, 0.25), (0, 0, 1)),
               "top": ((0.0, -0.1, 1.5), (0, 1, 0))}[which]
        self.plotter.camera_position = [pos[0], (0.0, -0.1, 0.18), pos[1]]
        self.plotter.render()

    # ------------------------------------------------------------------ dragging
    def _on_drag_toggled(self, on: bool):
        self._set_drag_ui(on)
        if on:
            self.sync_drag_to_robot()
        else:
            self._drag_target = None
            self._end_drag()
            self.plotter.unsetCursor()
        self.set_state(self._q, self._width, force=True)

    def sync_drag_to_robot(self):
        self._drag_target = self._q.copy()
        self.drag_target_changed.emit(self._drag_target.copy())
        self.set_state(self._q, self._width, force=True)

    @property
    def drag_target(self) -> Optional[np.ndarray]:
        return None if self._drag_target is None else self._drag_target.copy()

    def _display_xy(self, ev):
        r = self.plotter.devicePixelRatioF()
        x = ev.position().x() * r
        y = (self.plotter.height() - ev.position().y()) * r
        return x, y

    def _pick(self, x, y):
        ren = self.plotter.renderer
        if not self._picker.Pick(x, y, 0, ren):
            return None, None
        key = self._actor_key.get(self._picker.GetActor())
        return key, np.array(self._picker.GetPickPosition())

    def _world_at(self, x, y, depth):
        ren = self.plotter.renderer
        ren.SetDisplayPoint(x, y, depth)
        ren.DisplayToWorld()
        w = ren.GetWorldPoint()
        return np.array(w[:3]) / (w[3] if w[3] else 1.0)

    def _highlight(self, key: Optional[str]):
        if key == self._hover_key:
            return
        p = palette()
        for k in (self._hover_key, key):
            if k is None:
                continue
            idx = self.scene.joint_index_of(k)
            for kk, lst in self._actors.items():
                if self.scene.joint_index_of(kk) == idx and (kk.startswith("dex/") == k.startswith("dex/")):
                    for a, _ in lst:
                        if k == key:
                            a.prop.color = p["hover"]
                        else:
                            a.prop.color = p["gripper"] if kk.startswith("dex/") else p["link"]
        self._hover_key = key
        self.plotter.render()

    def _end_drag(self):
        self._drag_joint = None
        self._drag_prev = None

    def eventFilter(self, obj, ev):
        try:
            if obj is not self.plotter or not self.btn_drag.isChecked():
                return False
        except RuntimeError:  # widgets already destroyed during shutdown
            return False
        t = ev.type()
        if t == QEvent.Type.MouseButtonPress and ev.button() == Qt.MouseButton.LeftButton:
            x, y = self._display_xy(ev)
            key, pt = self._pick(x, y)
            idx = self.scene.joint_index_of(key) if key else None
            if idx is None:
                return False  # empty space: let the camera rotate
            if self._drag_target is None:
                self._drag_target = self._q.copy()
            ren = self.plotter.renderer
            ren.SetWorldPoint(*pt, 1.0)
            ren.WorldToDisplay()
            self._drag_depth = ren.GetDisplayPoint()[2]
            self._drag_joint, self._drag_prev = idx, pt
            return True
        if t == QEvent.Type.MouseMove:
            x, y = self._display_xy(ev)
            if self._drag_joint is None:
                key, _ = self._pick(x, y)
                self._highlight(key if key and self.scene.joint_index_of(key) is not None else None)
                self.plotter.setCursor(QCursor(Qt.CursorShape.PointingHandCursor if self._hover_key
                                               else Qt.CursorShape.ArrowCursor))
                return False
            cur = self._world_at(x, y, self._drag_depth)
            cam = self.plotter.renderer.GetActiveCamera()
            view = np.array(cam.GetFocalPoint()) - np.array(cam.GetPosition())
            view /= np.linalg.norm(view) + 1e-12
            axis, pivot = self.scene.joint_frame(self._drag_target, self._drag_joint)
            d = revolute_delta(axis, pivot, self._drag_prev, cur, view)
            i = self._drag_joint
            self._drag_target[i] = float(np.clip(self._drag_target[i] + d, self.lower[i], self.upper[i]))
            self._drag_prev = cur
            self.drag_target_changed.emit(self._drag_target.copy())
            self.set_state(self._q, self._width, force=True)
            return True
        if t == QEvent.Type.MouseButtonRelease and self._drag_joint is not None:
            self._end_drag()
            return True
        return False

    def set_drag_target(self, q):
        """External edit of the drag target (joint panel)."""
        if self._drag_target is not None:
            self._drag_target = np.asarray(q, float).copy()
            self.set_state(self._q, self._width, force=True)

    def closeEvent(self, ev):
        if self.plotter is not None:
            self.plotter.close()
        super().closeEvent(ev)
