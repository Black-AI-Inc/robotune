# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""Generate the model YAML that the C++ core loads, from a URDF serial chain.

The chain of revolute (or continuous) joints from --base-link to the last joint (or --tip-link) is taken verbatim:
joint origins, axes, limits and link inertials. Bodies fixed to the last link (gripper, adapter, tool) come from
an optional --payload YAML list of {name, mass, com, inertia: [ixx, ixy, ixz, iyy, iyz, izz]} in that link's frame.

Examples:
  python tools/gen_model.py --profile unitree_r1_7a        # urdf/payload/name from the profile's gen_model section
  python tools/gen_model.py --urdf my_arm.urdf --out model.yaml --name "My arm" --payload tool.yaml
"""
import argparse
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
ROBOTS = ROOT / "python/robotune/resources/robots"


def floats(s):
    return [float(v) for v in s.split()]


def parse_chain(urdf_path, base_link="base_link", tip_link=None):
    root = ET.parse(urdf_path).getroot()
    links = {l.get("name"): l for l in root.findall("link")}
    by_parent = {}
    for j in root.findall("joint"):
        by_parent.setdefault(j.find("parent").get("link"), []).append(j)
    chain, link = [], base_link
    while link in by_parent and link != tip_link:
        movable = [j for j in by_parent[link] if j.get("type") in ("revolute", "continuous")]
        if not movable:
            others = {j.get("type") for j in by_parent[link]}
            if others - {"fixed"}:
                sys.exit(f"{link}: unsupported joint type(s) {sorted(others)}; only revolute chains are supported")
            break
        if len(movable) > 1:
            sys.exit(f"{link} has {len(movable)} movable child joints; the model needs a single serial chain")
        j = movable[0]
        child = j.find("child").get("link")
        org = j.find("origin")
        lim = j.find("limit")
        inertial = links[child].find("inertial")
        if inertial is None:
            sys.exit(f"link {child} has no <inertial>; dynamics need mass, COM and inertia for every link")
        io = inertial.find("origin")
        it = inertial.find("inertia")
        cont = j.get("type") == "continuous"
        chain.append({
            "name": j.get("name"),
            "parent": link,
            "child": child,
            "origin_xyz": floats(org.get("xyz", "0 0 0")) if org is not None else [0.0, 0.0, 0.0],
            "origin_rpy": floats(org.get("rpy", "0 0 0")) if org is not None else [0.0, 0.0, 0.0],
            "axis": floats(j.find("axis").get("xyz")) if j.find("axis") is not None else [1.0, 0.0, 0.0],
            "lower": -math.pi if cont else float(lim.get("lower")),
            "upper": math.pi if cont else float(lim.get("upper")),
            "effort": float(lim.get("effort", 0)) if lim is not None else 0.0,
            "velocity": float(lim.get("velocity", 0)) if lim is not None else 0.0,
            "inertial": {
                "mass": float(inertial.find("mass").get("value")),
                "com": floats(io.get("xyz", "0 0 0")) if io is not None else [0.0, 0.0, 0.0],
                "rpy": floats(io.get("rpy", "0 0 0")) if io is not None else [0.0, 0.0, 0.0],
                "inertia": [float(it.get(k)) for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")],
            },
        })
        link = child
    if not chain:
        sys.exit(f"no revolute joints below {base_link}")
    return chain


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", help="bundled robot profile: read urdf/payload/name/out from its gen_model section")
    ap.add_argument("--urdf")
    ap.add_argument("--out")
    ap.add_argument("--name", default="")
    ap.add_argument("--base-link", default="base_link")
    ap.add_argument("--tip-link")
    ap.add_argument("--payload", help="YAML list of bodies fixed to the last link")
    ap.add_argument("--note", default="", help="extra header line (data source / license)")
    args = ap.parse_args()
    if args.profile:
        pdir = ROBOTS / args.profile
        prof = yaml.safe_load((pdir / "robot.yaml").read_text())
        g = prof.get("gen_model", {})
        args.urdf = args.urdf or str(pdir / g["urdf"])
        args.out = args.out or str(pdir / prof.get("model", "model.yaml"))
        args.payload = args.payload or (str(pdir / g["payload"]) if g.get("payload") else None)
        args.name = args.name or prof.get("name", args.profile)
        args.base_link = g.get("base_link", args.base_link)
        args.tip_link = args.tip_link or g.get("tip_link")
        args.note = args.note or g.get("note", "")
    if not args.urdf or not args.out:
        ap.error("--urdf and --out are required (or --profile)")
    chain = parse_chain(args.urdf, args.base_link, args.tip_link)
    model = {"name": args.name or Path(args.urdf).stem, "source_urdf": Path(args.urdf).name,
             "gravity": [0.0, 0.0, -9.81], "joints": chain}
    if args.payload:
        model["tool_payloads"] = yaml.safe_load(Path(args.payload).read_text()) or []
    header = f"# Generated by tools/gen_model.py from {Path(args.urdf).name}. Do not edit by hand.\n"
    if args.note:
        header += f"# {args.note}\n"
    Path(args.out).write_text(header + yaml.safe_dump(model, sort_keys=False, default_flow_style=None))
    print(f"wrote {args.out}: {len(chain)} joints")


if __name__ == "__main__":
    main()
