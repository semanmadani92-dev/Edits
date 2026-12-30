"""The dark knight's helmet as a giant ghost in the sky behind the last shot: same camera, black around it.

    python3 edits/ghost.py --out DIR --part 0/2 [--frames 94]      # DIR/ghost_NNNN.png
"""
import argparse
import math
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np


HZ = .105


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--frames", default="24-131")
    ap.add_argument("--size", default="540x960")
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    a = ap.parse_args()
    import bpy
    from mathutils import Matrix, Vector
    import fighter
    import render_ride
    import voodoo_shots as v
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sc = render_ride.setup(bpy, SimpleNamespace(size=a.size, samples=a.samples, noise=.05, device=a.device, threads=2 if a.device == "cpu" else 0, need_gpu=a.device == "gpu"))
    sc.render.use_motion_blur = False
    sc.world = bpy.data.worlds.new("black")
    sc.world.node_tree.nodes["Background"].inputs[0].default_value = (0, 0, 0, 1)
    K = fighter.make_dark_knight(bpy)
    for n, o in K.items():
        for c in o.children_recursive:
            c.hide_render = n != "head"
    S, at = 12.5, Vector((0, 4.8, 3.35))
    K["head"].matrix_world = Matrix.Translation(at) @ Matrix.Rotation(math.radians(31), 4, "X") @ Matrix.Scale(S, 4)
    for o in K["head"].children_recursive:                      # wider open, burning eyes
        if o.name.startswith("E_eyes"):
            for q in o.data.vertices:
                q.co.z = .0135 + HZ + (q.co.z - .0135 - HZ) * 1.9
                q.co.y -= .004
    em = bpy.data.materials["ember_eyes"].node_tree.nodes["ember"].inputs
    em["Color"].default_value = (1, .012, .008, 1)
    em["Strength"].default_value = 5

    def lamp(e, col, d, size):
        l = bpy.data.lights.new("l", "AREA")
        l.energy, l.color, l.size = e, col, size
        o = bpy.data.objects.new("l", l)
        mid = at + Vector((0, 0, 1.2))
        o.location = mid + Vector(d)
        o.rotation_euler = (-Vector(d)).to_track_quat("-Z", "Y").to_euler()
        sc.collection.objects.link(o)
    lamp(1500, (.45, .55, 1), (-5, 1.5, 4), 2.0)
    lamp(1300, (1, .10, .06), (5, 1.5, 1), 2.0)
    lamp(420, (.55, .62, 1), (-1.5, -6, 1.5), 3.0)
    cam = v.camera(bpy, sc)
    cam.data.dof.use_dof = False
    i, k = (int(q) for q in a.part.split("/"))
    for n in render_ride.parse(a.frames)[i::k]:
        p, to, fov, roll = v.string_state("free", n)[2]
        v.aim(cam, p.tolist(), to.tolist(), roll)
        cam.data.angle_y = math.radians(fov)
        t = out / f"ghost_{n:04d}.png"
        if not t.exists():
            sc.render.filepath = str(out / f"part_{n:04d}.png")
            bpy.ops.render.render(write_still=True)
            Path(sc.render.filepath).replace(t)
            print("GHOST", n, flush=True)


main()
