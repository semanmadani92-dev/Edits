"""White cut-out of our knight (armour, sword, cape) on black for the last shot, from the same camera.

    python3 edits/cutout.py --out DIR --part 0/2 [--frames 40-131]      # DIR/mask_NNNN.png
"""
import argparse
import math
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shot", default="free")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--frames", default="40-131")
    a = ap.parse_args()
    import bpy
    import hero
    import render_ride
    import voodoo_shots as v
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sc = render_ride.setup(bpy, SimpleNamespace(size="540x960", samples=8, noise=.2, device="cpu", threads=2, need_gpu=False))
    sc.render.use_motion_blur, sc.cycles.use_denoising, sc.cycles.max_bounces = False, False, 0
    sc.view_settings.view_transform, sc.view_settings.look, sc.view_settings.exposure = "Standard", "None", 0
    sc.world = bpy.data.worlds.new("black")
    sc.world.node_tree.nodes["Background"].inputs[0].default_value = (0, 0, 0, 1)
    K, C = hero.make(bpy), hero.Cape(bpy)
    m = bpy.data.materials.new("white")
    b = m.node_tree.nodes["Principled BSDF"].inputs
    b["Base Color"].default_value, b["Emission Color"].default_value, b["Emission Strength"].default_value = (0, 0, 0, 1), (1, 1, 1, 1), 1.0
    bpy.context.view_layer.material_override = m
    cam = v.camera(bpy, sc)
    cam.data.dof.use_dof = False
    i, k = (int(q) for q in a.part.split("/"))
    for n in render_ride.parse(a.frames)[i::k]:
        P = v.string_pose(a.shot, n)
        hero.put(K, P)
        C.set(v.string_cape(C, a.shot, n, P))
        p, to, fov, roll = v.string_state(a.shot, n)[2]
        v.aim(cam, p.tolist(), to.tolist(), roll)
        cam.data.angle_y = math.radians(fov)
        sc.render.filepath = str(out / f"mask_{n:04d}.png")
        bpy.ops.render.render(write_still=True)
        print("MASK", n, flush=True)


main()
