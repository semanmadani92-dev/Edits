"""For words that live inside the shots: the camera of every picture and a cut-out of knights and horse.

    python3 edits/track.py SHOT [SHOT ...] --out DIR      # DIR/SHOT.npz (camera, places) and DIR/SHOT_NNNN.png (white = figure)
"""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np


def main():
    i = sys.argv.index("--out")
    shot, out = sys.argv[1], Path(sys.argv[i + 1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    import bpy
    import render_ride
    import voodoo_shots as v
    a = SimpleNamespace(shot=shot, out=str(out), size="540x960" if shot == "free" else "270x480", samples=6, noise=.2, quality="draft", device="cpu", threads=2, need_gpu=False)
    sc = render_ride.setup(bpy, a)
    N = v.LENGTH[shot]
    gen = (v.ride_shot if shot in v.PLACE else v.fight_shot if shot in ("eyes", "orbit") else v.string_shot)(bpy, sc, a, shot, list(range(N)))
    rows, keep = [], None
    for n in gen:
        if keep is None:
            top = lambda o: o if o.parent is None else top(o.parent)
            fig = lambda o: o.name.startswith(("H_", "E_", "cape", "horse", "rein", "saddle", "mane", "tail")) or top(o).name.startswith(("H_", "E_", "horse", "puppet"))
            keep = [o for o in sc.objects if fig(o) and not o.name.startswith("string")]
            print("figure:", len(keep), sorted({top(o).name for o in keep})[:12], "| others:", sorted({top(o).name.rstrip("0123456789._") for o in sc.objects if o not in keep})[:60])
            for o in sc.objects:
                if o not in keep and o.type not in ("CAMERA",):
                    o.hide_render = True
            sc.render.film_transparent, sc.render.use_motion_blur = True, False
            sc.cycles.use_denoising, sc.cycles.max_bounces = False, 0
            sc.camera.data.dof.use_dof = False
            sc.render.image_settings.color_mode = "RGBA"
        M = np.array(sc.camera.matrix_world)
        z = lambda name: np.array(bpy.data.objects[name].matrix_world) if name in bpy.data.objects else np.zeros((4, 4))
        rows.append((M, sc.camera.data.angle_y, z("H_chest"), z("H_sword"), z("H_head"), z("E_head"), z(top(keep[0]).name) if keep else z("-")))
        if shot != "eyes":
            sc.render.filepath = str(out / f"{shot}_{n:04d}.png")
            bpy.ops.render.render(write_still=True)
    np.savez(out / f"{shot}.npz", **{k: np.array([r[i] for r in rows]) for i, k in enumerate(("cam", "fov", "chest", "sword", "head", "ehead", "root"))})
    print("TRACKED", shot, len(rows))


main()
