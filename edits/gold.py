"""Words as real 3D letters in worn, torn gold that hang from threads in the string shots; same camera, transparent around them.

    python3 edits/gold.py --shot hang --word PUPPET --at 0,1.0,2.55 --height .52 --frames 80-118 --font F.ttf --out DIR [--part 0/2]
"""
import argparse
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np


def torn_gold(bpy):
    m = bpy.data.materials.new("torn_gold")
    nt = m.node_tree
    b, out = nt.nodes["Principled BSDF"], next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    N, L = nt.nodes.new, nt.links.new
    geo = N("ShaderNodeNewGeometry")

    def noise(scale, detail=8, rough=.65):
        t = N("ShaderNodeTexNoise")
        t.inputs["Scale"].default_value, t.inputs["Detail"].default_value, t.inputs["Roughness"].default_value = scale, detail, rough
        L(tc.outputs["Object"], t.inputs["Vector"])
        return t.outputs[0]

    def step(x, a, c):
        r = N("ShaderNodeMapRange")
        r.inputs["From Min"].default_value, r.inputs["From Max"].default_value = a, c
        L(x, r.inputs["Value"])
        return r.outputs[0]
    tc = N("ShaderNodeTexCoord")
    worn, holes, fine = step(noise(7), .47, .58), step(noise(5.5, 10, .72), .595, .605), noise(60, 6)
    mix = N("ShaderNodeMix")
    mix.data_type = "RGBA"
    L(worn, mix.inputs["Factor"])
    mix.inputs[6].default_value, mix.inputs[7].default_value = (.95, .60, .19, 1), (.085, .040, .018, 1)
    L(mix.outputs[2], b.inputs["Base Color"])
    rough = N("ShaderNodeMapRange")
    rough.inputs["To Min"].default_value, rough.inputs["To Max"].default_value = .24, .78
    L(worn, rough.inputs["Value"])
    L(rough.outputs[0], b.inputs["Roughness"])
    b.inputs["Metallic"].default_value = 1.0
    bump = N("ShaderNodeBump")
    bump.inputs["Strength"].default_value, bump.inputs["Distance"].default_value = .5, .012
    add = N("ShaderNodeMath")
    L(worn, add.inputs[0])
    L(fine, add.inputs[1])
    L(add.outputs[0], bump.inputs["Height"])
    L(bump.outputs[0], b.inputs["Normal"])
    clear, cut = N("ShaderNodeBsdfTransparent"), N("ShaderNodeMixShader")
    L(holes, cut.inputs[0])
    L(b.outputs[0], cut.inputs[1])
    L(clear.outputs[0], cut.inputs[2])
    L(cut.outputs[0], out.inputs["Surface"])
    return m


def main():
    ap = argparse.ArgumentParser()
    for k, d in (("shot", "hang"), ("word", "PUPPET"), ("at", "0,1.0,2.55"), ("frames", "100"), ("font", None), ("out", None), ("part", "0/1"), ("size", "540x960")):
        ap.add_argument("--" + k, default=d)
    ap.add_argument("--height", type=float, default=.60)
    ap.add_argument("--rise", action="store_true", help="the word is hauled up together with him")
    a = ap.parse_args()
    import bpy
    from mathutils import Vector
    import horse
    import render_ride
    import voodoo_shots as v
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sc = render_ride.setup(bpy, SimpleNamespace(size=a.size, samples=32, noise=.05, device="cpu", threads=2, need_gpu=False))
    sc.render.use_motion_blur, sc.render.film_transparent = False, True
    sc.render.image_settings.color_mode = "RGBA"
    w = sc.world = bpy.data.worlds.new("dim")
    w.node_tree.nodes["Background"].inputs[0].default_value = (.05, .06, .09, 1)
    gold, (thread, power) = torn_gold(bpy), v.string_mat(bpy, 0.0)
    power.default_value = 4.5
    font, at, rnd = bpy.data.fonts.load(str(Path(a.font).resolve())), np.array([float(q) for q in a.at.split(",")]), random.Random(4)
    letters, x = [], 0.0
    for i, ch in enumerate(a.word):
        cu = bpy.data.curves.new(f"l{i}", "FONT")
        cu.body, cu.font, cu.size, cu.extrude, cu.bevel_depth, cu.bevel_resolution, cu.align_x = ch, font, a.height * 1.35, .045, .010, 3, "CENTER"
        cu.materials.append(gold)
        o = bpy.data.objects.new(f"l{i}", cu)
        sc.collection.objects.link(o)
        bpy.context.view_layer.update()
        wd, top = o.dimensions.x, max(c[1] for c in o.bound_box)
        letters.append(dict(o=o, x=x + wd / 2, w=wd, top=top, ph=rnd.uniform(0, 6), dz=rnd.uniform(-.06, .06), t=[horse._tube(bpy, f"t{i}{k}", [(0, 0, 0)] * 2, .0028, thread) for k in (0, 1)]))
        x += wd + .055
    for l in letters:
        l["x"] -= (x - .055) / 2

    def lamp(e, col, loc, size):
        q = bpy.data.lights.new("l", "AREA")
        q.energy, q.color, q.size = e, col, size
        o = bpy.data.objects.new("l", q)
        o.location, o.rotation_euler = loc, (Vector(at) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        sc.collection.objects.link(o)
    lamp(150, (1, .62, .32), (2.2, at[1] - 2.4, at[2] + 1.6), .9)
    lamp(90, (.6, .72, 1), (-2.6, at[1] - 1.6, at[2] + 1.2), 1.2)
    lamp(160, (1, .35, .12), (0, at[1] + 1.8, at[2] + 1.8), 1.0)
    cam = v.camera(bpy, sc)
    cam.data.dof.use_dof = False
    i, k = (int(q) for q in a.part.split("/"))
    for n in render_ride.parse(a.frames)[i::k]:
        t = n / 30
        for l in letters:                                       # each letter is a small swing on two threads
            sw, tw = .05 * math.sin(t * 2.1 + l["ph"]), math.radians(16) * math.sin(t * 1.3 + l["ph"] * 1.7)
            up = v.string_state(a.shot, n)[1] - v.string_state(a.shot, 0)[1] if a.rise else 0
            p = at + np.array([0, 0, up]) + np.array([l["x"] + sw, .05 * math.sin(t * 1.7 + l["ph"]), l["dz"]])
            l["o"].location, l["o"].rotation_euler = p.tolist(), (math.radians(90), -sw * .9, tw)
            bpy.context.view_layer.update()
            for s, c in zip((-1, 1), l["t"]):
                e = l["o"].matrix_world @ Vector((s * l["w"] * .30, l["top"] - .012, 0))
                for q, z in zip(c.data.splines[0].points, (e, (e.x - sw + s * .02, at[1], 9.0))):
                    q.co = (*z, 1)
                c.data.update_tag()
        p, to, fov, roll = v.string_state(a.shot, n)[2]
        v.aim(cam, p.tolist(), to.tolist(), roll)
        cam.data.angle_y = math.radians(fov)
        sc.render.filepath = str(out / f"{a.shot}_{n:04d}.png")
        bpy.ops.render.render(write_still=True)
        print("GOLD", n, flush=True)


main()
