#!/usr/bin/env python3
"""Render the ride that follows the sword fight (film frames 2552 onwards).

    python render_ride.py --out frames --device gpu --resume                     # everything
    python render_ride.py --out frames --frames 2552-2700 --size 360x640 --samples 12 --quality draft

Frames are grouped by place, each place is its own scene. While the head turns two places are visible: both pictures
are rendered (layers/) and joined along a fixed bearing, so the new place is simply there when the eyes arrive.
"""
import argparse
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def parse(s):
    out = []
    for p in filter(None, s.split(",")):
        a, _, b = p.partition("-")
        out += range(int(a), int(b or a) + 1)
    return sorted(set(out))


def load_px(bpy, np, p):
    im = bpy.data.images.load(str(p))
    im.colorspace_settings.name = "Non-Color"
    w, h = im.size
    a = np.empty(w * h * 4, "f4")
    im.pixels.foreach_get(a)
    bpy.data.images.remove(im)
    return a.reshape(h, w, 4)


def join(bpy, np, D, i, new, old, out):
    """Two pictures of one head position -> one, split at the bearing where the new place begins."""
    from scipy.spatial.transform import Rotation as R
    A, B = load_px(bpy, np, old), load_px(bpy, np, new)
    h, w = A.shape[:2]
    j = 0 if D["other"][i] < D["where"][i] else 1                     # which stored camera belongs to the new place
    k = max(D["where"][i], D["other"][i])
    q = D["quat"][j, i]
    ty = math.tan(math.radians(D["fov"][i]) / 2)
    X, Y = np.meshgrid(((np.arange(w) + .5) / w * 2 - 1) * ty * w / h, ((np.arange(h) + .5) / h * 2 - 1) * ty)
    d = R.from_quat([q[1], q[2], q[3], q[0]]).apply(np.stack([X, Y, -np.ones_like(X)], -1).reshape(-1, 3))
    b = (np.degrees(np.arctan2(d[:, 0], d[:, 1])) - D["head"][k, i]).reshape(h, w)
    s = D["seam"][i]
    m = np.clip((b * np.sign(s) - abs(s)) / 14 + .5, 0, 1)
    m = (m * m * (3 - 2 * m))[..., None]
    C = A * (1 - m) + B * m
    C[..., 3] = 1
    im = bpy.data.images.new("join", w, h)
    im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(C.astype("f4").ravel())
    tmp = out.with_name("part_" + out.name)
    im.filepath_raw, im.file_format = str(tmp), "PNG"
    im.save()
    bpy.data.images.remove(im)
    tmp.replace(out)


def setup(bpy, a):
    import render_fight
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    if a.device == "gpu" and not render_fight.use_gpu(bpy, sc) and a.need_gpu:
        sys.exit(4)
    if a.threads:
        sc.render.threads_mode, sc.render.threads = "FIXED", a.threads
    r, cy = sc.render, sc.cycles
    r.resolution_x, r.resolution_y = (int(v) for v in a.size.split("x"))
    sc.view_settings.view_transform = "AgX"
    looks = [l.identifier for l in bpy.types.ColorManagedViewSettings.bl_rna.properties["look"].enum_items]
    for w in ("AgX - Medium High Contrast", "AgX - High Contrast", "Medium High Contrast"):       # as in render_fight.py
        if w in looks:
            sc.view_settings.look = w
            break
    sc.view_settings.exposure = 0.25
    r.fps, r.use_motion_blur, r.motion_blur_shutter, r.use_persistent_data = 30, True, .5, True
    cy.samples, cy.use_adaptive_sampling, cy.adaptive_threshold = a.samples, True, a.noise
    cy.use_denoising, cy.denoiser = True, "OPENIMAGEDENOISE"
    cy.denoising_input_passes, cy.denoising_prefilter = "RGB_ALBEDO_NORMAL", "ACCURATE"
    cy.denoising_use_gpu = cy.device == "GPU"
    cy.max_bounces, cy.diffuse_bounces, cy.glossy_bounces = 6, 3, 4
    cy.transparent_max_bounces, cy.sample_clamp_indirect, cy.light_sampling_threshold = 16, 8, .02
    im = r.image_settings
    im.file_format, im.color_mode, im.compression = "PNG", "RGB", 50
    return sc


def plain(bpy, sc, a, D, F0):
    """The land of the sword fight, exactly as its last frame left it, with more grass along the way ahead."""
    import numpy as np
    import fight_scene
    import painting_land as pl
    sc.world = bpy.data.worlds.new("dark")
    land = pl.build_land(bpy, sc)
    # embers and lights of the fight's end go on for as long as they can be seen
    fight = {k: v for k, v in np.load(HERE / "fight_cache.npz", allow_pickle=True).items()}
    ext = 100
    for k in ("pos", "quat", "fov", "eyes"):
        fight[k] = np.concatenate([fight[k], np.repeat(fight[k][-1:], ext, 0)])
    tmp = Path(a.out).resolve() / "_cache"
    tmp.mkdir(parents=True, exist_ok=True)
    before = set(bpy.data.objects)
    fight_scene.add_effects(bpy, sc, fight, 1675, tmp)
    fight_scene.add_fill(bpy, sc, fight, 1675)
    for o in set(bpy.data.objects) - before:
        for f, h in ((F0 + ext - 5, False), (F0 + ext - 4, True)):
            o.hide_render = h
            o.keyframe_insert("hide_render", frame=f)
    for nme in ("fill", "warm_edge"):                                 # the knight's lights fade while the horse forms
        l = bpy.data.lights[nme]
        e = l.energy
        for f, k in ((F0 + 49, 1), (F0 + ext - 5, 0)):
            l.energy = e * k
            l.keyframe_insert("energy", frame=f)
    # clear the way: nothing to ride through between here and the ruins
    for o in list(sc.objects):
        n = o.name
        if n.startswith(("fir_", "sapling", "oak", "rock_", "deadwood")) and o.location.y > 50:
            d = abs(o.location.x - pl.trail_x(o.location.y))
            if d < (3.2 if n.startswith(("oak", "fir_")) else 1.9) or math.hypot(o.location.x - 2.75, o.location.y - 55.75) < 2.6:
                o.hide_render = True
                o.keyframe_insert("hide_render", frame=F0 + 42)
                o.hide_render = False
                o.keyframe_insert("hide_render", frame=F0 + 41)
    extra = bpy.data.objects["land_terrain"].copy()
    extra.data = extra.data.copy()
    extra.name = "ride_grass"
    sc.collection.objects.link(extra)
    extra.modifiers.clear()
    me = extra.data
    co = np.empty(len(me.vertices) * 3, "f4")
    me.vertices.foreach_get("co", co)
    x, y = co[0::3], co[1::3]
    tr = np.array([pl.trail_x(v) for v in y])
    d = np.abs(x - tr)
    ss = lambda e0, e1, v: (lambda u: u * u * (3 - 2 * u))(np.clip((v - e0) / (e1 - e0), 0, 1))
    k = ss(56, 68, y) * ss(112, 104, y) * ss(.7, 1.3, d) * ss(38, 8, d)
    at = me.attributes.new("d_more", "FLOAT", "POINT")
    at.data.foreach_set("value", (13 * k * (np.array([pl._pond_e(*p) for p in zip(x, y)]) > 1.4)).astype("f4"))
    pl.scatter_modifier(bpy, extra, [("d_more", bpy.data.collections["mix_grass"], .8, 1.7, .14)], seed=9)
    j = extra.modifiers["scatter"].node_group                          # only the grass, not a second ground
    jn = next(n for n in j.nodes if n.type == "JOIN_GEOMETRY")
    for l in [l for l in jn.inputs[0].links if l.from_node.type == "GROUP_INPUT"]:
        j.links.remove(l)
    for f, h in ((F0 + 40, True), (F0 + 41, False)):
        extra.hide_render = h
        extra.keyframe_insert("hide_render", frame=f)
    return land


def arms(D, np):
    """Both arms for every row and place, from the shoulders of the rider to fists on the reins (world transforms)."""
    from fight_motion import solve_arms, norm
    from ride_motion import MOUNTED, curve, ease
    from scipy.spatial.transform import Rotation as R
    t, n, out = D["t"], len(D["t"]), {}
    for k in range(6):
        col = np.where(D["where"] == k, 0, np.where(D["other"] == k, 1, -1))
        i = np.where(col >= 0)[0]
        h = np.radians(D["head"][k, i])
        o, z = np.zeros(len(i)), np.ones(len(i))
        f, r, u = np.stack([np.sin(h), np.cos(h), o], -1), np.stack([np.cos(h), -np.sin(h), o], -1), np.stack([o, o, z], -1)
        hp, cam = D["horse"][k, i], D["cam"][col[i], i]
        w = lambda p: hp + r * p[:, :1] + f * p[:, 1:2] + u * p[:, 2:3]
        ti = t[i]
        # the chest follows the head only a little
        q = D["quat"][col[i], i]
        d = R.from_quat(q[:, [1, 2, 3, 0]]).apply([0, 0, -1])
        yw = np.arctan2(d[:, 0], d[:, 1])
        on = ease((ti - 5.2) / 1.2)
        tw = np.where(on < 1, yw * (1 - on) + h * on, h) + (np.radians(D["yaw"][i]) * .14)
        bf, br = np.stack([np.sin(tw), np.cos(tw), o], -1), np.stack([np.cos(tw), -np.sin(tw), o], -1)
        neck = cam + bf * -.10 - u * .235
        sho = {-1: neck + br * .20, 1: neck - br * .20}
        rein = {-1: w(D["handR"][i]), 1: w(D["handL"][i])}
        rest = {s: neck + br * (.30 * -s) + bf * .06 - u * .50 for s in (-1, 1)}
        P = lambda x, y, zz: hp + r * x + f * y + u * zz
        grab = {1: P(-.05, .40, 1.93), -1: P(-.10, -.38, 1.93)}
        g1, g2 = {1: ease((ti - 4.25) / .55), -1: ease((ti - 4.45) / .6)}, {1: ease((ti - 6.25) / .6), -1: ease((ti - 5.75) / .85)}
        guard = {s: (rest[s] * (1 - g1[s][:, None]) + grab[s] * g1[s][:, None]) * (1 - g2[s][:, None]) + rein[s] * g2[s][:, None] for s in (-1, 1)}
        if k:
            guard = rein
        res = {}
        for s in (-1, 1):
            blade = norm(u * .86 + f * .42 + r * (.16 * s))              # thumbs up, knuckles forward
            edge = norm(f * .9 - u * .42)
            poles = {q_: -u * .5 - br * (.34 * q_) - bf * .35 for q_ in (-1, 1)}
            res[s] = solve_arms(sho, guard[s], blade, edge, poles, {-1: 0.0, 1: 0.0})[s]
        out[k] = (i, res, guard)
    return out


def build_ride(bpy, sc, a, D, k, rows, A):
    """Camera, horse and hands for place k; everything keyed one frame beyond the wanted rows for the motion blur."""
    import numpy as np
    from mathutils import Quaternion
    import fighter
    import horse
    from ride_motion import F0
    H = horse.build(bpy)
    col = np.where(D["where"] == k, 0, np.where(D["other"] == k, 1, -1))
    have = np.where(col >= 0)[0]
    H.rows = have
    P = fighter.make_our_arms(bpy)
    for o in list(P["sword"].children):
        o.hide_render = True
    idx, res, guard = A[k]
    at = {int(v): j for j, v in enumerate(idx)}
    need = sorted({int(np.clip(r + d, have[0], have[-1])) for r in rows for d in (-1, 0, 1)})
    from scipy.spatial.transform import Rotation as R
    for i in need:
        j = at[i]
        for s, n in ((-1, "R"), (1, "L")):
            for part in ("upper", "elbow", "fore", "hand"):
                p, M = res[s][part]
                o = P[part + n]
                q = R.from_matrix(M[j]).as_quat()
                o.location, o.rotation_quaternion = p[j].tolist(), (q[3], q[0], q[1], q[2])
                o.keyframe_insert("location", frame=F0 + i)
                o.keyframe_insert("rotation_quaternion", frame=F0 + i)
    cam_data = bpy.data.cameras.new("cam")
    cam_data.sensor_fit, cam_data.clip_end, cam_data.clip_start = "VERTICAL", 8000.0, .02
    cam = bpy.data.objects.new("cam", cam_data)
    sc.collection.objects.link(cam)
    sc.camera, cam.rotation_mode = cam, "QUATERNION"
    cam_data.dof.use_dof = True
    last = None
    for i in need:
        q = Quaternion(D["quat"][col[i], i].tolist())
        if last and last.dot(q) < 0:
            q.negate()
        last = q
        cam.location, cam.rotation_quaternion = D["cam"][col[i], i].tolist(), q
        cam_data.angle_y = math.radians(float(D["fov"][i]))
        tt = D["t"][i]
        inv = np.interp(tt, [0, 1.6, 2.6, 5.5, 7.6, 40], [1 / 25, 1 / 25, 1 / 3.2, 1 / 1.6, 1 / 14, 1 / 16])
        cam_data.dof.focus_distance = 1 / inv
        cam_data.dof.aperture_fstop = 8.0
        for o, p in ((cam, "location"), (cam, "rotation_quaternion"), (cam_data, "lens"), (cam_data.dof, "focus_distance"), (cam_data.dof, "aperture_fstop")):
            o.keyframe_insert(p, frame=F0 + i)
    if k == 0:                                   # he forms out of blue light
        names = [m for m in bpy.data.materials if m.name.startswith("horse_")]
        H.solid = horse.dissolve(bpy, names)
        li = bpy.data.objects.new("spirit_light", bpy.data.lights.new("spirit_light", "POINT"))
        li.data.color, li.data.shadow_soft_size = (.22, .52, 1), .5
        li.location = (*D["horse"][0, 0, :2], D["horse"][0, 0, 2] + 1.5)
        sc.collection.objects.link(li)
        for tt, e in ((.5, 0), (1.3, 160), (2.2, 420), (3.0, 60), (4.2, 0)):
            li.data.energy = e
            li.data.keyframe_insert("energy", frame=F0 + round(tt * 30))
        import places
        m = places.flat(bpy, "spirit_mote", (.2, .5, 1), .4, 22, (.20, .50, 1))
        p = D["horse"][0, 0]
        places.motes(bpy, m, 700, .008, ((p[0] - 1.1, p[0] + 1.1), (p[1] - 1.7, p[1] + 1.7), (p[2], p[2] + 2.4)), (.05, .03, .30), .35, 9, (F0, F0 + 210))
        mm = m.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"]
        for tt, e in ((.4, 0), (1.4, 26), (3.2, 18), (6.0, 0)):
            mm.default_value = e
            mm.keyframe_insert("default_value", frame=F0 + round(tt * 30))
        for o in bpy.data.objects:
            if o.name.startswith("motes_") and o.data.materials[0] == m:
                for tt, h in ((0, True), (.4, False), (6.0, True)):
                    o.hide_render = h
                    o.keyframe_insert("hide_render", frame=F0 + round(tt * 30))
    return H, cam, guard, at


def horse_at(H, D, np, k, i, guard, at, key=True):
    """Pose the horse for row i; returns its strands."""
    import horse
    from ride_motion import F0
    t = float(D["t"][i])
    p, h, s = D["horse"][k, i], float(D["head"][k, i]), float(D["slope"][k, i])
    H.root.location = p.tolist()
    H.root.rotation_euler = (math.radians(-s), 0, math.radians(180 - h))
    look = np.interp(t, [0, 1.6, 2.6, 4.2, 5.2, 7.2, 50], [30, 30, 38, 26, 8, 0, 0]) if k == 0 else 0
    ny = look + 3 * math.sin(t * .9) - .06 * float(D["yaw"][i])
    dip = float(np.interp(t, [0, 2.8, 3.3, 3.8, 5, 34.5, 36, 37.2, 50], [0, 0, 7, 0, 0, 0, 0, 8, 6]))
    st = horse.pose(H, float(D["phase"][i]), float(D["run"][i]), ny, .30 + .9 * float(D["v"][i]) / 13, t, dip)
    if key:
        f = F0 + i
        H.root.keyframe_insert("location", frame=f)
        H.root.keyframe_insert("rotation_euler", frame=f)
        H.fit.keyframe_insert("location", frame=f)
        H.fit.keyframe_insert("rotation_euler", frame=f)
        for b in H.arm.pose.bones:
            if b.rotation_mode == "QUATERNION":
                b.keyframe_insert("rotation_quaternion", frame=f)
    return st


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", help="film frames, e.g. 2552-2700 or 2600,2700 (default: all)")
    ap.add_argument("--frames-file")
    ap.add_argument("--size", default="1080x1920")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--noise", type=float, default=.02)
    ap.add_argument("--beam-max", type=float, default=1.0)
    ap.add_argument("--quality", choices=("final", "draft"), default="final")
    ap.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    ap.add_argument("--need-gpu", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    import bpy
    import numpy as np
    import gothic_castle as gc
    import horse
    import places
    import ride_motion
    F0 = ride_motion.F0
    D = ride_motion.solve()
    n = len(D["t"])
    A = arms(D, np)
    want = parse(Path(a.frames_file).read_text().strip() if a.frames_file else a.frames or f"{F0}-{F0 + n - 1}")
    out = Path(a.out).resolve()
    lay = out / "layers"
    lay.mkdir(parents=True, exist_ok=True)
    done = lambda p: a.resume and p.exists() and p.stat().st_size > 0
    want = [f - F0 for f in want if 0 <= f - F0 < n and not done(out / f"f_{f:04d}.png")]

    def finish(i):
        f = F0 + i
        p = [lay / f"L{q}_{f:04d}.png" for q in sorted((D["where"][i], D["other"][i]))]
        if all(q.exists() for q in p) and not done(out / f"f_{f:04d}.png"):
            join(bpy, np, D, i, p[1], p[0], out / f"f_{f:04d}.png")
            print(f"JOINED {f}", flush=True)
    for k in range(6):
        todo = [i for i in want if k in (D["where"][i], D["other"][i])]
        todo = [i for i in todo if not (D["other"][i] >= 0 and (lay / f"L{k}_{F0 + i:04d}.png").exists())]
        if not todo:
            continue
        t0 = time.time()
        sc = setup(bpy, a)
        sc.frame_start, sc.frame_end = F0, F0 + n
        if k == 0:
            land = plain(bpy, sc, a, D, F0)
        else:
            r = np.where((D["where"] == k) | (D["other"] == k))[0]
            land = places.build(bpy, sc, ride_motion.STOPS[k - 1][0], a.quality, (F0 + int(r[0]), F0 + int(r[-1])))
        b = land["beams"].inputs
        b["Clamp"].default_value, b["Maximum"].default_value = True, a.beam_max
        H, cam, guard, at = build_ride(bpy, sc, a, D, k, todo, A)
        lo, hi = int(H.rows[0]), int(H.rows[-1])
        for i in sorted({min(hi, max(lo, i + d)) for i in todo for d in (-1, 0, 1)}):
            horse_at(H, D, np, k, i, guard, at)
            if k == 0:
                for s in H.solid:
                    s.default_value = float(np.interp(D["t"][i], [0, .9, 2.9], [-.05, -.05, 1.3]))
                    s.keyframe_insert("default_value", frame=F0 + i)
        print(f"PLACE {D['names'][k]} ready in {time.time() - t0:.0f}s, {len(todo)} pictures", flush=True)
        for c, i in enumerate(todo):
            t0, f = time.time(), F0 + i
            i0, i1 = max(lo, i - 1), min(hi, i + 1)
            S = [np.array(x, "f4") for x in horse_at(H, D, np, k, i0, guard, at, False)]
            E = [np.array(x, "f4") for x in horse_at(H, D, np, k, i1, guard, at, False)]
            M = horse_at(H, D, np, k, i, guard, at, False)
            horse.set_strands(H, M, [(e - s) * 30 / max(1, i1 - i0) for s, e in zip(S, E)])
            inv = H.root.matrix_world.inverted()
            j = at[i]
            horse.reins(H, [inv @ H.Vector(guard[s][j].tolist()) for s in (1, -1)] if D["t"][i] > ride_motion.MOUNTED - .4 or k
                        else [(-.13, -.40, 1.76), (.13, -.40, 1.76)])
            fov = float(D["fov"][i])
            sc.view_settings.exposure = .25 + (float(np.interp(D["t"][i], [9.5, 11.6], [0, .85])) if k == 0 else 0)      # eyes adapt to the shade of the ruins
            sc.frame_set(f)
            gc.sun_beams(land, cam, fov, sc, (0, 99, 0), f)
            sc.frame_set(f)
            double = D["other"][i] >= 0
            p = lay / f"L{k}_{f:04d}.png" if double else out / f"f_{f:04d}.png"
            tmp = out / f"part_{f:04d}.png"
            sc.render.filepath = str(tmp)
            bpy.ops.render.render(write_still=True)
            tmp.replace(p)
            print(f"FRAME {f} {D['names'][k]} done in {time.time() - t0:.1f}s ({c + 1}/{len(todo)})", flush=True)
            if double:
                finish(i)
    for i in want:
        if D["other"][i] >= 0:
            finish(i)


if __name__ == "__main__":
    main()
