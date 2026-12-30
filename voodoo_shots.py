#!/usr/bin/env python3
"""New camera shots for the beat edit: our knight and the dark knight seen from outside.

    python voodoo_shots.py SHOT --out DIR [--frames 0,10,20] [--size 1080x1920] [--samples 64] [--device gpu] [--resume]

Shots (30 pictures a second):  side = gallop through the golden hills, front = charge through the red waste, cliff = the last look over
the lake, eyes = the dark knight's helmet, orbit = the first clash, frozen, with the camera flying around it.
"""
import argparse
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
LENGTH = {"side": 54, "front": 40, "cliff": 112, "eyes": 48, "orbit": 48, "doll": 150, "strings": 60, "spell": 72}
PLACE = {"side": "gold", "front": "red", "cliff": "vista"}


def ease(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def aim(cam, p, target, roll=0.0):
    from mathutils import Quaternion, Vector
    q = (Vector(target) - Vector(p)).to_track_quat("-Z", "Y") @ Quaternion((0, 0, 1), math.radians(roll))
    if q.dot(cam.rotation_quaternion) < 0:
        q.negate()
    cam.location, cam.rotation_quaternion = p, q


def camera(bpy, sc):
    d = bpy.data.cameras.new("cam")
    d.sensor_fit, d.clip_end, d.clip_start = "VERTICAL", 8000.0, .02
    c = bpy.data.objects.new("cam", d)
    sc.collection.objects.link(c)
    sc.camera, c.rotation_mode, d.dof.use_dof = c, "QUATERNION", True
    return c


def ride_state(shot, n, z):
    """What happens at picture n: horse place, stride phase, run, wind, sword, camera place/target/fov/roll, focus."""
    t = n / 30
    if shot == "side":                                        # we race beside him, low through the grass, and slip ahead
        y = 9 + 12.5 * t
        k = ease(n / 53)
        cam = (5.6 - .9 * k, y + 2.6 + 2.6 * k, z(5.4, y + 4) + 1.05 + .15 * math.sin(t * 9) * .3)
        return dict(y=y, ph=t * 12.5 / 6 + .1, run=1.0, wind=1.0, up=0, cam=cam, to=(0, y + .25, z(0, y) + 1.72), fov=44, roll=-4 + 5 * k, look=(-22, 0))
    if shot == "front":                                       # straight at us, over us
        y = 7 + 13.0 * t
        k = n / 39
        cy = 23.5
        cam = (-1.05, cy, z(-1.05, cy) + .34 + .12 * k)
        return dict(y=y, ph=t * 13.0 / 6 + .55, run=1.0, wind=1.05, up=ease((n - 4) / 16), cam=cam, to=(0, y + .5, z(0, y) + 1.55 + .35 * k), fov=34 + 22 * k ** 2, roll=5 - 9 * k, look=(0, 4))
    y = 45.6                                                  # cliff: from close behind his shoulder back and up over the crest
    k = ease(n / 111)
    cam = (1.25 - .65 * k, 41.8 - 5.4 * k, z(.6, 41.8 - 5.4 * k) + 2.75 + .45 * k)
    return dict(y=y, ph=0.0, run=0.0, wind=.42, up=ease((n - 62) / 20), cam=cam, to=(.25 * (1 - k), y + 4, z(0, y) + 2.55 + .55 * k), fov=46 + 8 * k, roll=0, look=(0, 2))


def ride_shot(bpy, sc, a, shot, todo):
    import numpy as np
    import gothic_castle as gc
    import hero
    import horse
    import places
    land = places.build(bpy, sc, PLACE[shot], a.quality, (0, LENGTH[shot]))
    land["beams"].inputs["Clamp"].default_value, land["beams"].inputs["Maximum"].default_value = True, 1.0
    z = land["z"]
    H = horse.build(bpy)
    K = hero.make(bpy)
    C = hero.Cape(bpy, H.root)
    for o in K.values():
        o.parent = H.root
    cam = camera(bpy, sc)

    def pose(n, key):
        s, t = ride_state(shot, n, z), n / 30
        y = s["y"]
        zf, zb = z(0, y + .75), z(0, y - .75)
        H.root.location = (0, y, (zf + zb) / 2)
        H.root.rotation_euler = (-math.atan2(zf - zb, 1.5), 0, math.pi)
        st = horse.pose(H, s["ph"], s["run"], 5 * math.sin(t * .8) if not s["run"] else 0, s["wind"], t + 3)
        b = math.sin(2 * math.pi * (s["ph"] + .10)) * .05 * s["run"]
        P = hero.riding(H, b, 24 * s["run"] + 5 * (1 - s["run"]) + 3 * math.sin(2 * math.pi * (s["ph"] + .3)) * s["run"], s["look"], None, s["up"])
        hero.put(K, P, n if key else None)
        cape = C.points(P["chest"], t + 1, s["wind"], 1.55 if s["run"] else 1.35, 1.0 if s["run"] else .55)
        if key:
            aim(cam, s["cam"], s["to"], s["roll"])
            d = math.dist(s["cam"], (0, y, z(0, y) + 2.0))
            cam.data.angle_y, cam.data.dof.focus_distance, cam.data.dof.aperture_fstop = math.radians(s["fov"]), max(.8, d), 4.0 if shot != "cliff" else 7.0
            for o, p in ((cam, "location"), (cam, "rotation_quaternion"), (cam.data, "lens"), (cam.data.dof, "focus_distance"), (H.root, "location"), (H.root, "rotation_euler"),
                         (H.fit, "location"), (H.fit, "rotation_euler")):
                o.keyframe_insert(p, frame=n)
            for q in H.arm.pose.bones:
                if q.rotation_mode == "QUATERNION":
                    q.keyframe_insert("rotation_quaternion", frame=n)
        return st, cape, P
    for n in sorted({n + d for n in todo for d in (-1, 0, 1)}):
        pose(n, True)
    for n in todo:
        A, B = pose(n - 1, False), pose(n + 1, False)
        A, B = ([np.array(x, "f4") for x in A[0]], np.array(A[1])), ([np.array(x, "f4") for x in B[0]], np.array(B[1]))
        st, cape, P = pose(n, False)
        horse.set_strands(H, st, [(e - s) * 15 for s, e in zip(A[0], B[0])])
        C.set(cape, (B[1] - A[1]) * 15)
        hands = [P["hand" + s][0] + P["hand" + s][1] @ np.array([0, -.029, -.086]) for s in "RL"]
        if ride_state(shot, n, z)["up"] > .02:                  # one hand holds both reins
            hands[0] = hands[1] + [-.03, 0, 0]
        horse.reins(H, hands)
        sc.frame_set(n)
        gc.sun_beams(land, cam, math.degrees(cam.data.angle_y), sc, (0, 99, 0), n)
        sc.frame_set(n)
        yield n


def fight_shot(bpy, sc, a, shot, todo):
    import numpy as np
    from mathutils import Matrix, Vector
    import fight_scene
    import gothic_castle as gc
    import hero
    import painting_land as pl
    F0 = 1675
    sc.world = bpy.data.worlds.new("dark")
    land = pl.build_land(bpy, sc, "final" if a.quality == "final" else "draft")
    land["beams"].inputs["Clamp"].default_value, land["beams"].inputs["Maximum"].default_value = True, 1.0
    if shot == "orbit":
        south(bpy, pl)
    D = fight_scene.add_fight(bpy, sc, F0, Path(a.out) / "_cache", (F0 + 170, F0 + 270))
    names = [str(q) for q in D["names"]]
    W = lambda n, i: (D["pos"][i, names.index(n)].astype(float), np.array(__import__("mathutils").Quaternion(D["quat"][i, names.index(n)].tolist()).to_matrix()))
    cam = camera(bpy, sc)
    sc.render.use_motion_blur = False                          # time stands (almost) still
    if shot == "orbit":                                        # the first-person arms belong to a whole knight now
        i = 251
        K = hero.make(bpy)
        aR, aL = W("P_upperR", i)[0], W("P_upperL", i)[0]
        x = hero.norm((aL - aR) * [1, 1, .4])
        eye = W("cam", i)[0]
        mid = (aR + aL) / 2
        Rc = hero.frame(x=x, z=hero.norm(np.array([0, 0, 1.0]) + .16 * hero.norm(np.cross(x, [0, 0, 1]) * [1, 1, 0])))
        c = mid - Rc @ (np.array([0, 0, 1.47]) - hero.WAIST)
        P = {"chest": (c, Rc)}
        Rp = hero.frame(x=hero.norm(x * [1, 1, 0]), z=np.array([0, 0, 1.0]))
        P["pelvis"] = (c - Rc @ (hero.WAIST - hero.PELV), Rp)
        P["head"] = (c + Rc @ (hero.NECK - hero.WAIST), Rp @ hero.rx(6))
        fwd = -Rp[:, 1]
        ank = {}
        for s, f in ((-1, -.34), (1, .30)):
            p = P["pelvis"][0] + Rp[:, 0] * s * .20 + fwd * f
            ank[s] = np.array([p[0], p[1], pl.ground_z(p[0], p[1]) + .09])
        low = max(0, P["pelvis"][0][2] - max(q[2] for q in ank.values()) - .82)
        P["pelvis"] = (P["pelvis"][0] - [0, 0, low * .25], Rp)
        hero.legs(P, {s: fwd + Rp[:, 0] * s * .35 for s in (-1, 1)}, ank)
        for s, q in ((-1, "R"), (1, "L")):
            P["foot" + q] = (P["foot" + q][0], Rp @ hero.rz(14 * -s if s < 0 else -14))
        hero.put(K, {k: v for k, v in P.items() if not k.startswith(("upper", "elbow", "fore", "hand", "sword"))})
        for n in hero_arm_names():
            for o in K[n].children:
                o.hide_render = True
        C = hero.Cape(bpy)
        G = Matrix([list(r) for r in np.eye(4)])
        cp = C.points((np.zeros(3) + hero.WAIST, np.eye(3)), 1.3, .30, 1.25, .6) - hero.WAIST
        C.set(cp @ Rc.T + c)
        hit = np.array([q for q, t, k in zip(D["cp"], D["ct"], D["ck"]) if abs(t - 8.30) < .05][0])
    for n in todo:
        if shot == "eyes":                                     # closer and closer to the slit of his helmet
            f = F0 + 182 + n * .55
            sc.frame_set(int(f), subframe=f % 1)
            i = min(len(D["pos"]) - 1, int(f) - F0)
            w = f % 1
            h0, h1 = W("E_head", i), W("E_head", i + 1)
            h, Rh = h0[0] * (1 - w) + h1[0] * w, h0[1]
            e = h + Rh @ np.array([0, -.10, .115])
            d = W("cam", i)[0] - e
            d = hero.norm(d * [1, 1, 0])
            s = np.array([-d[1], d[0], 0])
            k = (n / 47) ** 1.6
            dist = 1.25 - .80 * k
            p = e + d * dist + s * (.34 - .30 * k) + np.array([0, 0, -.14 + .185 * k])
            aim(cam, p.tolist(), (e + [0, 0, .02 * (1 - k)]).tolist(), 6 - 6 * k)
            cam.data.angle_y, cam.data.dof.focus_distance, cam.data.dof.aperture_fstop = math.radians(34), dist + .02, 3.2
            bpy.data.materials["ember_eyes"].node_tree.nodes["ember"].inputs["Strength"].default_value = 1.5 + 190 * ease((n - 24) / 9)
        else:
            f = F0 + 250.2 + n * .055
            sc.frame_set(int(f), subframe=f % 1)
            k = n / 47
            ang = math.radians(-38 + 190 * (k + .06 * math.sin(2 * math.pi * k)))
            v = hero.norm((W("E_chest", 251)[0] - W("cam", 251)[0]) * [1, 1, 0])
            s = np.array([v[1], -v[0], 0])
            r = 3.0 + 1.45 * abs(math.cos(ang)) ** 1.5                 # further off when both stand side by side in the picture
            mid = hit * [1, 1, 0] + np.array([0, 0, hit[2]])
            p = mid + (s * math.cos(ang) + v * math.sin(ang)) * r + np.array([0, 0, -.75 + .95 * k])
            p[2] = max(p[2], pl.ground_z(p[0], p[1]) + .35)
            aim(cam, p.tolist(), (mid + [0, 0, -.42]).tolist(), 7 * math.sin(2 * math.pi * k))
            cam.data.angle_y, cam.data.dof.focus_distance, cam.data.dof.aperture_fstop = math.radians(52), r, 5.6
        gc.sun_beams(land, cam, math.degrees(cam.data.angle_y), sc, (0, 99, 0), 0)
        land["beams"].inputs["Sun Position"].id_data.animation_data_clear()
        yield n


def south(bpy, pl):
    """The land behind the first-person camera, which the film never showed: rising meadows with a wall of firs."""
    import random
    import numpy as np
    xs, ys = np.concatenate([np.arange(-150, -24, 6.0), np.arange(-24, 24.1, .6), np.arange(30, 151, 6.0)]), np.concatenate([np.arange(-140, 10, 6.0), np.arange(10, pl.Y0 + .3, .6)])
    edge = np.array([pl.ground_z(x, pl.Y0 + .3) for x in np.clip(xs, -pl.XW + 1, pl.XW - 1)])

    def h(x, y):
        d = pl.Y0 - y
        k = np.clip(d / 34, 0, 1)
        return np.interp(x, xs, edge) * np.exp(-d / 30) - .04 + 11 * k * k * (3 - 2 * k) + 1.1 * np.sin(x * .13 + 1) * np.sin(y * .11) * np.clip(d / 9, 0, 1) + .16 * np.sin(x * .9 + y * .4) * np.cos(y * .7) * np.clip(d / 3, 0, 1)
    X, Y = np.meshgrid(xs, ys)
    Z = h(X, Y)
    n = len(xs)
    me = bpy.data.meshes.new("south")
    me.from_pydata(np.stack([X, Y, Z], -1).reshape(-1, 3).tolist(), [], [(j * n + i, j * n + i + 1, j * n + n + i + 1, j * n + n + i) for j in range(len(ys) - 1) for i in range(n - 1)])
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.materials.append(bpy.data.materials["land_ground"])
    a = me.attributes.new("d_grass", "FLOAT", "POINT")
    a.data.foreach_set("value", (15 * (np.abs(X) < 24) * (Y > 12)).astype("f4").ravel())
    o = bpy.data.objects.new("south", me)
    bpy.context.scene.collection.objects.link(o)
    pl.scatter_modifier(bpy, o, [("d_grass", bpy.data.collections["mix_grass"], .8, 1.6, .12)], seed=5)
    rnd = random.Random(3)
    fir = sorted(pl.import_variants(bpy, "fir_tree_01").objects, key=lambda q: q.name)
    for i in range(150):
        x, y = rnd.uniform(-75, 75), rnd.uniform(-35, pl.Y0 - 7)
        if math.hypot(x, y - 50) < 17:
            continue
        q = bpy.data.objects.new(f"south_fir_{i}", fir[i % len(fir)].data)
        k = rnd.uniform(.8, 1.5)
        q.location, q.scale, q.rotation_euler[2] = (x, y, float(h(x, y)) - .2), (k, k, k), rnd.uniform(0, 6.28)
        bpy.context.scene.collection.objects.link(q)


# ------------------------------------------------------------------ the puppeteer behind him, in the drowned colonnade at night
YS = 26.0                                                      # where he hangs


def limp(t, jerk, lift):
    """Our knight as a puppet: hanging from wrists, elbows, knees and head. jerk 0..1 = a pull on the strings, lift = off the ground."""
    import hero
    s1, s2 = math.sin(t * 1.7), math.sin(t * 2.3 + 1)
    pel = __import__("numpy").array([.03 * s1, 0, .80 + lift])
    P = hero.torso(pel, 16 - 26 * jerk + 2 * s2, 5 * s1 * (1 - jerk), (6 * s2, 44 - 62 * jerk))
    c, Rc = P["chest"]
    import numpy as np
    knee = {s: np.array([.25 * s, -1, 0]) for s in (-1, 1)}
    drop = min(1, lift * 3)
    ank = {s: np.array([.13 * s + .02 * s1, (.16 if s < 0 else .02) + .10 * drop + .05 * s2 * s - .34 * jerk * (s < 0), .09 + lift * .92 + (.02 + .30 * jerk) * (s < 0)]) for s in (-1, 1)}
    hero.legs(P, knee, ank, (-12, 16), 24 * drop + 20 * jerk * 0)
    g = {}
    for s in (-1, 1):
        rest = np.array([.50 * s, -.20 + .03 * s2 * s, 1.30 + .05 * s1 * s + lift])
        up = np.array([.40 * s, -.34, 1.86 + lift]) if s < 0 else np.array([.60, -.26, 1.50 + lift])
        g[s] = rest * (1 - jerk) + up * jerk
    hang = {s: np.array([.10 * s, -.55 + .3 * jerk, -.80 + 1.5 * jerk * (s < 0)]) for s in (-1, 1)}
    hero.arms(P, g, hang, {s: np.array([0, -1, -.4]) for s in (-1, 1)})
    P["sword"] = (np.array(g[-1]), hero.frame(z=hero.norm(np.array([-.12, -.42, -.90]) * (1 - jerk) + np.array([-.10, -.45, .95]) * jerk), y=np.array([1., 0, 0])))
    return P


def doll_shot(bpy, sc, a, shot, todo):
    import numpy as np
    import gothic_castle as gc
    import hero
    import places
    import puppeteer as pu
    places.LOOK["swamp"].update(sky=.075, tint=(.50, .62, 1.25), haze=(.030, .036, .070), mist=(4, 62), keep=.90, sun=-150)
    land = places.build(bpy, sc, "swamp", a.quality, (0, LENGTH[shot]))
    land["beams"].inputs["Clamp"].default_value, land["beams"].inputs["Maximum"].default_value = True, 1.0
    z0 = land["z"](0, YS)
    for o in list(sc.objects):                                  # an open stage for the two
        if o.name.startswith(("dead_", "roots")) and abs(o.location.x) < 7.5 and YS - 13 < o.location.y < YS + 15:
            o.hide_render = True
    K = hero.make(bpy)
    root = bpy.data.objects.new("puppet", None)
    sc.collection.objects.link(root)
    root.location = (0, YS, z0)
    for o in K.values():
        o.parent = root
    C = hero.Cape(bpy, root)
    G = 4.6
    D = pu.make(bpy, G)
    D["root"].location = (0, YS + 3.6, z0 - 1.9)
    S = pu.Strings(bpy, D["string_mat"], 19, .0030)
    cam = camera(bpy, sc)

    def lamp(name, kind, e, col, loc, to, size=1.0):
        from mathutils import Vector
        l = bpy.data.lights.new(name, kind)
        l.energy, l.color = e, col
        if kind == "AREA":
            l.size = size
        else:
            l.shadow_soft_size = size
        o = bpy.data.objects.new(name, l)
        o.location = loc
        o.rotation_euler = (Vector(to) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        sc.collection.objects.link(o)
        return l
    he = (0, YS, z0 + 1.2)
    fa = (0, YS + 3.4, z0 + 5.4)
    key = lamp("moon", "AREA", 420, (.62, .74, 1), (-5.5, YS - 4.5, z0 + 7.0), he, 2.2)
    rim = lamp("rim", "AREA", 900, (1, .12, .20), (4.5, YS + 6.5, z0 + 5.0), he, 1.8)
    rim2 = lamp("rim2", "AREA", 700, (.35, .30, 1), (-5.0, YS + 7.5, z0 + 6.5), fa, 2.5)
    face = lamp("face", "AREA", 0, (.72, .78, 1), (-1.6, YS - 1.5, z0 + 7.2), fa, 1.6)
    glow = lamp("glow", "POINT", 0, (1, .10, .16), (0, YS + 1.4, z0 + 3.1), he, .5)
    FPSB = 30 * 60 / 154.0                                       # pictures per beat

    def state(n):
        """(jerk, lift, her awakening 0..1, hands' pull per arm, camera)"""
        b = n / FPSB
        pulse = lambda q: math.exp(-(b - q) * 3.2) * ease((b - q) * 5 + .5) if b > q - .1 else 0.0
        if shot == "doll":                                       # he hangs alone in the mist ... threads ... her hands ... her face
            j = .30 * pulse(4) + .34 * pulse(8) + .40 * pulse(10)
            aw = ease((b - 6.0) / 4.6)
            k = ease((b - 1.0) / 11.0)
            c0, c1 = np.array([-.75, YS - 2.5, z0 + .85]), np.array([.55, YS - 5.6, z0 + 2.05])
            t0, t1 = np.array([0, YS, z0 + 1.25]), np.array([0, YS + 1.6, z0 + 4.05])
            return j, .10 + .06 * k, aw, {q: .10 + .5 * j for q in pu.SHO}, (c0 * (1 - k) + c1 * k, t0 * (1 - k) + t1 * k, 40 + 14 * k, 4 - 4 * k)
        if shot == "strings":                                    # the hands from close by, jerking on every beat
            j = max(.9 * pulse(q) for q in range(0, 6))
            k = n / 59
            return j, .30 + .2 * j, 1.0, {q: (.15 + .85 * pulse(2 * i + (q[0] == "L"))) if True else 0 for i, q in enumerate(pu.SHO)}, \
                (np.array([-2.3 + 1.2 * k, YS - 1.7, z0 + 3.7 + .3 * k]), np.array([-.25 + .2 * k, YS + 2.4, z0 + 4.6]), 46, -7 + 9 * k)
        j = ease((b - .2) / .8) * (1 - .25 * pulse(2)) * (1 + .0 * b)         # spell: hauled up into the air, sword high, she leans over him
        k = ease(n / 71)
        return min(1, j), .35 + 1.0 * ease(b / 3), 1.0, {q: .35 + .6 * min(1, j) for q in pu.SHO}, (np.array([1.5 - 1.9 * k, YS - 3.6 - 2.2 * k, z0 + .55 + .25 * k]), np.array([0, YS + 1.2, z0 + 3.4 + .5 * k]), 58 + 6 * k, 6 - 8 * k)

    def world(q):                                                 # from her own units to the scene
        return np.array(D["root"].location) + np.asarray(q) * G

    def pose(n, key_it):
        j, lift, aw, pull, (cp, ct, fov, roll) = state(n)
        t = n / 30
        P = limp(t, j, lift)
        hero.put(K, P, n if key_it else None)
        W = {}
        for i, q in enumerate(pu.SHO):
            sd = -1 if q[0] == "R" else 1
            low = q[1] == "2"
            hide = 1 - aw
            base = np.array([sd * (.385 if not low else .235), -.50 if not low else -.56, 1.50 if not low else 1.13])
            W[q] = base + [sd * .03 * math.sin(t * 1.9 + i), .02 * math.sin(t * 1.4 + i * 2), .16 * pull[q] + .02 * math.sin(t * 2.2 + i) - .02 * hide]
        pu.pose(D, W, {q: .30 + .55 * pull[q] for q in W}, (30 - 12 * aw + 4 * math.sin(t * .9), 3 * math.sin(t * .7), 7 * math.sin(t * .6) + (5 if shot == "strings" else 0)))
        D["root"].location = (0, YS + 3.6 + 4.0 * (1 - aw), z0 - 1.9 - .2 * (1 - aw))
        if key_it:
            aim(cam, cp.tolist(), ct.tolist(), roll)
            cam.data.angle_y, cam.data.dof.focus_distance, cam.data.dof.aperture_fstop = math.radians(fov), float(np.linalg.norm(ct - cp)), 3.4 if shot == "strings" else 5.6
            for o, p in [(cam, "location"), (cam, "rotation_quaternion"), (cam.data, "lens"), (cam.data.dof, "focus_distance"), (D["root"], "location")] + \
                    [(o, p) for q, o in D.items() if hasattr(o, "rotation_quaternion") and q not in ("root", "face") for p in ("location", "rotation_quaternion")]:
                o.keyframe_insert(p, frame=n)
        return P, C.points(P["chest"], t * .55 + 1, .10 + .25 * j, 1.30, .5), aw, j
    for n in sorted({n + d for n in todo for d in (-1, 0, 1)}):
        pose(n, True)
    for n in todo:
        A, B = pose(n - 1, False)[1], pose(n + 1, False)[1]
        P, cape, aw, j = pose(n, False)
        C.set(cape, (B - A) * 15)
        key.energy, rim.energy, rim2.energy = 420 * (.45 + .55 * aw), 900 * (.10 + .90 * aw), 700 * aw ** 1.3
        D["pearl"].default_value = .02 + 3.0 * aw ** 2
        face.energy, glow.energy = 520 * aw ** 1.5, 60 * aw + 260 * j
        D["eye"].default_value = 45 * ease((aw - .62) / .3) * (1 + 2.0 * j)
        for g in D["glow"]:
            g.default_value = 6 * aw ** 1.5 + 12 * j * aw
        D["string_mat"].node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = (1.6 + 7 * aw) * (1 + 1.8 * j)
        sc.frame_set(n)
        bpy.context.view_layer.update()
        tip = lambda q, i: np.array(D["tips" + q][i].matrix_world.translation)
        at = lambda name, off=(0, 0, 0): np.array(root.location) + P[name][0] + P[name][1] @ np.array(off, float)
        ends = [("R1", 0, at("handR", (0, .03, -.03)), 0), ("R1", 1, at("handR", (0, .02, -.10)), 0), ("R1", 2, at("elbowR", (0, .05, 0)), 0), ("R1", 3, at("upperR", (-.06, 0, .03)), 0), ("R1", 4, at("sword", (0, 0, .45)), 0),
                ("L1", 0, at("handL", (0, .03, -.03)), 0), ("L1", 1, at("handL", (0, .02, -.10)), 0), ("L1", 2, at("elbowL", (0, .05, 0)), 0), ("L1", 3, at("upperL", (.06, 0, .03)), 0), ("L1", 4, at("head", (.06, 0, .20)), 0),
                ("R2", 0, at("kneeR", (0, -.06, .03)), 0), ("R2", 1, at("footR", (0, -.10, .05)), 0), ("R2", 2, at("pelvis", (-.13, .05, .08)), 0), ("R2", 3, at("chest", (-.10, .13, .36)), 0),
                ("L2", 0, at("kneeL", (0, -.06, .03)), 0), ("L2", 1, at("footL", (0, -.10, .05)), 0), ("L2", 2, at("pelvis", (.13, .05, .08)), 0), ("L2", 3, at("chest", (.10, .13, .36)), 0), ("R2", 4, at("head", (-.06, 0, .20)), 0)]
        S.set([(tip(q, i), e, s) for q, i, e, s in ends])
        gc.sun_beams(land, cam, math.degrees(cam.data.angle_y), sc, (0, 99, 0), n)
        sc.frame_set(n)
        yield n


def hero_arm_names():
    return [p + s for p in ("upper", "elbow", "fore", "hand") for s in "RL"] + ["sword"]


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shot", choices=sorted(LENGTH))
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames")
    ap.add_argument("--size", default="1080x1920")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--noise", type=float, default=.02)
    ap.add_argument("--quality", choices=("final", "draft"), default="final")
    ap.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    ap.add_argument("--need-gpu", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    import bpy
    import render_ride
    a.out = str(Path(a.out).resolve())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sc = render_ride.setup(bpy, a)
    todo = [n for n in (render_ride.parse(a.frames) if a.frames else range(LENGTH[a.shot])) if not (a.resume and (out / f"{a.shot}_{n:04d}.png").exists())]
    if not todo:
        return
    t0 = time.time()
    for n in (ride_shot if a.shot in PLACE else doll_shot if a.shot in ('doll', 'strings', 'spell') else fight_shot)(bpy, sc, a, a.shot, todo):
        tmp = out / f"part_{a.shot}_{n:04d}.png"
        sc.render.filepath = str(tmp)
        bpy.ops.render.render(write_still=True)
        tmp.replace(out / f"{a.shot}_{n:04d}.png")
        print(f"FRAME {a.shot} {n} done in {time.time() - t0:.1f}s", flush=True)
        t0 = time.time()


if __name__ == "__main__":
    main()
