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
LENGTH = {"side": 54, "front": 40, "cliff": 112, "eyes": 74, "orbit": 48, "hang": 150, "pull": 60, "yank": 72, "cut": 48, "free": 132, "palm": 62}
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
            k = (min(n, 47) / 47) ** 1.6
            dist = 1.25 - .80 * k
            p = e + d * dist + s * (.34 - .30 * k) + np.array([0, 0, -.14 + .185 * k])
            to = e + [0, 0, .02 * (1 - k)]
            if n > 47:                                         # and on, through the slit, into the dark between his eyes
                m = (n - 47) / 26
                m = .35 * m + .65 * m * m
                dist = .45 - .56 * m
                fade = max(0.0, 1 - 1.6 * m)
                mid = e + Rh @ np.array([0, 0, .0065])
                p = mid + d * dist + s * .04 * fade + np.array([0, 0, .045]) * fade
                to = mid - d * .6 * min(1, 3 * m)
                cam.data.clip_start = .004
            aim(cam, p.tolist(), to.tolist(), 6 - 6 * k)
            cam.data.angle_y, cam.data.dof.focus_distance, cam.data.dof.aperture_fstop = math.radians(34 + (16 * m if n > 47 else 0)), max(.05, dist + .02), 3.2 if n <= 47 else 5.6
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


# ------------------------------------------------------------------ our knight on strings, in the drowned colonnade at night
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


def stand(n):
    """Free: head bowed, then upright with the sword straight up on the last hit (picture 94)."""
    import hero
    import numpy as np
    t = n / 30
    br = math.sin(t * 2.4)
    up, arm = ease((n - 22) / 40), ease((n - 74) / 20)
    P = hero.torso(np.array([0, 0, .905 + .006 * br]), 11 * (1 - up) - 3 * arm, 4 - 4 * up, (0, 34 * (1 - up) - 12 * arm))
    hero.legs(P, {s: np.array([.22 * s, -1, 0]) for s in (-1, 1)}, {-1: np.array([-.20, -.12, .09]), 1: np.array([.21, .14, .09])}, (0, 0), 0)
    low, high = np.array([-.42, -.20, .98]), np.array([-.25, -.10, 2.02])
    g = {-1: low * (1 - arm) + high * arm + np.array([-.12, -.25, 0]) * math.sin(math.pi * arm), 1: np.array([.42, -.06, .92 + .01 * br])}
    hero.arms(P, g, {-1: np.array([-.5 * (1 - arm), .5, -.8 + .5 * arm]), 1: np.array([.5, .5, -.6])}, {s: np.array([0, -1, -.4]) for s in (-1, 1)})
    z = np.array([-.18, -.50, -.85]) * (1 - arm) + np.array([.03, -.04, 1.0]) * arm + np.array([-.7, -.4, 0]) * math.sin(math.pi * arm)
    P["sword"] = (np.array(g[-1]), hero.frame(z=hero.norm(z), y=np.array([1., 0, 0]) * (1 - arm) + np.array([0.02, -1., 0]) * arm))
    return P


FPSB, CUT = 30 * 60 / 154.0, 12                                # pictures per beat; the picture of the cut


def string_state(shot, n, z0=0.0, ys=0.0):
    """jerk, lift, camera (place, target, angle, roll)"""
    import numpy as np
    b = n / FPSB
    pulse = lambda q: math.exp(-(b - q) * 3.2) * ease((b - q) * 5 + .5) if b > q - .1 else 0.0
    V = lambda x, y, z: np.array([x, ys + y, z0 + z])
    if shot == "hang":
        k = ease(b / 12)
        return .30 * pulse(4) + .34 * pulse(8) + .42 * pulse(10), .10 + .06 * k, (V(-.75 + 1.2 * k, -2.0 - 3.0 * k, 1.75 - .7 * k), V(0, 0, 1.55 + 1.05 * k), 40 + 12 * k, 5 - 5 * k)
    if shot == "pull":
        k = n / 59
        j = max(.9 * pulse(q) for q in range(6))
        return j, .30 + .2 * j, (V(-1.1 + .8 * k, -1.7, 3.5 - .3 * k), V(0, 0, 1.45), 48, -10 + 14 * k)
    if shot == "yank":
        k = ease(n / 71)
        return min(1, ease((b - .2) / .8) * (1 - .25 * pulse(2))), .35 + 1.0 * ease(b / 3), (V(1.5 - 1.9 * k, -3.3 - 1.2 * k, .55), V(0, 0, 2.1 + .9 * k), 56 + 6 * k, 6 - 8 * k)
    if shot == "free":
        k, a1 = ease(n / 131), ease((n - 70) / 30)
        return .35 * a1, 0.0, (V(1.5 - 2.1 * k, -3.3 - .5 * a1, .55 + .1 * k), V(0, 0, 1.25 + .45 * a1), 50 + 6 * a1, 5 - 5 * k)
    f = max(0, n - CUT - 3) / 30
    k = ease(n / 47)
    return 1 - .75 * ease((n - CUT - 6) / 10), max(.02, 1.35 - 4.9 * f * f), (V(-.9 + .7 * k, -3.6 + .5 * k, .8), V(0, 0, 2.5 - 1.3 * ease((n - CUT) / 16)), 54, -6 + 6 * k)

def string_pose(shot, n):
    """All parts of the knight for one picture, around his own spot on the ground."""
    import hero
    import numpy as np
    j, lift, _ = string_state(shot, n)
    P = stand(n) if shot == "free" else limp(n / 30, j, lift)
    if shot == "cut":                                           # one wide sweep over his head
        w = ease((n - CUT + 5) / 10)
        ang = math.radians(-75 + 150 * w)
        P["sword"] = (P["sword"][0], hero.frame(z=hero.norm(np.array([math.sin(ang), -.15, math.cos(ang)])), y=np.array([0, -1., 0])))
    return P


def string_cape(C, shot, n, P):
    j = string_state(shot, n)[0]
    up = min(1.0, max(0.0, (n - CUT - 3) / 14)) if shot == "cut" else 0
    return C.points(P["chest"], n / 30 * .55 + 1, .10 + .25 * j + .5 * up * (1 - up), 1.30, .5)


def string_mat(bpy, z0):
    """Molten thread that fades into the black sky, so nobody sees who holds it."""
    m = bpy.data.materials.new("thread")
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value, b.inputs["Emission Color"].default_value = (.02, .004, .002, 1), (1, .16, .03, 1)
    g, x, r, k = (nt.nodes.new(t) for t in ("ShaderNodeNewGeometry", "ShaderNodeSeparateXYZ", "ShaderNodeMapRange", "ShaderNodeMath"))
    r.inputs["From Min"].default_value, r.inputs["From Max"].default_value = z0 + 7.5, z0 + 3.0
    k.operation = "MULTIPLY"
    nt.links.new(g.outputs["Position"], x.inputs[0])
    nt.links.new(x.outputs["Z"], r.inputs["Value"])
    nt.links.new(r.outputs[0], k.inputs[0])
    nt.links.new(k.outputs[0], b.inputs["Emission Strength"])
    return m, k.inputs[1]


def string_shot(bpy, sc, a, shot, todo):
    """hang: limp in the mist; pull: strings jerk him on every beat; yank: hauled into the air; cut: he cuts himself free; free: he stands and raises his sword."""
    import numpy as np
    import gothic_castle as gc
    import hero
    import places
    import threads
    from mathutils import Vector
    places.LOOK["swamp"].update(sky=.026, tint=(.50, .62, 1.25), haze=(.013, .016, .032), mist=(4, 62), keep=.90, sun=-150)
    land = places.build(bpy, sc, "swamp", a.quality, (0, LENGTH[shot]))
    land["beams"].inputs["Clamp"].default_value, land["beams"].inputs["Maximum"].default_value = True, 1.0
    z0 = land["z"](0, YS)
    for o in list(sc.objects):
        if o.name.startswith(("dead_", "roots")) and abs(o.location.x) < 4.5 and YS - 10 < o.location.y < YS + 7:
            o.hide_render = True
    K = hero.make(bpy)
    root = bpy.data.objects.new("puppet", None)
    sc.collection.objects.link(root)
    root.location = (0, YS, z0)
    for o in K.values():
        o.parent = root
    C = hero.Cape(bpy, root)
    mat, power = string_mat(bpy, z0)
    T = threads.Threads(bpy, K, mat, shot)
    cam = camera(bpy, sc)

    def lamp(name, kind, e, col, loc, to, size):
        l = bpy.data.lights.new(name, kind)
        l.energy, l.color = e, col
        setattr(l, "size" if kind == "AREA" else "shadow_soft_size", size)
        o = bpy.data.objects.new(name, l)
        o.location = loc
        o.rotation_euler = (Vector(to) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        sc.collection.objects.link(o)
        return l
    he = (0, YS, z0 + 1.4)
    lamp("moon", "AREA", 360, (.62, .74, 1), (-4.5, YS - 3.5, z0 + 6.0), he, 2.0)
    rim = lamp("rim", "AREA", 700, (1, .30, .10), (3.5, YS + 4.5, z0 + 4.5), he, 1.5)
    lamp("rim2", "AREA", 420, (.40, .50, 1), (-3.8, YS + 4.5, z0 + 4.0), he, 1.5)
    glow = lamp("glow", "POINT", 0, (1, .28, .08), (0, YS + .5, z0 + 3.4), he, .4)

    def pose(n, key_it):
        j, lift, (cp, ct, fov, roll) = string_state(shot, n, z0, YS)
        P = string_pose(shot, n)
        hero.put(K, P, n if key_it else None)
        if key_it:
            aim(cam, cp.tolist(), ct.tolist(), roll)
            cam.data.angle_y, cam.data.dof.focus_distance, cam.data.dof.aperture_fstop = math.radians(fov), float(np.linalg.norm(V0 - cp)), 4.0
            for o, p in ((cam, "location"), (cam, "rotation_quaternion"), (cam.data, "lens"), (cam.data.dof, "focus_distance")):
                o.keyframe_insert(p, frame=n)
        return P, string_cape(C, shot, n, P), j
    V0 = np.array([0, YS, z0 + 1.6])
    for n in sorted({n + d for n in todo for d in (-1, 0, 1)}):
        pose(n, True)
    for n in todo:
        A, B = pose(n - 1, False)[1], pose(n + 1, False)[1]
        P, cape, j = pose(n, False)
        C.set(cape, (B - A) * 15)
        flash = math.exp(-abs(n - CUT) / 2.2) if shot == "cut" else (.6 * math.exp(-max(0, n - 94) / 9) if n >= 92 else 0) if shot == "free" else 0
        glow.energy, rim.energy = 25 + 160 * j + 500 * flash, 700 * (.45 + .55 * j)
        power.default_value = (3.5 if shot == "hang" else 6) * (1 + 1.6 * j) * (1 + 2 * flash)
        T.set(n, P, cape, np.array(root.location))
        gc.sun_beams(land, cam, math.degrees(cam.data.angle_y), sc, (0, 99, 0), n)
        sc.frame_set(n)
        yield n


def palm_shot(bpy, sc, a, shot, todo):
    """Night: our knight, small as a toy, sits slumped in the palm of a giant gauntlet; the fingers slowly close around him."""
    import numpy as np
    import armor
    import hero
    import threads
    from mathutils import Matrix, Vector
    G = 14.0                                                   # the hand is this many times too big for him
    w = bpy.data.worlds.new("night")
    sc.world = w
    w.node_tree.nodes["Background"].inputs[0].default_value = (.0016, .0020, .0040, 1)
    armor._init()
    old, hands = armor._FINGERS, []
    for curl in ((10, 12, 8), (34, 40, 26)):                    # the same hand twice: open and closing
        armor._FINGERS = [(*f[:6], tuple(curl)) for f in old]
        piv = armor._empty(bpy, f"giant{curl[0]}")
        armor._build_hand(bpy, 1, piv, f"giant{curl[0]}", vamb_len=.34)
        hands.append(piv)
    armor._FINGERS = old
    R0 = Matrix(((-1, 0, 0), (0, 0, -1), (0, -1, 0))).to_4x4()   # palm up, fingers away from us
    for q in hands:
        q.matrix_world = Matrix.Rotation(math.radians(6), 4, "X") @ R0 @ Matrix.Scale(G, 4)
    pairs = []
    for o, c in zip(sorted(hands[0].children_recursive, key=lambda q: q.name), sorted(hands[1].children_recursive, key=lambda q: q.name)):
        c.hide_render = True
        if o.type == "MESH":
            A, B = (np.array([v.co for v in q.data.vertices], "f4") for q in (o, c))
            assert A.shape == B.shape
            pairs.append((o, A, B))
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    from mathutils.bvhtree import BVHTree
    vs, fs, k = [], [], 0
    for o, A, _ in pairs:
        M = np.array(o.matrix_world)
        vs.append(A @ M[:3, :3].T + M[:3, 3])
        fs += [tuple(i + k for i in p.vertices) for p in o.data.polygons]
        k += len(A)
    tree = BVHTree.FromPolygons(np.vstack(vs).tolist(), fs)

    def ground(x, y):
        h = tree.ray_cast((x, y, 3.0), (0, 0, -1))[0]
        return h.z if h else -9.0
    SY = .055 * G                                             # the middle of the palm
    seat = max(ground(x, SY + y) for x in (-.15, 0, .15) for y in (-.1, 0, .1))
    K = hero.make(bpy)
    root = bpy.data.objects.new("toy", None)
    sc.collection.objects.link(root)
    root.location = (0, SY, 0)
    for o in K.values():
        o.parent = root
    for o in K["sword"].children_recursive:
        o.hide_render = True
    C = hero.Cape(bpy, root)
    mat, power = string_mat(bpy, 0.0)
    body = threads.Body(bpy, K)
    TIE = [("head", (-.05, .02, .24)), ("head", (.05, .02, .24)), ("upperR", (-.09, 0, -.02)), ("upperL", (.09, 0, -.02)), ("foreR", (-.05, 0, -.12)), ("foreL", (.05, 0, -.12)),
           ("kneeR", (-.03, -.08, .04)), ("kneeL", (.03, -.08, .04))]
    import horse
    TH = [horse._tube(bpy, f"string_{i}", [(0, 0, 0)] * 2, .0034, mat) for i in range(len(TIE))]
    cam = camera(bpy, sc)

    def lamp(name, e, col, loc, to, size):
        l = bpy.data.lights.new(name, "AREA")
        l.energy, l.color, l.size = e, col, size
        o = bpy.data.objects.new(name, l)
        o.location, o.rotation_euler = loc, (Vector(to) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        sc.collection.objects.link(o)
        return l
    mid = (0, SY, .5)
    lamp("moon", 210, (.55, .68, 1), (-4.5, SY + 3.5, 4.0), mid, 1.6)
    lamp("ember", 170, (1, .32, .10), (3.8, SY + 3.0, 2.2), mid, 1.2)
    lamp("above", 95, (1, .42, .18), (.2, SY - .6, 4.6), mid, .7)

    def pose(n):
        t = n / 30
        br, sw = math.sin(t * 2.2), math.sin(t * 1.3 + .5)
        P = hero.torso(np.array([0, .10, seat + .15]), 20 + 1.5 * br, 3 * sw, (5 * sw, 34 + 2 * br))
        gz = lambda x, y: max(ground(x, SY + y), seat - .25)
        hero.legs(P, {s: np.array([.35 * s, -.35, 1.0]) for s in (-1, 1)}, {-1: np.array([-.21, -.60, gz(-.21, -.60) + .09]), 1: np.array([.24, -.50, gz(.24, -.50) + .09])}, (-14, 16), 0)
        g = {s: np.array([.47 * s, -.12, seat + .22 + .01 * br]) for s in (-1, 1)}
        hero.arms(P, g, {s: np.array([.25 * s, -1, -.15]) for s in (-1, 1)}, {s: np.array([0, -.3, -1]) for s in (-1, 1)})
        cape = C.points(P["chest"], t * .3 + 1, .03, 1.25, .15).reshape(C.NV + 1, C.NU + 1, 3)
        for i in range(C.NU + 1):                               # what would hang through the hand lies on it
            over = 0.0
            for j in range(C.NV + 1):
                p = cape[j, i]
                y = p[1] + over
                h = gz(p[0], y) + .02
                if p[2] < h:
                    over, y = h - p[2], p[1] + h - p[2]
                    p[2] = max(gz(p[0], y), seat - .1) + .02 + .012 * math.sin(i * 1.1 + j * .5)
                p[1] = y
        return P, cape.reshape(-1, 3)
    P0 = pose(0)[0]
    tops = []
    for name, off in TIE:                                       # straight up, moved aside until nothing of him is in the way
        c, M = np.asarray(P0[name][0]), np.asarray(P0[name][1])
        p, best = c + M @ np.array(off), None
        sd = math.copysign(1, p[0])
        for r_ in np.arange(0, 3.4, .3):
            for q in ((sd * r_, 0), (sd * r_, -.5 * r_), (0, -r_), (sd * r_, .5 * r_)):
                e = np.array([p[0] + q[0], p[1] + q[1], 9.0])
                if best is None and body.at(P0).hit(p + threads.norm(e - p) * .05, e, ("sword",), .006) is None:
                    best = e
        print("toy string", name, "clean" if best is not None else "LEFT OUT")
        tops.append(best)

    def camera_at(n):
        k = ease(n / 61)
        return np.array([.95 - 1.15 * k, SY - 3.7 + .75 * k, 2.55 - .55 * k]), np.array([0, SY + .05, .62 + .10 * k])
    for n in sorted({n + d for n in todo for d in (-1, 0, 1)}):
        hero.put(K, pose(n)[0], n)
        p, to = camera_at(n)
        aim(cam, p.tolist(), to.tolist(), -3 + 5 * n / 61)
        cam.data.angle_y, cam.data.dof.focus_distance, cam.data.dof.aperture_fstop = math.radians(46), float(np.linalg.norm(to - p)), 2.0
        for o, q in ((cam, "location"), (cam, "rotation_quaternion"), (cam.data, "lens"), (cam.data.dof, "focus_distance")):
            o.keyframe_insert(q, frame=n)
    for n in todo:
        P, cape = pose(n)
        C.set(cape)
        k = .9 * ease((n - 8) / 50)
        for o, A, B in pairs:
            o.data.vertices.foreach_set("co", (A * (1 - k) + B * k).ravel())
            o.data.update()
        power.default_value = 5.0
        for c, (name, off), e in zip(TH, TIE, tops):
            p = np.asarray(P[name][0]) + np.asarray(P[name][1]) @ np.array(off)
            if e is None:
                e = p = np.array([0, 0, -50.0])
            for q, v in zip(c.data.splines[0].points, (p, e + [0, 0, .01])):
                q.co = (v[0], v[1] + SY, v[2], 1)
            c.data.update_tag()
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
    for n in (ride_shot if a.shot in PLACE else string_shot if a.shot in ('hang', 'pull', 'yank', 'cut', 'free') else palm_shot if a.shot == 'palm' else fight_shot)(bpy, sc, a, a.shot, todo):
        tmp = out / f"part_{a.shot}_{n:04d}.png"
        sc.render.filepath = str(tmp)
        bpy.ops.render.render(write_still=True)
        tmp.replace(out / f"{a.shot}_{n:04d}.png")
        print(f"FRAME {a.shot} {n} done in {time.time() - t0:.1f}s", flush=True)
        t0 = time.time()


if __name__ == "__main__":
    main()
