"""The strings that hold our knight. They are tied to the outside of his armour and led up so that none runs through him or his cape.

    python3 threads.py solve      # find where each string is tied and where it goes, for all shots: threads.json
    python3 threads.py check      # look at every picture of every shot and report any string that touches him
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

FILE = Path(__file__).with_name("threads.json")
TOP = 9.0
TIED = {"wristR": "foreR", "wristL": "foreL", "elbowR": "elbowR", "elbowL": "elbowL", "upperR": "upperR", "upperL": "upperL", "headR": "head", "headL": "head",
        "kneeR": "kneeR", "kneeL": "kneeL", "footR": "footR", "footL": "footL", "hipR": "pelvis", "hipL": "pelvis", "sword": "sword"}
SHOTS = ("hang", "pull", "yank", "cut")
CUT = 12


def norm(v):
    return v / max(1e-9, float(np.linalg.norm(v)))


class Body:
    """Armour and cape as solid things that can be asked: is this in the way?"""
    def __init__(s, bpy, K):
        from mathutils.bvhtree import BVHTree
        dg = bpy.context.evaluated_depsgraph_get()
        s.tree, s.v = {}, {}
        bpy.context.view_layer.update()
        for n, o in K.items():                                  # a part is an empty with its plates hanging on it
            vs, fs, k = [], [], 0
            for q in [o, *o.children_recursive]:
                if q.type not in ("MESH", "CURVE") or q.hide_render:
                    continue
                me = q.evaluated_get(dg).to_mesh()
                M = np.array(o.matrix_world.inverted() @ q.matrix_world)
                w = np.array([p.co for p in me.vertices]).reshape(-1, 3)
                vs.append(w @ M[:3, :3].T + M[:3, 3])
                fs += [tuple(i + k for i in p.vertices) for p in me.polygons]
                k += len(w)
            if k:
                s.v[n] = np.vstack(vs)
                s.tree[n] = BVHTree.FromPolygons(s.v[n].tolist(), fs)
        s.BVH = BVHTree

    def at(s, P, cape=None, shape=(45, 61)):
        s.P = {n: (np.asarray(P[n][0], float), np.asarray(P[n][1], float)) for n in s.tree if n in P}
        s.cape = None
        if cape is not None:
            nu, nv = shape
            s.cape = s.BVH.FromPolygons(cape.tolist(), [(j * nu + i, j * nu + i + 1, (j + 1) * nu + i + 1, (j + 1) * nu + i) for j in range(nv - 1) for i in range(nu - 1)])
        return s

    def hit(s, a, b, skip=(), thick=.010):
        """First part between a and b, or None. The line counts as a rod of the given radius."""
        d = b - a
        L = float(np.linalg.norm(d))
        d = d / L
        x = norm(np.cross(d, [0.31, .95, .05]))
        y = np.cross(d, x)
        for k, o in enumerate((0 * x, x, -x, y, -y)):
            q = a + o * thick + d * (0 if k == 0 else .05)
            for n, (c, M) in s.P.items():
                if n not in skip and s.tree[n].ray_cast((M.T @ (q - c)).tolist(), (M.T @ d).tolist(), L)[0] is not None:
                    return n
            if s.cape and s.cape.ray_cast(q.tolist(), d.tolist(), L)[0] is not None:
                return "cape"
        return None


class Threads:
    def __init__(s, bpy, K, mat, shot):
        import horse
        s.shot, s.body, s.d = shot, Body(bpy, K), json.loads(FILE.read_text())
        s.names = list(s.d["tie"])
        s.low = [horse._tube(bpy, f"string_{n}", [(0, 0, 0)] * 24, .0026, mat) for n in s.names]
        s.high = [horse._tube(bpy, f"string_up_{n}", [(0, 0, 0)] * 24, .0026, mat) for n in s.names]

    def lines(s, n, P, cape):
        """All strings of a picture as lists of points, around his spot on the ground."""
        s.body.at(P, cape)
        low, high = [], []
        U = np.linspace(0, 1, 24)[:, None]
        for i, name in enumerate(s.names):
            part, (off, nor) = TIED[name], s.d["tie"][name]
            c, M = np.asarray(P[part][0], float), np.asarray(P[part][1], float)
            p, o = c + M @ np.array(off), M @ np.array(nor)
            t = 0.0
            if s.shot == "free":
                w = math.sin(n / 30 * 1.6 + i * 1.7)
                low.append(np.repeat(np.array([[0, 0, -5.0]]), 24, 0) + U * .01)      # burnt away
                x = np.array([(i / 14 - .5) * 4.6, 1.5 + 1.5 * (i * 5 % 7) / 6, 2.3 + 1.3 * (i * 4 % 9) / 8])
                top = np.array([x[0], x[1], TOP])
                high.append(x + (top - x) * U + np.array([.45 * w, .2 * math.cos(n / 30 * 1.3 + i), 0]) * (1 - U) ** 2)
                continue
            top = np.array([*s.d["top"][s.shot][name], TOP])
            if s.shot == "cut":
                t = (n - CUT - (i * 4 % 15) * .22) / 30
            if t <= 0:
                low.append(p + (top - p) * U)
                high.append(np.repeat(top[None], 24, 0) + U * .01)
            else:                                               # the lower end tips over and falls, the upper end whips away
                k = min(1.0, t / .30)                          # it burns up along its own clean line
                low.append(p + norm(top - p) * 1.25 * (1 - k) ** 1.5 * U if k < 1 else np.repeat(np.array([[0, 0, -5.0]]), 24, 0) + U * .01)
                q = p + (top - p) * .16 + np.array([0, 0, 9 * t])
                q[2] = min(q[2], TOP - .1)
                high.append(q + (top - q) * U + np.array([.25 * math.sin(i * 3 + 14 * t) * min(t, .5), 0, 0]) * (1 - U))
        return low, high

    def set(s, n, P, cape, root):
        for cs, ls in zip((s.low, s.high), s.lines(n, P, cape)):
            for c, l in zip(cs, ls):
                w = np.ones((24, 4), "f4")
                w[:, :3] = l + root
                c.data.splines[0].points.foreach_set("co", w.ravel())
                c.data.update_tag()


def frames(shot):
    import voodoo_shots as v
    return range(CUT + 3 if shot == "cut" else v.LENGTH[shot])


def solve(bpy, K, C):
    import voodoo_shots as v
    B = Body(bpy, K)
    poses = {}
    for sh in SHOTS:
        N = list(frames(sh))
        poses[sh] = []
        for n in N[::max(1, len(N) // 36)] + [N[-1]]:
            P = v.string_pose(sh, n)
            poses[sh].append((P, v.string_cape(C, sh, n, P), v.string_state(sh, n)[2][0]))
    grid = sorted(((x, y) for x in np.arange(-3.6, 3.7, .6) for y in np.arange(-3.0, 4.3, .6)), key=lambda q: math.hypot(q[0], q[1] - .6))
    out = {"tie": {}, "top": {sh: {} for sh in SHOTS}}
    for name, part in TIED.items():
        sd = -1 if name.endswith("R") else 1
        c, M = (np.asarray(q, float) for q in poses["hang"][3][0][part])
        mid = (B.v[part].min(0) + B.v[part].max(0)) / 2 if part != "sword" else np.array([0, 0, .42])
        if name.startswith("wrist"):                          # close to the hand end of the forearm
            h = np.asarray(poses["hang"][3][0]["hand" + name[-1]][0], float)
            mid = mid * .62 + (M.T @ (h - c)) * .38
        ties = []
        for d in ([sd, 0, .2], [sd, -1, .3], [0, -1, .3], [sd * .5, -.6, 1], [0, 0, 1], [sd, .8, .3], [0, 1, .3], [sd * .7, 0, 1]):
            d = M.T @ norm(np.array(d, float))
            loc, nor, _, _ = B.tree[part].ray_cast((mid + d * .8).tolist(), (-d).tolist(), 1.2)
            if loc is not None:
                nor = np.array(nor) if np.array(nor) @ d > 0 else -np.array(nor)
                ties.append((np.array(loc) + nor * .006, nor))
        best = None
        for off, nor in ties:
            tops, cost = {}, 0
            for sh in SHOTS:
                top = None
                for x, y in grid:
                    e, ok = np.array([x + sd * .3, y, TOP]), True
                    for P, cape, cam in poses[sh]:
                        c, M = np.asarray(P[part][0], float), np.asarray(P[part][1], float)
                        a = c + M @ off
                        u = norm(e - a)
                        near = a + u * max(0.0, (cam - a) @ u)
                        B.at(P, None)
                        if np.linalg.norm(near - cam) < .55 or (M @ nor) @ u < -.15:
                            ok = False
                            break
                        B.cape = None
                        if B.hit(a + u * .006, e, ("sword",) if sh == "cut" or part == "sword" else ()):
                            ok = False
                            break
                    if ok and all(B.at(P, cape) and not B.hit(np.asarray(P[part][0]) + np.asarray(P[part][1]) @ off + .02 * norm(e - np.asarray(P[part][0])), e, tuple(B.tree)) for P, cape, _ in poses[sh]):
                        top = (float(e[0]), float(y))
                        cost += math.hypot(x, y)
                        break
                if top is None:
                    break
                tops[sh] = top
            if len(tops) == len(SHOTS) and (best is None or cost < best[0]):
                best = (cost, off, nor, tops)
        if best is None:
            print("no clean way for", name, "- left out")
            continue
        out["tie"][name] = [np.round(best[1], 5).tolist(), np.round(best[2], 5).tolist()]
        for sh in SHOTS:
            out["top"][sh][name] = np.round(best[3][sh], 3).tolist()
        print("ok", name, {k: tuple(round(q, 1) for q in t) for k, t in best[3].items()}, flush=True)
    FILE.write_text(json.dumps(out, indent=1) + "\n")


def check(bpy, K, C, shots):
    """Every picture, every piece of every string: is any of it inside armour or crossing the cape?"""
    import voodoo_shots as v
    for sh in shots:
        T, bad, total = Threads(bpy, K, bpy.data.materials.new("x"), sh), {}, 0
        for n in range(v.LENGTH[sh]):
            P = v.string_pose(sh, n)
            cape = v.string_cape(C, sh, n, P)
            for kind, ls in zip(("low", "high"), T.lines(n, P, cape)):
                for name, l in zip(T.names, ls):
                    total += 1
                    skip = ("sword",) if sh == "cut" or TIED[name] == "sword" else ()
                    for g, (a, b) in enumerate(zip(l[:-1], l[1:])):
                        if np.linalg.norm(b - a) < 1e-4:
                            continue
                        h = T.body.hit(a + (norm(b - a) * min(.006, np.linalg.norm(b - a) * .9) if g == 0 or np.linalg.norm(a - l[0]) < .006 else 0), b, skip, 0.0)
                        if h:
                            bad.setdefault((name, kind, h), []).append(n)
                            break
        print(sh, total, "strings looked at,", sum(map(len, bad.values())), "touching him")
        for k, q in bad.items():
            print("   ", *k, len(q), "pictures:", q[:6], "..." if len(q) > 6 else "")


if __name__ == "__main__":
    import bpy
    import hero
    bpy.ops.wm.read_factory_settings(use_empty=True)
    K_ = hero.make(bpy)
    C_ = hero.Cape(bpy)
    if sys.argv[1] == "solve":
        solve(bpy, K_, C_)
    else:
        check(bpy, K_, C_, sys.argv[2:] or (*SHOTS, "free"))
