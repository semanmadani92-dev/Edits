"""The puppeteer: an original character for the beat edit. A giant porcelain doll sorceress with four jointed arms, a halo of
voodoo pins and glowing strings that hold our knight. The face starts from a CC0 scan (Poly Haven, marble_bust_01), reshaped.

She is built about 1.75 units tall, facing -Y, and scaled up by the root empty.
"""
import math
import random

import numpy as np

from fight_motion import frame, ik2, norm, perp

UP, FORE = .36, .34
SHO = {"R1": (-.185, .01, 1.405), "L1": (.185, .01, 1.405), "R2": (-.165, .035, 1.215), "L2": (.165, .035, 1.215)}
FINGERS = [(-.030, .0, -.082, .80, 5), (-.0105, -.004, -.090, 1.0, 1), (.0095, -.002, -.088, .97, -2), (.028, .002, -.080, .80, -6)]     # x, y, z of the knuckle, length, spread


def _mat(bpy, name):
    m = bpy.data.materials.new(name)
    return m, m.node_tree, m.node_tree.nodes["Principled BSDF"]


def porcelain(bpy):
    """White glaze with a fine net of cracks that glow from inside."""
    m, nt, b = _mat(bpy, "doll_porcelain")
    N, L = nt.nodes.new, nt.links.new
    tc, v, big = N("ShaderNodeTexCoord"), N("ShaderNodeTexVoronoi"), N("ShaderNodeTexNoise")
    v.feature, v.inputs["Scale"].default_value = "DISTANCE_TO_EDGE", 13
    warp, add = N("ShaderNodeTexNoise"), N("ShaderNodeVectorMath")
    warp.inputs["Scale"].default_value = 9
    sc = N("ShaderNodeVectorMath")
    sc.operation, sc.inputs["Scale"].default_value = "SCALE", .07
    L(tc.outputs["Object"], warp.inputs["Vector"])
    L(warp.outputs["Color"], sc.inputs[0])
    L(tc.outputs["Object"], add.inputs[0])
    L(sc.outputs[0], add.inputs[1])
    L(add.outputs[0], v.inputs["Vector"])
    big.inputs["Scale"].default_value = 3.2
    L(tc.outputs["Object"], big.inputs["Vector"])
    line, where, k = N("ShaderNodeMapRange"), N("ShaderNodeMapRange"), N("ShaderNodeMath")
    line.inputs["From Min"].default_value, line.inputs["From Max"].default_value = .012, .002
    where.inputs["From Min"].default_value, where.inputs["From Max"].default_value = .50, .60
    L(v.outputs["Distance"], line.inputs["Value"])
    L(big.outputs[0], where.inputs["Value"])
    k.operation = "MULTIPLY"
    L(line.outputs[0], k.inputs[0])
    L(where.outputs[0], k.inputs[1])
    mx = N("ShaderNodeMix")
    mx.data_type = "RGBA"
    L(k.outputs[0], mx.inputs["Factor"])
    mx.inputs[6].default_value, mx.inputs[7].default_value = (.74, .70, .70, 1), (.10, .01, .02, 1)
    L(mx.outputs[2], b.inputs["Base Color"])
    g = N("ShaderNodeMath")
    g.name, g.operation, g.inputs[1].default_value = "crack_glow", "MULTIPLY", 7.0
    L(k.outputs[0], g.inputs[0])
    b.inputs["Emission Color"].default_value = (1, .10, .13, 1)
    L(g.outputs[0], b.inputs["Emission Strength"])
    b.inputs["Roughness"].default_value, b.inputs["Coat Weight"].default_value, b.inputs["Coat Roughness"].default_value = .32, .9, .06
    b.inputs["Subsurface Weight"].default_value, b.inputs["Subsurface Radius"].default_value, b.inputs["Subsurface Scale"].default_value = .12, (.6, .3, .25), .03
    return m


def cloth(bpy):
    m, nt, b = _mat(bpy, "doll_robe")
    n, p, tc = nt.nodes.new("ShaderNodeTexNoise"), nt.nodes.new("ShaderNodeBump"), nt.nodes.new("ShaderNodeTexCoord")
    n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = 60, 6
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    nt.links.new(n.outputs[0], p.inputs["Height"])
    p.inputs["Strength"].default_value, p.inputs["Distance"].default_value = .25, .004
    nt.links.new(p.outputs[0], b.inputs["Normal"])
    b.inputs["Base Color"].default_value, b.inputs["Roughness"].default_value = (.022, .010, .034, 1), .55
    b.inputs["Sheen Weight"].default_value, b.inputs["Sheen Tint"].default_value, b.inputs["Sheen Roughness"].default_value = .9, (.42, .16, .60, 1), .35
    return m


def plain(bpy, name, col, rough, metal=0.0, emit=0.0, ecol=None):
    m, nt, b = _mat(bpy, name)
    b.inputs["Base Color"].default_value, b.inputs["Roughness"].default_value, b.inputs["Metallic"].default_value = (*col, 1), rough, metal
    if emit:
        b.inputs["Emission Color"].default_value, b.inputs["Emission Strength"].default_value = (*(ecol or col), 1), emit
    return m


def _mesh(bpy, name, v, f, mat, parent):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, q)) for q in v], [], f)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.materials.append(mat)
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    o.parent = parent
    return o


def lathe(bpy, name, rows, mat, parent, n=40, closed=True):
    """Surface from rows of (centre, x axis, y axis, rx, ry)."""
    v, f = [], []
    for c, x, y, rx, ry in rows:
        for k in range(n):
            a = 2 * math.pi * k / n
            v.append(np.asarray(c) + np.asarray(x) * rx * math.cos(a) + np.asarray(y) * ry * math.sin(a))
    for j in range(len(rows) - 1):
        for k in range(n):
            f.append((j * n + k, j * n + (k + 1) % n, (j + 1) * n + (k + 1) % n, (j + 1) * n + k))
    f += [tuple(range(n))[::-1], tuple(range((len(rows) - 1) * n, len(rows) * n))]
    return _mesh(bpy, name, v, f, mat, parent)


def limb(bpy, name, L, r0, r1, mat, parent, bulge=.12):
    """A turned doll limb hanging down -Z from its joint, with a round ball joint on top."""
    X, Y = np.array([1., 0, 0]), np.array([0, 1., 0])
    rows = []
    for i in range(22):
        t = i / 21
        r = (r0 * (1 - t) + r1 * t) * (1 + bulge * math.sin(math.pi * min(1, t * 1.5))) * min(1, (.35 + 6 * t)) * min(1, .45 + 7 * (1 - t))
        rows.append(((0, 0, -.018 - (L - .036) * t), X, Y, r, r))
    lathe(bpy, name, rows, mat, parent, 28)
    ball(bpy, name + "_ball", (0, 0, 0), r0 * .92, mat, parent)


def ball(bpy, name, c, r, mat, parent, n=20):
    X, Y = np.array([1., 0, 0]), np.array([0, 1., 0])
    rows = [((c[0], c[1], c[2] + r * math.cos(math.pi * (i + .02) / (n * 1.0 + .04))), X, Y, r * math.sin(math.pi * (i + .02) / (n + .04)), r * math.sin(math.pi * (i + .02) / (n + .04))) for i in range(n + 1)]
    return lathe(bpy, name, rows, mat, parent, n)


def make(bpy, scale=5.0):
    import painting_land as pl
    rnd = random.Random(8)
    D = {"root": bpy.data.objects.new("puppeteer", None)}
    link = bpy.context.scene.collection.objects.link
    link(D["root"])
    D["root"].scale = (scale,) * 3

    def empty(n, parent):
        e = bpy.data.objects.new("doll_" + n, None)
        e.rotation_mode = "QUATERNION"
        link(e)
        e.parent = parent
        D[n] = e
        return e
    por, robe = porcelain(bpy), cloth(bpy)
    gold = plain(bpy, "doll_gold", (.80, .52, .20), .25, 1.0)
    hair = bpy.data.materials.new("doll_hair")
    nt = hair.node_tree
    nt.nodes.clear()
    h, o = nt.nodes.new("ShaderNodeBsdfHairPrincipled"), nt.nodes.new("ShaderNodeOutputMaterial")
    h.parametrization = "COLOR"
    h.inputs["Color"].default_value, h.inputs["Roughness"].default_value = (.070, .030, .055, 1), .24
    nt.links.new(h.outputs[0], o.inputs["Surface"])
    pearl = plain(bpy, "doll_pearl", (.55, .01, .03), .12, 0, 3.0, (1, .02, .05))
    D["pearl"] = pearl.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"]
    eye = plain(bpy, "doll_eye", (1, .2, .2), .3, 0, 0.01, (1, .16, .14))
    D["eye"] = eye.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"]

    # ---- head: the bust without its neck and curls, finer and longer
    head = empty("head", D["root"])
    src = sorted(pl.import_variants(bpy, "marble_bust_01").objects, key=lambda q: -len(q.data.vertices))[0]
    co = np.array([q.co for q in src.data.vertices])
    H = co[:, 2].max()
    co = co / H * .56                                                 # the bust is about .56 units tall next to her body
    face = [tuple(p.vertices) for p in src.data.polygons]
    z = co[:, 2]
    top = z.max()
    head_h = .262
    lo = top - head_h                                                 # chin
    c = co[(z > lo + .05) & (z < top - .04)]
    cx, cy = (c[:, 0].min() + c[:, 0].max()) / 2, (c[:, 1].min() + c[:, 1].max()) / 2
    v = co - [cx, cy, lo]
    t = np.clip(v[:, 2] / head_h, -1, 1)
    nose = v[(t > .28) & (t < .50)]                                    # the statue looks a little to the side: turn it straight
    nose = nose[np.argsort((nose[:, :2] ** 2).sum(1) * (nose[:, 1] < 0))[-25:]].mean(0)
    w = math.atan2(nose[0], -nose[1])
    cw, sw = math.cos(-w), math.sin(-w)
    v[:, 0], v[:, 1] = v[:, 0] * cw - v[:, 1] * sw, v[:, 0] * sw + v[:, 1] * cw
    print("face turned by", round(math.degrees(w), 1))
    front = v[:, 1] < 0
    k = .90 - .15 * np.clip(1 - t / .45, 0, 1) ** 1.2                    # narrow jaw, slim face
    v[:, 0] *= k
    v[:, 2] = np.where(v[:, 2] > 0, v[:, 2], v[:, 2] * 1.0)
    keep = v[:, 2] > -.055
    idx = np.cumsum(keep) - 1
    f = [tuple(int(idx[i]) for i in p) for p in face if all(keep[i] for i in p)]
    fm = por.copy()
    fm.name = "doll_face_paint"
    fn = fm.node_tree
    bs = fn.nodes["Principled BSDF"]
    base = bs.inputs["Base Color"].links[0].from_socket
    tcf = fn.nodes.new("ShaderNodeTexCoord")
    for spots, size, soft, col in ((((0, -.10, head_h * .188),), (.0245, .05, .0095), .55, (.16, .004, .012, 1)), (((-.030, -.10, head_h * .470), (.030, -.10, head_h * .470)), (.026, .06, .0165), .9, (.035, .008, .022, 1))):
        for sp in spots:
            sub, ln, mr, mx = (fn.nodes.new(t) for t in ("ShaderNodeVectorMath", "ShaderNodeVectorMath", "ShaderNodeMapRange", "ShaderNodeMix"))
            dv = fn.nodes.new("ShaderNodeVectorMath")
            sub.operation, dv.operation, ln.operation = "SUBTRACT", "DIVIDE", "LENGTH"
            sub.inputs[1].default_value, dv.inputs[1].default_value = sp, size
            fn.links.new(tcf.outputs["Object"], sub.inputs[0])
            fn.links.new(sub.outputs[0], dv.inputs[0])
            fn.links.new(dv.outputs[0], ln.inputs[0])
            fn.links.new(ln.outputs["Value"], mr.inputs["Value"])
            mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value, mr.inputs["To Max"].default_value = 1.0, 1.0 - soft, .92
            mx.data_type = "RGBA"
            fn.links.new(mr.outputs[0], mx.inputs["Factor"])
            fn.links.new(base, mx.inputs[6])
            mx.inputs[7].default_value = col
            base = mx.outputs[2]
    fn.links.new(base, bs.inputs["Base Color"])
    D["face"] = _mesh(bpy, "doll_face", v[keep], f, fm, head)
    D["face"].modifiers.new("fine", "SUBSURF").render_levels = 1
    fy = v[(np.abs(v[:, 0]) < .012) & (t > .38) & (t < .60)][:, 1].min()
    D["face_y"], D["eye_z"] = float(fy), head_h * .468
    # ---- body
    body = empty("body", D["root"])
    X, Y = np.array([1., 0, 0]), np.array([0, 1., 0])
    lathe(bpy, "doll_neck", [((0, .012 - .02 * i / 8, 1.40 + .16 * i / 8), X, Y, .050 - .006 * math.sin(math.pi * i / 8), .050 - .006 * math.sin(math.pi * i / 8)) for i in range(9)], por, body)
    lathe(bpy, "doll_bust", [((0, .01, zz), X, Y, a, b) for zz, a, b in ((1.13, .120, .085), (1.20, .135, .098), (1.28, .155, .104), (1.35, .165, .095), (1.40, .150, .078), (1.435, .095, .062), (1.45, .055, .052))], por, body)
    rows, n = [], 220                                                 # robe: a long bell of deep folds
    vv, ff = [], []
    for j in range(80):
        s = j / 79
        zz = 1.335 - 1.77 * s
        r = .183 - .062 * math.sin(math.pi * min(1, s * 4.0)) + .60 * s ** 1.55
        for i in range(n):
            a = 2 * math.pi * i / n
            fold = (.045 * math.sin(a * 13 + 2 * math.sin(a * 2)) + .022 * math.sin(a * 29 + 1)) * min(1, s * 2.2) * (.4 + r)
            vv.append(((r + fold) * math.cos(a), (r * .82 + fold) * math.sin(a) + .015, zz))
    for j in range(79):
        for i in range(n):
            ff.append((j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i))
    _mesh(bpy, "doll_robe", vv, ff, robe, body)
    vv, ff = [], []                                                   # standing collar, open in front
    for j in range(14):
        s = j / 13
        for i in range(61):
            a = math.radians(-52 + 284 * i / 60)
            r = .105 + .165 * s ** 1.3
            e = 1 + .10 * math.cos(a * 11) * s
            vv.append((r * e * math.cos(a), .03 + r * e * .85 * math.sin(a), 1.395 + .235 * s * (.55 + .45 * max(0, math.sin(a))) * (1 + .10 * math.cos(a * 11) * s)))
    for j in range(13):
        for i in range(60):
            ff.append((j * 61 + i, j * 61 + i + 1, (j + 1) * 61 + i + 1, (j + 1) * 61 + i))
    q = _mesh(bpy, "doll_collar", vv, ff, robe, body)
    q.modifiers.new("t", "SOLIDIFY").thickness = .008
    import horse
    horse._tube(bpy, "doll_trim", [vv[13 * 61 + i] for i in range(61)], .0045, gold, body)
    # ---- arms and hands, all in doll joints
    for a in SHO:
        up, fo, ha = empty("up" + a, D["root"]), empty("fo" + a, D["root"]), empty("ha" + a, D["root"])
        limb(bpy, "up" + a, UP, .043, .033, por, up)
        limb(bpy, "fo" + a, FORE, .036, .024, por, fo)
        horse._tube(bpy, "cuff" + a, [(.030 * math.cos(q * math.pi / 12), .030 * math.sin(q * math.pi / 12), -.285) for q in range(25)], .0055, gold, fo)
        ball(bpy, "wrist" + a, (0, 0, 0), .024, por, ha)
        lathe(bpy, "palm" + a, [((0, 0, -.012 - .070 * i / 9), X, Y, .022 + .016 * math.sin(math.pi * min(1, .25 + i / 9 * .6)), .0135) for i in range(10)], por, ha)
        side = -1 if a[0] == "R" else 1
        D["tips" + a] = []
        for fi, (x, y, zz, ln, sp) in enumerate(FINGERS + [(-.030 * side * 1.0, -.004, -.040, .74, 38 * side)]):
            par, L = ha, [.040 * ln, .028 * ln, .024 * ln]
            for q in range(3):
                e = empty(f"f{a}{fi}{q}", par)
                e.location = (x * (side if fi < 4 else 1) * (1 if fi < 4 else 1), y, zz) if q == 0 else (0, 0, -L[q - 1])
                ball(bpy, "k", (0, 0, 0), .0088 - .0012 * q, por, e, 10)
                r0 = .0082 - .0014 * q
                lathe(bpy, "phal", [((0, 0, -L[q] * i / 6), X, Y, r0 * (1 - .20 * i / 6) * (1 if i < 6 else (.35 if q == 2 else 1)),) * 1 + (r0 * (1 - .20 * i / 6) * (1 if i < 6 else (.35 if q == 2 else 1)),) for i in range(7)], por, e, 12)
                par = e
            t = bpy.data.objects.new(f"tip{a}{fi}", None)
            link(t)
            t.parent, t.location = par, (0, 0, -L[2])
            D["tips" + a].append(t)
        D["spread" + a] = [sp * side if i < 4 else sp for i, (_, _, _, _, sp) in enumerate(FINGERS + [(0, 0, 0, 0, 38 * side)])]
    # ---- halo of voodoo pins behind the head
    for i in range(23):
        a = math.radians(-112 + 224 * i / 22)
        long = .30 + .09 * (i % 2) + .10 * math.cos(a)
        p0 = np.array([.075 * math.sin(a), .055, .165 + .080 * math.cos(a)])
        d = norm(np.array([math.sin(a), .16, math.cos(a)]))
        horse._tube(bpy, "pin", [p0, p0 + d * long], [.0036, .0022], gold, head)
        ball(bpy, "pearl", p0 + d * long, .0125 + .004 * (i % 2), pearl, head, 12)
    # ---- eyes: two lights under half-closed lids
    for s in (-1, 1):
        from mathutils import Vector
        from mathutils.bvhtree import BVHTree
        tree = BVHTree.FromPolygons([q.co for q in D["face"].data.vertices], [tuple(q.vertices) for q in D["face"].data.polygons])
        hit = tree.ray_cast(Vector((s * .0300, -.5, D["eye_z"])), Vector((0, 1, 0)))[0]
        ball(bpy, "iris", (s * .0300, hit.y + .0050, D["eye_z"]), .0078, eye, head, 14)
    # ---- hair: long, straight, parted in the middle, falling before and behind the shoulders
    co, count = [], 0
    for i in range(15000):
        s = rnd.choice((-1, 1))
        back = rnd.random()
        a = back ** .9 * 1.9
        p = np.array([s * (.003 + .050 * rnd.random() ** 1.5), -.075 + .175 * back, 0])
        p[2] = .137 + .150 * math.sqrt(max(0, 1 - (p[0] / .099) ** 2 - ((p[1] - .012) / .122) ** 2)) + rnd.random() * .006
        ln, wob = rnd.uniform(.80, 1.30), rnd.gauss(0, 1)
        d = np.array([s * .80, -.25 + .75 * back, -.10])
        pts = [p.copy()]
        for j in range(15):
            u = j / 14
            goal = np.array([s * (.20 * math.exp(-((u - .30) / .14) ** 2) - .02) + .05 * math.sin(6 * u + wob) * s, (-.16 if back < .40 else .20) * math.exp(-((u - .28) / .16) ** 2) + .03 * wob * u, -1.0])
            d = norm(d * .52 + norm(goal) * .48)
            p = p + d * ln / 15
            r = math.hypot(p[0], p[1] - .02)                        # stay outside the head
            if p[2] > .0:                                           # an egg-shaped skull
                q = (p - [0, .012, .135]) / [.099, .122, .150]
                m = math.sqrt(q @ q)
                if m < 1:
                    p = q / max(m, 1e-6) * [.099, .122, .150] + [0, .012, .135]
            elif r < .10 + .55 * min(.18, -p[2]):                   # and over collar and shoulders
                lim = .10 + .55 * min(.18, -p[2])
                p[:2] = (p[:2] - [0, .02]) * lim / max(r, 1e-6) + [0, .02]
            pts.append(p.copy())
        co += [w for q in pts for w in q]
        count += 1
    cd = bpy.data.hair_curves.new("doll_hair")
    cd.add_curves([16] * count)
    cd.attributes["position"].data.foreach_set("vector", np.array(co, "f4"))
    rad = cd.attributes.get("radius") or cd.attributes.new("radius", "FLOAT", "POINT")
    rad.data.foreach_set("value", [.00085 * (1 - .6 * j / 15) for _ in range(count) for j in range(16)])
    cd.materials.append(hair)
    ho = bpy.data.objects.new("doll_hair", cd)
    link(ho)
    ho.parent = head
    D["glow"] = [m.node_tree.nodes["crack_glow"].inputs[1] for m in (por, fm)]
    D["string_mat"] = plain(bpy, "string", (.5, .004, .010), .4, 0, 8.0, (1, .012, .030))
    return D


def quat(M):
    from scipy.spatial.transform import Rotation as R
    q = R.from_matrix(np.asarray(M)).as_quat()
    return (q[3], q[0], q[1], q[2])


def pose(D, hands, curl, nod=(10.0, 0.0, 0.0), palm=None):
    """hands: wrist position per arm in her own units; curl: finger bend per arm 0..1; nod = head pitch, yaw, roll in degrees."""
    from scipy.spatial.transform import Rotation as R
    D["head"].location = (0, -.022, 1.515)
    D["head"].rotation_quaternion = quat(R.from_euler("zyx", [nod[1], nod[2], nod[0]], degrees=True).as_matrix())
    for a, s0 in SHO.items():
        s = np.array(s0)
        side = -1 if a[0] == "R" else 1
        pole = np.array([side * 1.0, .45, -.55 if a[1] == "1" else -.85])
        e, w = ik2(s[None], np.asarray(hands[a], float)[None], UP, FORE, pole[None])
        e, w = e[0], w[0]
        for n, o, z, ref in (("up", s, s - e, pole), ("fo", e, e - w, pole)):
            D[n + a].location, D[n + a].rotation_quaternion = o.tolist(), quat(frame(z=norm(z), y=perp(ref, norm(z))))
        # the hand hangs from the wrist, palm down, knuckles forward
        fwd = norm(np.array([-.22 * side, -1.0, -.62]) if palm is None else np.asarray(palm[a], float))
        D["ha" + a].location, D["ha" + a].rotation_quaternion = w.tolist(), quat(frame(z=-fwd, y=np.array([0, .4, 1.0])))
        for fi in range(5):
            b = curl[a] * (1.0 + .18 * math.sin(fi * 2.1 + side))
            for q in range(3):
                x = (12 + 46 * b, 10 + 50 * b, 6 + 34 * b)[q] * (.6 if fi == 4 else 1)
                D[f"f{a}{fi}{q}"].rotation_quaternion = quat(R.from_euler("yx", [D["spread" + a][fi] if q == 0 else 0, -x], degrees=True).as_matrix())


class Strings:
    """Glowing threads between points that move: call set([(from, to, slack), ...]) for every picture."""
    def __init__(s, bpy, mat, n, r=.006):
        import horse
        s.c = [horse._tube(bpy, f"string_{i}", [(0, 0, 0)] * 14, r, mat) for i in range(n)]

    def set(s, pairs):
        for c, (a, b, slack) in zip(s.c, pairs):
            a, b = np.asarray(a, float), np.asarray(b, float)
            for i, p in enumerate(c.data.splines[0].points):
                t = i / 13
                q = a * (1 - t) + b * t - np.array([0, 0, 4 * slack * t * (1 - t)])
                p.co = (*q, 1)
            c.data.update_tag()
