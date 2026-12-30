"""The two swordsmen of fight_motion.py as Blender geometry: armor.py's plate armour cut into rigid parts at the joints,
a blackened and gilded version for the dark knight, drawn swords, and closed gauntlets.

make_dark_knight(bpy) / make_our_arms(bpy) -> {part name: empty}; every part's geometry is expressed relative to its joint.
"""
import math

import armor
from fight_motion_const import ANK, FORE, GSW, HIP, KNEE, LSW, NECK, PELV, SHO, UP, WAIST

FIST = [(-0.0320, 0.090, 0.002, 0.0098, (0.046, 0.028, 0.024), 3.0, (58.0, 78.0, 52.0)),
        (-0.0105, 0.094, 0.003, 0.0102, (0.050, 0.032, 0.025), 1.0, (62.0, 76.0, 52.0)),
        (0.0115, 0.091, 0.002, 0.0098, (0.047, 0.030, 0.024), -1.0, (64.0, 78.0, 52.0)),
        (0.0315, 0.082, 0.000, 0.0086, (0.037, 0.023, 0.021), -3.0, (62.0, 82.0, 54.0))]


# ------------------------------------------------------------------ blackened steel, gilding, ember eyes
def _black_steel(g, m):
    """Fire-blackened plate: dark oxide, bare bright metal where edges and blows have worn it through."""
    tc = g.n("ShaderNodeTexCoord")
    vec = tc.outputs["Object"]
    big, mid, fine = g.noise(vec, 3.0, 5.0, 0.6), g.noise(vec, 14.0, 4.0, 0.6), g.noise(vec, 70.0, 3.0, 0.6)
    scr = armor._scratches(g, vec)
    grime = armor._ao_grime(g, 0.015, 0.55, 0.95)
    bev = g.n("ShaderNodeBevel", Radius=0.0022)
    bev.samples = 4
    geo = g.n("ShaderNodeNewGeometry")
    dot = g.nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    g.set(dot.inputs[0], bev.outputs[0])
    g.set(dot.inputs[1], geo.outputs["Normal"])
    edge = g.remap(dot.outputs["Value"], 0.985, 0.86)
    wear = g.math("MULTIPLY", edge, g.remap(mid, 0.36, 0.60), clamp=True)
    wear = g.math("MAXIMUM", wear, g.math("MULTIPLY", scr, g.remap(big, 0.45, 0.6)))
    col = g.mix(g.remap(big, 0.3, 0.7), (0.035, 0.036, 0.042, 1), (0.085, 0.082, 0.085, 1))
    col = g.mix(g.math("MULTIPLY", g.remap(mid, 0.58, 0.75), 0.5), col, (0.10, 0.060, 0.035, 1))
    col = g.mix(wear, col, (0.52, 0.51, 0.50, 1))
    col = g.mix(g.math("MULTIPLY", grime, 0.8), col, (0.02, 0.016, 0.012, 1))
    rough = g.math("ADD", 0.24, g.math("MULTIPLY", g.remap(mid, 0.3, 0.7), 0.18))
    rough = g.math("ADD", rough, g.math("MULTIPLY", grime, 0.4), clamp=True)
    ham = g.n("ShaderNodeTexVoronoi", Scale=62.0)
    ham.feature = "SMOOTH_F1"
    g.set(ham.inputs["Vector"], vec)
    nrm = g.bump(ham.outputs["Distance"], 0.14, 0.002)
    nrm = g.bump(fine, 0.07, 0.0006, nrm)
    nrm = g.bump(g.math("MULTIPLY", scr, -1.0), 0.15, 0.0003, nrm)
    p = g.n("ShaderNodeBsdfPrincipled", Metallic=0.95)
    g.set(p.inputs["Base Color"], col)
    g.set(p.inputs["Roughness"], rough)
    g.set(p.inputs["Normal"], nrm)
    g.out(p.outputs[0])


def _blade_steel(g, m):
    tc = g.n("ShaderNodeTexCoord")
    vec = tc.outputs["Object"]
    polish = g.noise(g.vscale(vec, (60.0, 60.0, 900.0)), 1.0, 3.0, 0.6)      # fine marks across the blade
    big = g.noise(vec, 9.0, 4.0, 0.6)
    scr = armor._scratches(g, vec)
    col = g.mix(g.remap(big, 0.35, 0.7), (0.56, 0.565, 0.575, 1), (0.70, 0.705, 0.715, 1))
    col = g.mix(g.math("MULTIPLY", g.remap(big, 0.62, 0.78), 0.35), col, (0.30, 0.27, 0.24, 1))
    rough = g.math("ADD", 0.13, g.math("MULTIPLY", polish, 0.14))
    rough = g.math("ADD", rough, g.math("MULTIPLY", scr, 0.15))
    nrm = g.bump(polish, 0.05, 0.0002)
    nrm = g.bump(g.math("MULTIPLY", scr, -1.0), 0.12, 0.0002, nrm)
    p = g.n("ShaderNodeBsdfPrincipled", Metallic=1.0)
    g.set(p.inputs["Base Color"], col)
    g.set(p.inputs["Roughness"], rough)
    g.set(p.inputs["Normal"], nrm)
    p.inputs["Anisotropic"].default_value = 0.35
    g.out(p.outputs[0])


def _black_wool(g, m):
    armor._wool_fn(g, m, base=(0.020, 0.017, 0.020), dark=(0.009, 0.008, 0.010))
    for n in m.node_tree.nodes:
        if n.type == "BSDF_PRINCIPLED":
            n.inputs["Sheen Tint"].default_value = (0.55, 0.5, 0.55, 1)
            n.inputs["Sheen Weight"].default_value = 0.35


def _ember(g, m):
    e = g.n("ShaderNodeEmission", Color=(1.0, 0.30, 0.045, 1), Strength=0.0)
    e.name = "ember"
    g.out(e.outputs[0])


def dark_materials(bpy):
    M = armor._new_mat
    black = M(bpy, "dark_steel", _black_steel)
    return {"steel": black, "brass": M(bpy, "armor_gilt", armor._brass_fn), "leather": M(bpy, "armor_leather", armor._leather_fn),
            "wool": M(bpy, "dark_wool", _black_wool), "gold": M(bpy, "armor_gold_trim", armor._gold_fn),
            "dark": M(bpy, "armor_dark_cloth", armor._dark_fn), "plume": M(bpy, "dark_wool", _black_wool)}


# ------------------------------------------------------------------ cutting merged meshes into parts
def islands(me):
    """Connected pieces of a mesh: (vertex -> piece id, centroids, mins, maxs)."""
    import numpy as np
    n = len(me.vertices)
    par = np.arange(n)
    ed = np.empty(len(me.edges) * 2, int)
    me.edges.foreach_get("vertices", ed)
    ed = ed.reshape(-1, 2)
    while True:                                       # min-label propagation with pointer jumping
        a, b = par[ed[:, 0]], par[ed[:, 1]]
        lo = np.minimum(a, b)
        new = par.copy()
        np.minimum.at(new, a, lo)
        np.minimum.at(new, b, lo)
        new = new[new]
        if (new == par).all():
            break
        par = new
    ids, lab = np.unique(par, return_inverse=True)
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    k = len(ids)
    cnt = np.bincount(lab, minlength=k)
    cen = np.stack([np.bincount(lab, co[:, i], k) / cnt for i in range(3)], 1)
    mn, mx = np.full((k, 3), 1e9), np.full((k, 3), -1e9)
    np.minimum.at(mn, lab, co)
    np.maximum.at(mx, lab, co)
    return lab, cen, mn, mx, co


def cut(bpy, ob, rule, parts, origins, xform=None):
    """Split one object by rule(centroid, min, max) -> part name (None drops the piece) and hang the pieces on the parts."""
    import numpy as np
    me = ob.data
    lab, cen, mn, mx, co = islands(me)
    names = [rule(c, a, b) for c, a, b in zip(cen, mn, mx)]
    faces = [tuple(p.vertices) for p in me.polygons]
    fm = [p.material_index for p in me.polygons]
    for part in sorted({x for x in names if x}):
        keep = np.array([x == part for x in names])[lab]
        idx = np.cumsum(keep) - 1
        v = co[keep]
        v = (xform(v) if xform else v) - np.array(origins[part])
        f = [(tuple(int(idx[i]) for i in p), m) for p, m in zip(faces, fm) if keep[p[0]]]
        new = bpy.data.meshes.new(f"{ob.name}_{part}")
        new.from_pydata(v.tolist(), [], [a for a, _ in f])
        for m in me.materials:
            new.materials.append(m)
        new.polygons.foreach_set("material_index", [m for _, m in f])
        new.polygons.foreach_set("use_smooth", [True] * len(f))
        o = bpy.data.objects.new(new.name, new)
        bpy.context.scene.collection.objects.link(o)
        o.parent = parts[part]
        for s in ob.modifiers:
            d = o.modifiers.new(s.name, s.type)
            for p in ("thickness", "offset", "use_even_offset", "use_quality_normals", "width", "segments", "limit_method", "angle_limit", "harden_normals"):
                if hasattr(s, p):
                    setattr(d, p, getattr(s, p))
    bpy.data.objects.remove(ob)


# ------------------------------------------------------------------ swords (guard at the origin, blade +Z, edge +X)
def sword(bpy, parent, name, M, L, dark):
    armor._init()
    V = armor.Vector
    BL = L["blade"]
    W, T = (0.029, 0.0052) if dark else (0.0245, 0.0046)
    blade = armor._MB()
    rows = []
    N = 90
    tip = 0.13
    for i in range(N + 1):
        z = BL * i / N
        k = 1.0 - (0.34 if dark else 0.38) * (z / BL)
        q = max(0.0, (z - (BL - tip)) / tip)
        w = W * k * math.sqrt(max(0.0, 1 - q ** 2.2)) + 0.0003
        th = T * (1 - 0.45 * z / BL) * (1 - 0.75 * q) + 0.0003
        ful = 0.36 * (1 - armor._ss(BL * 0.60, BL * 0.74, z)) * armor._ss(-0.02, 0.02, z)
        sec = [(1, 0.05), (.80, .42), (.50, .80), (.34, .96), (.24, .90 - ful * .8), (.12, .90 - ful * 1.35), (0, .90 - ful * 1.5)]
        if ful < .02:
            sec = [(1, 0.05), (.80, .26), (.50, .54), (.34, .70), (.24, .80), (.12, .91), (0, 1.0)]
        half = [(x * w, y * th) for x, y in sec]
        prof = half + [(-x, y) for x, y in half[-2::-1]]
        prof = prof + [(x, -y) for x, y in prof[::-1]]
        rows.append([V((x, y, z)) for x, y in prof])
    b, nu, nv, fl = blade.grid(rows, closed_u=True, out=lambda p: V((p.x, p.y, 0)))
    blade.fan(V((0, 0, BL + 0.001)), b + (nv - 1) * nu, nu, fl)
    blade.build(bpy, name + "_blade", [armor._new_mat(bpy, "blade_steel", _blade_steel)], parent)
    fit = armor._MB()
    lea = armor._MB()
    brs = armor._MB()
    span = 0.135 if dark else 0.108
    drop = 0.040 if dark else 0.012
    cr = [V((span * x, 0, -0.008 + drop * abs(x) ** 2.2)) for x in [(i - 14) / 14 for i in range(29)]]
    armor._tube(fit, cr, lambda t, th: (0.0062 + 0.0030 * abs(2 * t - 1) ** 5, 0.0078 + 0.0040 * abs(2 * t - 1) ** 5), up0=V((0, 0, 1)), nr=12, cap_end=True, cap_start=True)
    armor._tube(fit, [V((0, 0, -0.020 + 0.036 * i / 6)) for i in range(7)], lambda t, th: (0.0115 - 0.003 * t, 0.034 - 0.006 * t), up0=V((1, 0, 0)), nr=16, cap_end=True, cap_start=True)
    G = L["grips"][1] + 0.055
    ridge = lambda t: 0.0007 * math.cos(2 * math.pi * t * G / 0.0062)
    swell = lambda t: 0.0020 * math.sin(math.pi * min(1, t * 1.15)) - 0.0018 * t
    armor._tube(lea, [V((0, 0, -0.016 - (G - 0.016) * i / 120)) for i in range(121)], lambda t, th: (0.0118 + swell(t) + ridge(t), 0.0146 + swell(t) + ridge(t)), up0=V((1, 0, 0)), nr=16)
    for z in (-0.020, -G * 0.52, -G + 0.006):
        armor._tube(brs, [V((0, 0, z + 0.004 * (i - 2))) for i in range(5)], lambda t, th: (0.0150, 0.0176), up0=V((1, 0, 0)), nr=18, cap_end=True, cap_start=True)
    if dark:                                          # faceted scent-stopper pommel
        armor._tube(fit, [V((0, 0, -G - 0.062 * i / 10)) for i in range(11)], lambda t, th: ((0.012 + 0.015 * math.sin(math.pi * t ** .75)) * (1 + .05 * math.cos(8 * th)),) * 2, up0=V((1, 0, 0)), nr=32, cap_end=True, cap_start=True)
    else:                                             # wheel pommel
        pm = V((0, 0, -G - 0.024))
        armor._tube(fit, [pm + V((0, -0.013 + 0.026 * i / 10, 0)) for i in range(11)], lambda t, th: ((0.021 + 0.006 * math.sin(math.pi * t)),) * 2, up0=V((1, 0, 0)), nr=36, cap_end=True, cap_start=True)
        for sy in (-1, 1):
            armor._rivet(brs, pm + V((0, sy * 0.019, 0)), V((0, sy, 0)), r=0.011, h=0.003, seg=24)
    fit.build(bpy, name + "_hilt", [M["steel"]], parent, bevel=0.0005)
    lea.build(bpy, name + "_grip", [M["leather"]], parent)
    brs.build(bpy, name + "_bands", [M["brass"]], parent)


# ------------------------------------------------------------------ fighters
def _parts(bpy, prefix, names):
    out = {}
    for n in names:
        e = armor._empty(bpy, prefix + n)
        e.rotation_mode = "QUATERNION"
        out[n] = e
    return out


def _arms(bpy, parts, M, prefix):
    """Upper arm, elbow, forearm and closed fist for both sides."""
    keep, armor._FINGERS = armor._FINGERS, FIST
    for side, n in ((-1, "R"), (1, "L")):
        before = set(bpy.data.objects)
        piv = armor._empty(bpy, "tmp_piv")
        armor._arm(bpy, M, side, piv, prefix + "arm" + n)
        org = {"upper" + n: (0, 0, 0), "elbow" + n: (0, 0, -UP), "fore" + n: (0, 0, -UP - FORE), "hand" + n: (0, 0, 0)}

        def arm_rule(c, a, b):
            if c[2] > -0.24:
                return "upper" + n
            return "elbow" + n if c[2] > -0.312 else "fore" + n

        def hand_rule(c, a, b, name):
            if "strap" in name or "sleeve" in name:
                return "w" + n
            if "_plates" in name:
                return "w" + n if b[2] > 0.15 else "hand" + n
            if "_brass" in name or "_rivets" in name:
                return "w" + n if c[2] > 0.099 else "hand" + n
            return "hand" + n
        parts["w" + n] = parts["fore" + n]
        org["w" + n] = (0, 0, 0)
        for o in [o for o in set(bpy.data.objects) - before if o.type == "MESH"]:
            if "gauntlet" in o.name:
                cut(bpy, o, lambda c, a, b, nm=o.name: hand_rule(c, a, b, nm), parts, org)
            else:
                cut(bpy, o, arm_rule, parts, org)
        del parts["w" + n]
        for o in [o for o in set(bpy.data.objects) - before if o.type == "EMPTY"]:
            bpy.data.objects.remove(o)
        # soft joint under the couter
        mb = armor._MB()
        armor._sphere(mb, armor.Vector((0, 0, 0)), 0.041, 0.041, 0.041)
        mb.build(bpy, prefix + "elbowpad" + n, [M["dark"]], parts["elbow" + n])
    armor._FINGERS = keep


ARM_PARTS = ["upperR", "elbowR", "foreR", "handR", "upperL", "elbowL", "foreL", "handL", "sword"]


def make_our_arms(bpy):
    armor._init()
    M = armor._materials(bpy)
    parts = _parts(bpy, "P_", ARM_PARTS)
    _arms(bpy, parts, M, "P_")
    sword(bpy, parts["sword"], "P_sword", M, LSW, False)
    return parts


def make_dark_knight(bpy, prefix="E_", M=None, dark=True):
    """A full knight in movable parts. dark=False (with the bright materials of armor.py) makes our own knight: no crown, a plume."""
    armor._init()
    V = armor.Vector
    M = M or dark_materials(bpy)
    names = ["pelvis", "chest", "head"] + [a + s for a in ("thigh", "knee", "shin", "foot", "tasset") for s in "RL"] + ARM_PARTS
    parts = _parts(bpy, prefix, names)
    org = {"pelvis": PELV, "chest": WAIST, "head": NECK}
    for s, n in ((-1, "R"), (1, "L")):
        org["thigh" + n] = (HIP[0] * s,) + tuple(HIP[1:])
        org["knee" + n] = org["shin" + n] = (KNEE[0] * s,) + tuple(KNEE[1:])
        org["foot" + n] = (ANK[0] * s,) + tuple(ANK[1:])
        org["tasset" + n] = (.12 * s, -.08, .895)

    def body(c, a, b):
        x, y, z = c
        n = "L" if x > 0 else "R"
        if b[2] - a[2] > 0.80 or z > 1.625:
            return None if b[2] - a[2] > 0.80 else "head"
        if z > 1.10 or (z > 1.0 and b[2] - a[2] > .2):
            return "chest"
        if abs(x) > .05 and b[2] < .955 and a[2] > .57 and abs(x) < .118 and z < .80:
            return "thigh" + n
        if abs(x) > .05 and .70 < z < .905 and y < -.03 and b[2] < .90:
            return "tasset" + n
        if z > .70:
            return "pelvis"
        if z > .52 and a[2] > .575:
            return "thigh" + n
        if z > .488:
            return "knee" + n
        return "shin" + n if z > .078 else "foot" + n

    before = set(bpy.data.objects)
    sw, mats, arm = armor._sword, armor._materials, armor._arm
    armor._sword, armor._materials, armor._arm = (lambda *a: None), (lambda b: M), (lambda *a: None)
    root, piv = armor.make_knight(bpy, "dk")
    armor._sword, armor._arm = sw, arm
    for o in [o for o in set(bpy.data.objects) - before if o.type == "MESH"]:
        if "tabard" in o.name or (dark and "plume" in o.name):
            bpy.data.objects.remove(o)                 # the cloth is simulated (fight_cloth.py)
        elif "helm" in o.name or "plume" in o.name:
            cut(bpy, o, lambda c, a, b: "head", parts, org)
        else:
            cut(bpy, o, body, parts, org)
    for o in [o for o in set(bpy.data.objects) - before if o.type == "EMPTY" and o not in parts.values()]:
        bpy.data.objects.remove(o)
    _arms(bpy, parts, M, prefix)
    armor._materials = mats
    sword(bpy, parts["sword"], prefix + "sword", M, GSW if dark else LSW, dark)

    # padding inside the joints
    for s, n in ((-1, "R"), (1, "L")):
        mb = armor._MB()
        armor._tube(mb, [V((0, .004, .04 - .44 * i / 10)) for i in range(11)], lambda t, th: (.062 - .020 * t, .066 - .022 * t), up0=V((0, -1, 0)), nr=18, cap_end=True, cap_start=True)
        mb.build(bpy, prefix + "hose" + n, [M["dark"]], parts["thigh" + n])
        mb = armor._MB()
        armor._sphere(mb, V((0, 0, 0)), .050, .052, .052)
        mb.build(bpy, prefix + "kneepad" + n, [M["dark"]], parts["knee" + n])
        mb = armor._MB()
        armor._tube(mb, [V((0, .004, -.44 * i / 10)) for i in range(11)], lambda t, th: (.042 - .010 * t, .044 - .010 * t), up0=V((0, -1, 0)), nr=16, cap_end=True, cap_start=True)
        mb.build(bpy, prefix + "sock" + n, [M["dark"]], parts["shin" + n])
    mb = armor._MB()
    armor._tube(mb, [V((0, 0, -.13 + .34 * i / 10)) for i in range(11)], lambda t, th: (.128, .096), up0=V((0, 1, 0)), nr=24, cap_end=True, cap_start=True)
    mb.build(bpy, prefix + "belly", [M["dark"]], parts["pelvis"])

    if not dark:
        return parts

    # helm crest: a crown of swept-back blades, gilt band, ember eyes behind the slit
    HC = V((0, 0.006, 1.705)) - V(NECK)
    cr = armor._MB()
    gilt = armor._MB()
    for k, a in enumerate((-64, -38, -13, 13, 38, 64)):
        a = math.radians(a)
        out = V((math.sin(a), 0.30 - 0.35 * math.cos(a), 0)).normalized()
        L = 0.150 + 0.055 * math.cos(a)
        base = HC + V((0.090 * math.sin(a), -0.055 * math.cos(a) + 0.012, 0.074 + 0.026 * math.cos(a)))
        rows = []
        for i in range(15):
            t = i / 14
            c = base + out * (0.018 * math.sin(math.pi * t * .9) + .012 * t) + V((0, 1, 0)) * (L * (0.35 * t + 0.65 * t * t)) + V((0, 0, 1)) * (L * (0.62 * t - 0.12 * t * t))
            w = 0.0235 * (1 - t) ** 0.70 + 0.0004
            tan = V((0, 0.35 + 1.3 * t, 0.62 - 0.24 * t)).normalized()
            sd = tan.cross(out).normalized()
            nn = sd.cross(tan).normalized()
            rows.append([c + sd * (w * x) + nn * (0.0075 * y * (1 - .8 * t)) for x, y in ((1, 0), (.45, .7), (0, 1), (-.45, .7), (-1, 0), (-.45, -.7), (0, -1), (.45, -.7))])
        cr.grid(rows, closed_u=True, out=lambda p, c=base: p - c)
    cr.build(bpy, "E_crown", [M["steel"]], parts["head"], bevel=0.0004)
    def rim(t):
        front = armor._ss(-0.25, 0.25, math.cos(t))
        ex = 0.0035 + 0.0125 * front
        z = 0.046 + 0.010 * math.cos(t)
        k = math.sqrt(1 - (z / 0.128) ** 2)
        return HC + V(((0.104 * k + ex) * math.sin(t), -(0.122 * k + ex) * math.cos(t), z))
    band = [rim(2 * math.pi * i / 72) for i in range(72)]
    armor._tube(gilt, band, lambda t, th: (0.0034, 0.0075), ups=[V((0, 0, 1))] * 72, nr=10, closed=True)
    gilt.build(bpy, "E_band", [M["brass"]], parts["head"])
    em = armor._MB()
    for sx in (-1, 1):
        armor._sphere(em, HC + V((sx * 0.034, -0.112, 0.0135)), 0.0125, 0.006, 0.0042, nu=14, nv=8)
    em.build(bpy, "E_eyes", [armor._new_mat(bpy, "ember_eyes", _ember)], parts["head"])
    return parts
