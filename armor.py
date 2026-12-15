"""Procedural late-medieval plate armour for Blender / Cycles.

Original, generic gothic-style armour built from code (bmesh-free from_pydata
surfaces + Solidify/Bevel modifiers) with procedural Principled materials.

Public API
----------
make_gauntlets(bpy) -> {-1: left_pivot, 1: right_pivot}
    First-person steel gauntlets with vambraces.  Each pivot is an Empty at the
    wrist; pivot space = camera space (+X right, +Y up, -Z forward).  The hand
    points along -Z (back of hand +Y), the vambrace runs along +Z (~0.34 m).

make_knight(bpy, name="knight") -> (root, arms)
    A ~1.9 m standing knight in full plate with a crimson tabard.  `root` is an
    Empty on the floor between the feet (knight faces -Y).  arms = {-1: right
    shoulder pivot, 1: left shoulder pivot}; each arm hangs along -Z from its
    pivot and is fully parented to it.

All materials are named "armor_*" and reused if they already exist.
Everything is deterministic and works in background mode; the functions do not
touch render settings or reset the scene.
"""

import math

Vector = None
Matrix = None


def _init():
    global Vector, Matrix
    if Vector is None:
        import mathutils
        Vector = mathutils.Vector
        Matrix = mathutils.Matrix


# ----------------------------------------------------------------------------
# small math helpers
# ----------------------------------------------------------------------------

def _ss(e0, e1, x):
    if e1 == e0:
        return 1.0 if x >= e1 else 0.0
    t = min(1.0, max(0.0, (x - e0) / (e1 - e0)))
    return t * t * (3 - 2 * t)


def _sgn(x):
    return 1.0 if x >= 0 else -1.0


def _spow(x, p):
    return _sgn(x) * abs(x) ** p


def _cr(tbl, u):
    """Catmull-Rom interpolation of a table of tuples, u in [0, len-1]."""
    n = len(tbl)
    i = int(math.floor(u))
    i = min(max(i, 0), n - 2)
    t = u - i
    p0 = tbl[max(i - 1, 0)]
    p1 = tbl[i]
    p2 = tbl[i + 1]
    p3 = tbl[min(i + 2, n - 1)]
    return tuple(0.5 * (2 * b + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t * t
                        + (-a + 3 * b - 3 * c + d) * t ** 3)
                 for a, b, c, d in zip(p0, p1, p2, p3))


def _basis(n):
    n = n.normalized()
    ref = Vector((0, 0, 1)) if abs(n.z) < 0.9 else Vector((1, 0, 0))
    t1 = ref.cross(n).normalized()
    t2 = n.cross(t1)
    return t1, t2


# ----------------------------------------------------------------------------
# mesh builder
# ----------------------------------------------------------------------------

class _MB:
    """Accumulates vertices/faces; optional X mirror (winding fixed)."""

    def __init__(self, mirror=1.0):
        self.v = []
        self.f = []
        self.m = []
        self.mirror = mirror

    def _add_v(self, p):
        self.v.append((p[0] * self.mirror, p[1], p[2]))
        return len(self.v) - 1

    def _add_f(self, idx, flip, mat=0):
        if flip:
            idx = list(reversed(idx))
        self.f.append(idx)
        self.m.append(mat)

    def grid(self, rows, closed_u=False, closed_v=False, out=None, flip=False,
             mat=0, matf=None):
        """rows[i][j]: i along v, j along u.  `out(p)` gives an outward hint."""
        nv = len(rows)
        nu = len(rows[0])
        base = len(self.v)
        for r in rows:
            for p in r:
                self._add_v(p)
        cu = nu if closed_u else nu - 1
        cv = nv if closed_v else nv - 1
        if out is not None:
            i, j = cv // 2, cu // 2
            a = rows[i][j]
            b = rows[i][(j + 1) % nu]
            d = rows[(i + 1) % nv][j]
            c = rows[(i + 1) % nv][(j + 1) % nu]
            nrm = (b - a).cross(d - a) + (c - d).cross(c - b)
            ctr = (a + b + c + d) * 0.25
            if nrm.dot(out(ctr)) < 0:
                flip = not flip
        fl = flip != (self.mirror < 0)
        for i in range(cv):
            for j in range(cu):
                a = base + i * nu + j
                b = base + i * nu + (j + 1) % nu
                c = base + ((i + 1) % nv) * nu + (j + 1) % nu
                d = base + ((i + 1) % nv) * nu + j
                mm = matf(i, j) if matf else mat
                self._add_f([a, b, c, d], fl, mm)
        return base, nu, nv, flip

    def fan(self, apex, ring_base, nu, flip, mat=0):
        ia = self._add_v(apex)
        fl = flip != (self.mirror < 0)
        for j in range(nu):
            self._add_f([ring_base + j, ring_base + (j + 1) % nu, ia], fl, mat)

    def build(self, bpy, name, mats, parent=None, solid=None, solid_off=-1.0,
              bevel=None, smooth=True):
        if not self.f:
            return None
        me = bpy.data.meshes.new(name)
        me.from_pydata(self.v, [], self.f)
        me.validate(clean_customdata=False)
        for m in mats:
            me.materials.append(m)
        n = len(me.polygons)
        if len(self.m) == n:
            me.polygons.foreach_set("material_index", self.m)
        me.polygons.foreach_set("use_smooth", [smooth] * n)
        me.update()
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
        if parent is not None:
            ob.parent = parent
        if solid:
            s = ob.modifiers.new("Solidify", "SOLIDIFY")
            s.thickness = solid
            s.offset = solid_off
            s.use_even_offset = True
            s.use_quality_normals = True
        if bevel:
            b = ob.modifiers.new("Bevel", "BEVEL")
            b.width = bevel
            b.segments = 2
            b.limit_method = "ANGLE"
            b.angle_limit = math.radians(40)
            b.harden_normals = True
        return ob


def _frames(pts, up0=None, ups=None, closed=False):
    n = len(pts)
    T = []
    for i in range(n):
        if closed:
            a, b = pts[(i - 1) % n], pts[(i + 1) % n]
        else:
            a, b = pts[max(i - 1, 0)], pts[min(i + 1, n - 1)]
        T.append((b - a).normalized())
    U = []
    u = (ups[0] if ups else up0).copy()
    for i in range(n):
        if ups:
            u = ups[i].copy()
        u = u - T[i] * u.dot(T[i])
        u.normalize()
        U.append(u.copy())
    S = [T[i].cross(U[i]) for i in range(n)]
    return T, U, S


def _tube(mb, pts, rfun, up0=None, ups=None, nr=16, cap_end=False,
          cap_start=False, closed=False, mat=0, flip=False):
    """Sweep an (elliptic) cross-section along pts.  rfun(t, th)->(rx, ry)."""
    T, U, S = _frames(pts, up0, ups, closed)
    acc = [0.0]
    for i in range(1, len(pts)):
        acc.append(acc[-1] + (pts[i] - pts[i - 1]).length)
    tot = acc[-1] or 1.0
    ths = [2 * math.pi * j / nr for j in range(nr)]
    rows = []
    for i, p in enumerate(pts):
        t = acc[i] / tot
        row = []
        for th in ths:
            rx, ry = rfun(t, th)
            row.append(p + S[i] * (rx * math.sin(th)) + U[i] * (ry * math.cos(th)))
        rows.append(row)
    if cap_end and not closed:
        p, i = pts[-1], len(pts) - 1
        for k in (1, 2, 3):
            ang = k / 4 * math.pi / 2
            row = []
            for th in ths:
                rx, ry = rfun(1.0, th)
                rr = math.cos(ang)
                row.append(p + T[i] * (math.sin(ang) * 0.5 * (rx + ry))
                           + S[i] * (rx * rr * math.sin(th)) + U[i] * (ry * rr * math.cos(th)))
            rows.append(row)
    pre = []
    if cap_start and not closed:
        p = pts[0]
        for k in (3, 2, 1):
            ang = k / 4 * math.pi / 2
            row = []
            for th in ths:
                rx, ry = rfun(0.0, th)
                rr = math.cos(ang)
                row.append(p - T[0] * (math.sin(ang) * 0.5 * (rx + ry))
                           + S[0] * (rx * rr * math.sin(th)) + U[0] * (ry * rr * math.cos(th)))
            pre.append(row)
    rows = pre + rows
    base, nu, nv, _ = mb.grid(rows, closed_u=True, closed_v=closed, flip=flip, mat=mat)
    if cap_end and not closed:
        rx, ry = rfun(1.0, 0.0)
        mb.fan(pts[-1] + T[-1] * 0.5 * (rx + ry), base + (nv - 1) * nu, nu, flip, mat)
    if cap_start and not closed:
        rx, ry = rfun(0.0, 0.0)
        mb.fan(pts[0] - T[0] * 0.5 * (rx + ry), base, nu, not flip, mat)


def _smooth_path(Q, cut=0.006, step=0.003, nb=5):
    segs = []
    n = len(Q)
    for i in range(n - 1):
        a, b = Q[i], Q[i + 1]
        d = b - a
        L = d.length
        d = d / L
        ca = min(cut, L * 0.45) if i > 0 else 0.0
        cb = min(cut, L * 0.45) if i < n - 2 else 0.0
        segs.append((a + d * ca, b - d * cb))
    pts = []
    for i, (s, e) in enumerate(segs):
        L = (e - s).length
        k = max(1, int(L / step))
        for j in range(k):
            pts.append(s.lerp(e, j / k))
        if i < len(segs) - 1:
            ns, C = segs[i + 1][0], Q[i + 1]
            for j in range(nb):
                t = j / nb
                pts.append(e * (1 - t) ** 2 + C * (2 * (1 - t) * t) + ns * (t * t))
        else:
            pts.append(e)
    return pts


def _rivet(mb, P, n, r=0.0016, h=0.0009, seg=10, rings=3, mat=0):
    n = n.normalized()
    t1, t2 = _basis(n)
    base = P - n * 0.0004
    rows = []
    for k in range(rings + 1):
        al = (k / (rings + 0.6)) * math.pi / 2
        row = []
        for j in range(seg):
            be = 2 * math.pi * j / seg
            row.append(base + n * (h * math.sin(al) + (0.0004 if k else 0))
                       + (t1 * math.cos(be) + t2 * math.sin(be)) * (r * math.cos(al)))
        rows.append(row)
    b, nu, nv, fl = mb.grid(rows, closed_u=True, out=lambda c: c - (base - n * r))
    mb.fan(base + n * (h + 0.0004), b + (nv - 1) * nu, nu, fl, mat)


def _sphere(mb, C, rx, ry, rz, nu=16, nv=10, mat=0):
    rows = []
    for i in range(1, nv):
        th = math.pi * i / nv
        rows.append([C + Vector((rx * math.sin(th) * math.cos(2 * math.pi * j / nu),
                                 ry * math.sin(th) * math.sin(2 * math.pi * j / nu),
                                 -rz * math.cos(th))) for j in range(nu)])
    b, nu_, nv_, fl = mb.grid(rows, closed_u=True, out=lambda c: c - C, mat=mat)
    mb.fan(C + Vector((0, 0, -rz)), b, nu_, not fl, mat)
    mb.fan(C + Vector((0, 0, rz)), b + (nv_ - 1) * nu_, nu_, fl, mat)


def _empty(bpy, name, parent=None, loc=(0, 0, 0), size=0.05):
    e = bpy.data.objects.new(name, None)
    e.empty_display_type = "PLAIN_AXES"
    e.empty_display_size = size
    e.location = loc
    bpy.context.scene.collection.objects.link(e)
    if parent is not None:
        e.parent = parent
    return e


# ----------------------------------------------------------------------------
# materials
# ----------------------------------------------------------------------------

class _G:
    def __init__(self, nt):
        self.nt = nt

    def n(self, typ, **inputs):
        node = self.nt.nodes.new(typ)
        for k, v in inputs.items():
            self.set(node.inputs[k], v)
        return node

    def set(self, sock, v):
        if hasattr(v, "is_linked") or hasattr(v, "links"):
            self.nt.links.new(v, sock)
        else:
            sock.default_value = v

    def math(self, op, a, b=0.0, clamp=False):
        m = self.nt.nodes.new("ShaderNodeMath")
        m.operation = op
        m.use_clamp = clamp
        self.set(m.inputs[0], a)
        self.set(m.inputs[1], b)
        return m.outputs[0]

    def mix(self, f, a, b):
        m = self.nt.nodes.new("ShaderNodeMix")
        m.data_type = "RGBA"
        self.set(m.inputs[0], f)
        self.set(m.inputs[6], a)
        self.set(m.inputs[7], b)
        return m.outputs[2]

    def noise(self, vec, scale, detail=4.0, rough=0.55):
        n = self.n("ShaderNodeTexNoise", Scale=scale, Detail=detail, Roughness=rough)
        self.set(n.inputs["Vector"], vec)
        return n.outputs["Fac"]

    def remap(self, v, a, b, c=0.0, d=1.0):
        m = self.nt.nodes.new("ShaderNodeMapRange")
        m.clamp = True
        self.set(m.inputs[0], v)
        m.inputs[1].default_value = a
        m.inputs[2].default_value = b
        m.inputs[3].default_value = c
        m.inputs[4].default_value = d
        return m.outputs[0]

    def vscale(self, vec, s):
        m = self.nt.nodes.new("ShaderNodeVectorMath")
        m.operation = "MULTIPLY"
        self.set(m.inputs[0], vec)
        m.inputs[1].default_value = s
        return m.outputs[0]

    def rot(self, vec, r):
        m = self.nt.nodes.new("ShaderNodeMapping")
        self.set(m.inputs["Vector"], vec)
        m.inputs["Rotation"].default_value = r
        return m.outputs[0]

    def bump(self, h, strength, dist, normal=None):
        b = self.n("ShaderNodeBump", Strength=strength, Distance=dist)
        self.set(b.inputs["Height"], h)
        if normal is not None:
            self.set(b.inputs["Normal"], normal)
        return b.outputs[0]

    def out(self, bsdf):
        o = self.nt.nodes.new("ShaderNodeOutputMaterial")
        self.nt.links.new(bsdf, o.inputs["Surface"])


def _new_mat(bpy, name, fn):
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    try:
        m.use_nodes = True
    except Exception:
        pass
    m.node_tree.nodes.clear()
    fn(_G(m.node_tree), m)
    return m


def _ao_grime(g, dist, lo, hi):
    ao = g.n("ShaderNodeAmbientOcclusion", Distance=dist)
    ao.samples = 4
    ao.only_local = True
    return g.remap(ao.outputs["AO"], hi, lo)   # 1 in creases, 0 open


def _scratches(g, vec):
    """thin directional scratch lines (0..1)."""
    tot = None
    for rot, sc in (((0.0, 0.0, 0.0), 260.0), ((0.7, 1.1, 0.4), 340.0), ((1.4, 0.2, 2.1), 200.0)):
        v = g.vscale(g.rot(vec, rot), (1.0, 1.0, 0.07))
        vor = g.n("ShaderNodeTexVoronoi", Scale=sc, Randomness=1.0)
        vor.feature = "DISTANCE_TO_EDGE"
        g.set(vor.inputs["Vector"], v)
        line = g.remap(vor.outputs["Distance"], 0.0, 0.035, 1.0, 0.0)
        mask = g.remap(g.noise(g.rot(vec, rot), 9.0, 2.0), 0.5, 0.62)
        s = g.math("MULTIPLY", line, mask)
        tot = s if tot is None else g.math("MAXIMUM", tot, s)
    return tot


def _steel_fn(g, m):
    tc = g.n("ShaderNodeTexCoord")
    vec = tc.outputs["Object"]
    big = g.noise(vec, 2.5, 5.0, 0.55)
    mid = g.noise(vec, 11.0, 4.0, 0.6)
    fine = g.noise(vec, 60.0, 3.0, 0.6)
    scr = _scratches(g, vec)
    grime = _ao_grime(g, 0.015, 0.55, 0.95)
    col = g.mix(g.remap(big, 0.3, 0.7), (0.47, 0.465, 0.455, 1), (0.59, 0.595, 0.60, 1))
    col = g.mix(g.math("MULTIPLY", g.remap(mid, 0.55, 0.75), 0.35), col, (0.46, 0.43, 0.40, 1))
    col = g.mix(g.math("MULTIPLY", scr, 0.5), col, (0.66, 0.665, 0.67, 1))
    col = g.mix(g.math("MULTIPLY", grime, 0.85), col, (0.07, 0.06, 0.05, 1))
    rough = g.math("ADD", 0.17, g.math("MULTIPLY", g.remap(mid, 0.3, 0.7), 0.13))
    rough = g.math("ADD", rough, g.math("MULTIPLY", g.remap(fine, 0.4, 0.6), 0.05))
    rough = g.math("ADD", rough, g.math("MULTIPLY", scr, 0.12))
    rough = g.math("ADD", rough, g.math("MULTIPLY", grime, 0.45), clamp=True)
    metal = g.math("SUBTRACT", 1.0, g.math("MULTIPLY", grime, 0.55))
    ham = g.n("ShaderNodeTexVoronoi", Scale=70.0)
    ham.feature = "SMOOTH_F1"
    g.set(ham.inputs["Vector"], vec)
    nrm = g.bump(ham.outputs["Distance"], 0.09, 0.002)
    nrm = g.bump(g.noise(vec, 900.0, 2.0), 0.04, 0.0003, nrm)
    nrm = g.bump(g.math("MULTIPLY", scr, -1.0), 0.12, 0.0003, nrm)
    p = g.n("ShaderNodeBsdfPrincipled")
    g.set(p.inputs["Base Color"], col)
    g.set(p.inputs["Metallic"], metal)
    g.set(p.inputs["Roughness"], rough)
    g.set(p.inputs["Normal"], nrm)
    g.out(p.outputs[0])


def _brass_fn(g, m):
    tc = g.n("ShaderNodeTexCoord")
    vec = tc.outputs["Object"]
    big = g.noise(vec, 9.0, 4.0, 0.6)
    fine = g.noise(vec, 120.0, 3.0, 0.6)
    grime = _ao_grime(g, 0.01, 0.5, 0.95)
    col = g.mix(g.remap(big, 0.35, 0.7), (0.56, 0.38, 0.17, 1), (0.80, 0.58, 0.29, 1))
    col = g.mix(g.math("MULTIPLY", grime, 0.9), col, (0.10, 0.075, 0.035, 1))
    rough = g.math("ADD", 0.28, g.math("MULTIPLY", g.remap(big, 0.3, 0.7), 0.14))
    rough = g.math("ADD", rough, g.math("MULTIPLY", grime, 0.4), clamp=True)
    p = g.n("ShaderNodeBsdfPrincipled", Metallic=1.0)
    g.set(p.inputs["Base Color"], col)
    g.set(p.inputs["Roughness"], rough)
    g.set(p.inputs["Normal"], g.bump(fine, 0.12, 0.0005))
    g.out(p.outputs[0])


def _leather_fn(g, m):
    tc = g.n("ShaderNodeTexCoord")
    vec = tc.outputs["Object"]
    big = g.noise(vec, 14.0, 4.0, 0.6)
    scuff = g.noise(vec, 40.0, 5.0, 0.65)
    col = g.mix(g.remap(big, 0.3, 0.7), (0.040, 0.025, 0.016, 1), (0.090, 0.056, 0.034, 1))
    col = g.mix(g.math("MULTIPLY", g.remap(scuff, 0.58, 0.72), 0.6), col, (0.11, 0.075, 0.05, 1))
    rough = g.math("ADD", 0.5, g.math("MULTIPLY", g.remap(scuff, 0.3, 0.7), 0.2))
    grain = g.n("ShaderNodeTexVoronoi", Scale=1100.0)
    g.set(grain.inputs["Vector"], vec)
    nrm = g.bump(grain.outputs["Distance"], 0.18, 0.0004)
    nrm = g.bump(g.noise(vec, 70.0, 3.0, 0.5), 0.25, 0.001, nrm)
    p = g.n("ShaderNodeBsdfPrincipled")
    g.set(p.inputs["Base Color"], col)
    g.set(p.inputs["Roughness"], rough)
    p.inputs["Coat Weight"].default_value = 0.12
    p.inputs["Coat Roughness"].default_value = 0.35
    g.set(p.inputs["Normal"], nrm)
    g.out(p.outputs[0])


def _wool_fn(g, m, base=(0.20, 0.022, 0.028), dark=(0.12, 0.014, 0.018)):
    tc = g.n("ShaderNodeTexCoord")
    vec = tc.outputs["Object"]
    big = g.noise(vec, 6.0, 5.0, 0.6)
    col = g.mix(g.remap(big, 0.3, 0.7), dark + (1,), base + (1,))
    w1 = g.n("ShaderNodeTexWave", Scale=700.0, Distortion=1.5)
    w1.bands_direction = "X"
    g.set(w1.inputs["Vector"], vec)
    w2 = g.n("ShaderNodeTexWave", Scale=700.0, Distortion=1.5)
    w2.bands_direction = "Z"
    g.set(w2.inputs["Vector"], vec)
    weave = g.math("MULTIPLY", w1.outputs["Fac"], w2.outputs["Fac"])
    nrm = g.bump(weave, 0.2, 0.0005)
    nrm = g.bump(g.noise(vec, 400.0, 4.0, 0.7), 0.25, 0.0005, nrm)
    p = g.n("ShaderNodeBsdfPrincipled", Roughness=0.92)
    g.set(p.inputs["Base Color"], col)
    p.inputs["Sheen Weight"].default_value = 0.9
    p.inputs["Sheen Roughness"].default_value = 0.4
    p.inputs["Sheen Tint"].default_value = (1.0, 0.55, 0.55, 1)
    p.inputs["Specular IOR Level"].default_value = 0.25
    g.set(p.inputs["Normal"], nrm)
    g.out(p.outputs[0])


def _gold_fn(g, m):
    tc = g.n("ShaderNodeTexCoord")
    vec = tc.outputs["Object"]
    big = g.noise(vec, 25.0, 4.0, 0.6)
    col = g.mix(g.remap(big, 0.3, 0.7), (0.36, 0.25, 0.09, 1), (0.66, 0.47, 0.19, 1))
    w = g.n("ShaderNodeTexWave", Scale=450.0, Distortion=0.5)
    w.bands_direction = "DIAGONAL"
    g.set(w.inputs["Vector"], vec)
    p = g.n("ShaderNodeBsdfPrincipled", Metallic=0.85)
    g.set(p.inputs["Base Color"], col)
    g.set(p.inputs["Roughness"], g.math("ADD", 0.38, g.math("MULTIPLY", big, 0.15)))
    g.set(p.inputs["Normal"], g.bump(w.outputs["Fac"], 0.45, 0.0006))
    g.out(p.outputs[0])


def _dark_fn(g, m):
    tc = g.n("ShaderNodeTexCoord")
    vec = tc.outputs["Object"]
    p = g.n("ShaderNodeBsdfPrincipled", Roughness=0.95)
    p.inputs["Base Color"].default_value = (0.016, 0.014, 0.013, 1)
    p.inputs["Sheen Weight"].default_value = 0.3
    g.set(p.inputs["Normal"], g.bump(g.noise(vec, 300.0, 3.0), 0.2, 0.0005))
    g.out(p.outputs[0])


def _plume_fn(g, m):
    _wool_fn(g, m, base=(0.34, 0.025, 0.03), dark=(0.22, 0.015, 0.02))


def _materials(bpy):
    return {
        "steel": _new_mat(bpy, "armor_steel", _steel_fn),
        "brass": _new_mat(bpy, "armor_brass", _brass_fn),
        "leather": _new_mat(bpy, "armor_leather", _leather_fn),
        "wool": _new_mat(bpy, "armor_crimson_wool", _wool_fn),
        "gold": _new_mat(bpy, "armor_gold_trim", _gold_fn),
        "dark": _new_mat(bpy, "armor_dark_cloth", _dark_fn),
        "plume": _new_mat(bpy, "armor_plume", _plume_fn),
    }


# ----------------------------------------------------------------------------
# gauntlet (built as a right hand, thumb toward -X; mirrored for the left)
# ----------------------------------------------------------------------------

def _hW(a):
    return 0.031 + 0.015 * _ss(-0.005, 0.065, a)


def _hHt(a):
    return 0.021 - 0.004 * _ss(0.0, 0.08, a)


def _hHb(a):
    return 0.020 - 0.004 * _ss(0.0, 0.08, a)


def _hand_pt(a, th, off=0.0, pe=0.8):
    """Point on the hand cross-section; th=0 top (+Y), +th toward +X."""
    s, c = math.sin(th), math.cos(th)
    H = _hHt(a) if c >= 0 else _hHb(a)
    x = (_hW(a) + off) * _spow(s, pe)
    y = (H + off) * _spow(c, pe)
    return Vector((x, y, -a))


def _hand_out(p):
    return Vector((p.x, p.y, 0.0))


# finger table: knuckle x, knuckle a, y, radius, lengths, yaw(deg), curls(deg)
_FINGERS = [
    (-0.0320, 0.090, 0.002, 0.0098, (0.046, 0.028, 0.024), 4.0, (12.0, 20.0, 15.0)),
    (-0.0105, 0.094, 0.003, 0.0102, (0.050, 0.032, 0.025), 1.0, (14.0, 22.0, 16.0)),
    (0.0115, 0.091, 0.002, 0.0098, (0.047, 0.030, 0.024), -2.0, (17.0, 25.0, 18.0)),
    (0.0315, 0.082, 0.000, 0.0086, (0.037, 0.023, 0.021), -6.0, (21.0, 28.0, 20.0)),
]


def _chain(P0, M0, lengths, curls):
    pts = [P0.copy()]
    Ms = []
    M = M0.copy()
    for L, c in zip(lengths, curls):
        M = M @ Matrix.Rotation(-math.radians(c), 3, "X")
        Ms.append(M.copy())
        pts.append(pts[-1] + M @ Vector((0, 0, -L)))
    return pts, Ms


def _lame(mb, P, M, a0, a1, rx, ry, th_max, nu=14, nv=6, cusp=0.0, tip=None,
          ridge=0.0010, th_min=None, flare=0.0):
    th_min = -th_max if th_min is None else th_min
    rows = []
    for i in range(nv + 1):
        v = i / nv
        row = []
        for j in range(nu + 1):
            th = th_min + (th_max - th_min) * j / nu
            w = math.cos(th / max(abs(th_min), th_max) * math.pi / 2)
            a = a0 + (a1 + cusp * w * w - a0) * v
            s = 1.0 + flare * v ** 2.5
            if tip is not None:
                a_s, rho = tip
                if a > a_s:
                    s = math.sqrt(max(0.06, 1 - ((a - a_s) / rho) ** 2))
            ra = ridge * math.exp(-(th / 0.35) ** 2)
            row.append(P + M @ Vector(((rx + ra) * s * math.sin(th),
                                       (ry + ra) * s * math.cos(th), -a)))
        rows.append(row)
    mb.grid(rows, out=lambda c, P=P, M=M: c - (P + M @ Vector((0, 0, -0.5 * (a0 + a1)))) )


def _finger(mbs, P0, M0, lengths, curls, r, n_steel_rivet=True, thumb=False):
    lames, leather, rivets = mbs["lames"], mbs["leather"], mbs["srivet"]
    pts, Ms = _chain(P0, M0, lengths, curls)
    fwd0 = M0 @ Vector((0, 0, -1))
    back = 0.026 if thumb else 0.018
    tipdir = Ms[-1] @ Vector((0, 0, -1))
    Q = [P0 - fwd0 * back] + pts[:-1] + [pts[-1] - tipdir * r * 0.95]
    spine = _smooth_path(Q, cut=0.007, step=0.0025)
    njoint = len(lengths)
    jl = []  # arc positions of joints for bulges
    acc = 0.0
    for i in range(len(Q) - 1):
        acc += (Q[i + 1] - Q[i]).length
        jl.append(acc)
    tot = acc

    def rf(t, th, r=r):
        rr = r * (1.0 - 0.16 * t)
        c = math.cos(th)
        for k in range(1, njoint):
            d = (t * tot - jl[k]) / 0.005
            e = math.exp(-d * d)
            rr += 0.0007 * e * max(0.0, c) - 0.0009 * e * max(0.0, -c)
        return rr * 1.06, rr * 0.93

    _tube(leather, spine, rf, up0=M0 @ Vector((0, 1, 0)), nr=16, cap_end=True)
    # steel lames, shingled toward the tip
    nl = len(lengths)
    for k in range(nl):
        L = lengths[k]
        rk = r * (1.0 - 0.16 * (k / nl))
        lay = (nl - 1 - k) * 0.0012
        rx = rk * 1.06 + 0.0022 + lay
        ry = rk * 0.93 + 0.0022 + lay
        if thumb and k == 0:
            _lame(lames, pts[0], Ms[0], -0.012, L + 0.003, rx * 1.30, ry * 1.18, 1.55,
                  nu=18, nv=8, cusp=0.005, flare=0.08, ridge=0.0016)
            continue
        if k == nl - 1:
            rho = rk * 1.45
            _lame(lames, pts[k], Ms[k], -0.003, L - rk + rho * 0.985, rx, ry, 1.85,
                  nu=16, nv=10, tip=(L - rk, rho), ridge=0.0012)
        else:
            _lame(lames, pts[k], Ms[k], -0.003 if k else -0.010, L + 0.0015, rx, ry, 1.80,
                  nu=16, nv=6, cusp=0.0042, flare=0.13, ridge=0.0012)
        if n_steel_rivet:
            for sgn in (-1, 1):
                th = sgn * 1.55
                pl = Vector((rx * math.sin(th), ry * math.cos(th), -0.0045))
                _rivet(rivets, pts[k] + Ms[k] @ pl,
                       Ms[k] @ Vector((math.sin(th), math.cos(th), 0)), r=0.0011, h=0.0007, seg=8)
    return pts, Ms


def _build_hand(bpy, hand, parent, prefix, vamb_len=0.34):
    """Build one gauntlet + vambrace, parented to `parent` (wrist frame)."""
    _init()
    M = _materials(bpy)
    mir = 1.0 if hand > 0 else -1.0
    mbs = {k: _MB(mir) for k in ("plates", "lames", "srivet", "brass", "leather",
                                 "strap", "cloth")}
    plates, lames, srivet, brass = mbs["plates"], mbs["lames"], mbs["srivet"], mbs["brass"]
    leather, strap, cloth = mbs["leather"], mbs["strap"], mbs["cloth"]

    # --- leather hand body ------------------------------------------------
    rows = []
    nu = 28
    a_list = [-0.035 + i * 0.0062 for i in range(21)]   # to ~0.089
    a_list = [a for a in a_list if a < 0.088] + [0.088]
    for a in a_list:
        row = []
        for j in range(nu):
            th = 2 * math.pi * j / nu - math.pi
            p = _hand_pt(a, th, -0.001, pe=0.85)
            s, c = math.sin(th), math.cos(th)
            # thenar bulge (palm, thumb side)
            if c < 0 and s < 0:
                b = math.exp(-((a - 0.03) / 0.03) ** 2) * (-s) * (-c)
                p.y -= 0.005 * b
                p.x -= 0.003 * b
            row.append(p)
        rows.append(row)
    for k in (1, 2, 3):
        ang = k / 4 * math.pi / 2
        a = 0.088 + 0.016 * math.sin(ang)
        rows.append([Vector((p.x * math.cos(ang), p.y * math.cos(ang), -a)) for p in rows[len(a_list) - 1]])
    b, nu_, nv_, fl = leather.grid(rows, closed_u=True, out=_hand_out)
    leather.fan(Vector((0, 0, -0.105)), b + (nv_ - 1) * nu_, nu_, fl)

    # --- fingers ----------------------------------------------------------
    for (fx, fa, fy, fr, lens, yaw, curls) in _FINGERS:
        P0 = Vector((fx, fy, -fa))
        M0 = Matrix.Rotation(math.radians(yaw), 3, "Y")
        _finger(mbs, P0, M0, lens, curls, fr)

    # --- thumb --------------------------------------------------------------
    d = Vector((-0.46, -0.30, -0.83)).normalized()
    up = Vector((-0.70, 0.70, -0.10))
    up = (up - d * up.dot(d)).normalized()
    zl = -d
    xl = up.cross(zl)
    Mt = Matrix((xl, up, zl)).transposed()
    _finger(mbs, Vector((-0.019, -0.011, -0.014)), Mt, (0.046, 0.033, 0.028),
            (0.0, 14.0, 20.0), 0.0112, thumb=True)

    # --- metacarpal lames + knuckle plate -----------------------------------
    spans = [(0.000, 0.031), (0.024, 0.049), (0.042, 0.067), (0.060, 0.085)]
    for i, (a0, a1) in enumerate(spans):
        off = 0.0035 + (4 - i) * 0.0011
        thl = -1.62 + 0.10 * i
        thr = 1.75
        rows = []
        nvv, nuu = 6, 30
        for vi in range(nvv + 1):
            v = vi / nvv
            row = []
            for j in range(nuu + 1):
                th = thl + (thr - thl) * j / nuu
                a = a0 + (a1 + 0.0035 * math.cos(th * 0.8) - a0) * v
                ridge = 0.0012 * math.exp(-(th / 0.22) ** 2)
                row.append(_hand_pt(a, th, off + ridge))
            rows.append(row)
        plates.grid(rows, out=_hand_out)
        for th in (thl + 0.25, thr - 0.3):
            am = 0.5 * (a0 + a1) + 0.002
            p = _hand_pt(am, th, off)
            _rivet(srivet, p, _hand_out(p), r=0.0015, h=0.0009)
    # knuckle plate with embossed knuckles
    off = 0.0035 + 0.0011
    rows = []
    for vi in range(11):
        v = vi / 10
        row = []
        for j in range(41):
            th = -1.45 + 3.15 * j / 40
            a = 0.078 + (0.104 + 0.003 * math.cos(th) - 0.078) * v
            p0 = _hand_pt(a, th, off)
            bump = 0.0
            for (fx, fa, fy, fr, lens, yaw, curls) in _FINGERS:
                bump += math.exp(-((p0.x - fx) / 0.0075) ** 2 - ((a - fa) / 0.0085) ** 2)
            row.append(_hand_pt(a, th, off + 0.0058 * min(bump, 1.2)))
        rows.append(row)
    plates.grid(rows, out=_hand_out)
    for th in (-1.2, 1.4):
        p = _hand_pt(0.088, th, off)
        _rivet(srivet, p, _hand_out(p), r=0.0016, h=0.001)

    # --- flared bell cuff ---------------------------------------------------
    def cuff_pt(t, th, extra=0.0):
        tp = t ** 2.2
        Wc = 0.0375 + 0.004 * t + 0.024 * tp + extra
        Hc = 0.0262 + 0.004 * t + 0.023 * tp + extra
        wu = max(0.0, math.cos(th))
        a_end = -0.074 - 0.022 * wu ** 4
        a = 0.010 + (a_end - 0.010) * t
        fl = 0.0034 * _ss(0.1, 0.9, t) * wu ** 0.6 * math.cos(8 * th)
        s, c = math.sin(th), math.cos(th)
        return Vector(((Wc + fl) * _spow(s, 0.9), 0.0012 * t + (Hc + fl) * _spow(c, 0.9), -a))

    ncu = 64
    rows = [[cuff_pt(i / 14, 2 * math.pi * j / ncu) for j in range(ncu)] for i in range(15)]
    plates.grid(rows, closed_u=True, out=_hand_out)
    # rolled brass trim on the rim
    rim = [cuff_pt(1.0, 2 * math.pi * j / ncu, -0.0006) for j in range(ncu)]
    ups = [_hand_out(p).normalized() for p in rim]
    _tube(brass, rim, lambda t, th: (0.0027, 0.0027), ups=ups, nr=10, closed=True)
    # inner brass band line + rivets
    for j in range(12):
        th = 2 * math.pi * (j + 0.5) / 12
        p = cuff_pt(0.80, th, 0.0003)
        _rivet(brass, p, _hand_out(p), r=0.0021, h=0.0013, seg=12)
    for th in (-0.7, 0.0, 0.7):
        p = _hand_pt(0.006, th, 0.0035 + 4 * 0.0011)
        _rivet(srivet, p, _hand_out(p), r=0.0017, h=0.001)

    # --- vambrace ------------------------------------------------------------
    def vamb_pt(ap, th, extra=0.0):     # ap = distance toward the elbow
        Wv = 0.033 + 0.050 * ap + extra
        Hv = 0.0238 + 0.050 * ap + extra
        ridge = 0.0026 * math.exp(-(th / 0.16) ** 2) * _ss(0.0, 0.03, ap)
        s, c = math.sin(th), math.cos(th)
        return Vector(((Wv + ridge) * _spow(s, 0.92), 0.002 + (Hv + ridge) * _spow(c, 0.92), ap))

    nva = max(8, int(vamb_len / 0.012))
    rows = [[vamb_pt(-0.004 + (vamb_len + 0.004) * i / nva, 2 * math.pi * j / 48)
             for j in range(48)] for i in range(nva + 1)]
    plates.grid(rows, closed_u=True, out=lambda p: Vector((p.x, p.y - 0.002, 0)))
    rim = [vamb_pt(vamb_len - 0.001, 2 * math.pi * j / 48, -0.0007) for j in range(48)]
    ups = [Vector((p.x, p.y - 0.002, 0)).normalized() for p in rim]
    _tube(srivet, rim, lambda t, th: (0.0028, 0.0028), ups=ups,
          nr=10, closed=True)
    # hinge rivets on the outer side
    sa = 0.135 if vamb_len > 0.3 else 0.105
    for k in range(5):
        ap = 0.10 + (vamb_len - 0.13) * k / 4
        if abs(ap - sa) < 0.025:
            continue
        p = vamb_pt(ap, 1.62)
        _rivet(srivet, p, Vector((p.x, p.y - 0.002, 0)), r=0.0018, h=0.0011)
    # arming sleeve inside
    sl = [Vector((0, 0.002, -0.01 + (vamb_len + 0.015) * i / 12)) for i in range(13)]
    _tube(cloth, sl, lambda t, th: (0.029 + 0.05 * t * (vamb_len + 0.015) - 0.001,
                                    0.020 + 0.05 * t * (vamb_len + 0.015) - 0.001),
          up0=Vector((0, 1, 0)), nr=20, cap_end=True)

    # --- strap and buckle ----------------------------------------------------
    sw = 0.012
    rows = [[vamb_pt(sa - sw + 2 * sw * i / 3, 2 * math.pi * j / 48, 0.0007)
             for j in range(48)] for i in range(4)]
    strap.grid(rows, closed_u=True, out=lambda p: Vector((p.x, p.y - 0.002, 0)))
    thb = 0.75                                     # buckle position (top-outer)
    pc = vamb_pt(sa, thb, 0.0028)
    nrm = Vector((pc.x, pc.y - 0.002, 0)).normalized()
    tang = (vamb_pt(sa, thb + 0.01) - vamb_pt(sa, thb - 0.01)).normalized()
    ax = Vector((0, 0, 1))
    pts = []
    for j in range(32):
        be = 2 * math.pi * j / 32
        u = _spow(math.cos(be), 0.35) * 0.0105
        v = _spow(math.sin(be), 0.35) * 0.0145
        curve = -(u * u) / (2 * 0.045)
        pts.append(pc + tang * u + ax * v + nrm * (curve + 0.0012))
    _tube(brass, pts, lambda t, th: (0.0016, 0.0016), ups=[nrm] * 32, nr=8, closed=True)
    # buckle prong
    pr = [pc - tang * 0.0105 + nrm * 0.0013 + tang * (0.0215 * i / 6) + nrm * (0.0006 * math.sin(math.pi * i / 6)) for i in range(7)]
    _tube(brass, pr, lambda t, th: (0.0009, 0.0009), up0=nrm, nr=6, cap_end=True, cap_start=True)
    # strap tail running on top of the strap past the buckle
    rows = []
    for i in range(9):
        th = thb + 0.10 + 0.95 * i / 8
        tl = 1.0 if i < 7 else (0.75 if i == 7 else 0.35)
        rows.append([vamb_pt(sa + (k / 4 - 0.5) * 2 * sw * 0.92 * tl, th, 0.0028) for k in range(5)])
    strap.grid(rows, out=lambda p: Vector((p.x, p.y - 0.002, 0)))
    # keeper loop near buckle
    rows = [[vamb_pt(sa + (k / 4 - 0.5) * 2 * sw * 1.05, thb + 0.32 + 0.05 * i, 0.0049)
             for k in range(5)] for i in range(3)]
    strap.grid(rows, out=lambda p: Vector((p.x, p.y - 0.002, 0)))

    # --- objects -------------------------------------------------------------
    objs = []
    objs.append(plates.build(bpy, prefix + "_plates", [M["steel"]], parent, solid=0.0014, bevel=0.00045))
    objs.append(lames.build(bpy, prefix + "_lames", [M["steel"]], parent, solid=0.0011, bevel=0.0004))
    objs.append(srivet.build(bpy, prefix + "_rivets", [M["steel"]], parent))
    objs.append(brass.build(bpy, prefix + "_brass", [M["brass"]], parent))
    objs.append(leather.build(bpy, prefix + "_glove", [M["leather"]], parent))
    objs.append(strap.build(bpy, prefix + "_strap", [M["leather"]], parent, solid=0.0022,
                            solid_off=1.0, bevel=0.0006))
    objs.append(cloth.build(bpy, prefix + "_sleeve", [M["dark"]], parent))
    return [o for o in objs if o is not None]


def make_gauntlets(bpy):
    """Two first-person gauntlets. Returns {-1: left_pivot, 1: right_pivot}."""
    _init()
    out = {}
    for hand, nm in ((-1, "L"), (1, "R")):
        piv = _empty(bpy, "gauntlet_pivot_" + nm, size=0.05)
        _build_hand(bpy, hand, piv, "gauntlet_" + nm, vamb_len=0.34)
        out[hand] = piv
    return out


# ----------------------------------------------------------------------------
# knight
# ----------------------------------------------------------------------------

# torso profile: z, half-width X, front depth Yf, back depth Yb
_TORSO = [
    (0.990, 0.139, 0.114, 0.104),
    (1.080, 0.140, 0.118, 0.104),
    (1.200, 0.152, 0.132, 0.108),
    (1.300, 0.163, 0.142, 0.114),
    (1.390, 0.168, 0.140, 0.118),
    (1.450, 0.164, 0.126, 0.116),
    (1.500, 0.142, 0.106, 0.104),
    (1.530, 0.105, 0.086, 0.086),
    (1.550, 0.078, 0.072, 0.072),
]
_TORSO_Z = None


def _torso_u(z):
    global _TORSO_Z
    if _TORSO_Z is None:
        _TORSO_Z = [(_cr(_TORSO, u * (len(_TORSO) - 1) / 400.0)[0], u * (len(_TORSO) - 1) / 400.0)
                    for u in range(401)]
    for (z0, u0), (z1, u1) in zip(_TORSO_Z, _TORSO_Z[1:]):
        if z0 <= z <= z1:
            return u0 + (u1 - u0) * (z - z0) / max(1e-9, z1 - z0)
    return 0.0 if z < _TORSO_Z[0][0] else _TORSO_Z[-1][1]


def _torso_pt(z, phi, off=0.0, ridge=1.0, pe=0.82):
    """phi = 0 at the front (-Y), positive toward +X (knight's left)."""
    _, X, Yf, Yb = _cr(_TORSO, _torso_u(z))
    s, c = math.sin(phi), math.cos(phi)
    Y = Yf if c >= 0 else Yb
    x = (X + off) * _spow(s, pe)
    y = -(Y + off) * _spow(c, pe)
    if c > 0 and ridge:
        w = _ss(0.99, 1.08, z) * (1 - _ss(1.40, 1.50, z))
        y -= ridge * 0.009 * w * math.exp(-abs(x) / 0.02) * c
    return Vector((x, y, z))


def _radial_out(p):
    return Vector((p.x, p.y, 0.0))


def _hoop(mb, z0, z1, X0, Y0f, Y0b, X1, Y1f, Y1b, phi0=-math.pi, phi1=math.pi, closed=True,
          n=48, nv=4, cx=0.0, cy=0.0, ridge=0.0, zfun=None, pe=0.85):
    rows = []
    for i in range(nv + 1):
        v = i / nv
        row = []
        cnt = n if closed else n + 1
        for j in range(cnt):
            phi = phi0 + (phi1 - phi0) * j / n
            s, c = math.sin(phi), math.cos(phi)
            X = X0 + (X1 - X0) * v
            Y = (Y0f + (Y1f - Y0f) * v) if c >= 0 else (Y0b + (Y1b - Y0b) * v)
            rr = ridge * math.exp(-(phi / 0.18) ** 2)
            z = z0 + (z1 - z0) * v
            if zfun:
                z += zfun(phi, v)
            row.append(Vector((cx + (X + rr) * _spow(s, pe), cy - (Y + rr) * _spow(c, pe), z)))
        rows.append(row)
    mb.grid(rows, closed_u=closed, out=lambda p: Vector((p.x - cx, p.y - cy, 0)))


def _cap(mb, C, axis, R, th_max, nu=24, nv=8, sx=1.0, sy=1.0, bumpf=None):
    """Spherical cap around `axis` with polar angle up to th_max."""
    axis = axis.normalized()
    t1, t2 = _basis(axis)
    rows = []
    for i in range(1, nv + 1):
        th = th_max * i / nv
        row = []
        for j in range(nu):
            be = 2 * math.pi * j / nu
            r = R + (bumpf(th, be) if bumpf else 0.0)
            row.append(C + axis * (r * math.cos(th))
                       + t1 * (r * math.sin(th) * math.cos(be) * sx)
                       + t2 * (r * math.sin(th) * math.sin(be) * sy))
        rows.append(row)
    b, nu_, nv_, fl = mb.grid(rows, closed_u=True, out=lambda p: p - C)
    r0 = R + (bumpf(0.0, 0.0) if bumpf else 0.0)
    mb.fan(C + axis * r0, b, nu_, not fl)


def _shell_disc(mb, C, n, ru, rv, cup=0.008, flutes=0, nu=32, nv=6, pe=0.9):
    """Slightly cupped superelliptic disc (wing plates)."""
    n = n.normalized()
    t1, t2 = _basis(n)
    rows = []
    for i in range(1, nv + 1):
        rr = i / nv
        row = []
        for j in range(nu):
            be = 2 * math.pi * j / nu
            h = cup * (1 - rr * rr)
            if flutes:
                h += 0.0018 * rr * math.cos(flutes * be)
            row.append(C + n * h + t1 * (ru * rr * _spow(math.cos(be), pe))
                       + t2 * (rv * rr * _spow(math.sin(be), pe)))
        rows.append(row)
    b, nu_, nv_, fl = mb.grid(rows, closed_u=True, out=lambda p: n)
    mb.fan(C + n * cup, b, nu_, not fl)


def _sword(mbs, A, d):
    """Sheathed sword: scabbard mouth at A, scabbard along d (down)."""
    steel, leather, brass, srivet = mbs["steel_solid"], mbs["leather"], mbs["brass"], mbs["srivet"]
    d = d.normalized()
    side = Vector((1, 0, 0))
    up = (side - d * side.dot(d)).normalized()     # flat of the scabbard faces sideways
    L = 0.84
    pts = [A + d * (L * i / 30) for i in range(31)]
    _tube(leather, pts, lambda t, th: (0.013 * (1 - 0.45 * t), 0.030 * (1 - 0.55 * t) + 0.002),
          up0=up, nr=14, cap_end=True)
    # chape + locket
    pts = [A + d * (L - 0.10 + 0.10 * i / 8) for i in range(9)]
    _tube(brass, pts, lambda t, th: (0.0135 * (1 - 0.45 * (0.88 + 0.12 * t)) + 0.0012,
                                      (0.030 * (1 - 0.55 * (0.88 + 0.12 * t)) + 0.0032)),
          up0=up, nr=14, cap_end=True)
    pts = [A + d * (-0.004 + 0.05 * i / 4) for i in range(5)]
    _tube(brass, pts, lambda t, th: (0.0145, 0.0325), up0=up, nr=14)
    # hilt: cross, grip, pommel
    G = A - d * 0.012
    cr = [G + up * (-0.105 + 0.21 * i / 20) - d * (0.012 * ((i - 10) / 10) ** 2) for i in range(21)]
    _tube(steel, cr, lambda t, th: (0.0055 + 0.002 * (2 * t - 1) ** 4, 0.0075 + 0.003 * (2 * t - 1) ** 4),
          up0=d, nr=10, cap_end=True, cap_start=True)
    gp = [G - d * (0.006 + 0.15 * i / 12) for i in range(13)]
    _tube(leather, gp, lambda t, th: (0.0135 - 0.002 * math.sin(math.pi * t),
                                       0.0150 - 0.002 * math.sin(math.pi * t)), up0=up, nr=12)
    Pm = G - d * 0.18
    _tube(steel, [Pm + d * 0.014 - d * (0.028 * i / 6) for i in range(7)],
          lambda t, th: (0.010 + 0.006 * math.sin(math.pi * t), 0.024 + 0.008 * math.sin(math.pi * t)),
          up0=up, nr=18, cap_end=True, cap_start=True)
    _rivet(srivet, Pm + side * 0.016, side, r=0.0045, h=0.003, seg=12)
    _rivet(srivet, Pm - side * 0.016, -side, r=0.0045, h=0.003, seg=12)


def _arm(bpy, M, side, piv, prefix):
    """Arm geometry in shoulder-pivot space (hangs along -Z)."""
    mb = _MB(side)
    sriv = _MB(side)
    cloth = _MB(side)
    # concentric spherical spaulder lames (rotate inside the fixed shoulder dome)
    for (R, a0, a1, b0, b1) in ((0.110, 58, 101, -120, 120), (0.104, 40, 62, -114, 114), (0.098, 26, 44, -110, 110)):
        rows = []
        for i in range(7):
            al = math.radians(a0 + (a1 - a0) * i / 6)
            row = []
            for j in range(31):
                be = math.radians(b0 + (b1 - b0) * j / 30)
                row.append(Vector((R * math.sin(al) * math.cos(be), R * math.sin(al) * math.sin(be),
                                   -R * math.cos(al))))
            rows.append(row)
        mb.grid(rows, out=lambda p: p)
        for be in (-80, 0, 80):
            al = math.radians(0.5 * (a0 + a1))
            b_ = math.radians(be)
            nrm = Vector((math.sin(al) * math.cos(b_), math.sin(al) * math.sin(b_), -math.cos(al)))
            _rivet(sriv, nrm * R, nrm, r=0.0026, h=0.0016, seg=10)
    # upper cannon
    _hoop(mb, -0.052, -0.272, 0.053, 0.050, 0.050, 0.046, 0.044, 0.045, n=40, nv=10)
    # couter
    E = Vector((0, 0.004, -0.300))
    _cap(mb, E, Vector((0, 1, 0)), 0.050, math.radians(78), nu=28, nv=9,
         bumpf=lambda th, be: 0.006 * math.exp(-(th / 0.35) ** 2))
    _shell_disc(mb, E + Vector((0.049, 0.010, 0.0)), Vector((1, 0.25, 0)), 0.050, 0.058,
                cup=0.010, flutes=9)
    _rivet(sriv, E + Vector((0.058, 0.0115, 0)), Vector((1, 0.25, 0)), r=0.004, h=0.0025, seg=12)
    _hoop(mb, -0.246, -0.282, 0.050, 0.047, 0.051, 0.052, 0.049, 0.054, phi0=math.pi - 2.2, phi1=math.pi + 2.2,
          closed=False, n=30, nv=3, cy=0.0)
    _hoop(mb, -0.318, -0.350, 0.051, 0.048, 0.053, 0.049, 0.046, 0.050, phi0=math.pi - 2.2, phi1=math.pi + 2.2,
          closed=False, n=30, nv=3)
    # dark arming sleeve + shoulder ball
    _tube(cloth, [Vector((0, 0, -0.02 - 0.29 * i / 10)) for i in range(11)],
          lambda t, th: (0.044 - 0.010 * t, 0.042 - 0.010 * t), up0=Vector((0, 1, 0)), nr=16, cap_end=True)
    _sphere(cloth, Vector((0, 0, -0.02)), 0.082, 0.082, 0.082)
    mb.build(bpy, prefix + "_plates", [M["steel"]], piv, solid=0.0018, bevel=0.0006)
    sriv.build(bpy, prefix + "_rivets", [M["steel"]], piv)
    cloth.build(bpy, prefix + "_sleeve", [M["dark"]], piv)
    # gauntlet + vambrace at the wrist
    wrist = _empty(bpy, prefix + "_wrist", piv, (0, 0, -0.565), size=0.03)
    wrist.rotation_euler = (0, 0, math.radians(-side * 50))
    _build_hand(bpy, -side, wrist, prefix + "_gauntlet", vamb_len=0.255)


def make_knight(bpy, name="knight"):
    """Standing ~1.9 m knight. Returns (root, {-1: right_pivot, 1: left_pivot})."""
    _init()
    M = _materials(bpy)
    root = _empty(bpy, name, size=0.3)
    steel = _MB()          # plate shells (solidify)
    steel_solid = _MB()    # closed steel solids (no solidify)
    srivet = _MB()
    brass = _MB()
    leather = _MB()
    belt = _MB()
    cloth = _MB()          # tabard (solidify)
    gold = _MB()
    dark = _MB()
    helm = _MB()
    plume = _MB()
    mbs = {"steel_solid": steel_solid, "leather": leather, "brass": brass, "srivet": srivet}

    # ---------------- torso ------------------------------------------------
    def torso_rows(z0, z1, phi0, phi1, off, n, nv, ridge=1.0, ztop=None):
        rows = []
        for i in range(nv + 1):
            v = i / nv
            row = []
            for j in range(n + 1):
                phi = phi0 + (phi1 - phi0) * j / n
                zt = ztop(phi) if ztop else z1
                row.append(_torso_pt(z0 + (zt - z0) * v, phi, off, ridge))
            rows.append(row)
        return rows

    steel.grid(torso_rows(0.99, 1.552, -1.98, 1.98, 0.0, 60, 26), out=_radial_out)        # breast
    steel.grid(torso_rows(0.99, 1.552, 1.80, 2 * math.pi - 1.80, -0.0025, 40, 26), out=_radial_out)
    # plackart (pointed lower breast plate)
    steel.grid(torso_rows(0.985, 1.30, -1.25, 1.25, 0.0045, 40, 12,
                          ztop=lambda phi: 1.30 - 0.21 * (phi / 1.25) ** 2), out=_radial_out)
    for phi in (-1.0, -0.5, 0.5, 1.0):
        zt = 1.30 - 0.21 * (phi / 1.25) ** 2 - 0.022
        p = _torso_pt(zt, phi, 0.0045)
        _rivet(srivet, p, _radial_out(p), r=0.004, h=0.0025, seg=12)
    for phi in (-1.7, 1.7):
        for z in (1.12, 1.30):
            p = _torso_pt(z, phi, 0.0)
            _rivet(brass, p, _radial_out(p), r=0.005, h=0.003, seg=12)
    # faulds
    for k in range(3):
        zt = 1.040 - 0.052 * k
        zb = zt - 0.062
        X0 = 0.137 + 0.008 * k
        _hoop(steel, zt, zb, X0, X0 - 0.023, X0 - 0.032, X0 + 0.014, X0 - 0.009, X0 - 0.020,
              n=64, nv=4, ridge=0.004)
    # tassets (front of the thighs)
    for sx in (-1, 1):
        for k in range(2):
            zt = 0.885 - 0.072 * k
            zb = zt - 0.085
            X0 = 0.180 + 0.008 * k
            p0, p1 = (0.18, 1.30) if sx > 0 else (-1.30, -0.18)
            _hoop(steel, zt, zb, X0, X0 - 0.014, X0, X0 + 0.010, X0 - 0.004, X0 + 0.01,
                  phi0=p0, phi1=p1, closed=False, n=20, nv=5,
                  zfun=lambda phi, v, sx=sx: -0.018 * (1 - math.cos((phi - sx * 0.74) * 2.6)) * v)
            pm = 0.74 * sx
            for ph in (pm - 0.35, pm + 0.35):
                p = Vector(((X0 + 0.001) * _spow(math.sin(ph), 0.85),
                            -(X0 - 0.014 + 0.001) * _spow(math.cos(ph), 0.85), zt - 0.015))
                _rivet(brass, p, _radial_out(p), r=0.0045, h=0.0028, seg=12)
    # belt with brass plaques
    def bz(phi, v):
        return -0.022 * math.cos(phi)
    _hoop(belt, 0.918, 0.952, 0.164, 0.141, 0.132, 0.164, 0.141, 0.132, n=64, nv=2,
          zfun=lambda phi, v: bz(phi, v))
    for j in range(14):
        phi = 2 * math.pi * (j + 0.5) / 14
        if abs(math.sin(phi)) < 0.2 and math.cos(phi) > 0:
            continue
        p = Vector((0.1685 * _spow(math.sin(phi), 0.85), -(0.1455 if math.cos(phi) >= 0 else 0.1365)
                    * _spow(math.cos(phi), 0.85), 0.935 + bz(phi, 0)))
        _rivet(brass, p, _radial_out(p), r=0.008, h=0.003, seg=12)
    bc = Vector((0, -0.1465, 0.935 - 0.022))
    _tube(brass, [bc + Vector((0.016 * _spow(math.cos(2 * math.pi * j / 24), 0.4), 0,
                               0.021 * _spow(math.sin(2 * math.pi * j / 24), 0.4))) for j in range(24)],
          lambda t, th: (0.0028, 0.0028), ups=[Vector((0, -1, 0))] * 24, nr=8, closed=True)

    # ---------------- gorget ----------------------------------------------
    steel.grid(torso_rows(1.462, 1.542, -math.pi, math.pi, 0.007, 64, 6, ridge=0.0), out=_radial_out)
    for k, (z0, z1, r) in enumerate(((1.500, 1.548, 0.098), (1.538, 1.582, 0.091), (1.572, 1.612, 0.085))):
        _hoop(steel, z0, z1, r + 0.016, r + 0.012, r + 0.010, r - 0.004, r - 0.006, r - 0.008, n=48, nv=3)
    # rondels
    for sx in (-1, 1):
        C = Vector((sx * 0.190, -0.088, 1.380))
        nrm = Vector((sx * 0.40, -0.9, 0.05))
        _shell_disc(steel, C, nrm, 0.042, 0.042, cup=0.008, flutes=0, nu=36)
        _rivet(brass, C + nrm.normalized() * 0.009, nrm, r=0.007, h=0.004, seg=12)

    # ---------------- shoulder domes (torso-fixed) -------------------------
    SH = 0.235
    SZ = 1.470
    for sx in (-1, 1):
        C = Vector((sx * SH, 0.0, SZ))
        rows = []
        R = 0.116
        for i in range(13):
            th_v = math.radians(1.5 + 76.0 * i / 12)          # polar from up (scaled per azimuth)
            row = []
            for j in range(48):
                be = 2 * math.pi * j / 48                      # 0 = lateral
                lat = math.cos(be)
                lim = 78 if lat > 0 else 78 - 6 * (-lat) ** 0.7
                th = th_v * lim / 77.5
                rr = R * (1 + 0.10 * (abs(math.sin(be)) ** 2) * math.sin(th))
                ridge = 0.004 * math.exp(-(math.sin(be) * math.sin(th) / 0.08) ** 2) * math.sin(th)
                row.append(C + Vector((sx * (rr + ridge) * math.sin(th) * lat,
                                       (rr + ridge) * math.sin(th) * math.sin(be),
                                       (rr + ridge) * math.cos(th))))
            rows.append(row)
        b, nu_, nv_, fl = steel.grid(rows, closed_u=True, out=lambda p, C=C: p - C)
        steel.fan(C + Vector((0, 0, R)), b, nu_, not fl)
        for be in (-1.2, 1.2, 0.0):
            th = math.radians(55)
            p = C + Vector((sx * R * math.sin(th) * math.cos(be), R * math.sin(th) * math.sin(be) * 1.03,
                            R * math.cos(th)))
            _rivet(brass, p, p - C, r=0.0055, h=0.0032, seg=12)

    # ---------------- legs -------------------------------------------------
    for sx in (-1, 1):
        lx = sx * 0.105
        # hose / arming
        _tube(dark, [Vector((lx, 0.005, 0.06 + 0.95 * i / 12)) for i in range(13)],
              lambda t, th: (0.034 + 0.022 * t, 0.036 + 0.026 * t), up0=Vector((0, -1, 0)), nr=16)
        # cuisse
        _hoop(steel, 0.605, 0.935, 0.060, 0.066, 0.060, 0.080, 0.086, 0.078, phi0=-2.35, phi1=2.35,
              closed=False, n=40, nv=10, cx=lx, cy=0.004, ridge=0.005)
        _hoop(steel, 0.585, 0.625, 0.060, 0.064, 0.06, 0.062, 0.067, 0.06, phi0=-2.1, phi1=2.1,
              closed=False, n=30, nv=3, cx=lx, cy=0.004)
        # poleyn
        K = Vector((lx, -0.020, 0.530))
        _cap(steel, K, Vector((0, -1, 0.08)), 0.056, math.radians(70), nu=28, nv=9,
             bumpf=lambda th, be: 0.004 * math.exp(-(th / 0.3) ** 2))
        _shell_disc(steel, K + Vector((sx * 0.052, 0.012, 0.0)), Vector((sx, -0.3, 0)), 0.045, 0.056,
                    cup=0.010, flutes=10)
        _rivet(brass, K + Vector((sx * 0.062, 0.0095, 0)), Vector((sx, -0.3, 0)), r=0.0045, h=0.003, seg=12)
        _hoop(steel, 0.468, 0.500, 0.052, 0.056, 0.05, 0.054, 0.058, 0.05, phi0=-2.0, phi1=2.0,
              closed=False, n=30, nv=3, cx=lx, cy=0.002)
        # greave
        rows = []
        for i in range(17):
            z = 0.088 + (0.468 - 0.088) * i / 16
            calf = math.exp(-((z - 0.33) / 0.09) ** 2)
            W = 0.040 + 0.010 * _ss(0.12, 0.33, z) + 0.004 * calf
            Yf = 0.042 + 0.006 * _ss(0.12, 0.35, z)
            Yb = 0.040 + 0.020 * calf + 0.006 * _ss(0.12, 0.4, z)
            row = []
            for j in range(40):
                phi = 2 * math.pi * j / 40
                s, c = math.sin(phi), math.cos(phi)
                rr = 0.004 * math.exp(-(phi / 0.2) ** 2) if c > 0 else 0.0
                Y = Yf if c >= 0 else Yb
                row.append(Vector((lx + (W + rr) * _spow(s, 0.88), 0.004 - (Y + rr) * _spow(c, 0.88), z)))
            rows.append(row)
        steel.grid(rows, closed_u=True, out=lambda p, lx=lx: Vector((p.x - lx, p.y - 0.004, 0)))
        # sabaton
        fx = sx * 0.108

        def foot_hw(y):
            return 0.044 + 0.006 * _ss(0.02, -0.08, y) - 0.030 * _ss(-0.13, -0.235, y)

        def foot_h(y):
            return 0.090 - 0.045 * _ss(0.0, -0.12, y) - 0.022 * _ss(-0.14, -0.235, y)
        spans = [(0.006, -0.030), (-0.022, -0.056), (-0.048, -0.082), (-0.074, -0.108), (-0.100, -0.134)]
        for k, (y0, y1) in enumerate(spans):
            lay = (len(spans) - k) * 0.0016
            rows = []
            for i in range(5):
                y = y0 + (y1 - y0) * i / 4
                row = []
                for j in range(21):
                    th = -1.62 + 3.24 * j / 20
                    row.append(Vector((fx + (foot_hw(y) + lay) * _spow(math.sin(th), 0.85),
                                       y, 0.012 + (foot_h(y) + lay) * _spow(math.cos(th), 0.85))))
                rows.append(row)
            steel.grid(rows, out=lambda p, fx=fx: Vector((p.x - fx, 0, p.z - 0.012)))
        rows = []
        for i in range(10):
            y = -0.126 + (-0.236 + 0.126) * i / 9
            row = []
            for j in range(21):
                th = -1.62 + 3.24 * j / 20
                row.append(Vector((fx + foot_hw(y) * _spow(math.sin(th), 0.85), y,
                                   0.012 + foot_h(y) * _spow(math.cos(th), 0.85))))
            rows.append(row)
        steel.grid(rows, out=lambda p, fx=fx: Vector((p.x - fx, 0, p.z - 0.012)))
        # heel cup
        _cap(steel, Vector((fx, 0.010, 0.058)), Vector((0, 1, 0.05)), 0.050, math.radians(72),
             nu=24, nv=6, sx=0.9, sy=0.95)
        # ankle hoop
        _hoop(steel, 0.072, 0.105, 0.050, 0.050, 0.05, 0.046, 0.046, 0.046, n=36, nv=3, cx=lx, cy=0.004)
        # sole
        rows = []
        for i in range(3):
            z = 0.013 * i / 2
            row = []
            for j in range(40):
                be = 2 * math.pi * j / 40
                y = -0.080 - 0.158 * math.cos(be)
                hw = foot_hw(y) + 0.004
                row.append(Vector((fx + hw * _spow(math.sin(be), 0.6), y, z)))
            rows.append(row)
        b, nu_, nv_, fl = leather.grid(rows, closed_u=True,
                                       out=lambda p, fx=fx: Vector((p.x - fx, p.y + 0.08, 0)))
        leather.fan(Vector((fx, -0.08, 0.013)), b + (nv_ - 1) * nu_, nu_, fl)
        leather.fan(Vector((fx, -0.08, 0.0)), b, nu_, not fl)

    # ---------------- tabard panels -----------------------------------------
    def panel_pt(x, z, sgn):
        k = (0.99 - z) / 0.47
        w = 0.100 + 0.09 * k
        xx = x * w
        d0 = 0.117 if sgn > 0 else 0.107
        dz = 0.99 - z
        depth = d0 + 0.155 * min(dz, 0.116) + 0.07 * max(0.0, dz - 0.116)
        y = -depth + 2.2 * xx * xx + 0.0075 * math.sin(xx * 52 + 0.6) * k ** 1.2
        return Vector((xx, sgn * y, z))
    for sgn in (1, -1):
        rows = [[panel_pt(-1 + 2 * j / 30, 0.99 - 0.47 * i / 24, sgn) for j in range(31)] for i in range(25)]
        cloth.grid(rows, out=lambda p, s=sgn: Vector((0, -s, 0)))
        # gold trim: hem + both edges
        def tp(x, z, sgn=sgn):
            p = panel_pt(x, z, sgn)
            return p + Vector((0, -sgn * 0.0018, 0))
        gold.grid([[tp(-1 + 2 * j / 30, 0.52 + 0.026 * i / 2) for j in range(31)] for i in range(3)],
                  out=lambda p, s=sgn: Vector((0, -s, 0)))
        for e in (-1, 1):
            gold.grid([[tp(e * (1 - 0.13 * j / 2), 0.546 + (0.985 - 0.546) * i / 20) for j in range(3)]
                       for i in range(21)], out=lambda p, s=sgn: Vector((0, -s, 0)))
    # ---------------- helmet -------------------------------------------------
    HC = Vector((0, 0.006, 1.705))
    HR = (0.104, 0.122, 0.128)

    def helm_pt(th, phi, scale=1.0, extra=0.0):
        # th polar from top, phi 0 = front (-Y)
        comb = 0.010 * math.exp(-((math.sin(phi) * math.sin(th)) / 0.05) ** 2) * (1 - _ss(0.6, 1.2, th))
        fl = 1.0 + 0.38 * _ss(math.radians(108), math.radians(140), th)
        rx, ry = (HR[0] * scale + extra + comb) * fl, (HR[1] * scale + extra + comb) * fl
        rz = HR[2] * scale + extra + comb
        return HC + Vector((rx * math.sin(th) * math.sin(phi), -ry * math.sin(th) * math.cos(phi),
                            rz * math.cos(th)))

    rows = []
    nth, nph = 30, 56
    for i in range(1, nth + 1):
        th = math.radians(140.0 * i / nth)
        rows.append([helm_pt(th, 2 * math.pi * j / nph - math.pi) for j in range(nph)])

    def helm_mat(i, j):
        th = 140.0 * (i + 1.5) / nth
        phi = math.degrees(2 * math.pi * (j + 0.5) / nph - math.pi)
        return 1 if (abs(phi) < 74 and 60 < th < 118) else 0
    b, nu_, nv_, fl = helm.grid(rows, closed_u=True, out=lambda p: p - HC, matf=helm_mat)
    helm.fan(HC + Vector((0, 0, HR[2] + 0.010)), b, nu_, not fl)
    # visor: upper (brow) and lower (snout) with eye slit between
    def visor_rows(th0, th1, nv, snout):
        rows = []
        for i in range(nv + 1):
            th = math.radians(th0 + (th1 - th0) * i / nv)
            row = []
            for j in range(37):
                phi = math.radians(-84 + 168 * j / 36)
                e = 0.012 + 0.002 * math.cos(phi)
                if snout:
                    tz = (math.degrees(th) - 106.0) / 18.0
                    e += 0.040 * math.exp(-(abs(phi) / 0.55) ** 1.3) * math.exp(-tz * tz)
                    e += 0.005 * math.exp(-(phi / 0.07) ** 2) * math.exp(-tz * tz * 0.3)
                else:
                    e += 0.006 * math.exp(-(phi / 0.5) ** 2) * _ss(52, 75, math.degrees(th))
                    e += 0.003 * math.exp(-(phi / 0.06) ** 2)
                row.append(helm_pt(th, phi, 1.0, e))
            rows.append(row)
        return rows
    helm.grid(visor_rows(50, 79.5, 8, False), out=lambda p: p - HC)
    helm.grid(visor_rows(84.5, 130, 12, True), out=lambda p: p - HC)
    # breaths on the right of the snout: small dark slots (rivet-like)
    for sx in (-1, 1):
        p = helm_pt(math.radians(81), sx * math.radians(84), 1.0, 0.012)
        _rivet(brass, p, p - HC, r=0.0075, h=0.004, seg=14)
    for k in range(5):
        for r_ in range(2):
            th = math.radians(100 + 6 * k)
            phi = -math.radians(28 + 7 * r_)
            tz = (math.degrees(th) - 106.0) / 18.0
            e = 0.012 + 0.040 * math.exp(-(abs(phi) / 0.55) ** 1.3) * math.exp(-tz * tz) + 0.0012
            p = helm_pt(th, phi, 1.0, e)
            _rivet(dark, p, p - HC, r=0.0022, h=0.0003, seg=8)
    # rim + void
    rim = [helm_pt(math.radians(139.5), 2 * math.pi * j / 56, 1.0, -0.0008) for j in range(56)]
    _tube(steel_solid, rim, lambda t, th: (0.0034, 0.0034),
          ups=[(p - HC).normalized() for p in rim], nr=10, closed=True)
    _sphere(dark, HC + Vector((0, 0.008, -0.01)), 0.086, 0.100, 0.108)
    # plume
    base = helm_pt(math.radians(32), math.pi, 1.0, 0.002)
    _tube(brass, [base + Vector((0, 0.004 * i, 0.007 * i)) for i in range(5)],
          lambda t, th: (0.008 - 0.002 * t, 0.008 - 0.002 * t), up0=Vector((0, 1, 0)), nr=12, cap_end=True)
    top = base + Vector((0, 0.016, 0.028))
    for k in range(13):
        sp = (k - 6) / 6.0
        lv = 0.85 + 0.15 * math.cos(k * 2.3)
        pts = []
        for i in range(16):
            t = i / 15 * lv
            pts.append(top + Vector((sp * 0.045 * t, 0.07 * t + 0.10 * t * t, 0.10 * t - 0.14 * t * t
                                     - 0.03 * abs(sp) * t + 0.01 * (k % 2) * t)))
        _tube(plume, pts, lambda t, th, sp=sp: (0.013 * math.sin(math.pi * (0.12 + 0.88 * t)) + 0.002,
                                                 0.003 + 0.002 * (1 - t)),
              up0=Vector((-sp * 0.3, 0, 1)), nr=8, cap_end=True)

    # ---------------- sword at the left hip --------------------------------
    _sword(mbs, Vector((0.128, -0.130, 0.905)), Vector((0.10, -0.02, -1.0)))
    # hanger strap from belt to locket
    leather.grid([[Vector((0.128 + 0.012 * (j - 1), -0.104 - 0.006 * i, 0.925 - 0.012 * i))
                   for j in range(3)] for i in range(3)], out=lambda p: Vector((0, -1, 0)))

    # ---------------- objects ----------------------------------------------
    steel.build(bpy, name + "_plates", [M["steel"]], root, solid=0.0018, bevel=0.0006)
    helm.build(bpy, name + "_helm", [M["steel"], M["dark"]], root, solid=0.0022, bevel=0.0007)
    steel_solid.build(bpy, name + "_steel_parts", [M["steel"]], root)
    srivet.build(bpy, name + "_rivets", [M["steel"]], root)
    brass.build(bpy, name + "_brass", [M["brass"]], root)
    leather.build(bpy, name + "_leather", [M["leather"]], root)
    belt.build(bpy, name + "_belt", [M["leather"]], root, solid=0.004, solid_off=1.0, bevel=0.001)
    cloth.build(bpy, name + "_tabard", [M["wool"]], root, solid=0.003, bevel=0.001)
    gold.build(bpy, name + "_tabard_trim", [M["gold"]], root, solid=0.0016, bevel=0.0005)
    dark.build(bpy, name + "_under", [M["dark"]], root)
    plume.build(bpy, name + "_plume", [M["plume"]], root)

    # ---------------- arms ---------------------------------------------------
    arms = {}
    for side in (-1, 1):
        piv = _empty(bpy, name + ("_shoulder_R" if side < 0 else "_shoulder_L"), root,
                     (side * SH, 0.0, SZ), size=0.08)
        _arm(bpy, M, side, piv, name + ("_armR" if side < 0 else "_armL"))
        arms[side] = piv
    return root, arms
