#!/usr/bin/env python3
"""Procedural colossal golden world-tree ("erdtree") for Blender / Cycles.

    from erdtree import build_erdtree
    objs = build_erdtree(bpy, base=(20.0, 165.0, 0.0), seed=7)

Builds, around ``base`` (ground point at the trunk centre, metres, Z up):
  * a braided trunk: 18 thick strands + counter-twisting vines + fine tendrils twisting like a
    rope around a slightly leaning axis, ~13 m thick at the ground, flaring into strand roots and
    extra surface roots (some forked) reaching 15-26 m from the axis (partly buried);
  * at 45-55 m the strands peel apart into six braided limbs (5 spreading + a central leader);
  * a broad, flattened umbrella (union of lobes, x: base-60..base+45, y: +-25, z: ~55..95) filled with
    ~250 flattened foliage "pads", loosely layered, with gaps, a carved vault above the limbs and a
    see-through, wispy rim;
  * a space-colonisation branch system that fans out from the limbs into ever finer twigs reaching
    into the pads;
  * the crown foliage: a few small golden leaf-cluster meshes (sprigs, a hanging streamer, a single
    leaf) instanced ~70k times with Geometry Nodes (Instance on Points with named point attributes
    for variant / rotation / scale / glow / hue; glow is higher deep in the pads and the crown core,
    and a per-leaf face attribute makes ~8% of the leaves glitter), plus ~1800 floating motes.
Materials (``erdtree_bark``, ``erdtree_leaf``, ``erdtree_mote``) are reused if they already exist; their
emission is excluded from light-tree sampling (thousands of emitters). The scene, render and world
settings are left untouched. Deterministic for a given seed (separate random streams per part).
Stats of the last build: ``build_erdtree.last_stats`` (also on the "Erdtree" collection).
"""
import math
import random

TAU = 2.0 * math.pi
LEAF_EMIT = (1.0, 0.62, 0.16)
LEAF_GLOW = 1.6        # emission strength of a leaf with glow attribute 1.0 (inner crown ~1.5-2.5, edges ~0.4)
MOTE_GLOW = 3.0
LEAF_TRIS = 8          # triangles per leaf blade (fan of 2k outline points)


# ------------------------------------------------------------------ small helpers
def _sm(a, b, x):
    """smoothstep"""
    if b == a:
        return 0.0 if x < a else 1.0
    t = min(1.0, max(0.0, (x - a) / (b - a)))
    return t * t * (3.0 - 2.0 * t)


def _lerp(a, b, t):
    return a + (b - a) * t


class _Wob:
    """Smooth deterministic 1-D noise (sum of sines)."""

    def __init__(self, rng, freq=0.05, amp=1.0, octaves=3):
        self.t = [(rng.uniform(0.7, 1.3) * freq * (1.9 ** i), rng.uniform(0.0, TAU), amp / (1.8 ** i))
                  for i in range(octaves)]

    def __call__(self, x):
        return sum(a * math.sin(f * x + p) for f, p, a in self.t)


class _Noise3:
    """Cheap smooth 3-D noise: sum of plane waves in random directions."""

    def __init__(self, rng, freq=0.08, n=7):
        self.w = []
        for i in range(n):
            z = rng.uniform(-1, 1)
            a = rng.uniform(0, TAU)
            s = math.sqrt(1 - z * z)
            f = freq * rng.uniform(0.6, 1.6) * (1.0 + 0.35 * i)
            self.w.append((s * math.cos(a) * f, s * math.sin(a) * f, z * f, rng.uniform(0, TAU), 1.0 / (1.0 + 0.4 * i)))
        self.norm = 1.0 / sum(w[4] for w in self.w)

    def __call__(self, x, y, z):
        return self.norm * sum(a * math.sin(fx * x + fy * y + fz * z + p) for fx, fy, fz, p, a in self.w)


def _smooth_poly(pts, iters=2, keep=()):
    """Laplacian smoothing of a polyline (endpoints fixed)."""
    for _ in range(iters):
        new = [pts[0]]
        for i in range(1, len(pts) - 1):
            if i in keep:
                new.append(pts[i])
            else:
                new.append(pts[i] * 0.5 + (pts[i - 1] + pts[i + 1]) * 0.25)
        new.append(pts[-1])
        pts = new
    return pts


class _MeshBuilder:
    """Accumulates swept tubes (quads + tip caps) with per-loop UVs (u around, v = metres along)."""

    def __init__(self, Vector):
        self.V = Vector
        self.v = []
        self.f = []
        self.uv = []

    def tube(self, pts, radii, sides, flute=0.0, phase=0.0, cap_start=True, cap_end=True):
        V = self.V
        n = len(pts)
        if n < 2:
            return
        T = []
        for i in range(n):
            a = pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]
            T.append(a.normalized() if a.length > 1e-9 else V((0, 0, 1)))
        ref = V((0, 0, 1)) if abs(T[0].z) < 0.9 else V((1, 0, 0))
        N = T[0].cross(ref).normalized()
        start = len(self.v)
        arc = 0.0
        vs = []
        cs = [(math.cos(TAU * j / sides), math.sin(TAU * j / sides), TAU * j / sides) for j in range(sides)]
        for i in range(n):
            t = T[i]
            N2 = N - t * N.dot(t)
            if N2.length < 1e-6:
                N2 = t.cross(V((1, 0, 0)) if abs(t.x) < 0.9 else V((0, 1, 0)))
            N = N2.normalized()
            Bn = t.cross(N)
            if i:
                arc += (pts[i] - pts[i - 1]).length
            vs.append(arc)
            r = radii[i]
            p = pts[i]
            for c, s, a in cs:
                rr = r
                if flute:
                    rr *= 1.0 + flute * (0.55 * math.sin(7 * a + arc * 0.11 + phase)
                                         + 0.3 * math.sin(12 * a - arc * 0.23 + 2.1 * phase)
                                         + 0.15 * math.sin(3 * a + arc * 0.05 + 0.7 * phase))
                self.v.append(p + (N * c + Bn * s) * rr)
        for i in range(n - 1):
            r0 = start + i * sides
            r1 = r0 + sides
            for j in range(sides):
                j2 = (j + 1) % sides
                self.f.append((r0 + j, r0 + j2, r1 + j2, r1 + j))
                u0, u1 = j / sides, (j + 1) / sides
                self.uv += ((u0, vs[i]), (u1, vs[i]), (u1, vs[i + 1]), (u0, vs[i + 1]))
        if cap_end:
            ti = len(self.v)
            self.v.append(pts[-1] + T[-1] * radii[-1] * 0.7)
            last = start + (n - 1) * sides
            for j in range(sides):
                j2 = (j + 1) % sides
                self.f.append((last + j, last + j2, ti))
                self.uv += ((j / sides, vs[-1]), ((j + 1) / sides, vs[-1]), ((j + 0.5) / sides, vs[-1] + radii[-1]))
        if cap_start:
            ti = len(self.v)
            self.v.append(pts[0] - T[0] * radii[0] * 0.7)
            for j in range(sides):
                j2 = (j + 1) % sides
                self.f.append((start + j2, start + j, ti))
                self.uv += (((j + 1) / sides, 0.0), (j / sides, 0.0), ((j + 0.5) / sides, -radii[0]))

    def ntris(self):
        return sum(len(f) - 2 for f in self.f)

    def to_object(self, bpy, name, mat, coll):
        me = bpy.data.meshes.new(name)
        me.from_pydata([tuple(v) for v in self.v], [], self.f)
        uvl = me.uv_layers.new(name="UVMap")
        flat = [c for uv in self.uv for c in uv]
        uvl.data.foreach_set("uv", flat)
        try:
            me.shade_smooth()
        except AttributeError:
            me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        me.materials.append(mat)
        me.update()
        ob = bpy.data.objects.new(name, me)
        coll.objects.link(ob)
        return ob


# ------------------------------------------------------------------ materials
def _new_mat(bpy, name):
    m = bpy.data.materials.new(name)
    try:
        m.use_nodes = True
    except Exception:
        pass
    try:
        m.cycles.emission_sampling = "NONE"   # thousands of emissive instances: keep them out of the light tree
    except Exception:
        pass
    return m


def _bark_material(bpy):
    m = bpy.data.materials.get("erdtree_bark")
    if m:
        return m
    m = _new_mat(bpy, "erdtree_bark")
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    bsdf = N["Principled BSDF"]
    tc = N.new("ShaderNodeTexCoord")
    sep = N.new("ShaderNodeSeparateXYZ")
    L.new(tc.outputs["UV"], sep.inputs[0])
    # world-space noise (seamless) used to wobble the grooves
    nz = N.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 0.35
    nz.inputs["Detail"].default_value = 4.0
    L.new(tc.outputs["Object"], nz.inputs["Vector"])
    nzf = N.new("ShaderNodeTexNoise")
    nzf.inputs["Scale"].default_value = 3.0
    nzf.inputs["Detail"].default_value = 6.0
    L.new(tc.outputs["Object"], nzf.inputs["Vector"])

    def math_node(op, a=None, b=None, va=None, vb=None):
        n = N.new("ShaderNodeMath")
        n.operation = op
        if a is not None:
            L.new(a, n.inputs[0])
        elif va is not None:
            n.inputs[0].default_value = va
        if b is not None:
            L.new(b, n.inputs[1])
        elif vb is not None:
            n.inputs[1].default_value = vb
        return n

    # grooves running along each strand: sin(2pi * 22 * u + distortion)
    gu = math_node("MULTIPLY", sep.outputs["X"], vb=TAU * 22.0)
    dist = math_node("MULTIPLY", nz.outputs["Fac"], vb=9.0)
    gv = math_node("MULTIPLY", sep.outputs["Y"], vb=0.9)          # slight spiral along the length
    s1 = math_node("ADD", gu.outputs[0], dist.outputs[0])
    s2 = math_node("ADD", s1.outputs[0], gv.outputs[0])
    sn = math_node("SINE", s2.outputs[0])
    g = math_node("MULTIPLY_ADD", sn.outputs[0], vb=0.5)
    g.inputs[2].default_value = 0.5
    gp = math_node("POWER", g.outputs[0], vb=0.45)                 # wide ridges, narrow grooves
    # final height: ridges + fine grain
    fine = math_node("MULTIPLY", nzf.outputs["Fac"], vb=0.35)
    h = math_node("ADD", gp.outputs[0], fine.outputs[0])
    bump = N.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.55
    bump.inputs["Distance"].default_value = 0.08
    L.new(h.outputs[0], bump.inputs["Height"])
    L.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    # colour: ivory-gold ridges, deeper amber grooves, large-scale variation
    ramp = N.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.20, 0.12, 0.05, 1)
    ramp.color_ramp.elements[1].position = 0.75
    ramp.color_ramp.elements[1].color = (0.64, 0.46, 0.21, 1)
    L.new(gp.outputs[0], ramp.inputs["Fac"])
    big = N.new("ShaderNodeTexNoise")
    big.inputs["Scale"].default_value = 0.06
    L.new(tc.outputs["Object"], big.inputs["Vector"])
    mix = N.new("ShaderNodeMix")
    mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
    L.new(big.outputs["Fac"], mix.inputs["Factor"])
    L.new(ramp.outputs["Color"], mix.inputs[6])
    mix.inputs[7].default_value = (1.0, 0.86, 0.62, 1)
    mix.inputs["Factor"].default_value = 0.5
    L.new(mix.outputs[2], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.62
    try:
        bsdf.inputs["Sheen Weight"].default_value = 0.15
        bsdf.inputs["Sheen Tint"].default_value = (1.0, 0.85, 0.55, 1)
    except Exception:
        pass
    # faint inner light, a little stronger in the grooves
    inv = math_node("SUBTRACT", va=1.0, b=gp.outputs[0])
    em = math_node("MULTIPLY_ADD", inv.outputs[0], vb=0.5)
    em.inputs[2].default_value = 0.04
    bsdf.inputs["Emission Color"].default_value = (1.0, 0.70, 0.32, 1)
    L.new(em.outputs[0], bsdf.inputs["Emission Strength"])
    return m


def _leaf_material(bpy, name, strength, translucency=0.35):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = _new_mat(bpy, name)
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    out = N["Material Output"]
    bsdf = N["Principled BSDF"]
    glow = N.new("ShaderNodeAttribute")
    glow.attribute_type = "INSTANCER"
    glow.attribute_name = "lglow"
    hue = N.new("ShaderNodeAttribute")
    hue.attribute_type = "INSTANCER"
    hue.attribute_name = "lhue"
    # emission hue: deeper amber .. pale gold around LEAF_EMIT, per instance
    col = N.new("ShaderNodeMix")
    col.data_type = "RGBA"
    L.new(hue.outputs["Fac"], col.inputs["Factor"])
    r, g, b = LEAF_EMIT                       # the brightness-correlated hue averages ~LEAF_EMIT
    col.inputs[6].default_value = (r, g - 0.12, b - 0.13, 1)
    col.inputs[7].default_value = (r, min(1.0, g + 0.10), b + 0.06, 1)
    # per-leaf glitter: a random value per leaf face of the cluster meshes; ~8% of the leaves burn hot
    spk = N.new("ShaderNodeAttribute")
    spk.attribute_type = "GEOMETRY"
    spk.attribute_name = "lspark"
    sr = N.new("ShaderNodeMapRange")
    sr.interpolation_type = "SMOOTHSTEP"
    L.new(spk.outputs["Fac"], sr.inputs["Value"])
    sr.inputs["From Min"].default_value = 0.86
    sr.inputs["From Max"].default_value = 1.0
    sr.inputs["To Min"].default_value = 0.6
    sr.inputs["To Max"].default_value = 3.6
    gs = N.new("ShaderNodeMath")
    gs.operation = "MULTIPLY"
    L.new(glow.outputs["Fac"], gs.inputs[0])
    L.new(sr.outputs["Result"], gs.inputs[1])
    es = N.new("ShaderNodeMath")
    es.operation = "MULTIPLY"
    L.new(gs.outputs[0], es.inputs[0])
    es.inputs[1].default_value = strength
    L.new(col.outputs[2], bsdf.inputs["Emission Color"])
    L.new(es.outputs[0], bsdf.inputs["Emission Strength"])
    # reflectance: saturated gold leaf, with a slight metallic-gilded sheen
    base = N.new("ShaderNodeMix")
    base.data_type = "RGBA"
    L.new(hue.outputs["Fac"], base.inputs["Factor"])
    base.inputs[6].default_value = (0.55, 0.34, 0.08, 1)    # moderate albedo: inter-reflections inside a
    base.inputs[7].default_value = (0.60, 0.48, 0.16, 1)    # glowing crown must not drift to orange-white
    L.new(base.outputs[2], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.5
    try:
        bsdf.inputs["Specular IOR Level"].default_value = 0.3
    except Exception:
        pass
    # backlit leaves: golden transmission (the sun stands behind the tree in the shot)
    tr = N.new("ShaderNodeBsdfTranslucent")
    trc = N.new("ShaderNodeMix")
    trc.data_type = "RGBA"
    trc.inputs["Factor"].default_value = 0.75
    L.new(col.outputs[2], trc.inputs[6])
    trc.inputs[7].default_value = (0.95, 0.90, 0.72, 1)
    L.new(trc.outputs[2], tr.inputs["Color"])
    mx = N.new("ShaderNodeMixShader")
    mx.inputs["Fac"].default_value = translucency
    L.new(bsdf.outputs[0], mx.inputs[1])
    L.new(tr.outputs[0], mx.inputs[2])
    L.new(mx.outputs[0], out.inputs["Surface"])
    return m


# ------------------------------------------------------------------ leaf cluster meshes
def _leaf_blade(Vector, verts, faces, M, L, W, curl, fold):
    """Append one leaf (elliptic fan, curled, slightly folded) in local space transformed by M."""
    k = 4
    outline = []
    for s in range(k + 1):                  # one side from base (x=0) to tip (x=L)
        x = L * s / k
        w = W * math.sin(math.pi * s / k) ** 0.75 * (1.0 - 0.15 * s / k)
        outline.append((x, w))
    pts = [(x, w) for x, w in outline] + [(x, -w) for x, w in reversed(outline[1:-1])]
    c = len(verts)
    verts.append(M @ Vector((L * 0.45, 0.0, curl * (L * 0.45) ** 2 / L + fold * 0.0)))
    for x, y in pts:
        z = curl * x * x / L + fold * abs(y)
        verts.append(M @ Vector((x, y, z)))
    n = len(pts)
    for i in range(n):
        faces.append((c, c + 1 + i, c + 1 + (i + 1) % n))


def _leaf_variants(bpy, rng, mat, Vector, Matrix):
    """Return list of leaf-cluster objects (not linked to any scene)."""
    objs = []
    coll = bpy.data.collections.new("erdtree_leaf_variants")

    def finish(name, verts, faces):
        me = bpy.data.meshes.new(name)
        me.from_pydata([tuple(v) for v in verts], [], faces)
        # one random value per leaf (each leaf is a fan of LEAF_TRIS triangles), read by the shader
        a = me.attributes.new("lspark", "FLOAT", "FACE")
        vals = []
        for _ in range(len(faces) // LEAF_TRIS):
            vals += [rng.random()] * LEAF_TRIS
        vals += [rng.random()] * (len(faces) - len(vals))
        a.data.foreach_set("value", vals)
        me.materials.append(mat)
        me.update()
        ob = bpy.data.objects.new(name, me)
        coll.objects.link(ob)
        objs.append(ob)

    def orient(pos, d, up_hint, roll):
        d = d.normalized()
        side = d.cross(up_hint)
        if side.length < 1e-4:
            side = d.cross(Vector((1, 0, 0)))
        side.normalize()
        nrm = side.cross(d)
        R = Matrix((d, side, nrm)).transposed().to_4x4()
        return Matrix.Translation(pos) @ R @ Matrix.Rotation(roll, 4, "X")

    # 0..3 : sprigs (leaves on a few short twigs radiating from the centre)
    for vi in range(4):
        verts, faces = [], []
        R = rng.uniform(0.75, 1.15)
        ntw = rng.randint(4, 6)
        for _ in range(ntw):
            z = rng.uniform(-0.55, 0.9)
            a = rng.uniform(0, TAU)
            s = math.sqrt(1 - z * z)
            tw = Vector((s * math.cos(a), s * math.sin(a), z))
            nl = rng.randint(3, 5)
            for li in range(nl):
                t = (li + 1) / (nl + 0.5)
                p = tw * (R * t) + Vector((rng.uniform(-.1, .1), rng.uniform(-.1, .1), rng.uniform(-.1, .1)))
                side = tw.cross(Vector((0, 0, 1)))
                if side.length < 1e-3:
                    side = Vector((1, 0, 0))
                side.normalize()
                d = (tw * 0.8 + side * rng.choice((-1, 1)) * rng.uniform(0.4, 1.0)
                     + Vector((0, 0, rng.uniform(-0.3, 0.4)))).normalized()
                Lf = rng.uniform(0.32, 0.5) * (1.1 - 0.3 * t)
                M = orient(p, d, Vector((0, 0, 1)), rng.uniform(-0.6, 0.6))
                _leaf_blade(Vector, verts, faces, M, Lf, Lf * rng.uniform(0.38, 0.5), rng.uniform(-0.25, 0.1), 0.15)
            # terminal leaf
            M = orient(tw * R * 1.05, tw, Vector((0, 0, 1)), rng.uniform(-0.5, 0.5))
            _leaf_blade(Vector, verts, faces, M, 0.4, 0.17, -0.15, 0.15)
        finish("erdtree_leafvar_%d" % vi, verts, faces)

    # 4 : hanging streamer (wispy feathery edge, droops along -Z)
    verts, faces = [], []
    p = Vector((0, 0, 0))
    d = Vector((0.35, 0.0, -1.0)).normalized()
    for li in range(16):
        step = 0.24
        d = (d + Vector((rng.uniform(-.12, .12), rng.uniform(-.12, .12), -0.05))).normalized()
        p = p + d * step
        for sgn in (-1, 1):
            if rng.random() < 0.85:
                side = Vector((sgn * 1.0, rng.uniform(-.5, .5), 0)).normalized()
                ld = (side + d * 0.9).normalized()
                Lf = 0.34 * (1.0 - li / 22.0)
                M = orient(p, ld, Vector((0, 0, 1)), rng.uniform(-0.4, 0.4))
                _leaf_blade(Vector, verts, faces, M, Lf, Lf * 0.42, -0.2, 0.12)
    finish("erdtree_leafvar_4", verts, faces)

    # 5 : single leaf (motes, sparse edge wisps)
    verts, faces = [], []
    M = Matrix.Translation(Vector((-0.25, 0, 0)))
    _leaf_blade(Vector, verts, faces, M, 0.5, 0.21, -0.2, 0.18)
    finish("erdtree_leafvar_5", verts, faces)
    return objs, coll


def _instancer_group(bpy, coll):
    ng = bpy.data.node_groups.new("erdtree_leaf_instancer", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gi = N.new("NodeGroupInput")
    go = N.new("NodeGroupOutput")
    ci = N.new("GeometryNodeCollectionInfo")
    ci.inputs["Collection"].default_value = coll
    ci.inputs["Separate Children"].default_value = True
    ci.inputs["Reset Children"].default_value = True
    try:
        ci.transform_space = "ORIGINAL"
    except Exception:
        pass

    def named(name, dtype):
        n = N.new("GeometryNodeInputNamedAttribute")
        n.data_type = dtype
        n.inputs["Name"].default_value = name
        return n

    iop = N.new("GeometryNodeInstanceOnPoints")
    iop.inputs["Pick Instance"].default_value = True
    L.new(gi.outputs[0], iop.inputs["Points"])
    L.new(ci.outputs[0], iop.inputs["Instance"])
    L.new(named("lidx", "INT").outputs["Attribute"], iop.inputs["Instance Index"])
    e2r = N.new("FunctionNodeEulerToRotation")
    L.new(named("lrot", "FLOAT_VECTOR").outputs["Attribute"], e2r.inputs[0])
    L.new(e2r.outputs[0], iop.inputs["Rotation"])
    L.new(named("lscale", "FLOAT").outputs["Attribute"], iop.inputs["Scale"])
    L.new(iop.outputs[0], go.inputs[0])
    return ng


def _points_object(bpy, name, pts, coll, ng):
    """pts: list of (pos, idx, rot(3), scale, glow, hue)"""
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(p[0]) for p in pts], [], [])
    for aname, dtype, key, k in (("lidx", "INT", "value", 1), ("lrot", "FLOAT_VECTOR", "vector", 2),
                                 ("lscale", "FLOAT", "value", 3), ("lglow", "FLOAT", "value", 4),
                                 ("lhue", "FLOAT", "value", 5)):
        a = me.attributes.new(aname, dtype, "POINT")
        if dtype == "FLOAT_VECTOR":
            a.data.foreach_set(key, [c for p in pts for c in p[k]])
        else:
            a.data.foreach_set(key, [p[k] for p in pts])
    me.update()
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    mod = ob.modifiers.new("erdtree_instances", "NODES")
    mod.node_group = ng
    return ob


# ------------------------------------------------------------------ main builder
def build_erdtree(bpy, base=(20.0, 165.0, 0.0), seed=7):
    """Build the golden world-tree at ``base``; returns the created (scene-linked) objects."""
    from mathutils import Vector, Matrix
    from mathutils.kdtree import KDTree

    rng = random.Random(seed)
    B = Vector(base)

    root_coll = bpy.data.collections.new("Erdtree")
    bpy.context.scene.collection.children.link(root_coll)
    bark = _bark_material(bpy)
    leaf_mat = _leaf_material(bpy, "erdtree_leaf", LEAF_GLOW, 0.3)
    mote_mat = _leaf_material(bpy, "erdtree_mote", MOTE_GLOW, 0.3)

    # ---------------- trunk axis & profile
    ph1, ph2 = rng.uniform(0, TAU), rng.uniform(0, TAU)

    def axis(z):
        return B + Vector((-0.065 * z + 1.2 * (math.sin(0.045 * z + ph1) - math.sin(ph1)),
                           0.9 * (math.sin(0.038 * z + ph2) - math.sin(ph2)), z))

    def axis_dir(z):
        return (axis(z + 0.5) - axis(z - 0.5)).normalized()

    def r_out(z):
        return 4.5 + 2.4 * math.exp(-max(z, 0.0) / 6.0) + 0.85 * _sm(26.0, 46.0, z)

    H0 = 40.0              # where limb axes leave the trunk axis (visible split ~45-55 m)
    T_TWIST = 46.0         # metres per full turn of the main strands

    # ---------------- limbs (axis = cubic bezier from the trunk axis)
    limb_ends = [(-41, 6, 66), (-26, -13, 70), (-12, 15, 72), (11, -12, 71), (28, 7, 67), (-7, 1, 81)]
    limbs = []
    for k, (ex, ey, ez) in enumerate(limb_ends):
        E = B + Vector((ex + rng.uniform(-3, 3), ey + rng.uniform(-3, 3), ez + rng.uniform(-2, 2)))
        P0 = axis(H0)
        leader = (k == len(limb_ends) - 1)
        L1 = rng.uniform(16, 22) if leader else rng.uniform(7.0, 14.0)
        P1 = P0 + axis_dir(H0) * L1
        P2 = P0.lerp(E, 0.55)
        P2.z = max(P2.z, E.z - rng.uniform(1.0, 5.0))
        if leader:
            P2 = P0.lerp(E, 0.7) + Vector((rng.uniform(-3, 3), rng.uniform(-3, 3), 0))
        ctrl = (P0, P1, P2, E)

        def bez(s, c=ctrl):
            a = 1 - s
            return c[0] * a ** 3 + c[1] * (3 * a * a * s) + c[2] * (3 * a * s * s) + c[3] * s ** 3
        # sample & parallel-transport frame
        ns = 90
        P = [bez(i / (ns - 1)) for i in range(ns)]
        Ls = [0.0]
        for i in range(1, ns):
            Ls.append(Ls[-1] + (P[i] - P[i - 1]).length)
        Tn = [(P[min(i + 1, ns - 1)] - P[max(i - 1, 0)]).normalized() for i in range(ns)]
        Nf, Bf = [], []
        n = Vector((1, 0, 0))
        for t in Tn:
            n = (n - t * n.dot(t)).normalized()
            Nf.append(n.copy())
            Bf.append(t.cross(n))
        az = math.atan2(E.y - P0.y, E.x - P0.x)
        limbs.append(dict(P=P, L=Ls, N=Nf, Bn=Bf, T=Tn, ns=ns, az=az, leader=leader,
                          rb0=rng.uniform(1.5, 1.9) if not leader else 1.6,
                          strands=[], vines=[]))

    def limb_sample(lb, s):
        f = s * (lb["ns"] - 1)
        i = min(int(f), lb["ns"] - 2)
        t = f - i
        return (lb["P"][i].lerp(lb["P"][i + 1], t), _lerp(lb["L"][i], lb["L"][i + 1], t),
                lb["N"][i].lerp(lb["N"][i + 1], t).normalized(), lb["Bn"][i].lerp(lb["Bn"][i + 1], t).normalized())

    def limb_rb(lb, s, rc0):
        """bundle radius (strand centres) along the limb"""
        return _lerp(rc0, lb["rb0"], _sm(0.0, 0.3, s)) * (1.0 - 0.72 * s ** 1.25)

    wood = _MeshBuilder(Vector)

    # ---------------- strand generator: root -> trunk -> (limb)
    def strand(theta0, rs, kind, z_end=None, limb=None, twist=T_TWIST, braid_amp=0.18,
               root_r=12.0, z_join=11.0, sides=16, flute=0.06, surface=0.9):
        braid = _Wob(rng, freq=TAU / rng.uniform(14, 22), amp=braid_amp, octaves=2)
        thick = _Wob(rng, freq=0.09, amp=0.12, octaves=2)
        wob = _Wob(rng, freq=0.07, amp=0.35, octaves=2)

        def ang(z):
            return theta0 + TAU * z / twist

        def rc(z):
            return max(0.6, r_out(z) - rs * surface) * (1.0 - braid_amp + braid(z) + braid_amp * 0.0)

        def tpos(z):
            a = ang(z) + wob(z) / max(r_out(z), 1.0)
            return axis(z) + Vector((math.cos(a), math.sin(a), 0.0)) * rc(z)

        pts, rad = [], []
        # root part
        aj = ang(z_join)
        ae = aj - rng.uniform(0.15, 0.55) * (1 if twist > 0 else -1) + rng.uniform(-0.2, 0.2)
        nr = 26
        rcj = rc(z_join)
        for i in range(nr):
            t = i / nr
            rr = rcj + (root_r - rcj) * (1 - t) ** 1.35
            z = -2.6 + (z_join + 2.6) * t ** 2.0 + 0.6 * math.sin(math.pi * t * 2.0) * (1 - t)
            a = _lerp(ae, aj, t ** 0.8)
            pts.append(axis(max(z, 0)) * 0 + B + Vector((math.cos(a) * rr, math.sin(a) * rr, z))
                       + (axis(max(z, 0.0)) - B - Vector((0, 0, max(z, 0.0)))) * t)
            rad.append(rs * (0.6 + 0.4 * _sm(0, 0.6, t)) * (1 + 0.5 * math.sin(math.pi * min(1, t * 1.15))))
        # trunk part
        z = z_join
        ztop = H0 if limb is not None else z_end
        while z <= ztop + 1e-6:
            pts.append(tpos(z))
            f = 1.0
            if limb is None and z_end is not None:          # vines/tendrils taper & dive in at the end
                f = 1.0 - 0.8 * _sm(z_end - 6.0, z_end, z)
            rad.append(rs * (1 + thick(z)) * f)
            z += 0.6
        if limb is None:
            # end: dive into the trunk
            a = ang(ztop)
            pts.append(axis(ztop + 1.0) + Vector((math.cos(a), math.sin(a), 0.0)) * rc(ztop) * 0.6)
            rad.append(rad[-1] * 0.5)
        else:
            lb = limb
            rc0 = rc(H0)
            a0 = ang(H0) + wob(H0) / max(r_out(H0), 1.0)
            Ltot = lb["L"][-1]
            send = 1.0 if (kind == "main") else rng.uniform(0.55, 0.85)
            nsamp = max(12, int(Ltot * send / 0.7))
            for i in range(1, nsamp + 1):
                s = send * i / nsamp
                c, arc, Nn, Bb = limb_sample(lb, s)
                a = a0 + TAU * arc / (twist * 0.65)
                rb = limb_rb(lb, s, rc0)
                if kind != "main":
                    rb = rb + rs * 1.3 * _sm(0, 0.3, s)
                pts.append(c + (Nn * math.cos(a) + Bb * math.sin(a)) * rb)
                r = rs * (1.0 + thick(H0 + arc)) * (1.0 - 0.74 * s ** 1.1)
                if kind != "main":
                    r *= 1.0 - 0.85 * _sm(send - 0.25, send, s)
                rad.append(r)
        pts = _smooth_poly(pts, iters=3)
        wood.tube(pts, rad, sides, flute=flute, phase=rng.uniform(0, TAU), cap_start=False)

    # main strands
    NS = 18
    mains = []
    for i in range(NS):
        th = TAU * i / NS + rng.uniform(-0.12, 0.12)
        mains.append(dict(theta=th, rs=rng.uniform(1.2, 1.6), a40=th + TAU * H0 / T_TWIST))
    # assign to limbs by azimuth at H0; leader takes every 6th
    outward = [lb for lb in limbs if not lb["leader"]]
    leader = [lb for lb in limbs if lb["leader"]][0]

    def adiff(a, b):
        return abs((a - b + math.pi) % TAU - math.pi)
    for i, m in enumerate(mains):
        if i % 6 == 3:
            leader["strands"].append(m)
            continue
        best = min(outward, key=lambda lb: adiff(lb["az"], m["a40"]))
        best["strands"].append(m)
    # balance: every outward limb at least 2 strands
    for lb in outward:
        while len(lb["strands"]) < 2:
            donor = max(outward, key=lambda l2: len(l2["strands"]))
            mv = min(donor["strands"], key=lambda m: adiff(lb["az"], m["a40"]))
            donor["strands"].remove(mv)
            lb["strands"].append(mv)
    # limb bundle radius from strand count
    for lb in limbs:
        n = max(2, len(lb["strands"]))
        lb["rb0"] = 0.55 + 0.32 * n
    for lb in limbs:
        for m in lb["strands"]:
            strand(m["theta"], m["rs"], "main", limb=lb, root_r=rng.uniform(14.0, 19.0),
                   z_join=rng.uniform(9.0, 13.0), sides=16, flute=0.07)

    # counter-twisting vines
    for i in range(11):
        th = rng.uniform(0, TAU)
        rv = rng.uniform(0.38, 0.75)
        tw = -rng.uniform(30.0, 40.0)
        if i % 3 == 0:
            a40 = th + TAU * H0 / tw
            lb = min(limbs, key=lambda l2: adiff(l2["az"], a40) if not l2["leader"] else 9)
            strand(th, rv, "vine", limb=lb, twist=tw, braid_amp=0.05, root_r=rng.uniform(8, 12),
                   z_join=rng.uniform(6, 10), sides=9, flute=0.05, surface=0.35)
        else:
            strand(th, rv, "vine", z_end=rng.uniform(24.0, 52.0), twist=tw, braid_amp=0.05,
                   root_r=rng.uniform(8, 12), z_join=rng.uniform(6, 10), sides=9, flute=0.05, surface=0.35)
    # fine tendrils on the surface
    for i in range(16):
        th = rng.uniform(0, TAU)
        tw = rng.choice((-1, 1)) * rng.uniform(16.0, 28.0)
        strand(th, rng.uniform(0.14, 0.28), "tendril", z_end=rng.uniform(10.0, 46.0), twist=tw, braid_amp=0.03,
               root_r=rng.uniform(7, 10), z_join=rng.uniform(4, 8), sides=6, flute=0.0, surface=0.0)

    # trunk core (fills the gaps between strands)
    core_pts, core_r = [], []
    z = -1.5
    while z <= H0 + 8.0:
        core_pts.append(axis(max(z, 0.0)) + Vector((0, 0, min(z, 0.0))))
        core_r.append(max(0.8, (r_out(z) - 1.9)) * (1.0 - 0.75 * _sm(H0 - 2, H0 + 8, z)))
        z += 0.7
    wood.tube(core_pts, core_r, 20, flute=0.08, phase=1.0, cap_start=False)
    # limb cores
    for lb in limbs:
        n = max(2, len(lb["strands"]))
        pts, rad = [], []
        for i in range(70):
            s = 0.02 + 0.98 * i / 69
            c, arc, _, _ = limb_sample(lb, s)
            pts.append(c)
            rad.append(limb_rb(lb, s, r_out(H0) - 2.0) * (0.62 if n > 2 else 0.45) + 0.15)
        wood.tube(pts, rad, 12, flute=0.06, phase=rng.uniform(0, 6))

    # extra surface roots snaking over the ground (partly buried), reaching ~15-26 m from the axis;
    # some fork once on the way out
    def surface_root(a, r0, reach, rr0, z0, sides):
        meander = _Wob(rng, freq=0.35, amp=0.22, octaves=2)
        lift = _Wob(rng, freq=0.5, amp=0.3, octaves=2)
        pts, rad = [], []
        n = max(12, int((reach - r0) / 0.55))
        for j in range(n):
            t = j / (n - 1)
            r = _lerp(r0, reach, t)
            aa = a + meander(t * 10) * t * 0.6
            z = _lerp(z0, -0.8 * rr0, t ** 0.6) + lift(t * 12) * t * (1 - t) * rr0 * 1.6
            pts.append(B + Vector((math.cos(aa) * r, math.sin(aa) * r, z)))
            rad.append(rr0 * (1.0 - 0.8 * t ** 0.8) * (1 + 0.35 * (1 - t) ** 3))
        pts.append(pts[-1] + (pts[-1] - pts[-2]).normalized() * 1.5 - Vector((0, 0, 0.8)))
        rad.append(rad[-1] * 0.4)
        wood.tube(pts, rad, sides, flute=0.05, phase=rng.uniform(0, 6), cap_start=False)
        return pts, rad

    for i in range(22):
        a = TAU * i / 22 + rng.uniform(-0.12, 0.12)
        reach = rng.uniform(14.0, 21.0) + (5.0 if rng.random() < 0.35 else 0.0)
        rr0 = rng.uniform(0.9, 1.8)
        pts, rad = surface_root(a, r_out(2.0) - 1.4, reach, rr0, 3.4, 10)
        if rng.random() < 0.55:                          # fork
            k = int(len(pts) * rng.uniform(0.35, 0.55))
            q = pts[k] - B
            r1 = math.hypot(q.x, q.y)
            surface_root(math.atan2(q.y, q.x) + rng.choice((-1, 1)) * rng.uniform(0.12, 0.25), r1,
                         r1 + rng.uniform(5.0, 9.0), rad[k] * 0.7, q.z + 0.2, 7)

    trunk_obj = wood.to_object(bpy, "Erdtree_Trunk", bark, root_coll)
    trunk_tris = wood.ntris()

    # ---------------- crown envelope: union of flattened lobes + noise
    rng = random.Random(seed * 1009 + 1)          # own stream: trunk edits do not reshuffle the crown
    #            cx,  cy, cz,  rx,  ry, r_up, r_down   (relative to base)
    lobes_rel = [(-6, 0, 73, 24, 18, 19, 20), (-34, 5, 72, 19, 16, 13, 13), (-49, -5, 70, 12, 11, 9, 8),
                 (18, -4, 73, 18, 15, 13, 14), (33, 6, 71, 12, 10, 8, 9), (-17, 3, 85, 19, 13, 10, 9),
                 (1, 13, 70, 14, 10, 12, 12), (-25, -13, 74, 15, 11, 11, 11), (10, 6, 82, 13, 10, 9, 8),
                 (-40, -9, 79, 11, 10, 9, 7), (24, 9, 79, 10, 9, 8, 7), (-14, 14, 63, 9, 7, 7, 7)]
    lobes = []
    for cx, cy, cz, rx, ry, ru, rd in lobes_rel:
        lobes.append((B.x + cx + rng.uniform(-2, 2), B.y + cy + rng.uniform(-1.5, 1.5), B.z + cz + rng.uniform(-1.5, 1.5),
                      rx * rng.uniform(0.93, 1.05), ry * rng.uniform(0.93, 1.05), ru, rd))
    n3 = _Noise3(rng, freq=0.07, n=7)
    n3b = _Noise3(rng, freq=0.21, n=5)
    n3c = _Noise3(rng, freq=0.5, n=6)

    def env_big(p):
        """overall umbrella: > 0 inside, ~1 at the lobe centres"""
        best = -9.0
        for cx, cy, cz, rx, ry, ru, rd in lobes:
            dz = p.z - cz
            rz = ru if dz > 0 else rd
            d2 = ((p.x - cx) / rx) ** 2 + ((p.y - cy) / ry) ** 2 + (dz / rz) ** 2
            best = max(best, 1.0 - d2)
        return best + 0.42 * n3(p.x, p.y, p.z)

    lo = Vector((B.x - 64, B.y - 28, B.z + 48))
    hi = Vector((B.x + 49, B.y + 28, B.z + 97))

    def rnd_box():
        return Vector((rng.uniform(lo.x, hi.x), rng.uniform(lo.y, hi.y), rng.uniform(lo.z, hi.z)))

    # foliage "puffs": flattened cloud-like pads, mostly in the outer shell of the umbrella, so the crown
    # reads as layered masses of light with gaps, a hollow, branch-filled interior and a bumpy outline
    puffs = []
    tries = 0
    tier0 = rng.uniform(0.0, 13.0)
    while len(puffs) < 260 and tries < 80000:
        tries += 1
        p = rnd_box()
        eb = env_big(p)
        if eb < -0.05 or (eb > 0.5 and rng.random() < 0.75):
            continue
        # large-scale gaps (sky shows through) and a loose horizontal layering of the pads
        gap = _sm(-0.45, 0.05, n3(p.x * 0.8 + 40.0, p.y * 0.8, p.z * 1.6))
        tier = 0.4 + 0.6 * math.cos(math.pi * (p.z - B.z - tier0) / 13.0) ** 2
        if rng.random() > gap * tier:
            continue
        rh = rng.uniform(3.5, 8.0) * (0.85 + 0.35 * _sm(0.0, 0.6, eb))
        puffs.append((p, rh, rh * rng.uniform(0.4, 0.62), eb))
    kdp = KDTree(len(puffs))
    for i, pf in enumerate(puffs):
        kdp.insert(pf[0], i)
    kdp.balance()
    RQ = max(pf[1] for pf in puffs) * 1.5

    top = axis(H0 + 8.0)

    def env(p):
        """foliage field: 1 at a puff centre, 0 on its surface, < 0 outside"""
        best = -1.3
        for co, i, d in kdp.find_range(p, RQ):
            c, rh, rv, _ = puffs[i]
            d2 = ((p.x - c.x) ** 2 + (p.y - c.y) ** 2) / (rh * rh) + ((p.z - c.z) / rv) ** 2
            if 1.0 - d2 > best:
                best = 1.0 - d2
        # carve the underside: an open vault above the limbs, lower towards the rim of the umbrella
        rh = math.hypot(p.x - top.x, (p.y - top.y) * 1.4)
        under = 65.5 - 0.32 * rh + 2.5 * n3(p.x * 2.0, p.y * 2.0, 0.0)
        if p.z < B.z + under:
            best -= (B.z + under - p.z) / 5.0
        return best + 0.22 * n3b(p.x, p.y, p.z) + 0.22 * n3c(p.x, p.y, p.z)

    # attractors
    att = []
    tries = 0
    while len(att) < 15000 and tries < 600000:
        tries += 1
        p = rnd_box()
        e = env(p)
        if e > 0.0 or (e > -0.6 and rng.random() < 0.06):     # a few outside: twigs poke out
            att.append(p)
        elif env_big(p) > 0.25 and rng.random() < 0.02:       # sparse inner branches
            att.append(p)

    # seeds: limb axis points (fixed)
    pos, par, fixed, frad = [], [], [], []
    for lb in limbs:
        rc0 = r_out(H0) - 1.4
        for s in [0.4 + 0.6 * i / 9 for i in range(10)]:
            c, _, _, _ = limb_sample(lb, s)
            pos.append(c)
            par.append(-1)
            fixed.append(True)
            frad.append(limb_rb(lb, s, rc0) + 0.8 * (1 - 0.7 * s))
    nfixed = len(pos)
    D, INFL, KILL = 1.05, 9.0, 1.7
    nchild = [0] * len(pos)
    alive = att
    for it in range(260):
        kd = KDTree(len(pos))
        for i, p in enumerate(pos):
            kd.insert(p, i)
        kd.balance()
        acc = {}
        survivors = []
        for p in alive:
            co, idx, dist = kd.find(p)
            if dist < KILL or nchild[idx] >= (12 if fixed[idx] else 4):
                continue
            survivors.append(p)
            if dist < INFL:
                d = (p - co) / dist
                if idx in acc:
                    acc[idx] += d
                else:
                    acc[idx] = d.copy()
        alive = survivors
        if not acc:
            break
        grown = 0
        for idx in sorted(acc):
            v = acc[idx]
            if v.length < 1e-3:
                continue
            v.normalize()
            v = (v + Vector((rng.uniform(-.2, .2), rng.uniform(-.2, .2), rng.uniform(-.1, .2)))).normalized()
            npos = pos[idx] + v * D
            pos.append(npos)
            par.append(idx)
            fixed.append(False)
            frad.append(0.0)
            nchild.append(0)
            nchild[idx] += 1
            grown += 1
        if not grown:
            break
    col_iters, col_left = it + 1, len(alive)

    nn = len(pos)
    children = [[] for _ in range(nn)]
    for i in range(nfixed, nn):
        children[par[i]].append(i)
    # pipe-model radii
    R_TIP, EXP = 0.055, 2.4
    rad = [0.0] * nn
    for i in range(nn - 1, nfixed - 1, -1):
        if not children[i]:
            rad[i] = R_TIP
        else:
            rad[i] = sum(rad[c] ** EXP for c in children[i]) ** (1.0 / EXP)
    for i in range(nfixed, nn):
        p = par[i]
        cap = 0.7 * frad[p] if fixed[p] else rad[p]
        rad[i] = min(rad[i], cap)
    # smooth growth paths
    for _ in range(3):
        newp = pos[:]
        for i in range(nfixed, nn):
            if children[i]:
                mc = max(children[i], key=lambda c: rad[c])
                newp[i] = pos[i] * 0.5 + (pos[par[i]] + pos[mc]) * 0.25
        pos = newp
    # extract chains and sweep tubes
    br = _MeshBuilder(Vector)
    stack = []
    for i in range(nfixed):
        for c in children[i]:
            stack.append((i, c))
    while stack:
        start, c = stack.pop()
        pts = [pos[start]]
        rr = [rad[c]]
        cur = c
        while True:
            pts.append(pos[cur])
            rr.append(rad[cur])
            ch = children[cur]
            if not ch:
                break
            mc = max(ch, key=lambda x: rad[x])
            for o in ch:
                if o != mc:
                    stack.append((cur, o))
            cur = mc
        if len(pts) < 2:
            continue
        r0 = max(rr)
        sides = 10 if r0 > 0.5 else 7 if r0 > 0.2 else 5 if r0 > 0.09 else 4
        if len(pts) == 2:
            pts.insert(1, pts[0].lerp(pts[1], 0.5))
            rr.insert(1, rr[1])
        br.tube(pts, rr, sides, flute=0.04 if r0 > 0.3 else 0.0, phase=rng.uniform(0, 6), cap_start=False)
    branch_obj = br.to_object(bpy, "Erdtree_Branches", bark, root_coll)
    branch_tris = br.ntris()

    # ---------------- foliage points
    rng = random.Random(seed * 1009 + 2)
    variants, var_coll = _leaf_variants(bpy, rng, leaf_mat, Vector, Matrix)
    leaf_pts = []

    def rrot():
        return (rng.uniform(-math.pi, math.pi), rng.uniform(-math.pi, math.pi), rng.uniform(-math.pi, math.pi))

    def glow_of(e, p):
        eb = env_big(p)
        g = 0.12 + 1.2 * _sm(-0.3, 0.8, e) ** 1.4 + 1.3 * _sm(0.0, 0.8, eb) ** 1.5  # brighter in pads & core
        g *= 0.4 + 1.2 * _sm(-0.6, 0.6, n3b(p.x * 0.9 + 7.0, p.y * 0.9, p.z * 0.9))   # bright clumps
        if rng.random() < 0.04:
            g *= 2.5                                   # scattered hot pockets of light
        return max(0.12, g)

    def hang_rot():
        return (rng.uniform(-.3, .3), rng.uniform(-.3, .3), rng.uniform(-math.pi, math.pi))

    for i in range(nfixed, nn):
        if rad[i] > 0.16:
            continue
        p = pos[i]
        e = env(p)
        if e > 0.3:
            k = rng.choice((3, 4, 5, 6))
        elif e > 0.0:
            k = rng.choice((2, 3, 3, 4))
        elif e > -0.35:
            k = rng.choice((0, 0, 1, 2))
        else:
            k = 1 if rng.random() < 0.12 else 0
        rim = 1.0 - _sm(-0.15, 0.3, env_big(p))           # 1 at the outer silhouette of the umbrella
        if e < 0.0 and rng.random() < 0.75 * rim:
            k += rng.choice((1, 2, 2, 3))                  # feathery rim: twigs out there carry wisps
        for _ in range(k):
            q = p + Vector((rng.gauss(0, 0.9), rng.gauss(0, 0.9), rng.gauss(0, 0.7)))
            eq = env(q)
            if eq < -0.1 and rng.random() < 0.65:
                # sparse wispy edge: single leaves / small sprigs
                leaf_pts.append((q, 5, rrot(), rng.uniform(0.9, 1.5), glow_of(eq, q), rng.random()))
                continue
            sc = rng.uniform(0.75, 1.2) * (0.75 + 0.35 * _sm(-0.2, 0.4, eq))
            leaf_pts.append((q, rng.randrange(4), rrot(), sc, glow_of(eq, q), rng.random()))
        # hanging streamers trailing from the undersides of the pads
        if -0.6 < e < 0.35 and rng.random() < 0.25:
            co, j, d = kdp.find(p)
            if p.z < co.z - 0.25 * puffs[j][2] or rng.random() < 0.15:
                leaf_pts.append((p, 4, hang_rot(), rng.uniform(1.0, 1.8), glow_of(e, p), rng.random()))
    # filler: dense, bright clusters inside the pads (the twigs alone leave them too airy)
    nfill = 0
    tries = 0
    while nfill < 30000 and tries < 900000:
        tries += 1
        p = rnd_box()
        e = env(p)
        if e > -0.25 and rng.random() < _sm(-0.25, 0.7, e) ** 1.4 * (0.3 + 0.7 * _sm(-0.2, 0.45, env_big(p))):
            # soft density falloff to the edge of each pad, and thinner, see-through pads on the rim
            leaf_pts.append((p, rng.randrange(4), rrot(), rng.uniform(1.0, 1.7), glow_of(e, p), rng.random()))
            nfill += 1
        elif e > -0.9 and rng.random() < 0.3:              # wisps around the pads, mostly on the rim
            eb = env_big(p)
            if eb < -0.3 or rng.random() > 0.13 + 0.7 * (1.0 - _sm(-0.15, 0.3, eb)):
                continue
            leaf_pts.append((p, rng.choice((4, 5, 5)), hang_rot() if rng.random() < 0.5 else rrot(),
                             rng.uniform(0.9, 1.5), glow_of(e, p), rng.random()))
    # hue follows brightness (dim leaves deeper amber, hot ones paler gold), with per-leaf jitter
    leaf_pts = [(q, i, r, sc, g, min(1.0, 0.08 + 0.3 * min(g, 2.0) + 0.42 * h)) for q, i, r, sc, g, h in leaf_pts]
    ng = _instancer_group(bpy, var_coll)
    leaves_obj = _points_object(bpy, "Erdtree_Leaves", leaf_pts, root_coll, ng)

    # ---------------- floating motes below the crown (static)
    rng = random.Random(seed * 1009 + 3)
    mote_var = _leaf_variants_mote(bpy, variants, mote_mat)
    mote_coll = bpy.data.collections.new("erdtree_mote_variants")
    mote_coll.objects.link(mote_var)
    ng2 = _instancer_group(bpy, mote_coll)
    motes = []
    drift = _Noise3(rng, freq=0.05, n=4)
    while len(motes) < 1800:
        z = B.z + 58.0 * (1.0 - rng.random() ** 2.2) + 2.0
        x = B.x + rng.uniform(-62, 46)
        y = B.y + rng.uniform(-30, 30)
        p = Vector((x, y, z))
        # denser under the crown, along drifting streams
        dens = 0.25 + 0.75 * max(0.0, drift(x, y, z * 0.5))
        dens *= 0.15 + 0.85 * _sm(15, 55, z - B.z)
        if (Vector((x, y, 0)) - Vector((B.x, B.y, 0))).length < 9.0 and z < B.z + 45:
            continue  # not inside the trunk
        if rng.random() < dens:
            motes.append((p, 0, rrot(), rng.uniform(0.35, 0.75), rng.uniform(0.6, 1.3), rng.random()))
    motes_obj = _points_object(bpy, "Erdtree_Motes", motes, root_coll, ng2)

    objs = [trunk_obj, branch_obj, leaves_obj, motes_obj]
    for ob in objs:
        ob["erdtree_seed"] = seed
    stats = dict(col_iters=col_iters, col_left=col_left, trunk_tris=trunk_tris, branch_tris=branch_tris, branch_nodes=nn - nfixed,
                 leaf_instances=len(leaf_pts), mote_instances=len(motes),
                 variant_tris=sum(sum(len(p.vertices) - 2 for p in v.data.polygons) for v in variants + [mote_var]))
    root_coll["erdtree_stats"] = str(stats)
    build_erdtree.last_stats = stats
    return objs


def _leaf_variants_mote(bpy, variants, mat):
    """Copy of the single-leaf variant with the mote material."""
    src = variants[-1]
    me = src.data.copy()
    me.name = "erdtree_mote_leaf"
    me.materials.clear()
    me.materials.append(mat)
    return bpy.data.objects.new("erdtree_motevar_0", me)
