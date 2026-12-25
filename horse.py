"""The spirit horse of the ride: a CC0 horse (OpenGameArt "Rigged Horse", model by Lyndon Daniels) with an original look.

Silver coat, strand mane with a faint blue light, small crystal antlers, bridle, reins and saddle. The horse stands at
the origin of the empty `horse`, facing -Y, hooves on z = 0, in metres. pose() moves it: phase counts strides.
"""
import math
import random
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "assets" / "horse" / "riggedHorse.blend"
URL = "https://opengameart.org/sites/default/files/riggedHorse.blend"
SIZE = 20194164
S = 0.2                                     # model units -> metres
SEAT = (0.0, 0.20, 1.74)                    # where the rider sits
BIT = (0.0, -1.44, 1.35)
ROOT = "Bone"
NECK, HEAD = "Bone.001", "Bone.002"
LEGS = {"FL": ["Bone_L", "Bone_L.001", "Bone_L.002"], "FR": ["Bone_R", "Bone_R.001", "Bone_R.002"],
        "HL": ["Bone_L.003", "Bone_L.004", "Bone_L.005"], "HR": ["Bone_R.003", "Bone_R.004", "Bone_R.005"]}
TAIL = ["Bone.003", "Bone.004"]


def fetch():
    if SRC.exists() and SRC.stat().st_size == SIZE:
        return
    SRC.parent.mkdir(parents=True, exist_ok=True)
    tmp = SRC.with_suffix(".part")
    for _ in range(5):
        have = tmp.stat().st_size if tmp.exists() else 0
        if have >= SIZE:
            break
        q = urllib.request.Request(URL, headers={"User-Agent": "beatedit-assets/1.0", "Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(q, timeout=60) as r, open(tmp, "ab" if r.status == 206 else "wb") as f:
                while b := r.read(1 << 18):
                    f.write(b)
        except OSError as e:
            print("horse download interrupted, continuing:", e)
    if tmp.stat().st_size != SIZE:
        raise SystemExit("could not download the horse model")
    tmp.replace(SRC)


# ------------------------------------------------------------------ materials
def _nodes(bpy, name):
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    return m, nt, nt.nodes["Principled BSDF"]


def _img(bpy, nt, key, data=False):
    n = nt.nodes.new("ShaderNodeTexImage")
    n.image = next(i for i in bpy.data.images if i.name.startswith(key))
    n.image.colorspace_settings.name = "Non-Color" if data else "sRGB"
    return n


def coat(bpy):
    """Dapple silver: the horse's own markings without their brown, brighter, with a velvet sheen."""
    m, nt, b = _nodes(bpy, "horse_coat")
    L = nt.links.new
    tx = _img(bpy, nt, "HorseMain4k00.png")
    bw = nt.nodes.new("ShaderNodeRGBToBW")
    L(tx.outputs[0], bw.inputs[0])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    e = ramp.color_ramp.elements
    e[0].position, e[0].color = .02, (.035, .040, .050, 1)
    e[1].position, e[1].color = .42, (.56, .58, .62, 1)
    e.new(.14).color = (.20, .215, .24, 1)
    L(bw.outputs[0], ramp.inputs[0])
    tc = nt.nodes.new("ShaderNodeTexCoord")
    v = nt.nodes.new("ShaderNodeTexVoronoi")          # dapples
    v.feature, v.inputs["Scale"].default_value = "SMOOTH_F1", 3.4
    L(tc.outputs["Object"], v.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = .1, .75
    mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = 1.12, .72
    L(v.outputs["Distance"], mr.inputs["Value"])
    hair = nt.nodes.new("ShaderNodeTexNoise")          # fine short hair, stretched along the body
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (95, 9, 38)
    L(tc.outputs["Object"], mp.inputs["Vector"])
    L(mp.outputs[0], hair.inputs["Vector"])
    hair.inputs["Detail"].default_value = 5
    hr = nt.nodes.new("ShaderNodeMapRange")
    hr.inputs["To Min"].default_value, hr.inputs["To Max"].default_value = .55, 1.4
    L(hair.outputs[0], hr.inputs["Value"])
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    L(mr.outputs[0], mul.inputs[0])
    L(hr.outputs[0], mul.inputs[1])
    mx = nt.nodes.new("ShaderNodeVectorMath")
    mx.operation = "SCALE"
    L(ramp.outputs[0], mx.inputs[0])
    L(mul.outputs[0], mx.inputs["Scale"])
    L(mx.outputs[0], b.inputs["Base Color"])
    nm, nx = nt.nodes.new("ShaderNodeNormalMap"), _img(bpy, nt, "HorseMain4k00Norm", True)
    nm.inputs["Strength"].default_value = .8
    L(nx.outputs[0], nm.inputs["Color"])
    bp = nt.nodes.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value, bp.inputs["Distance"].default_value = .35, .02
    L(hair.outputs[0], bp.inputs["Height"])
    L(nm.outputs[0], bp.inputs["Normal"])
    L(bp.outputs[0], b.inputs["Normal"])
    b.inputs["Roughness"].default_value = .52
    b.inputs["Sheen Weight"].default_value, b.inputs["Sheen Roughness"].default_value = .35, .4
    b.inputs["Sheen Tint"].default_value = (.75, .87, 1, 1)
    return m


def mane_mat(bpy):
    """Strand hair, dark silver at the root, a cold light running to the tips."""
    m = bpy.data.materials.new("horse_mane")
    nt = m.node_tree
    nt.nodes.clear()
    out, h = nt.nodes.new("ShaderNodeOutputMaterial"), nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    h.parametrization = "COLOR"
    h.inputs["Color"].default_value = (.13, .155, .20, 1)
    h.inputs["Roughness"].default_value, h.inputs["Radial Roughness"].default_value = .28, .5
    hi, r = nt.nodes.new("ShaderNodeHairInfo"), nt.nodes.new("ShaderNodeMapRange")
    r.inputs["From Min"].default_value, r.inputs["To Max"].default_value = .55, .30
    nt.links.new(hi.outputs["Intercept"], r.inputs["Value"])
    em, add = nt.nodes.new("ShaderNodeEmission"), nt.nodes.new("ShaderNodeAddShader")
    em.inputs["Color"].default_value = (.16, .48, 1, 1)
    nt.links.new(r.outputs[0], em.inputs["Strength"])
    nt.links.new(h.outputs[0], add.inputs[0])
    nt.links.new(em.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs["Surface"])
    return m


def simple(bpy, name, col, rough, metal=0.0, emit=0.0, bump=0.0):
    m, nt, b = _nodes(bpy, name)
    b.inputs["Base Color"].default_value = (*col, 1)
    b.inputs["Roughness"].default_value, b.inputs["Metallic"].default_value = rough, metal
    if emit:
        b.inputs["Emission Color"].default_value, b.inputs["Emission Strength"].default_value = (.25, .55, 1, 1), emit
    if bump:
        n, p = nt.nodes.new("ShaderNodeTexNoise"), nt.nodes.new("ShaderNodeBump")
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = 140, 6
        p.inputs["Strength"].default_value, p.inputs["Distance"].default_value = bump, .002
        nt.links.new(n.outputs[0], p.inputs["Height"])
        nt.links.new(p.outputs[0], b.inputs["Normal"])
    return m


# ------------------------------------------------------------------ building
def _tube(bpy, name, pts, rad, mat, parent=None, flat=1.0):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions, cu.bevel_depth, cu.bevel_resolution, cu.use_fill_caps = "3D", 1.0, 3, True
    sp = cu.splines.new("POLY")
    sp.points.add(len(pts) - 1)
    for p, q, r in zip(sp.points, pts, rad if hasattr(rad, "__len__") else [rad] * len(pts)):
        p.co, p.radius = (*q, 1), r
    o = bpy.data.objects.new(name, cu)
    cu.materials.append(mat)
    bpy.context.scene.collection.objects.link(o)
    o.parent = parent
    return o


class Horse:
    pass


def build(bpy):
    from mathutils import Matrix, Vector
    from mathutils.bvhtree import BVHTree
    fetch()
    with bpy.data.libraries.load(str(SRC)) as (a, b):
        names = ["Armature", "Plane", "Sphere", "Sphere.002"]
        b.objects = list(names)
        b.images = [i for i in a.images if i.startswith("HorseMain4k")]
    ob = dict(zip(names, b.objects))              # their names may have changed on the way in
    H = Horse()
    link = bpy.context.scene.collection.objects.link
    H.root = bpy.data.objects.new("horse", None)
    link(H.root)
    body, arm = ob["Plane"], ob["Armature"]
    base = min(v.co.z for v in body.data.vertices)
    fit = Matrix.Scale(S, 4) @ Matrix.Translation((0, 0, -base))
    H.fit = bpy.data.objects.new("horse_fit", None)
    link(H.fit)
    H.fit.parent, H.fit.matrix_basis = H.root, fit
    H.arm, H.loc0 = arm, H.fit.location.z
    for n, o in ob.items():
        link(o)
    arm.parent = H.fit
    arm.hide_render = True
    if body.parent != arm:
        body.parent = H.fit
    for p in body.data.polygons:
        p.use_smooth = True
    sub = body.modifiers.new("smooth", "SUBSURF")
    sub.levels = sub.render_levels = 2
    body.data.materials.clear()
    body.data.materials.append(coat(bpy))
    H.body = body
    bpy.context.view_layer.update()

    def on_bone(o, bone):
        """Keep the object where it is and let the bone carry it."""
        w = o.matrix_world.copy()
        o.parent, o.parent_type, o.parent_bone = arm, "BONE", bone
        bpy.context.view_layer.update()
        o.matrix_world = w
        bpy.context.view_layer.update()
    H.on_bone = on_bone
    eye = simple(bpy, "horse_eye", (.01, .02, .035), .05, emit=.5)
    for n in ("Sphere", "Sphere.002"):
        ob[n].parent = H.fit
        ob[n].data.materials.clear()
        ob[n].data.materials.append(eye)
        bpy.context.view_layer.update()
        on_bone(ob[n], HEAD)

    # surface of the standing horse, in metres
    mw = body.matrix_world
    tree = BVHTree.FromPolygons([mw @ v.co for v in body.data.vertices], [tuple(p.vertices) for p in body.data.polygons])

    def top(y, x=0.0):
        h = tree.ray_cast(Vector((x, y, 4)), Vector((0, 0, -1)))
        return h[0] if h[0] else Vector((x, y, 1.7))
    H.top, H.tree = top, tree

    # ---- mane: strands along the crest from the forehead to the withers, falling to the right, stirred by wind.
    # the crest line follows neck and body: each strand is carried by a mix of the two bones through shape keys in pose()
    rnd = random.Random(5)
    H.strands = []
    y0, y1 = -1.33, -.52
    for i in range(8200):
        u = rnd.random()
        y = y0 + (y1 - y0) * u
        side = rnd.gauss(.004, .011)
        r = top(y, side)
        ln = (.17 + .25 * math.sin(math.pi * min(1, u * 1.15 + .12)) ** .8) * rnd.uniform(.65, 1.15)
        clump = round(u * 46) + round(rnd.gauss(0, .35))
        H.strands.append((r, ln, u, side, clump * 1.7, rnd.random(), rnd.gauss(0, 1), rnd.gauss(0, 1)))
    n, k = len(H.strands), 9
    cd = bpy.data.hair_curves.new("mane")
    cd.add_curves([k] * n)
    rad = cd.attributes.get("radius") or cd.attributes.new("radius", "FLOAT", "POINT")
    rad.data.foreach_set("value", [.00042 * (1 - .75 * j / (k - 1)) for _ in range(n) for j in range(k)])
    H.mane = bpy.data.objects.new("mane", cd)
    cd.materials.append(mane_mat(bpy))
    link(H.mane)
    H.mane.parent = H.root
    H.k = k

    # ---- antlers: two short crystal beams with tines
    ice = simple(bpy, "horse_antler", (.62, .74, .86), .22, emit=.10, bump=.5)
    for s in (-1, 1):
        a0 = top(-1.36, .035 * s) + Vector((0, 0, -.008))
        beam = [a0 + Vector((s * (.05 * t + .10 * t * t), .10 * t - .02 * t * t, .05 * t + .19 * t ** 1.3)) for t in [j / 12 for j in range(13)]]
        o = _tube(bpy, f"antler_{s}", beam, [.0115 * (1 - .82 * j / 12) for j in range(13)], ice)
        on_bone(o, NECK)
        for j, (dx, dy, dz) in ((4, (.02, -.075, .06)), (8, (.05, -.05, .05))):
            t = [beam[j] + Vector((s * dx, dy, dz)) * (q / 6) + Vector((0, 0, .012)) * (q / 6) ** 2 for q in range(7)]
            on_bone(_tube(bpy, f"tine_{s}_{j}", t, [.0070 * (1 - .85 * q / 6) for q in range(7)], ice), NECK)

    # ---- saddle: a dark leather seat and pommel laid over the back, red cloth under it
    H.leather = simple(bpy, "horse_leather", (.045, .022, .012), .42, bump=.6)
    H.brass = simple(bpy, "horse_brass", (.55, .36, .13), .33, metal=1.0, bump=.3)
    cloth = simple(bpy, "horse_blanket", (.16, .018, .022), .9, bump=1.0)

    def drape(name, ya, yb, half, off, mat, lift=lambda a, b: 0.0):
        import bmesh
        bm, nu, nv = bmesh.new(), 28, 40
        rows = []
        for a in range(nu + 1):
            y, row = ya + (yb - ya) * a / nu, []
            c = Vector((0, y, 1.25))
            for q in range(nv + 1):
                th = half * (2 * q / nv - 1)
                d = Vector((math.sin(th), 0, math.cos(th)))
                h = tree.ray_cast(c + d * 1.5, -d)[0] or c + d * .4
                row.append(bm.verts.new(h + d * (off + lift(a / nu, abs(2 * q / nv - 1)))))
            rows.append(row)
        for a in range(nu):
            for q in range(nv):
                bm.faces.new((rows[a][q], rows[a][q + 1], rows[a + 1][q + 1], rows[a + 1][q]))
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        for p in me.polygons:
            p.use_smooth = True
        o = bpy.data.objects.new(name, me)
        me.materials.append(mat)
        link(o)
        sd = o.modifiers.new("thick", "SOLIDIFY")
        sd.thickness = .010
        on_bone(o, ROOT)
        return o
    drape("saddle_cloth", -.47, .62, 1.55, .010, cloth)
    drape("saddle", -.36, .50, 1.05, .024, H.leather,
          lambda a, b: (.075 * max(0, 1 - a / .16) ** 1.5 + .06 * max(0, (a - .84) / .16) ** 1.5) * (1 - b * b))
    # ---- tail: long strands from the dock, carried by the first tail bone
    H.tail = []
    dock = arm.matrix_world @ arm.pose.bones[TAIL[0]].tail
    for i in range(3200):
        a, r0 = rnd.uniform(0, 2 * math.pi), .034 * math.sqrt(rnd.random())
        p = dock + Vector((r0 * math.cos(a), -.07 * rnd.random() - .02, r0 * math.sin(a)))
        H.tail.append((p, rnd.uniform(.62, 1.0), math.cos(a), round(rnd.random() * 26) * 1.9, rnd.gauss(0, 1), rnd.gauss(0, 1)))
    cd = bpy.data.hair_curves.new("tail")
    cd.add_curves([12] * len(H.tail))
    rad = cd.attributes.get("radius") or cd.attributes.new("radius", "FLOAT", "POINT")
    rad.data.foreach_set("value", [.00055 * (1 - .7 * j / 11) for _ in H.tail for j in range(12)])
    H.tail_ob = bpy.data.objects.new("tail", cd)
    cd.materials.append(H.mane.data.materials[0])
    link(H.tail_ob)
    H.tail_ob.parent = H.root
    H.tail0 = arm.pose.bones[TAIL[0]].matrix.copy()
    H.update = bpy.context.view_layer.update
    H.Vector, H.Matrix = Vector, Matrix
    H.rest = {pb.name: arm.matrix_world.to_3x3().normalized().inverted() for pb in arm.pose.bones}
    H.neck0, H.root0 = arm.pose.bones[NECK].matrix.copy(), arm.pose.bones[ROOT].matrix.copy()
    H.fit0 = arm.matrix_world.copy()
    # bridle: straps around the head, found by casting rays at the head in planes along it
    b0 = arm.matrix_world @ arm.pose.bones[HEAD].head
    b1 = arm.matrix_world @ arm.pose.bones[HEAD].tail
    ax = (b1 - b0).normalized()
    up = Vector((1, 0, 0)).cross(ax).normalized()
    for t, nme in ((.30, "brow"), (.86, "nose")):
        c, ring = b0.lerp(b1, t), []
        for q in range(41):
            th = 2 * math.pi * q / 40
            d = Vector((1, 0, 0)) * math.sin(th) + up * math.cos(th)
            h = tree.ray_cast(c + d * .6, -d)[0]
            ring.append((h if h else c + d * .12) + d * .004)
        on_bone(_tube(bpy, "bridle_" + nme, ring, .0065, H.leather), HEAD)
    H.bits = []
    for s in (-1, 1):
        c = b0.lerp(b1, .92)
        h = tree.ray_cast(c + Vector((s * .6, 0, 0)), Vector((-s, 0, 0)))[0] or c + Vector((s * .08, 0, 0))
        e = bpy.data.objects.new(f"bit_{s}", None)
        link(e)
        e.location = h
        bpy.context.view_layer.update()
        on_bone(e, HEAD)
        H.bits.append(e)
        cheek = []
        for q in range(9):
            p = c.lerp(b0.lerp(b1, .22), q / 8)
            g = tree.ray_cast(p + Vector((s * .6, 0, 0)), Vector((-s, 0, 0)))[0]
            if g:
                cheek.append(g + Vector((s * .004, 0, 0)))
        on_bone(_tube(bpy, f"cheek_{s}", cheek, .006, H.leather), HEAD)
    # reins: rebuilt every frame between bit and hand
    H.reins = [_tube(bpy, f"rein_{s}", [(0, 0, 0)] * 24, .0055, H.leather, H.root) for s in (-1, 1)]
    return H


# ------------------------------------------------------------------ motion
def _bone(H, name, ang, axis=(1, 0, 0)):
    """Rotate a bone by ang (radians) about an axis of the horse's own space, relative to its rest pose."""
    pb = H.arm.pose.bones[name]
    r = pb.bone.matrix_local.to_3x3()
    a = (H.arm.matrix_basis.to_3x3().normalized().inverted() @ H.Vector(axis)).normalized()
    M = r.inverted() @ H.Matrix.Rotation(ang, 3, a) @ r
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = M.to_quaternion()


def gait(ph, run):
    """Leg angles (hip, knee, foot) per leg and body motion for a stride phase; run 0 = standing, .35 walk, 1 gallop."""
    two = 2 * math.pi
    out = {}
    order = {"HL": .00, "HR": .12, "FL": .45, "FR": .60} if run > .6 else {"HL": .0, "FL": .25, "HR": .5, "FR": .75}
    sw = 40 * run if run > .6 else 48 * run
    for leg, o in order.items():
        p = two * (ph + o)
        swing = math.sin(p)
        fold = max(0, math.cos(p)) ** 1.3                 # leg lifted while it moves forward
        hip = -sw * swing - (4 * run)
        if leg[0] == "F":
            out[leg] = (hip, 75 * run * fold, 55 * run * fold)
        else:
            out[leg] = (hip * .85, -38 * run * fold, 62 * run * fold)
    body = math.sin(two * (ph + .16))
    return out, body * run, math.sin(two * (ph + .36)) * run


def pose(H, ph, run=1.0, neck_yaw=0.0, wind=1.0, t=0.0, dip=0.0):
    """Set the horse for one frame. Returns the strand positions of mane and tail for set_strands()."""
    legs, b, n = gait(ph, run)
    pitch, rise = math.radians(4.2) * b, .062 * b
    H.fit.rotation_euler[0] = -pitch
    H.fit.location.z = H.loc0 + rise
    rad = math.radians
    _bone(H, ROOT, 0)
    _bone(H, NECK, rad(8.5 * n + 7 * run + dip))
    pb = H.arm.pose.bones[NECK]
    q0 = pb.rotation_quaternion.copy()
    _bone(H, NECK, rad(neck_yaw), (0, 0, 1))
    pb.rotation_quaternion = pb.rotation_quaternion @ q0
    _bone(H, HEAD, rad(-7 * n - 10 * run))
    flick = 6 * math.sin(t * 2.1) + 4 * math.sin(t * 5.3)
    _bone(H, "Bone.001_L", rad(-14 * run + flick))
    _bone(H, "Bone.001_R", rad(-14 * run - flick * .6))
    for leg, (a, k, f) in legs.items():
        for bn, ang in zip(LEGS[leg], (a, k, f)):
            _bone(H, bn, rad(ang))
    _bone(H, TAIL[0], rad(38 * run + 6 * b))
    _bone(H, TAIL[1], rad(26 * run + 9 * math.sin(2 * math.pi * ph - 1.2) * run))
    H.update()
    return _mane(H, ph, run, wind, t)


def _mane(H, ph, run, wind, t):
    """Move every strand with the neck under it and let it lag, lift and wave in the wind."""
    pbN, pbR = H.arm.pose.bones[NECK], H.arm.pose.bones[ROOT]
    W = H.root.matrix_world.inverted() @ H.arm.matrix_world          # everything here is in the horse's own frame
    inv = H.fit0.inverted()
    MN = W @ pbN.matrix @ H.neck0.inverted() @ inv
    MR = W @ pbR.matrix @ H.root0.inverted() @ inv
    V, co = H.Vector, []
    back = wind * (.35 + .65 * run)
    bounce = math.sin(2 * math.pi * (ph + .05)) * run
    for r, ln, u, side, clump, rn, g1, g2 in H.strands:
        over = -1 if rn < .30 else 1                                  # a third of it falls to the near side
        wN = max(0.0, min(1.0, (1 - u) / .72))
        wN = wN * wN * (3 - 2 * wN)
        w = math.sin(clump * 2.3) * .5 + g1 * .10
        wave = math.sin(t * 7.5 + clump * .9 + u * 5)
        prev, step = r.copy(), ln / (H.k - 1)
        d = V((over * (.30 + w * .3) + side * 9, .10, 1.25)).normalized()       # leaves the crest upwards, then falls over
        for j in range(H.k):
            s = j / (H.k - 1)
            p = MN @ prev if wN > .999 else (MN @ prev) * wN + (MR @ prev) * (1 - wN)
            co.extend(p)
            fall = V((over * (.75 + .35 * w), back * (1.25 + .3 * wave) + .05 * g2, -1.15 + back * (.95 + .25 * wave) + .35 * bounce * s))
            d = (d * (1 - .34) + fall.normalized() * .34 + V((.05 * wave * s, 0, .05 * math.sin(t * 11 + clump) * s * back))).normalized()
            prev = prev + d * step
    out = [co]
    MT, co = W @ H.arm.pose.bones[TAIL[0]].matrix @ H.tail0.inverted() @ inv, []
    RT = MT.to_3x3()
    lift = back * .9 + .25 * bounce
    for p, ln, cx, clump, g1, g2 in H.tail:
        p, d = MT @ p, (RT @ V((0, 1, -.25))).normalized()
        sway = .16 * math.sin(t * 3.1 + clump * .3) + .10 * math.sin(t * 6.7 + clump)
        co.extend(p)
        for j in range(1, 12):
            s = j / 11
            fall = V((sway * s + .16 * cx * (1 - s) + .05 * g1, .25 + 1.6 * lift * (1 - .45 * s), -1.25 + .12 * g2 + .3 * math.sin(clump + t * 5) * s * run))
            d = (d * .62 + (RT @ fall.normalized()) * .38).normalized()
            p = p + d * (ln / 11)
            co.extend(p)
    return out + [co]


def set_strands(H, now, vel=None):
    """Write strand positions (and their speed in m/s, for motion blur)."""
    for o, a, v in zip((H.mane, H.tail_ob), now, vel or (None, None)):
        o.data.attributes["position"].data.foreach_set("vector", a)
        if v is not None:
            at = o.data.attributes.get("velocity") or o.data.attributes.new("velocity", "FLOAT_VECTOR", "POINT")
            at.data.foreach_set("vector", v)
        o.data.update_tag()


def reins(H, hands):
    """Leather from the bit through each fist (positions in the horse's frame), hanging a little."""
    inv = H.root.matrix_world.inverted()
    for cu, e, h in zip(H.reins, H.bits, hands):
        a, b = inv @ e.matrix_world.translation, H.Vector(h)
        pts = cu.data.splines[0].points
        for i, p in enumerate(pts):
            s = i / (len(pts) - 1)
            q = a.lerp(b, s) + H.Vector((.10 * (1 if a.x > 0 else -1), .0, -.30)) * (4 * s * (1 - s)) + H.Vector((0, 0, .012 * math.sin(s * 9 + a.z * 40)))
            p.co = (*q, 1)
        cu.data.update_tag()


def dissolve(bpy, mats):
    """Give materials a way to form out of blue light: returns the value sockets (0 = not there, 1 = solid)."""
    socks = []
    for m in mats:
        nt = m.node_tree
        out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
        src = out.inputs["Surface"].links[0].from_socket
        N, L = nt.nodes.new, nt.links.new
        val, geo, noi = N("ShaderNodeValue"), N("ShaderNodeNewGeometry"), N("ShaderNodeTexNoise")
        noi.inputs["Scale"].default_value, noi.inputs["Detail"].default_value = 5.5, 6
        L(geo.outputs["Position"], noi.inputs["Vector"])
        rng = N("ShaderNodeMapRange")                       # noise .25-.75 -> 0-1
        rng.inputs["From Min"].default_value, rng.inputs["From Max"].default_value = .27, .73
        L(noi.outputs[0], rng.inputs["Value"])
        sub, solid, edge = N("ShaderNodeMath"), N("ShaderNodeMapRange"), N("ShaderNodeMapRange")
        sub.operation = "SUBTRACT"
        L(val.outputs[0], sub.inputs[0])
        L(rng.outputs[0], sub.inputs[1])
        solid.inputs["From Min"].default_value, solid.inputs["From Max"].default_value = 0, .02
        edge.inputs["From Min"].default_value, edge.inputs["From Max"].default_value = .22, 0
        L(sub.outputs[0], solid.inputs["Value"])
        L(sub.outputs[0], edge.inputs["Value"])
        em, tr, add, mix, st = N("ShaderNodeEmission"), N("ShaderNodeBsdfTransparent"), N("ShaderNodeAddShader"), N("ShaderNodeMixShader"), N("ShaderNodeMath")
        em.inputs["Color"].default_value = (.12, .42, 1, 1)
        st.operation = "MULTIPLY"
        st.inputs[1].default_value = 7.0
        L(edge.outputs[0], st.inputs[0])
        L(st.outputs[0], em.inputs["Strength"])
        L(src, add.inputs[0])
        L(em.outputs[0], add.inputs[1])
        L(solid.outputs[0], mix.inputs[0])
        L(tr.outputs[0], mix.inputs[1])
        L(add.outputs[0], mix.inputs[2])
        L(mix.outputs[0], out.inputs["Surface"])
        socks.append(val.outputs[0])
    return socks
