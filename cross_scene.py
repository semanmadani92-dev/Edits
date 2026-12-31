"""A crucifixion at sunset: one still, seen from below against the light.

python3 cross_scene.py --assets DIR --out PIC.png [--width 540] [--samples 64] [--clay] [--close]

DIR holds the free (CC0) files: Blender's human base meshes, a Poly Haven sky,
wood, ground and boulder. They are downloaded, not kept in this repo.
"""
import argparse
import glob
import math
import random
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector, noise
from mathutils.bvhtree import BVHTree

ap = argparse.ArgumentParser()
ap.add_argument("--assets", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--width", type=int, default=540)
ap.add_argument("--samples", type=int, default=64)
ap.add_argument("--clay", action="store_true", help="grey, evenly lit: to check the pose")
ap.add_argument("--close", action="store_true", help="camera on the upper body")
A = ap.parse_args(sys.argv[1:])
D = A.assets
random.seed(4)
V = Vector

FEET = 1.45                     # height of his feet above the ground
BEAM = FEET + 1.50              # height of the cross-beam
WOOD_Y = 0.135                  # front face of the wood; he faces -Y

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.preferences.addon_enable(module="io_scene_gltf2")
sc = bpy.context.scene


def link(o):
    sc.collection.objects.link(o)
    return o


def mesh(name, verts, faces, mat=None, smooth=True):
    m = bpy.data.meshes.new(name)
    m.from_pydata([tuple(v) for v in verts], [], faces)
    m.update()
    if smooth:
        m.polygons.foreach_set("use_smooth", [True] * len(m.polygons))
    if mat:
        m.materials.append(mat)
    return link(bpy.data.objects.new(name, m))


def strands(name, lines, radius, mat, taper=True):
    """Many thin tubes in one curve object."""
    c = bpy.data.curves.new(name, "CURVE")
    c.dimensions = "3D"
    c.bevel_depth = radius
    c.bevel_resolution = 1
    for pts in lines:
        s = c.splines.new("POLY")
        s.points.add(len(pts) - 1)
        for i, p in enumerate(pts):
            s.points[i].co = (*p, 1)
            s.points[i].radius = (1 - .75 * i / (len(pts) - 1)) if taper else 1
        s.use_smooth = True
    c.materials.append(mat)
    return link(bpy.data.objects.new(name, c))


# ---------------------------------------------------------------- materials
def material(name, col=(.5, .5, .5), rough=.6, **kw):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*col, 1)
    b.inputs["Roughness"].default_value = rough
    for k, v in kw.items():
        b.inputs[k.replace("_", " ")].default_value = v
    return m


def textured(name, stem, scale, dark=1.0, bump=.5, sat=.75):
    m = material(name)
    n, l = m.node_tree.nodes, m.node_tree.links
    b = n["Principled BSDF"]
    tc = n.new("ShaderNodeTexCoord")
    mp = n.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = scale
    l.new(tc.outputs["Object"], mp.inputs[0])

    def img(kind, colour=False):
        t = n.new("ShaderNodeTexImage")
        t.image = bpy.data.images.load(f"{D}/tex/{stem}_{kind}.jpg")
        t.image.colorspace_settings.name = "sRGB" if colour else "Non-Color"
        t.projection = "BOX"
        t.projection_blend = .3
        l.new(mp.outputs[0], t.inputs[0])
        return t
    h = n.new("ShaderNodeHueSaturation")
    h.inputs["Value"].default_value = dark
    h.inputs["Saturation"].default_value = sat
    l.new(img("diffuse", True).outputs[0], h.inputs["Color"])
    l.new(h.outputs[0], b.inputs["Base Color"])
    l.new(img("rough").outputs[0], b.inputs["Roughness"])
    bp = n.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = bump
    bp.inputs["Distance"].default_value = .02
    l.new(img("displacement").outputs[0], bp.inputs["Height"])
    l.new(bp.outputs[0], b.inputs["Normal"])
    return m


SKIN = material("skin", (.36, .19, .115), .5, Subsurface_Weight=.12, Subsurface_Scale=.01)
HAIR = material("hair", (.018, .010, .006), .45)
CLOTH = material("cloth", (.50, .44, .35), .9, Sheen_Weight=.3)
ROPE = material("rope", (.20, .13, .07), .95)
THORN = material("thorn", (.055, .032, .018), .8)
def mottle(m, a, b, scale):
    """Uneven skin: sun, dust and dirt."""
    n, l = m.node_tree.nodes, m.node_tree.links
    t, c = n.new("ShaderNodeTexNoise"), n.new("ShaderNodeValToRGB")
    g = n.new("ShaderNodeNewGeometry")
    t.inputs["Scale"].default_value, t.inputs["Detail"].default_value = scale, 9
    t.inputs["Roughness"].default_value = .68
    c.color_ramp.elements[0].position, c.color_ramp.elements[1].position = .36, .62
    c.color_ramp.elements[0].color, c.color_ramp.elements[1].color = (*a, 1), (*b, 1)
    l.new(g.outputs["Position"], t.inputs["Vector"])
    l.new(t.outputs["Fac" if "Fac" in t.outputs else 0], c.inputs[0])
    l.new(c.outputs[0], n["Principled BSDF"].inputs["Base Color"])
    b_ = n.new("ShaderNodeBump")
    b_.inputs["Strength"].default_value, b_.inputs["Distance"].default_value = .25, .004
    l.new(t.outputs[0], b_.inputs["Height"])
    l.new(b_.outputs[0], n["Principled BSDF"].inputs["Normal"])


mottle(SKIN, (.19, .095, .055), (.38, .20, .12), 9)
mottle(CLOTH, (.24, .19, .13), (.52, .45, .36), 7)
IRON = material("iron", (.05, .045, .04), .5, Metallic=1)
WOOD = textured("wood", "wood", (1.6, 1.6, .7), .55, .9)
GROUND = textured("ground", "ground", (.35, .35, .35), .42, 1.0, .25)

# ---------------------------------------------------------------- the body
src = glob.glob(f"{D}/dl/**/human_base_meshes_bundle.blend", recursive=True)[0]
with bpy.data.libraries.load(src) as (_, b):
    b.objects = ["GEO-body_male_realistic"]
body = link(b.objects[0])
body.location = (0, 0, 0)
body.rotation_euler = (0, 0, 0)
body.data.materials.clear()
body.data.materials.append(SKIN)

for v in body.data.vertices:                # leaner than the model comes
    k = min(1, max(0, (v.co.z - .15) / .1)) * min(1, max(0, (1.40 - v.co.z) / .08))
    waist = math.exp(-((v.co.z - 1.08) / .10) ** 2) if abs(v.co.x) < .2 else 0
    v.co -= v.normal * (.006 + .006 * waist) * k

# joint: (rest head, rest tail, parent). Left side is +X.
J = {
    "hips": ((0, .02, .88), (0, .02, 1.0), None),
    "spine": ((0, .02, 1.0), (0, .03, 1.16), "hips"),
    "chest": ((0, .03, 1.16), (0, .02, 1.36), "spine"),
    "neck": ((0, .02, 1.36), (0, -.02, 1.46), "chest"),
    "head": ((0, -.02, 1.46), (0, -.03, 1.68), "neck"),
}
for s, n in ((1, ".L"), (-1, ".R")):
    J["clav" + n] = ((.02 * s, 0, 1.33), (.165 * s, .01, 1.32), "chest")
    J["upper" + n] = ((.165 * s, .01, 1.32), (.30 * s, -.005, 1.07), "clav" + n)
    J["fore" + n] = ((.30 * s, -.005, 1.07), (.385 * s, -.08, .87), "upper" + n)
    J["hand" + n] = ((.385 * s, -.08, .87), (.43 * s, -.115, .74), "fore" + n)
    J["thigh" + n] = ((.09 * s, .01, .87), (.125 * s, .0, .47), "hips")
    J["shin" + n] = ((.125 * s, .0, .47), (.165 * s, .055, .08), "thigh" + n)
    J["foot" + n] = ((.165 * s, .055, .08), (.21 * s, -.10, .02), "shin" + n)

arm = bpy.data.armatures.new("rig")
rig = link(bpy.data.objects.new("rig", arm))
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
for n, (h, t, p) in J.items():
    e = arm.edit_bones.new(n)
    e.head, e.tail = h, t
    if p:
        e.parent = arm.edit_bones[p]
bpy.ops.object.mode_set(mode="OBJECT")
rig.select_set(True)
body.select_set(True)
bpy.ops.object.parent_set(type="ARMATURE_AUTO")
dm = next(m for m in body.modifiers if m.type == "ARMATURE")
dm.use_deform_preserve_volume = True
body.modifiers.move(body.modifiers.find(dm.name), 0)        # pose first, sculpted detail after

# where each bone points (world directions) and how far it rolls about itself
AIM = {
    "hips": ((.04, .02, 1), 0), "spine": ((-.05, -.02, 1), 0), "chest": ((-.07, -.10, 1), 0),
    "neck": ((-.14, -.55, 1), 0), "head": ((-.34, -.62, .80), 0),
    "clav.L": ((1, .02, .42), 0), "clav.R": ((-1, .02, .36), 0),
    "upper.L": ((1, .08, .40), 0), "upper.R": ((-1, .08, .34), 0),
    "fore.L": ((1, .07, .37), 0), "fore.R": ((-1, .07, .31), 0),
    "hand.L": ((1, -.12, .22), 70), "hand.R": ((-1, -.12, .16), -70),
    "thigh.L": ((-.06, -.42, -1), 0), "thigh.R": ((.16, -.40, -1), 0),
    "shin.L": ((-.17, .36, -1), 0), "shin.R": ((.02, .36, -1), 0),
    "foot.L": ((-.10, -.45, -1), 0), "foot.R": ((.06, -.45, -1), 0),
}
pos = {}
for n, (h, t, p) in J.items():
    h, t = V(h), V(t)
    rest = arm.bones[n].matrix_local.to_3x3()
    d, roll = AIM[n]
    d = V(d).normalized()
    q = (t - h).rotation_difference(d).to_matrix()
    q = Matrix.Rotation(math.radians(roll), 3, d) @ q
    if p:
        ph, pr = pos[p]
        head = ph + pr @ (h - V(J[p][0]))
    else:
        head = h
    pos[n] = (head, q)
    rig.pose.bones[n].matrix = Matrix.Translation(head) @ (q @ rest).to_4x4()
    bpy.context.view_layer.update()
mod = body.modifiers.new("smooth", "CORRECTIVE_SMOOTH")
mod.iterations = 6
mod.factor = .5
body.modifiers.move(body.modifiers.find(mod.name), 1)
mr = next(m for m in body.modifiers if m.type == "MULTIRES")
mr.levels = mr.render_levels = 2

# freeze the pose and hang him in place
dg = bpy.context.evaluated_depsgraph_get()
me = bpy.data.meshes.new_from_object(body.evaluated_get(dg))
bpy.data.objects.remove(body)
bpy.data.objects.remove(rig)
him = link(bpy.data.objects.new("him", me))
me.transform(Matrix.Translation((0, 0, FEET)))
co = np.array([v.co for v in me.vertices])
back = np.percentile(co[(np.abs(co[:, 0]) < .12) & (co[:, 2] > FEET + .9) & (co[:, 2] < FEET + 1.35)][:, 1], 99.5)
dy = WOOD_Y - back - .005
me.transform(Matrix.Translation((0, dy, 0)))
co[:, 1] += dy
bvh = BVHTree.FromPolygons([v.co for v in me.vertices], [p.vertices for p in me.polygons])


def at(name, frac=0.0):
    """A point on a posed bone, in the scene."""
    h, t, _ = J[name]
    hd, r = pos[name]
    return hd + r @ ((V(t) - V(h)) * frac) + V((0, dy, FEET))


R_HEAD = pos["head"][1]
print("wrists", at("hand.L"), at("hand.R"), "feet", at("foot.L", 1), at("foot.R", 1), "back", back)


def headpt(p):
    """Rest-pose head coordinates to the scene."""
    return pos["head"][0] + R_HEAD @ (V(p) - V(J["head"][0])) + V((0, dy, FEET))


# ---------------------------------------------------------------- hair, beard
def hang(start, out, length, steps=14, wave=.006, lift=.012, comb=None, held=0):
    """A strand that leaves the skin, then falls, staying outside the body."""
    p, d = start.copy(), out.normalized()
    pts, k, ph = [p.copy()], length / steps, random.uniform(0, 6)
    for i in range(steps):
        if i < held:
            d = (d * .4 + comb * .6).normalized()
        else:
            d = (d * .62 + V((0, 0, -1)) * .38).normalized()
        p = p + d * k + V((math.sin(ph + i * .8), math.cos(ph * 1.7 + i * .7), 0)) * wave * .35
        loc, nor, _, dist = bvh.find_nearest(p)
        if loc is not None:
            sd = (p - loc).dot(nor)
            gap = lift * min(1, (i + 1) / 3)
            if sd < gap and dist < .08:
                p = loc + nor * gap
        pts.append(p.copy())
    return pts


def scalp_points(n, keep):
    """Random points on the skin of the head whose rest position passes `keep`."""
    inv = R_HEAD.inverted()
    out, tris = [], []
    for f in me.polygons:
        c = inv @ (f.center - V((0, dy, FEET)) - pos["head"][0]) + V(J["head"][0])
        if c.z > 1.40 and abs(c.x) < .1 and keep(c):
            tris.append((f, f.area))
    w = [a for _, a in tris]
    for f, _ in random.choices(tris, w, k=n):
        vs = [me.vertices[i].co for i in f.vertices]
        r = [random.random() for _ in vs]
        out.append((sum((v * x for v, x in zip(vs, r)), V()) / sum(r), f.normal.copy()))
    return out


hair = []
for p, n in scalp_points(9000, lambda c: c.z > 1.525 and (c.z > 1.615 or c.y > -.075 + (1.64 - c.z) * .75)):
    c = R_HEAD.inverted() @ (p - V((0, dy, FEET)) - pos["head"][0]) + V(J["head"][0])
    side = 1 if c.x + .004 * math.sin(c.y * 90) > 0 else -1      # parted in the middle, combed off the face
    front = max(0, min(1, (-.02 - c.y) / .08)) * max(0, 1 - abs(c.x) / .085)
    comb = (R_HEAD @ V((side, .75 * front + .1, -.25))).normalized()
    hair.append(hang(p, n * .15 + comb, random.uniform(.22, .36), 20, lift=random.uniform(.002, .013),
                     comb=comb, held=round(1 + 4 * front + 1 * max(0, 1 - abs(c.x) / .06))))
for k_, st in enumerate(hair):              # loose waves, in locks
    a = noise.noise(st[0] * 38) * 9
    for i, q in enumerate(st):
        f = (i / len(st)) ** 1.3
        q += V((math.sin(a + i * .55), math.cos(a * 1.3 + i * .5) * .6, 0)) * .013 * f
strands("hair", hair, .0009, HAIR)
beard = []
for p, n in scalp_points(2600, lambda c: 1.445 < c.z < 1.535 and c.y < -.055 - (1.535 - c.z) * .1 and c.z < 1.505 + abs(c.x) * .35):
    beard.append(hang(p, n, random.uniform(.035, .085), 7, .003, random.uniform(.002, .012)))
strands("beard", beard, .0009, HAIR)

# ---------------------------------------------------------------- crown of thorns
lines, thorns = [], []
cen = V((0, -.043, 1.612))
for k in range(5):
    ring, ph = [], random.uniform(0, 6)
    for i in range(97):
        a = i / 96 * 2 * math.pi
        w = 1 + .05 * math.sin(a * 5 + ph)
        q = V((math.sin(a) * .088 * w, -math.cos(a) * .110 * w,
               .012 * math.sin(a * 4 + ph * 2) + .010 * math.cos(a) + .006 * (k - 2)))
        ring.append(headpt(cen + q))
        if i % 5 == k and i < 96:
            d = (R_HEAD @ (V((q.x, q.y, 0)).normalized() + V([random.uniform(-.8, .8) for _ in range(3)]))).normalized()
            thorns.append([ring[-1], ring[-1] + d * .016, ring[-1] + d * random.uniform(.03, .045)])
    lines.append(ring)
strands("crown", lines, .0042, THORN, taper=False)
strands("thorns", thorns, .0024, THORN)

# ---------------------------------------------------------------- loincloth
SEG, ROWS = 220, 46
top, bot = FEET + .945, FEET + .655
hip = at("hips", .3)
axis = lambda z: V((hip.x, hip.y - max(0, (hip.z - z)) * .30, z))
rad = np.zeros((ROWS, SEG))
for r in range(ROWS):
    z = top + (bot - top) * r / (ROWS - 1)
    for s in range(SEG):
        a = 2 * math.pi * s / SEG
        d = V((math.cos(a), math.sin(a), 0))
        far = 0
        o = axis(z) + d * .6
        hit = bvh.ray_cast(o, -d, .6)       # from outside inwards: the outermost skin
        if hit[0] is not None:
            far = .6 - hit[3]
        rad[r, s] = far
for r in range(1, ROWS):                    # cloth hangs: it never tucks back in under a bulge
    rad[r] = np.maximum(rad[r], rad[r - 1] * .985)
k = np.exp(-np.linspace(-2, 2, 15) ** 2)
k /= k.sum()
rad = np.array([np.convolve(np.r_[x[-7:], x, x[:7]], k, "valid") for x in rad])
vs, fs = [], []
for r in range(ROWS):
    t = r / (ROWS - 1)
    for s in range(SEG):
        a = 2 * math.pi * s / SEG
        droop = .10 * math.sin(a - .6) * t + .035 * math.sin(3 * a + 1) * t
        z = top + (bot - top) * t + droop + .018 * math.sin(a + .5)
        n = noise.noise(V((math.cos(a) * 3.2, math.sin(a) * 3.2, t * 1.1 + 3)))
        pleat = math.sin(a * 17 + n * 5 + t * 1.5) * (.003 + .012 * t)
        swag = .007 * math.sin(t * 26 + 3.0 * math.sin(a - .4) + n * 4) * (1 - t * .6)
        w = rad[r, s] + .012 + max(0, pleat) + swag * .8 + .006
        c = axis(top + (bot - top) * t)
        vs.append((c.x + math.cos(a) * w, min(c.y + math.sin(a) * w, WOOD_Y - .004), z))
        if r < ROWS - 1:
            fs.append((r * SEG + s, r * SEG + (s + 1) % SEG, (r + 1) * SEG + (s + 1) % SEG, (r + 1) * SEG + s))
for i, v in enumerate(vs):                  # nothing may poke through
    p = V(v)
    for _ in range(3):
        loc, nor, _i, dist = bvh.find_nearest(p)
        if (p - loc).dot(nor) < .014 and dist < .12:
            p = loc + nor * .015
    vs[i] = p
cl = mesh("cloth", vs, fs, CLOTH)
cl.modifiers.new("t", "SOLIDIFY").thickness = .004
m = cl.modifiers.new("s", "SUBSURF")
m.levels = m.render_levels = 1
# the loose end, knotted at his hip and blowing sideways
vs, fs, N, M = [], [], 40, 14
kn = V((hip.x + .175, hip.y - .02, top - .045))
for i in range(N):
    t = i / (N - 1)
    c = kn + V((.05 * t + .20 * t * t, -.03 * t, -.42 * t + .10 * t * t))
    for j in range(M):
        u = j / (M - 1) - .5
        wd = .035 + .14 * t ** .7
        vs.append(c + V((u * wd * .8, .022 * math.sin(u * 13 + t * 5) * (.3 + t), u * wd * .45 + .012 * math.sin(t * 9 + u * 3))))
        if i < N - 1 and j < M - 1:
            q = i * M + j
            fs.append((q, q + 1, q + M + 1, q + M))
tail = mesh("tail", vs, fs, CLOTH)
tail.modifiers.new("t", "SOLIDIFY").thickness = .004
m = tail.modifiers.new("s", "SUBSURF")
m.levels = m.render_levels = 2


# ---------------------------------------------------------------- the cross
def timber(name, size, loc, seed):
    """A rough-hewn beam: `size` along x, y, z."""
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    bmesh.ops.transform(bm, matrix=Matrix.Diagonal((*size, 1)), verts=bm.verts)
    bmesh.ops.bevel(bm, geom=bm.edges[:], offset=.014, segments=2, affect="EDGES")
    long = max(range(3), key=lambda i: size[i])
    for i in range(1, int(size[long] / .03)):
        co_ = [0, 0, 0]
        no = [0, 0, 0]
        co_[long] = -size[long] / 2 + i * .03
        no[long] = 1
        bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=co_, plane_no=no)
    for v in bm.verts:
        q = v.co.copy()
        q[long] *= .35
        v.co += V([noise.noise(q * 5 + V((seed + 9 * i, 0, 0))) * .022 + noise.noise(q * 21 + V((seed, 7 * i, 0))) * .006
                   if i != long else 0 for i in range(3)])
    d = bpy.data.meshes.new(name)
    bm.to_mesh(d)
    d.materials.append(WOOD)
    o = link(bpy.data.objects.new(name, d))
    o.location = loc
    return o


TH = .19
wl, wr = at("hand.L", .05), at("hand.R", .05)
beam_z = (wl.z + wr.z) / 2
timber("post", (.21, TH, 4.9), (0, WOOD_Y + .012 + TH / 2, 1.45), 1)
beam = timber("beam", (2.25, .16, .19), (0, WOOD_Y + .012 + .08, beam_z), 5)
beam.data.transform(Matrix.Identity(4))
beam.rotation_euler = (0, -math.atan2(wl.z - wr.z, wl.x - wr.x), 0)
sign = timber("sign", (.40, .03, .17), (.01, WOOD_Y - .012, 3.62), 9)
sign.rotation_euler = (0, math.radians(-3), 0)
tx = bpy.data.curves.new("inri", "FONT")
tx.body = "I N R I"
tx.size = .10
tx.extrude = .003
tx.align_x = tx.align_y = "CENTER"
tx.materials.append(THORN)
to = link(bpy.data.objects.new("inri", tx))
to.rotation_euler = (math.radians(90), math.radians(-3), 0)
to.location = (.01, WOOD_Y - .036, 3.62)
timber("step", (.24, .12, .07), (.0, WOOD_Y - .04, min(at("foot.L", 1).z, at("foot.R", 1).z) - .05), 13)

# rope round each wrist and the beam, and round the crossing
ropes = []
for w, s in ((wl, 1), (wr, -1)):
    for k in range(6):
        x = w.x - s * (.035 + k * .017)
        loop = []
        for i in range(41):
            a = i / 40 * 2 * math.pi
            cy, cz = WOOD_Y + .05, w.z - .01
            loop.append(V((x + .006 * math.sin(a * 2 + k), cy + math.cos(a) * .150, cz + math.sin(a) * .118 + .004 * math.sin(k * 3))))
        ropes.append(loop)
for k in range(9):
    for g in (1, -1):
        o = (k - 4) * .017
        loop = []
        for i in range(33):
            a = i / 32 * 2 * math.pi
            r_ = V((math.cos(a) * .118, 0, math.cos(a) * .118 * g))
            loop.append(V((o, WOOD_Y + .10 + math.sin(a) * .135, beam_z - o * g)) + r_)
        ropes.append(loop)
strands("rope", ropes, .0075, ROPE, taper=False)


# ---------------------------------------------------------------- the hill
def hill(x, y):
    r = math.hypot(x * .8, y)
    h = .25 - 1.9 * (1 - math.exp(-(r / 6.5) ** 2)) - .0
    h += .30 * noise.noise(V((x * .35, y * .35, 1))) + .13 * noise.noise(V((x * 1.1, y * 1.1, 4)))
    rid = 1 - abs(noise.noise(V((x * .8, y * .8, 9)))) * 2
    h += .16 * max(0, rid) ** 2
    h += .035 * noise.noise(V((x * 4, y * 4, 2))) + .012 * noise.noise(V((x * 13, y * 13, 2)))
    return h


NX, NY = 420, 520
xs = np.linspace(-1, 1, NX)
xs = np.sign(xs) * np.abs(xs) ** 1.6 * 14
ys = np.linspace(-9.5, 9, NY)
vs = [(x, y, hill(x, y)) for y in ys for x in xs]
fs = [(j * NX + i, j * NX + i + 1, (j + 1) * NX + i + 1, (j + 1) * NX + i) for j in range(NY - 1) for i in range(NX - 1)]
mesh("hill", vs, fs, GROUND)

before = set(bpy.data.objects)
bpy.ops.import_scene.gltf(filepath=f"{D}/tex/b/boulder.gltf")
new = [o for o in bpy.data.objects if o not in before]
rock = [o for o in new if o.type == "MESH"][0]
size = max(rock.dimensions)
for i in range(150):
    big = i < 9
    if big:                                 # wedged round the foot of the cross
        a = i / 9 * 2 * math.pi
        x, y = math.cos(a) * random.uniform(.22, .34), WOOD_Y + .1 + math.sin(a) * random.uniform(.22, .32)
        r = random.uniform(.13, .24)
    else:
        x, y = random.gauss(0, 2.4), random.uniform(-7, 3)
        r = random.choice([.06, .09, .12, .16, .25, .5]) * random.uniform(.7, 1.3)
        if abs(x) < .5 and y < 0 and r > .2:
            continue
    o = link(bpy.data.objects.new("rock", rock.data))
    o.location = (x, y, hill(x, y) + r * .02)
    k = r / size
    o.scale = (k, k * random.uniform(.8, 1.2), k * random.uniform(.7, 1.1))
    o.rotation_euler = [random.uniform(0, 6.28) for _ in range(3)]
for o in new:
    o.hide_render = True

# ---------------------------------------------------------------- light, camera
w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
n, l = w.node_tree.nodes, w.node_tree.links
bg = n["Background"]


def sun(name, strength, col, direction, angle):
    d = bpy.data.lights.new(name, "SUN")
    d.energy, d.color, d.angle = strength, col, math.radians(angle)
    o = link(bpy.data.objects.new(name, d))
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = V(direction).to_track_quat("-Z", "Y")


if A.clay:
    bg.inputs[0].default_value = (.5, .5, .5, 1)
    sun("key", 2.5, (1, 1, 1), (.5, 1, -.6), 5)
else:
    tc = n.new("ShaderNodeTexCoord")
    mp = n.new("ShaderNodeMapping")
    env = n.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(f"{D}/hdri/sky.hdr")
    mp.vector_type = "POINT"
    # the sun sits at u = .593 of the picture; bring it to just beside +Y, a little up
    mp.inputs["Rotation"].default_value = (math.radians(-8), 0, math.radians(-90 + (.593 - .5) * -360 + 2))
    l.new(tc.outputs["Generated"], mp.inputs[0])
    l.new(mp.outputs[0], env.inputs[0])
    # what the camera sees is darker and stormier than what lights the scene
    gm, tint, lp, mix = [n.new("ShaderNode" + x) for x in ("Gamma", "MixRGB", "LightPath", "MixRGB")]
    gm.inputs[1].default_value = 2.7
    tint.blend_type = "MULTIPLY"
    tint.inputs[0].default_value = 1
    tint.inputs[2].default_value = (1.25, .80, .56, 1)
    l.new(env.outputs[0], gm.inputs[0])
    l.new(gm.outputs[0], tint.inputs[1])
    l.new(lp.outputs["Is Camera Ray"], mix.inputs[0])
    l.new(env.outputs[0], mix.inputs[1])
    l.new(tint.outputs[0], mix.inputs[2])
    l.new(mix.outputs[0], bg.inputs[0])
    bg.inputs[1].default_value = .30
    sun("rim", 7.0, (1, .60, .30), (-.45, -1, -.34), 1.2)
    sun("rim2", 1.6, (1, .66, .42), (.75, -1, -.22), 3)

cam = bpy.data.cameras.new("cam")
co_ = link(bpy.data.objects.new("cam", cam))
sc.camera = co_
if A.close:
    co_.location, aim, cam.lens = (-.9, -3.6, FEET + .9), V((0, 0, FEET + 1.25)), 75
else:
    co_.location, aim, cam.lens = (-1.0, -6.6, -.25), V((.02, 0, 2.12)), 56
co_.rotation_mode = "QUATERNION"
co_.rotation_quaternion = (aim - co_.location).to_track_quat("-Z", "Y")
sc.render.engine = "CYCLES"
sc.cycles.samples = A.samples
sc.cycles.use_denoising = True
sc.cycles.max_bounces = 6
sc.render.resolution_x = A.width
sc.render.resolution_y = A.width * 16 // 9
sc.view_settings.view_transform = "AgX"
if not A.clay:
    sc.view_settings.look = "AgX - Medium High Contrast"
sc.render.filepath = A.out
bpy.ops.render.render(write_still=True)
