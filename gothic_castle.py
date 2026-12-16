#!/usr/bin/env python3
"""Dark-fantasy gothic castle walk-through (Blender, procedural + CC0 Poly Haven assets).

Three halls along +y:  entrance hall (y 0-10) -> long gallery (y 11-27) -> final hall (y 28-40).
Stone walls, columns every 4 m, ribbed pointed vaults, pointed-arch doorways, chandeliers,
gold-brown banners, gothic statues, shields; framed canvases between the columns and one big
painting on the end wall that the camera pushes into.

    python gothic_castle.py --canvases a.jpg ... --final erdtree.jpg --out frames/ \
        [--path tour | --path-json shot.json] [--seconds 20] [--start 1 --end N] [--size 720x1280] [--samples 32]
Deterministic: several workers can each render a frame range of the same scene.
Assets: python getassets.py  (Poly Haven, CC0) -> assets/polyhaven/
"""
import argparse
import math
from pathlib import Path

PH = Path(__file__).parent / "assets" / "polyhaven"
HALF_W = 4.5             # hall half-width (m)
WALL_H = 6.0             # vault springing height
ROOMS = [(0.0, 10.0), (11.0, 27.0), (28.0, 40.0)]
PARTS = [(10.0, 11.0), (27.0, 28.0)]
END_Y = 40.0
EYE = 1.7


# ------------------------------------------------------------------ materials
def tex_mat(bpy, name, folder, scale=0.5, tint=(1, 1, 1), rough_mul=1.0, bump=1.0):
    """World-space box-projected PBR material from a Poly Haven texture folder (no UVs needed)."""
    t = PH / folder / "textures"
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (scale, scale, scale)
    nt.links.new(geo.outputs["Position"], mp.inputs["Vector"])

    def img(kind, non_color=False):
        f = next(t.glob(f"*_{kind}_*.jpg"), None)
        if f is None:
            return None
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = bpy.data.images.load(str(f))
        if non_color:
            n.image.colorspace_settings.name = "Non-Color"
        n.projection, n.projection_blend = "BOX", 0.25
        nt.links.new(mp.outputs["Vector"], n.inputs["Vector"])
        return n
    d = img("diff")
    if d:
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        nt.links.new(d.outputs["Color"], mix.inputs[6])
        mix.inputs[7].default_value = (*tint, 1)
        nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    r = img("rough", True)
    if r:
        m = nt.nodes.new("ShaderNodeMath")
        m.operation, m.inputs[1].default_value = "MULTIPLY", rough_mul
        nt.links.new(r.outputs["Color"], m.inputs[0])
        nt.links.new(m.outputs[0], bsdf.inputs["Roughness"])
    nrm = img("nor_gl", True)
    if nrm:
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = bump
        nt.links.new(nrm.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def flat_mat(bpy, name, color, metallic=0.0, rough=0.5, emit=None, emit_strength=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    b = mat.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    if emit:
        b.inputs["Emission Color"].default_value = (*emit, 1)
        b.inputs["Emission Strength"].default_value = emit_strength
    return mat


def image_mat(bpy, name, image, emit_strength=0.6):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    b = nt.nodes["Principled BSDF"]
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(image))
    nt.links.new(tex.outputs["Color"], b.inputs["Base Color"])
    nt.links.new(tex.outputs["Color"], b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value = emit_strength
    b.inputs["Roughness"].default_value = 0.7
    return mat


def reveal_words(bpy, mat, words_image, t0, fps, dur=1.0):
    """Burn a second image (the painting with words, see paint_words.py) into `mat`:
    a noisy dissolve from t0 to t0 + dur with a faint ember edge."""
    nt = mat.node_tree
    b = nt.nodes["Principled BSDF"]
    base = next(n for n in nt.nodes if n.type == "TEX_IMAGE")
    words = nt.nodes.new("ShaderNodeTexImage")
    words.image = bpy.data.images.load(str(words_image))
    uv = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 9.0
    noise.inputs["Detail"].default_value = 6.0
    nt.links.new(uv.outputs["UV"], noise.inputs["Vector"])
    prog = nt.nodes.new("ShaderNodeValue")
    sub = nt.nodes.new("ShaderNodeMath")
    sub.operation = "SUBTRACT"
    nt.links.new(prog.outputs[0], sub.inputs[0])
    nt.links.new(noise.outputs["Factor"], sub.inputs[1])
    fac = nt.nodes.new("ShaderNodeMath")
    fac.operation, fac.use_clamp = "MULTIPLY", True
    fac.inputs[1].default_value = 7.0
    nt.links.new(sub.outputs[0], fac.inputs[0])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    nt.links.new(fac.outputs[0], mix.inputs[0])
    nt.links.new(base.outputs["Color"], mix.inputs[6])
    nt.links.new(words.outputs["Color"], mix.inputs[7])
    # ember edge: f * (1 - f), only where the words differ from the plain painting
    inv = nt.nodes.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    nt.links.new(fac.outputs[0], inv.inputs[1])
    edge = nt.nodes.new("ShaderNodeMath")
    edge.operation = "MULTIPLY"
    nt.links.new(fac.outputs[0], edge.inputs[0])
    nt.links.new(inv.outputs[0], edge.inputs[1])
    diff = nt.nodes.new("ShaderNodeMix")
    diff.data_type, diff.blend_type = "RGBA", "DIFFERENCE"
    diff.inputs[0].default_value = 1.0
    nt.links.new(base.outputs["Color"], diff.inputs[6])
    nt.links.new(words.outputs["Color"], diff.inputs[7])
    bw = nt.nodes.new("ShaderNodeRGBToBW")
    nt.links.new(diff.outputs[2], bw.inputs[0])
    glow = nt.nodes.new("ShaderNodeMath")
    glow.operation, glow.use_clamp = "MULTIPLY", True
    nt.links.new(edge.outputs[0], glow.inputs[0])
    nt.links.new(bw.outputs[0], glow.inputs[1])
    glow2 = nt.nodes.new("ShaderNodeMath")
    glow2.operation, glow2.use_clamp = "MULTIPLY", True
    glow2.inputs[1].default_value = 12.0
    nt.links.new(glow.outputs[0], glow2.inputs[0])
    ember = nt.nodes.new("ShaderNodeMix")
    ember.data_type, ember.blend_type = "RGBA", "ADD"
    nt.links.new(glow2.outputs[0], ember.inputs[0])
    nt.links.new(mix.outputs[2], ember.inputs[6])
    ember.inputs[7].default_value = (1.0, 0.45, 0.12, 1.0)
    nt.links.new(mix.outputs[2], b.inputs["Base Color"])
    nt.links.new(ember.outputs[2], b.inputs["Emission Color"])
    sock = prog.outputs[0]
    for t, v in ((t0, -0.15), (t0 + dur, 1.15)):
        sock.default_value = v
        sock.keyframe_insert("default_value", frame=int(round(t * fps)) + 1)


# ------------------------------------------------------------------ geometry helpers
def box(bpy, name, x0, x1, y0, y1, z0, z1, mat):
    bpy.ops.mesh.primitive_cube_add(size=1, location=((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    o = bpy.context.active_object
    o.name = name
    o.scale = (x1 - x0, y1 - y0, z1 - z0)
    bpy.ops.object.transform_apply(scale=True)
    o.data.materials.append(mat)
    return o


def pointed_arch_pts(half, spring, n=14):
    """Equilateral pointed arch outline (x, z) from left springing point over the apex to the right."""
    s = 2 * half
    left = [(half + s * math.cos(math.radians(a)), spring + s * math.sin(math.radians(a)))
            for a in [180 - 60 * i / n for i in range(n + 1)]]
    right = [(-x, z) for x, z in reversed(left)]
    return left + right[1:]


def curve_from_pts(bpy, name, pts_xz, y, mat, bevel=0.0, extrude=0.0):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    sp = cu.splines.new("POLY")
    sp.points.add(len(pts_xz) - 1)
    for p, (x, z) in zip(sp.points, pts_xz):
        p.co = (x, y, z, 1)
    cu.bevel_depth = bevel
    cu.bevel_resolution = 3
    o = bpy.data.objects.new(name, cu)
    bpy.context.scene.collection.objects.link(o)
    o.data.materials.append(mat)
    return o


def vault(bpy, y0, y1, mat):
    """Pointed barrel vault over a hall, as a mesh swept along y."""
    import bmesh
    pts = pointed_arch_pts(HALF_W, WALL_H, 20)
    me = bpy.data.meshes.new("vault")
    bm = bmesh.new()
    a = [bm.verts.new((x, y0, z)) for x, z in pts]
    b = [bm.verts.new((x, y1, z)) for x, z in pts]
    for i in range(len(pts) - 1):
        bm.faces.new((a[i], a[i + 1], b[i + 1], b[i]))
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    o = bpy.data.objects.new("vault", me)
    bpy.context.scene.collection.objects.link(o)
    o.data.materials.append(mat)
    mod = o.modifiers.new("solid", "SOLIDIFY")
    mod.thickness = 0.4
    return o


def wall_with_door(bpy, y0, y1, mat, door_half=1.6, door_spring=3.6):
    """Partition wall (full vault height) with a pointed-arch doorway cut by a boolean."""
    w = box(bpy, "partition", -HALF_W - 0.5, HALF_W + 0.5, y0, y1, 0, WALL_H + 0.9 * 2 * HALF_W, mat)
    import bmesh
    pts = [(-door_half, 0.0)] + pointed_arch_pts(door_half, door_spring) + [(door_half, 0.0)]
    me = bpy.data.meshes.new("door_cut")
    bm = bmesh.new()
    a = [bm.verts.new((x, y0 - 0.5, z)) for x, z in pts]
    b = [bm.verts.new((x, y1 + 0.5, z)) for x, z in pts]
    bm.faces.new(a)
    bm.faces.new(list(reversed(b)))
    for i in range(len(pts)):
        j = (i + 1) % len(pts)
        bm.faces.new((a[i], a[j], b[j], b[i]))
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    cut = bpy.data.objects.new("door_cut", me)
    bpy.context.scene.collection.objects.link(cut)
    m = w.modifiers.new("door", "BOOLEAN")
    m.object, m.operation = cut, "DIFFERENCE"
    bpy.context.view_layer.objects.active = w
    bpy.ops.object.modifier_apply(modifier="door")
    bpy.data.objects.remove(cut)
    return w


def column(bpy, x, y, stone, trim):
    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.42, depth=WALL_H - 0.8, location=(x, y, WALL_H / 2))
    c = bpy.context.active_object
    c.data.materials.append(stone)
    box(bpy, "base", x - 0.6, x + 0.6, y - 0.6, y + 0.6, 0, 0.45, trim)
    box(bpy, "capital", x - 0.62, x + 0.62, y - 0.62, y + 0.62, WALL_H - 0.4, WALL_H, trim)


def _bounds(bpy, objs):
    import mathutils
    bpy.context.view_layer.update()
    pts = [o.matrix_world @ mathutils.Vector(c) for o in objs if o.type == "MESH" for c in o.bound_box]
    return [min(p[i] for p in pts) for i in range(3)], [max(p[i] for p in pts) for i in range(3)]


def import_model(bpy, folder, loc, rot_z=0.0, target_size=None, axis=2, anchor="bottom"):
    """Import a Poly Haven glTF, scale it to target_size (along axis), keep its own import transform,
    then place it so its bottom (or top, for hanging things) centre sits at loc."""
    f = next((PH / folder).glob("*.gltf"))
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(f))
    new = [o for o in bpy.context.scene.objects if o not in before]
    roots = [o for o in new if o.parent is None]
    k = 1.0
    if target_size:
        mn, mx = _bounds(bpy, new)
        k = target_size / max(mx[axis] - mn[axis], 1e-3)
    for r in roots:   # multiply, don't overwrite: glTF roots often carry a unit scale / axis rotation
        r.scale = (r.scale[0] * k, r.scale[1] * k, r.scale[2] * k)
        r.rotation_euler[2] += rot_z
    mn, mx = _bounds(bpy, new)
    cx, cy = (mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2
    cz = mn[2] if anchor == "bottom" else mx[2]
    for r in roots:
        r.location = (r.location[0] + loc[0] - cx, r.location[1] + loc[1] - cy, r.location[2] + loc[2] - cz)
    return new


def framed_canvas(bpy, image, x, y, z, width, facing, gold, wood):
    """facing: +1 on the left wall (looks +x), -1 on the right wall, 0 = end wall (looks -y)."""
    from PIL import Image
    w_px, h_px = Image.open(image).size
    h = width * h_px / w_px
    bpy.ops.mesh.primitive_plane_add(size=1)
    pic = bpy.context.active_object
    pic.scale = (width, h, 1)
    pic.data.materials.append(image_mat(bpy, f"canvas_{Path(image).stem}", image))
    pieces = [pic]
    for mat, pad, depth, off in ((wood, 0.34, 0.08, -0.03), (gold, 0.2, 0.12, -0.01)):
        bpy.ops.mesh.primitive_cube_add(size=1)
        fr = bpy.context.active_object
        fr.scale = (width + pad, h + pad, depth)
        bev = fr.modifiers.new("bevel", "BEVEL")
        bev.width, bev.segments = 0.04, 2
        fr.data.materials.append(mat)
        fr["off"] = off
        pieces.append(fr)
    for o in pieces:
        off = o.get("off", 0.07)
        if facing == 0:
            o.rotation_euler = (math.radians(90), 0, 0)          # front (+z of the plane) faces -y
            o.location = (x, y - off, z)
        else:
            o.rotation_euler = (math.radians(90), 0, math.radians(90 if facing > 0 else -90))
            o.location = (x + facing * off, y, z)
    pic["pieces"] = [o.name for o in pieces[1:]]
    return pic


FEATURED = (2, 7, 8)   # canvas slots the "tour" camera holds on (one per voice line)


def picture_light(bpy, x, y, z_top, facing, energy):
    """Warm gallery lamp above a side-wall canvas, aimed at its centre."""
    import mathutils
    lx = x + facing * 1.4
    bpy.ops.object.light_add(type="AREA", location=(lx, y, z_top + 0.9))
    L = bpy.context.active_object
    L.data.shape, L.data.size, L.data.size_y = "RECTANGLE", 2.4, 0.2   # long side along the wall
    L.data.energy, L.data.color = energy, (1.0, 0.78, 0.52)
    d = mathutils.Vector((x, y, z_top - 0.8)) - L.location
    L.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    L.data.spread = math.radians(28)   # keep the beam on the canvas, not the stones
    L.data.use_shadow = False
    return L


def banner(bpy, x, y, facing, cloth, trim):
    import bmesh
    me = bpy.data.meshes.new("banner")
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=6, y_segments=16, size=0.5)
    for v in bm.verts:  # gentle folds + pointed bottom
        v.co.z = 0.04 * math.sin(v.co.x * 18)
        if v.co.y < -0.45:
            v.co.y -= 0.12 * (1 - abs(v.co.x) * 2)
    bm.to_mesh(me)
    bm.free()
    o = bpy.data.objects.new("banner", me)
    bpy.context.scene.collection.objects.link(o)
    o.data.materials.append(cloth)
    o.scale = (1.1, 3.4, 1)
    o.rotation_euler = (math.radians(90), 0, math.radians(-90 if facing > 0 else 90))
    o.location = (x, y, 4.2)
    rod = box(bpy, "rod", x - 0.05, x + 0.05, y - 0.7, y + 0.7, 5.95, 6.05, trim)
    return o, rod


# ------------------------------------------------------------------ scene
def build(bpy, canvases, final, size, samples):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 4
    sc.cycles.light_sampling_threshold = 0.02
    sc.render.resolution_x, sc.render.resolution_y = size
    sc.view_settings.view_transform = "AgX"
    looks = [l.identifier for l in bpy.types.ColorManagedViewSettings.bl_rna.properties["look"].enum_items]
    for want in ("AgX - Medium High Contrast", "AgX - High Contrast", "Medium High Contrast"):
        if want in looks:
            sc.view_settings.look = want
            break
    sc.view_settings.exposure = -0.4
    world = bpy.data.worlds.new("dark")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.004, 0.005, 0.009, 1)
    sc.world = world

    wall = tex_mat(bpy, "wall", "medieval_blocks_02", 0.32, (0.24, 0.25, 0.27), bump=1.4)
    stone = tex_mat(bpy, "stone", "medieval_blocks_03", 0.45, (0.27, 0.27, 0.29), bump=1.2)
    trim = tex_mat(bpy, "trim", "medieval_blocks_03", 0.9, (0.17, 0.17, 0.18))
    floor = tex_mat(bpy, "floor", "cobblestone_floor_03", 0.3, (0.22, 0.22, 0.23), rough_mul=0.7)
    wood = tex_mat(bpy, "wood", "dark_wood", 1.5, (0.55, 0.45, 0.35))
    gold = flat_mat(bpy, "gold", (0.62, 0.42, 0.16), metallic=1.0, rough=0.32)
    cloth = flat_mat(bpy, "cloth_goldbrown", (0.16, 0.075, 0.02), rough=0.95)

    box(bpy, "floor", -HALF_W - 1, HALF_W + 1, -1.5, END_Y + 1, -0.2, 0, floor)
    for sx in (-1, 1):  # side walls
        box(bpy, "side", sx * HALF_W, sx * (HALF_W + 0.8), -1.5, END_Y + 1, 0, WALL_H + 0.2, wall)
    box(bpy, "back", -HALF_W - 1, HALF_W + 1, -1.6, -1.0, 0, 15, wall)
    box(bpy, "end", -HALF_W - 1, HALF_W + 1, END_Y, END_Y + 0.8, 0, 15, wall)
    for y0, y1 in PARTS:
        wall_with_door(bpy, y0, y1, wall)
    for y0, y1 in ROOMS:
        vault(bpy, y0, y1, stone)
        # columns + transverse ribs every 4 m
        ys = [y for y in [y0 + 2 + 4 * i for i in range(10)] if y < y1 - 0.5]
        for y in ys:
            for sx in (-1, 1):
                column(bpy, sx * (HALF_W - 0.4), y, stone, trim)
            curve_from_pts(bpy, "rib", pointed_arch_pts(HALF_W - 0.4, WALL_H, 20), y, trim, bevel=0.22)
        # wall-plate moulding
        for sx in (-1, 1):
            box(bpy, "cornice", sx * (HALF_W - 0.25), sx * HALF_W, y0, y1, WALL_H - 0.15, WALL_H + 0.15, trim)

    # canvases between the columns
    slots = []
    for y0, y1 in ROOMS:
        ys = [y for y in [y0 + 4 + 4 * i for i in range(10)] if y < y1 - 1]
        for y in ys:
            slots += [(-HALF_W + 0.02, y, +1), (HALF_W - 0.02, y, -1)]
    for k, (img, (x, y, f)) in enumerate(zip(canvases, slots)):
        pic = framed_canvas(bpy, img, x, y, 2.7, 2.7, f, gold, wood)
        if k in FEATURED:   # the paintings the voices talk over glow a little more
            pic.active_material.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 0.75
        picture_light(bpy, x, y, 2.7 + pic.scale[1] / 2, f, 70 if k in FEATURED else 30)
    framed_canvas(bpy, final, 0, END_Y - 0.02, 3.6, 6.2, 0, gold, wood)

    # banners on alternate columns, statues at doorways, shields + hammer, cabinet + candles, lantern
    for y0, y1 in ROOMS:
        for i, y in enumerate([y for y in [y0 + 2 + 4 * i for i in range(10)] if y < y1 - 0.5]):
            if i % 2 == 0:
                for sx in (-1, 1):
                    banner(bpy, sx * (HALF_W - 0.92), y, -sx, cloth, gold)
    for y in (9.3, 26.3, 29.0):
        for sx in (-1, 1):
            import_model(bpy, "gothic_statue", (sx * 2.7, y, 0), math.pi if y < 28 else 0, target_size=2.4)
    for y in (12.0, 28.6):
        for sx in (-1, 1):
            import_model(bpy, "kite_shield", (sx * 2.6, y - 0.62 if y < 28 else y + 0.62, 3.9), 0, target_size=1.1)
    import_model(bpy, "GothicCabinet_01", (-HALF_W + 0.6, 38.6, 0), -math.pi / 2, target_size=2.0)
    import_model(bpy, "brass_candleholders", (-HALF_W + 0.6, 38.6, 2.36), math.pi / 2, target_size=0.55, axis=2)
    import_model(bpy, "Lantern_01", (1.6, 37.5, 0), 0, target_size=0.55)
    import_model(bpy, "ornate_war_hammer", (HALF_W - 0.15, 37.2, 1.4), math.pi / 2, target_size=1.3)

    # lighting: chandeliers (+ warm point lights), sconces on columns, key light on the final painting
    for y, model in ((5.0, "lantern_chandelier_01"), (15.0, "lantern_chandelier_01"), (23.0, "lantern_chandelier_01"), (34.0, "lantern_chandelier_01")):
        import_model(bpy, model, (0, y, 8.6), 0, target_size=1.9, axis=0, anchor="top")
        bpy.ops.object.light_add(type="POINT", location=(0, y, 7.2))
        L = bpy.context.active_object.data
        L.energy, L.color, L.shadow_soft_size = 1300, (1.0, 0.66, 0.38), 0.6
    for y0, y1 in ROOMS:
        for y in [y for y in [y0 + 2 + 4 * i for i in range(10)] if y < y1 - 0.5]:
            for sx in (-1, 1):
                bpy.ops.object.light_add(type="POINT", location=(sx * (HALF_W - 1.0), y, 3.6))
                L = bpy.context.active_object.data
                L.energy, L.color, L.shadow_soft_size = 80, (1.0, 0.6, 0.3), 0.12
                bpy.ops.mesh.primitive_uv_sphere_add(radius=0.07, location=(sx * (HALF_W - 1.0), y, 3.6))
                bpy.context.active_object.data.materials.append(
                    flat_mat(bpy, "flame", (1, 0.6, 0.2), emit=(1.0, 0.55, 0.18), emit_strength=25))
    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(35), math.radians(-20), 0))
    moon = bpy.context.active_object.data
    moon.energy, moon.color = 0.35, (0.55, 0.68, 1.0)
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.01, 0.014, 0.026, 1)
    bpy.ops.object.light_add(type="AREA", location=(0, END_Y - 5.5, 7.0), rotation=(math.radians(-60), 0, 0))
    k = bpy.context.active_object.data
    k.energy, k.color, k.size = 1800, (1.0, 0.82, 0.55), 3.5


# ------------------------------------------------------------------ camera (hand-authored path)
# camera paths: (time, position, look-at), authored for PATH_SECONDS and scaled to --seconds
PATHS = {
    # original 20 s walk: quick glances left/right at the canvases
    "walk": [
        (0.0, (0.0, -0.6, EYE), (-4.0, 6.0, EYE + 0.9)),       # entrance hall, glance at the left canvas
        (2.4, (0.5, 2.5, EYE), (4.5, 5.0, EYE + 1.0)),         # swing right to the opposite canvas
        (4.6, (0.0, 7.5, EYE), (0.0, 20.0, EYE + 1.4)),        # line up the first archway
        (6.4, (0.0, 12.8, EYE), (-4.5, 16.0, EYE + 1.0)),      # into the gallery, look left
        (8.6, (-0.4, 18.0, EYE), (4.5, 21.0, EYE + 1.0)),      # sweep right under the chandelier
        (10.6, (0.3, 22.6, EYE), (-4.5, 24.5, EYE + 1.1)),     # and left again
        (12.4, (0.0, 26.0, EYE), (0.0, 40.0, EYE + 1.6)),      # line up the second archway
        (14.4, (0.0, 30.5, EYE + 0.2), (0.0, 40.0, 3.4)),      # final hall: the great painting
        (18.0, (0.0, 36.4, 3.0), (0.0, 40.0, 3.6)),            # slow approach
        (20.0, (0.0, 38.1, 3.6), (0.0, 40.0, 3.6)),            # the canvas fills the frame
    ],
    # 26 s tour: the camera tracks one painting through each voice line
    # (slot 2 = left wall y 8, slot 7 = right wall y 19, slot 8 = left wall y 23)
    "tour": [
        (0.0, (0.8, -0.8, EYE), (-4.5, 8.0, 2.9)),             # entrance: painting in slot 2 ...
        (5.8, (0.9, 4.6, EYE), (-4.5, 8.0, 2.75)),             # ... tracked while dollying in (voice 1)
        (7.6, (0.0, 10.0, EYE), (0.0, 22.0, 3.0)),             # through the first archway
        (8.8, (-0.4, 13.0, EYE), (4.5, 19.0, 2.85)),           # turn to slot 7 ...
        (13.8, (-1.0, 16.8, EYE), (4.5, 19.0, 2.75)),          # ... tracked (voice 2)
        (14.8, (-0.2, 19.2, EYE), (-4.5, 23.0, 2.85)),         # turn to slot 8 ...
        (18.2, (0.9, 21.4, EYE), (-4.5, 23.0, 2.75)),          # ... tracked (voice 3)
        (19.8, (0.0, 26.0, EYE), (0.0, 40.0, EYE + 1.6)),      # second archway
        (21.6, (0.0, 30.5, EYE + 0.2), (0.0, 40.0, 3.4)),      # final hall: the great painting
        (24.0, (0.0, 36.4, 3.0), (0.0, 40.0, 3.6)),            # slow approach (title + voice 4)
        (26.0, (0.0, 38.1, 3.6), (0.0, 40.0, 3.6)),            # the canvas fills the frame
    ],
}


EASES = {"smooth": lambda u: u * u * (3 - 2 * u), "linear": lambda u: u, "in": lambda u: u * u,
         "out": lambda u: 1 - (1 - u) ** 2, "hold": lambda u: 0.0}
DEFAULT_FOV = 62.0   # vertical field of view (degrees)
STEP_HZ = 1.85       # walking steps per second (head bob)
LAND_Y0 = 40.8       # the landscape inside the final painting starts here (painting_land.py)


def load_path_json(fn):
    """Keyframes saved from the shot director page:
    {"keys": [{"t", "pos": [x,y,z], "look": [x,y,z], "fov"?, "roll"?, "cut"?, "ease"?}], "words_at"?, "voices"?}
    cut: hard cut to this key (no move from the previous one); ease: how the move out of this key accelerates."""
    import json
    d = json.loads(Path(fn).read_text())
    return d, sorted(d["keys"], key=lambda k: k["t"])


def camera_path(seconds, name="walk", custom=None):
    """Keyframe dicts for path `name` (or a custom key list), scaled to `seconds`."""
    P = custom or [{"t": t, "pos": p, "look": l} for t, p, l in PATHS[name]]
    k = seconds / P[-1]["t"]
    return [dict(key, t=key["t"] * k) for key in P]


def _seg(keys, t):
    i = max([j for j, key in enumerate(keys) if key["t"] <= t] or [0])
    i = min(i, len(keys) - 2)
    a, b = keys[i], keys[i + 1]
    raw = (t - a["t"]) / ((b["t"] - a["t"]) or 1e-6)
    ez = lambda f: 1.0 if raw >= 1 else 0.0 if (b.get("cut") or raw <= 0) else EASES.get(f or "smooth", EASES["smooth"])(raw)
    return a, b, ez(a.get("ease")), ez(a.get("pease") or ("linear" if a.get("walk") else a.get("ease")))


def grounded(p, walk):
    """Walking keys keep the eyes EYE above the ground inside the painting (painting_land.land_h)."""
    if walk and p[1] > LAND_Y0:
        from painting_land import land_h
        return (p[0], p[1], land_h(p[0], p[1]) + EYE)
    return tuple(p)


def _wpos(keys, t):
    a, b, _, pu = _seg(keys, t)
    return grounded([a["pos"][c] + (b["pos"][c] - a["pos"][c]) * pu for c in range(3)], a.get("walk"))


def sample(keys, t):
    """(pos, look, fov, roll) at time t. The shot director page uses the same rules.
    walk: feet on the ground, steady pace (or `pease`), and a head bob that grows with walking speed."""
    a, b, u, _ = _seg(keys, t)
    mix = lambda f, d: a.get(f, d) + (b.get(f, d) - a.get(f, d)) * u
    pos = list(_wpos(keys, t))
    bob_roll = 0.0
    if a.get("walk"):
        q, r = _wpos(keys, t + 0.05), _wpos(keys, t - 0.05)
        amp = min(1.0, math.hypot(q[0] - r[0], q[1] - r[1]) / 0.1 / 1.4)
        ph = 2 * math.pi * STEP_HZ * t
        pos[2] += amp * 0.03 * math.cos(ph)
        pos[0] += amp * 0.015 * math.sin(ph / 2)
        bob_roll = amp * 0.5 * math.sin(ph / 2)
    pos = tuple(pos)
    if all(abs(x - y) < 1e-6 for x, y in zip(a["look"], b["look"])):   # tracking one target
        look = tuple(map(float, a["look"]))
    else:   # turn the head at an even angular pace instead of sliding the target across the room
        (y0, p0, d0) = look_angles(grounded(a["pos"], a.get("walk")), a["look"])
        (y1, p1, d1) = look_angles(grounded(b["pos"], a.get("walk")), b["look"])
        dy = (y1 - y0 + math.pi) % (2 * math.pi) - math.pi
        yaw, pitch, dist = y0 + dy * u, p0 + (p1 - p0) * u, d0 + (d1 - d0) * u
        look = (pos[0] + math.sin(yaw) * math.cos(pitch) * dist, pos[1] + math.cos(yaw) * math.cos(pitch) * dist,
                pos[2] + math.sin(pitch) * dist)
    return pos, look, mix("fov", DEFAULT_FOV), mix("roll", 0.0) + bob_roll


def look_angles(pos, look):
    """(yaw from +y toward +x, pitch, distance) of the view direction."""
    dx, dy, dz = (look[c] - pos[c] for c in range(3))
    h = math.hypot(dx, dy)
    return math.atan2(dx, dy), math.atan2(dz, h), math.hypot(h, dz)


def smooth(t):
    return t * t * (3 - 2 * t)


class Props:
    """Knights that turn and beckon, and the walker's armoured hands (rules shared with the shot director page)."""

    def __init__(self, bpy, sc, cam, props, land):
        self.knights, self.hands, self.hand_props = [], None, [q for q in props if q.get("type") == "hands"]
        knights = [q for q in props if q.get("type", "knight") == "knight"]
        try:
            import armor
        except ImportError:
            armor = None
            print("armor.py not found: no knights or hands")
        if armor and knights:
            for i, q in enumerate(knights):
                root, arms = armor.make_knight(bpy, f"knight_{i}")
                root.location = (q["pos"][0], q["pos"][1], 0.0)
                for p_ in arms.values():
                    p_.rotation_mode = "ZYX"
                self.knights.append((q, root, arms))
        if armor and self.hand_props:
            self.hands = armor.make_gauntlets(bpy)
            for p_ in self.hands.values():
                p_.parent = cam
                p_.rotation_mode = "ZYX"

    @staticmethod
    def _children(o):
        out = []
        for c in o.children:
            out += [c] + Props._children(c)
        return out

    def key(self, t, f):
        for q, root, arms in self.knights:
            u = smooth(min(1.0, max(0.0, (t - q["t"]) / q["dur"])))
            yaw = math.radians(q["yaw0"] + (q["yaw1"] - q["yaw0"]) * u)
            root.rotation_euler = (0, 0, math.pi - yaw)
            root.keyframe_insert("rotation_euler", frame=f)
            side = -1 if -math.sin(math.radians(q["yaw1"])) > 0 else 1
            for sd, piv in arms.items():
                piv.rotation_euler = (-0.55 * u, -sd * 0.95 * u, 0) if sd == side else (0, 0, 0)
                piv.keyframe_insert("rotation_euler", frame=f)
        if not self.hands:
            return 0.0
        hu = max([smooth(min(1, max(0, (t - q["t"]) / .7))) * smooth(min(1, max(0, (q["t"] + q["dur"] - t) / .7)))
                  for q in self.hand_props] or [0.0])
        t0 = self.hand_props[0]["t"] + .9
        turn = smooth(min(1.0, max(0.0, (t - t0 - .3) / 1.1)))
        for sx, piv in self.hands.items():
            piv.location = (sx * (.112 + .04 * (1 - hu)), -.16 - .34 * (1 - hu) + .004 * math.sin(t * 1.3 + sx), -.52 + .1 * (1 - hu))
            piv.rotation_euler = (.5 + .4 * (1 - hu), sx * .2, sx * (-.25 - 2.4 * turn))
            piv.keyframe_insert("location", frame=f)
            piv.keyframe_insert("rotation_euler", frame=f)
            for c in self._children(piv):
                c.hide_render = hu <= 0
                c.keyframe_insert("hide_render", frame=f)
        return hu


class Portal:
    """Walking into the final painting: the canvas dissolves, the end wall and the frame go, the eyes adjust."""

    def __init__(self, bpy, sc, final, land):
        self.on, self.sc = land, sc
        if not land:
            return
        pic = next(o for o in bpy.data.objects if o.get("pieces") and o.active_material
                   and o.active_material.name == f"canvas_{Path(final).resolve().stem}")
        self.pieces = [bpy.data.objects[nm] for nm in pic["pieces"]]
        self.end = bpy.data.objects["end"]
        nt = pic.active_material.node_tree
        out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
        bsdf = nt.nodes["Principled BSDF"]
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        self.mix = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(tr.outputs[0], self.mix.inputs[1])
        nt.links.new(bsdf.outputs[0], self.mix.inputs[2])
        nt.links.new(self.mix.outputs[0], out.inputs["Surface"])
        self.t_in = None

    def key(self, pos, t, f, land_exposure):
        if not self.on:
            return
        y = pos[1]
        op = 1 - min(1.0, max(0.0, (y - 38.4) / 1.4))
        self.mix.inputs[0].default_value = op
        self.mix.inputs[0].keyframe_insert("default_value", frame=f)
        self.end.hide_render = y > 38.3
        self.end.keyframe_insert("hide_render", frame=f)
        for o in self.pieces:
            o.hide_render = op < 1
            o.keyframe_insert("hide_render", frame=f)
        # exposure: castle grade, a flood of daylight through the dissolving canvas, then the eyes adjust
        if op < 1 and self.t_in is None:
            self.t_in = t
        if self.t_in is None:
            e = -0.4
        else:
            k = t - self.t_in
            flood = -0.4 + 2.0 * smooth(min(1.0, k / 0.9))
            e = flood + (land_exposure - flood) * smooth(min(1.0, max(0.0, (k - 0.9) / 1.8)))
        self.sc.view_settings.exposure = e
        self.sc.view_settings.keyframe_insert("exposure", frame=f)


def sun_beams(land, cam, fov, sc, pos, f):
    """Aim the compositor's sun beams at where the sun sits in (or just outside) the frame."""
    import mathutils
    g = land["beams"]
    R = cam.rotation_quaternion.to_matrix()
    d = R.transposed() @ mathutils.Vector(land["sun"])
    strength, sp = 0.0, (0.5, 1.2)
    if d.z < 0 and pos[1] > END_Y:
        ty = math.tan(math.radians(fov) / 2)
        tx = ty * sc.render.resolution_x / sc.render.resolution_y
        sp = (0.5 + 0.5 * (d.x / -d.z) / tx, 0.5 + 0.5 * (d.y / -d.z) / ty)
        ang = math.degrees(math.acos(max(-1.0, min(1.0, -d.z))))
        strength = 0.28 * max(0.0, 1 - ang / 70.0) * smooth(min(1.0, (pos[1] - END_Y) / 2.0))
    g.inputs["Sun Position"].default_value = sp
    g.inputs["Strength"].default_value = strength
    g.inputs["Sun Position"].keyframe_insert("default_value", frame=f)
    g.inputs["Strength"].keyframe_insert("default_value", frame=f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--canvases", nargs="+", required=True)
    ap.add_argument("--final", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--final-words", help="the final painting with words on it (paint_words.py), burned in at --words-at")
    ap.add_argument("--words-at", type=float, default=22.0, help="seconds (in --seconds time) when the words appear")
    ap.add_argument("--path", choices=sorted(PATHS), default="tour")
    ap.add_argument("--path-json", help="keyframes exported from the shot director page (overrides --path)")
    ap.add_argument("--seconds", type=float, help="default: the path's authored length")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--step", type=int, default=1, help="render every Nth frame (previews)")
    ap.add_argument("--end", type=int, default=0)
    ap.add_argument("--size", default="720x1280")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--save-blend", help="also save the built scene as a .blend file")
    ap.add_argument("--resume", action="store_true", help="skip frames already in --out (restartable renders)")
    ap.add_argument("--land", action="store_true",
                    help="also build the photoreal landscape inside the final painting (painting_land.py) and walk into it")
    ap.add_argument("--land-exposure", type=float, default=0.25, help="exposure once the eyes have adjusted to daylight")
    a = ap.parse_args()
    custom = shot = None
    if a.path_json:
        shot, custom = load_path_json(a.path_json)
        if "words_at" in shot and "--words-at" not in " ".join(__import__("sys").argv):
            a.words_at = float(shot["words_at"])
    a.seconds = a.seconds or (custom[-1]["t"] if custom else PATHS[a.path][-1][0])
    import bpy
    size = tuple(int(v) for v in a.size.split("x"))
    build(bpy, [Path(c).resolve() for c in a.canvases], Path(a.final).resolve(), size, a.samples)
    sc = bpy.context.scene
    if a.final_words:
        reveal_words(bpy, bpy.data.materials[f"canvas_{Path(a.final).resolve().stem}"], Path(a.final_words).resolve(),
                     a.words_at, a.fps)
    if a.threads:
        sc.render.threads_mode, sc.render.threads = "FIXED", a.threads
    n = int(round(a.seconds * a.fps))
    sc.render.fps = a.fps
    sc.frame_start, sc.frame_end, sc.frame_step = a.start, (a.end or n), a.step
    import mathutils
    cam_data = bpy.data.cameras.new("cam")
    cam_data.sensor_fit = "VERTICAL"
    cam_data.clip_end = 8000.0                # the far hills and the Erdtree stand kilometres out
    cam = bpy.data.objects.new("cam", cam_data)
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.rotation_mode = "QUATERNION"
    path = camera_path(a.seconds, a.path, custom)
    sc.render.use_motion_blur, sc.render.motion_blur_shutter = True, 0.5
    land = None
    if a.land:
        import painting_land
        for o in [o for o in sc.objects if o.type == "LIGHT" and o.data.type == "SUN"]:
            bpy.data.objects.remove(o)          # the castle's moonlight; the sky has its own sun now
        land = painting_land.build_land(bpy, sc)
        sc.render.use_persistent_data = True    # keep the big scene between frames: only the camera moves
        sc.cycles.use_adaptive_sampling, sc.cycles.adaptive_threshold = True, 0.02
        sc.cycles.max_bounces, sc.cycles.diffuse_bounces, sc.cycles.glossy_bounces = 6, 3, 3
        sc.cycles.transparent_max_bounces, sc.cycles.sample_clamp_indirect = 16, 8
        cam_data.dof.use_dof = True
    props = (shot or {}).get("props", []) if a.path_json else []
    anim = Props(bpy, sc, cam, props, land is not None)
    portal = Portal(bpy, sc, a.final, land is not None)
    for f in range(1, n + 1):
        t = (f - 1) / a.fps
        pos, look, fov, roll = sample(path, t)
        cam.location = pos
        d = mathutils.Vector(look) - mathutils.Vector(pos)
        cam.rotation_quaternion = d.to_track_quat("-Z", "Y") @ mathutils.Quaternion((0, 0, 1), math.radians(roll))
        cam_data.angle_y = math.radians(fov)
        cam.keyframe_insert("location", frame=f)
        cam.keyframe_insert("rotation_quaternion", frame=f)
        cam_data.keyframe_insert("lens", frame=f)
        u_hands = anim.key(t, f)
        portal.key(pos, t, f, a.land_exposure)
        if land:
            focus = max(0.6, END_Y - 0.1 - pos[1]) if pos[1] < END_Y else 2.0 + 23.0 * smooth(min(1.0, (pos[1] - END_Y) / 3.0))
            cam_data.dof.focus_distance = focus + (0.55 - focus) * u_hands
            cam_data.dof.aperture_fstop = 8.0 + (2.8 - 8.0) * u_hands
            cam_data.dof.keyframe_insert("focus_distance", frame=f)
            cam_data.dof.keyframe_insert("aperture_fstop", frame=f)
            sun_beams(land, cam, fov, sc, pos, f)
    if a.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(a.save_blend).resolve()))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sc.render.image_settings.file_format = "PNG"
    sc.render.filepath = str(out.resolve() / "f_")
    if a.resume:
        sc.render.use_overwrite, sc.render.use_placeholder = False, True
        for f in out.glob("f_*.png"):  # empty placeholders left by a killed render
            if f.stat().st_size == 0:
                f.unlink()
    bpy.ops.render.render(animation=True)


if __name__ == "__main__":
    main()
