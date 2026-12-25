"""The landscape inside the final painting: a photoreal late-afternoon valley with a colossal golden tree.

Built by gothic_castle.py behind the end wall of the castle (y > 40.8) when the camera path walks into it.
Everything is procedural or CC0 Poly Haven (getassets.py --land): scanned rocks, trees, grass, ground
textures and an 8k sky.  The macro terrain shape (land_h) is shared with the shot director page, so the
walking camera keeps its eyes 1.7 m above this ground.
"""
import math
import random
from pathlib import Path

PH = Path(__file__).parent / "assets" / "polyhaven"
Y0, Y1, XW = 40.8, 230.0, 90.0          # terrain extent (m)
ENTRY = 1.9                              # the rise you step out onto (eye height there = canvas centre 3.6 m)
TOWERS = [(-38, 108, 20), (-15, 112, 16), (-6, 110, 19), (1, 118, 34)]
TREE = (20.0, 165.0)                     # the bearing of the Erdtree, seen from the rise
ERD_DIST, ERD_SCALE = 2400.0, 15.0
ERD_GLOW, ERD_AURA = 0.9, 1.0              # how strongly the crown's light bleeds out / the wide golden aura
ERD_INDEX = 7                            # object pass index of the tree (compositor haze/aura)       # it stands this far out, scaled up, rising from behind the hills
CLIFF = (48.0, 135.0, 14.0)
RUIN_Y, RUIN_X0, RUIN_X1 = 110.0, -46.0, 6.0
POND = (9.5, 61.0, 4.6, 3.0)             # centre x, y and radii
SUN_DIR = (-0.34, 0.94)                  # where the sun stands, seen from the painting (plan direction)
SUN_ELEV = 13.0                          # degrees


def land_h(x, y):
    """Macro ground height. Identical to landH() in the shot director page (keep them in sync)."""
    if y < Y0:
        return 0.0
    a = 0.25 + min(1.0, abs(x) / 22)
    m = max(0.0, 1 - math.hypot(x, y - 41) / 16)
    ms = m * m * (3 - 2 * m)
    h = (a * (1.6 * math.sin(x * .11 + 1.3) * math.cos(y * .083) + 1.1 * math.sin(x * .23 + y * .17)
              + .6 * math.cos(x * .41 - y * .29)) - 1.2 + max(0, y - 150) * .35 + max(0, abs(x) - 38) * .5
         - max(0, 1 - abs(y - 48) / 8) * 1.5)
    return ENTRY * ms + (1 - ms) * h


def _clamp(v, a=0.0, b=1.0):
    return max(a, min(b, v))


def _smooth(e0, e1, x):
    t = _clamp((x - e0) / (e1 - e0))
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ layout helpers
def trail_x(y):
    """Centre of the worn footpath: under the walking camera (x 0-0.2), then bending left to the ruins."""
    return 0.15 - 9.0 * _smooth(52.0, 108.0, y)


def trail_half(y):
    return 0.55 + 0.12 * math.sin(y * 0.71) + 0.08 * math.sin(y * 1.9 + 1.0)


def _pond_e(x, y):
    px, py, rx, ry = POND
    return ((x - px) / rx) ** 2 + ((y - py) / ry) ** 2


def pond_level():
    px, py, rx, ry = POND
    return min(land_h(px + rx * 1.15 * math.cos(a), py + ry * 1.15 * math.sin(a))
               for a in [i * math.pi / 18 for i in range(36)]) - 0.12


def ground_z(x, y):
    """Final ground height in Blender: land_h plus small undulations, the footpath groove and the pond bowl.
    Within ~1.5 m of the footpath it stays on land_h (the walking camera's eye height is measured from it)."""
    h = land_h(x, y)
    d_tr = abs(x - trail_x(y))
    k = _smooth(1.5, 7.0, d_tr) * _smooth(Y0, Y0 + 3.0, y)
    h += k * (0.28 * math.sin(x * 0.9 + y * 0.41) * math.cos(y * 0.73 - x * 0.31)
              + 0.12 * math.sin(x * 2.3 + 1.7) * math.sin(y * 1.9 + 0.4)
              + 0.05 * math.sin(x * 5.1 - y * 4.3))
    if y < 115:
        h -= 0.06 * (1 - _smooth(trail_half(y), trail_half(y) + 0.45, d_tr))
    e = _pond_e(x, y)
    if e < 1.7:
        lvl = pond_level()
        bowl = lvl - 0.55 * (1 - _smooth(0.0, 1.0, e)) - 0.08
        h = min(h, bowl + (h - bowl) * _smooth(0.85, 1.7, e))
    return h


def _cam_dist(x, y):
    """Distance from the walking camera's path (a short line on the footpath, y 41-50)."""
    yy = _clamp(y, 41.0, 50.0)
    return math.hypot(x - 0.1, y - yy)


# ------------------------------------------------------------------ materials
def _img(bpy, nt, path, non_color=False, vec=None, proj="BOX", blend=0.3):
    n = nt.nodes.new("ShaderNodeTexImage")
    n.image = bpy.data.images.load(str(path), check_existing=True)
    if non_color:
        n.image.colorspace_settings.name = "Non-Color"
    n.projection = proj
    if proj == "BOX":
        n.projection_blend = blend
    if vec is not None:
        nt.links.new(vec, n.inputs["Vector"])
    return n


def _maps(folder):
    t = PH / folder / "textures"
    pick = lambda k: next(iter(sorted(t.glob(f"*_{k}_*.jpg"))), None)
    return {k: pick(k) for k in ("diff", "nor_gl", "rough", "arm")}


def pbr_nodes(bpy, nt, folder, vec, tint=None, proj="BOX"):
    """(color, roughness, normal-color) sockets of a Poly Haven texture set sampled at `vec`."""
    m = _maps(folder)
    d = _img(bpy, nt, m["diff"], vec=vec, proj=proj)
    col = d.outputs["Color"]
    if tint:
        mx = nt.nodes.new("ShaderNodeMix")
        mx.data_type, mx.blend_type = "RGBA", "MULTIPLY"
        mx.inputs["Factor"].default_value = 1.0
        nt.links.new(col, mx.inputs[6])
        mx.inputs[7].default_value = (*tint, 1)
        col = mx.outputs[2]
    if m["rough"]:
        rough = _img(bpy, nt, m["rough"], True, vec, proj).outputs["Color"]
    elif m["arm"]:
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(_img(bpy, nt, m["arm"], True, vec, proj).outputs["Color"], sep.inputs[0])
        rough = sep.outputs[1]
    else:
        rough = None
    nrm = _img(bpy, nt, m["nor_gl"], True, vec, proj).outputs["Color"]
    return col, rough, nrm


def _world_vec(bpy, nt, scale, rot_z=0.0, offset=(0, 0, 0)):
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (scale, scale, scale)
    mp.inputs["Rotation"].default_value = (0, 0, rot_z)
    mp.inputs["Location"].default_value = offset
    nt.links.new(geo.outputs["Position"], mp.inputs["Vector"])
    return mp.outputs["Vector"]


def _mix(nt, fac, a, b, kind="RGBA"):
    m = nt.nodes.new("ShaderNodeMix")
    m.data_type = kind
    if isinstance(fac, float):
        m.inputs["Factor"].default_value = fac
    else:
        nt.links.new(fac, m.inputs["Factor"])
    ia, ib = (6, 7) if kind == "RGBA" else (2, 3)
    for sock, v in ((m.inputs[ia], a), (m.inputs[ib], b)):
        if isinstance(v, (float, int)):
            sock.default_value = v
        else:
            nt.links.new(v, sock)
    return m.outputs[2] if kind == "RGBA" else m.outputs[0]


def _math(nt, op, a, b=None, clamp=False):
    m = nt.nodes.new("ShaderNodeMath")
    m.operation, m.use_clamp = op, clamp
    for i, v in enumerate((a, b)):
        if v is None:
            continue
        if isinstance(v, (float, int)):
            m.inputs[i].default_value = v
        else:
            nt.links.new(v, m.inputs[i])
    return m.outputs[0]


def _noise(nt, vec, scale, detail=4.0, rough=0.55):
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = detail
    n.inputs["Roughness"].default_value = rough
    nt.links.new(vec, n.inputs["Vector"])
    return n.outputs["Fac"] if "Fac" in n.outputs else n.outputs[0]


def _ramp(nt, fac, lo, hi):
    """Remap fac so lo..hi -> 0..1 (clamped, smooth)."""
    m = nt.nodes.new("ShaderNodeMapRange")
    m.interpolation_type = "SMOOTHSTEP"
    m.inputs["From Min"].default_value, m.inputs["From Max"].default_value = lo, hi
    nt.links.new(fac, m.inputs["Value"])
    return m.outputs["Result"]


def ground_material(bpy):
    """Meadow (aerial scan) + forest-floor detail, worn footpath, rocky slopes, wet pond bank."""
    mat = bpy.data.materials.new("land_ground")
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    v_big = _world_vec(bpy, nt, 1 / 7.0)
    v_mid = _world_vec(bpy, nt, 1 / 2.2, 0.6)
    v_trail = _world_vec(bpy, nt, 1 / 1.6, 0.3)
    v_rock = _world_vec(bpy, nt, 1 / 3.0, 1.1)
    g_c, g_r, g_n = pbr_nodes(bpy, nt, "aerial_grass_rock", v_big, tint=(0.86, 0.9, 0.62))
    f_c, f_r, f_n = pbr_nodes(bpy, nt, "forest_ground_04", v_mid, tint=(0.95, 0.92, 0.7))
    t_c, t_r, t_n = pbr_nodes(bpy, nt, "brown_mud_leaves_01", v_trail, tint=(0.9, 0.82, 0.68))
    r_c, r_r, r_n = pbr_nodes(bpy, nt, "rocky_terrain_02", v_rock)
    vec = _world_vec(bpy, nt, 1.0)
    # meadow: mix the aerial scan with forest-floor detail in noisy patches
    patch = _ramp(nt, _noise(nt, vec, 0.11, 5), 0.45, 0.62)
    col = _mix(nt, patch, g_c, f_c)
    rough = _mix(nt, patch, g_r, f_r, "FLOAT") if g_r and f_r else 0.85
    nrm = _mix(nt, patch, g_n, f_n)
    # rocky where steep
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geo.outputs["Normal"], sep.inputs[0])
    steep = _ramp(nt, sep.outputs["Z"], 0.9, 0.78)
    col = _mix(nt, steep, col, r_c)
    rough = _mix(nt, steep, rough, r_r, "FLOAT") if r_r else rough
    nrm = _mix(nt, steep, nrm, r_n)
    # footpath (mesh attribute "trail", 0..1, with a noisy edge) and the wet pond bank ("wet")
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "trail"
    edge = _math(nt, "ADD", at.outputs["Fac"], _math(nt, "MULTIPLY", _math(nt, "SUBTRACT", _noise(nt, vec, 3.5, 3), 0.5), 0.6))
    tr = _ramp(nt, edge, 0.35, 0.65)
    col = _mix(nt, tr, col, t_c)
    rough = _mix(nt, tr, rough, t_r, "FLOAT") if t_r else rough
    nrm = _mix(nt, tr, nrm, t_n)
    wet = nt.nodes.new("ShaderNodeAttribute")
    wet.attribute_name = "wet"
    darken = nt.nodes.new("ShaderNodeMix")
    darken.data_type, darken.blend_type = "RGBA", "MULTIPLY"
    nt.links.new(wet.outputs["Fac"], darken.inputs["Factor"])
    nt.links.new(col, darken.inputs[6])
    darken.inputs[7].default_value = (0.45, 0.43, 0.4, 1)
    col = darken.outputs[2]
    rough = _mix(nt, wet.outputs["Fac"], rough, 0.25, "FLOAT")
    nt.links.new(col, bsdf.inputs["Base Color"])
    if not isinstance(rough, float):
        nt.links.new(rough, bsdf.inputs["Roughness"])
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = 1.2
    nt.links.new(nrm, nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Specular IOR Level"].default_value = 0.35
    return mat


def stone_material(bpy, name="land_ruin_stone"):
    """Weathered ruin masonry with moss on top-facing surfaces and lower courses."""
    mat = bpy.data.materials.get(name)
    if mat:
        return mat
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    v = _world_vec(bpy, nt, 1 / 2.6)
    s_c, s_r, s_n = pbr_nodes(bpy, nt, "rabdentse_ruins_wall", v, tint=(0.92, 0.88, 0.8))
    m_c, m_r, m_n = pbr_nodes(bpy, nt, "mossy_stone_wall", _world_vec(bpy, nt, 1 / 2.0, 0.7))
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geo.outputs["Normal"], sep.inputs[0])
    sepp = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geo.outputs["Position"], sepp.inputs[0])
    up = _ramp(nt, sep.outputs["Z"], 0.35, 0.8)
    noise = _noise(nt, _world_vec(bpy, nt, 1.0), 0.35, 6)
    low = _ramp(nt, _math(nt, "SUBTRACT", sepp.outputs["Z"], _math(nt, "MULTIPLY", noise, 6.0)), 1.5, -1.5)
    moss = _math(nt, "MAXIMUM", _math(nt, "MULTIPLY", up, _ramp(nt, noise, 0.35, 0.55)), _math(nt, "MULTIPLY", low, 0.85))
    nt.links.new(_mix(nt, moss, s_c, m_c), bsdf.inputs["Base Color"])
    if s_r and m_r:
        nt.links.new(_mix(nt, moss, s_r, m_r, "FLOAT"), bsdf.inputs["Roughness"])
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = 1.4
    nt.links.new(_mix(nt, moss, s_n, m_n), nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def water_material(bpy):
    mat = bpy.data.materials.new("land_water")
    nt = mat.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0.012, 0.018, 0.014, 1)
    b.inputs["Roughness"].default_value = 0.025
    b.inputs["IOR"].default_value = 1.333
    b.inputs["Specular IOR Level"].default_value = 0.5
    vec = _world_vec(bpy, nt, 1.0)
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.06
    bump.inputs["Distance"].default_value = 0.02
    nt.links.new(_math(nt, "ADD", _noise(nt, vec, 2.2, 3, 0.5), _math(nt, "MULTIPLY", _noise(nt, vec, 9.0, 2), 0.3)), bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    return mat


# ------------------------------------------------------------------ geometry
def _axis_samples(lo, hi, centre, s0, grow):
    """Sample positions from lo..hi, spacing s0 at `centre`, growing by `grow` per metre away from it."""
    out = [centre]
    x = centre
    while x < hi:
        x += s0 + grow * abs(x - centre)
        out.append(min(x, hi))
    x = centre
    while x > lo:
        x -= s0 + grow * abs(x - centre)
        out.insert(0, max(x, lo))
    return out


def build_terrain(bpy, mat, fine=0.22):
    import bmesh
    xs = _axis_samples(-XW, XW, 0.0, fine, 0.028)
    ys = [y for y in _axis_samples(Y0 - 30, Y1, Y0 + 6, fine, 0.02) if y >= Y0]
    if ys[0] > Y0:
        ys.insert(0, Y0)
    me = bpy.data.meshes.new("land_terrain")
    bm = bmesh.new()
    grid = [[bm.verts.new((x, y, ground_z(x, y))) for x in xs] for y in ys]
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            bm.faces.new((grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]))
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    o = bpy.data.objects.new("land_terrain", me)
    bpy.context.scene.collection.objects.link(o)
    me.materials.append(mat)
    # per-vertex attributes: footpath mask, wet bank, scatter densities
    n = len(me.vertices)
    co = [v.co for v in me.vertices]
    def attr(name, fn):
        a = me.attributes.new(name, "FLOAT", "POINT")
        a.data.foreach_set("value", [fn(c.x, c.y) for c in co])
    def trail(x, y):
        if y > 116:
            return 0.0
        return 1 - _smooth(trail_half(y) - 0.15, trail_half(y) + 0.25, abs(x - trail_x(y)))
    def wet(x, y):
        e = _pond_e(x, y)
        return 1 - _smooth(1.0, 1.45, e)
    attr("trail", trail)
    attr("wet", wet)
    def open_ground(x, y):   # 0 on the path, in the pond, at the ruins and under the tree roots
        k = _smooth(0.25, 0.6, abs(x - trail_x(y)) - trail_half(y)) if y < 116 else 1.0
        k *= _smooth(1.05, 1.5, _pond_e(x, y))
        if abs(y - RUIN_Y) < 2.5 and RUIN_X0 - 2 < x < RUIN_X1 + 2:
            k = 0.0
        if math.hypot(x - TREE[0], y - TREE[1]) < 16:
            k = 0.0
        return k
    def near(x, y, r0, r1):
        return 1 - _smooth(r0, r1, _cam_dist(x, y))
    # densities in instances per square metre
    attr("d_grass", lambda x, y: open_ground(x, y) * (18.0 * near(x, y, 6, 40) + 1.6 * (1 - _smooth(110, 160, y))))
    attr("d_tall", lambda x, y: open_ground(x, y) * 2.2 * near(x, y, 4, 22)
         * _smooth(0.3, 0.8, 0.5 + 0.5 * math.sin(x * 0.37 + 1.1) * math.cos(y * 0.29)))
    attr("d_flower", lambda x, y: open_ground(x, y) * 1.4 * near(x, y, 5, 30)
         * _smooth(0.55, 0.85, 0.5 + 0.5 * math.sin(x * 0.53 - 0.4) * math.sin(y * 0.47 + 2.0)))
    attr("d_shrub", lambda x, y: open_ground(x, y) * 0.07 * _smooth(3.5, 9, _cam_dist(x, y)) * (1 - _smooth(90, 120, y)))
    attr("d_pebble", lambda x, y: (trail(x, y) * 2.5 + (1 - _smooth(1.0, 1.3, _pond_e(x, y))) * _smooth(0.8, 1.0, _pond_e(x, y)) * 6.0) * near(x, y, 4, 24))
    return o


def build_pond(bpy):
    px, py, rx, ry = POND
    bpy.ops.mesh.primitive_circle_add(vertices=96, radius=1.0, fill_type="NGON", location=(px, py, pond_level()))
    o = bpy.context.active_object
    o.name = "land_pond"
    o.scale = (rx * 1.3, ry * 1.3, 1)
    o.data.materials.append(water_material(bpy))
    return o


def _box(bpy, name, c, size, mat, rot_z=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=c)
    o = bpy.context.active_object
    o.name = name
    o.scale = size
    o.rotation_euler[2] = rot_z
    bpy.ops.object.transform_apply(location=False, scale=True, rotation=True)
    o.data.materials.append(mat)
    return o


def _jag_top(o, z_top, amp, rnd):
    """Break the top of a box: knock its top vertices down unevenly (a ruined, weathered edge)."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.subdivide_edges(bm, edges=[e for e in bm.edges], cuts=5, use_grid_fill=True)
    zt = z_top - o.location.z          # the mesh is in local space (origin at the box centre)
    for v in bm.verts:
        if v.co.z > zt - 0.01:
            v.co.z -= rnd.random() * amp
    bm.to_mesh(o.data)
    bm.free()


def build_ruins(bpy, rnd):
    import bmesh
    stone = stone_material(bpy)
    objs = []
    # arcade: square piers with pointed arches, partly collapsed
    x = RUIN_X0
    i = 0
    while x <= RUIN_X1:
        gz = ground_z(x, RUIN_Y) - 0.6
        broken = -23 < x < -16 or rnd.random() < 0.18
        h = (rnd.uniform(2.5, 5.0) if broken else 9.0)
        p = _box(bpy, "ruin_pier", (x, RUIN_Y, gz + h / 2), (1.5, 1.6, h), stone)
        _jag_top(p, gz + h, 0.9 if broken else 0.25, rnd)
        p.modifiers.new("bevel", "BEVEL").width = 0.05
        objs.append(p)
        if x + 4.6 <= RUIN_X1 and not broken and rnd.random() > 0.15:
            # arch span: a slab with a pointed opening (boolean)
            ax = x + 2.3
            span = _box(bpy, "ruin_span", (ax, RUIN_Y, gz + 9.8), (4.6, 1.3, 3.6), stone)
            bm = bmesh.new()
            half, spring, n = 1.55, 0.0, 12
            s = 2 * half
            left = [(half + s * math.cos(math.radians(a)), spring + s * math.sin(math.radians(a)))
                    for a in [180 - 60 * k / n for k in range(n + 1)]]
            right = [(-px_, pz) for px_, pz in reversed(left)]
            pts = [(-half, -2.0)] + left + right[1:] + [(half, -2.0)]
            fa = [bm.verts.new((ax + px_, RUIN_Y - 1.0, gz + 6.8 + pz)) for px_, pz in pts]
            fb = [bm.verts.new((ax + px_, RUIN_Y + 1.0, gz + 6.8 + pz)) for px_, pz in pts]
            bm.faces.new(fa)
            bm.faces.new(list(reversed(fb)))
            for k in range(len(pts)):
                k2 = (k + 1) % len(pts)
                bm.faces.new((fa[k], fa[k2], fb[k2], fb[k]))
            me = bpy.data.meshes.new("arch_cut")
            bm.to_mesh(me)
            bm.free()
            cut = bpy.data.objects.new("arch_cut", me)
            bpy.context.scene.collection.objects.link(cut)
            m = span.modifiers.new("arch", "BOOLEAN")
            m.object, m.operation = cut, "DIFFERENCE"
            bpy.context.view_layer.objects.active = span
            bpy.ops.object.modifier_apply(modifier="arch")
            bpy.data.objects.remove(cut)
            _jag_top(span, gz + 9.8 + 1.8, 0.7, rnd)
            objs.append(span)
        x += 4.6
        i += 1
    # towers: square keeps with arrow slits; the tall slim one keeps its crenellations
    for k, (tx, ty, th) in enumerate(TOWERS):
        w = 3.4 if k == 3 else 5.2
        gz = min(ground_z(tx + dx, ty + dy) for dx in (-w / 2, w / 2) for dy in (-w / 2, w / 2)) - 0.8
        t = _box(bpy, "ruin_tower", (tx, ty, gz + th / 2), (w, w, th), stone, rot_z=rnd.uniform(-0.15, 0.15))
        if k != 3:
            _jag_top(t, gz + th, rnd.uniform(1.5, 3.5), rnd)
        for s_ in range(3):
            slit = _box(bpy, "slit", (tx, ty - w / 2, gz + th * (0.35 + 0.18 * s_)), (0.25, 0.8, 1.4), stone)
            m = t.modifiers.new("slit", "BOOLEAN")
            m.object, m.operation = slit, "DIFFERENCE"
            bpy.context.view_layer.objects.active = t
            bpy.ops.object.modifier_apply(modifier="slit")
            bpy.data.objects.remove(slit)
        if k == 3:
            for cx in (-1, 0, 1):
                for cy in (-1, 1):
                    objs.append(_box(bpy, "merlon", (tx + cx * w * 0.36, ty + cy * w * 0.42, gz + th + 0.5), (0.7, 0.5, 1.0), stone))
                    objs.append(_box(bpy, "merlon", (tx + cy * w * 0.42, ty + cx * w * 0.36, gz + th + 0.5), (0.5, 0.7, 1.0), stone))
        bev = t.modifiers.new("bevel", "BEVEL")
        bev.width = 0.06
        objs.append(t)
    # fallen blocks around the ruins
    for _ in range(40):
        bx = rnd.uniform(RUIN_X0 - 4, RUIN_X1 + 6)
        by = RUIN_Y + rnd.uniform(-7, 6)
        s = rnd.uniform(0.5, 1.4)
        b = _box(bpy, "rubble", (bx, by, ground_z(bx, by) + s * 0.25), (s * 1.3, s, s * 0.7), stone, rnd.uniform(0, 3))
        b.rotation_euler[0] = rnd.uniform(-0.3, 0.3)
        objs.append(b)
    return objs


# ------------------------------------------------------------------ CC0 scans: variants, scattering, placement
def import_variants(bpy, asset, keep=None):
    """Import a Poly Haven glTF into a hidden collection; every mesh becomes one variant object with its
    transforms applied and its origin at the centre of its base (so it can be instanced on the ground)."""
    coll = bpy.data.collections.get("src_" + asset)
    if coll:
        return coll
    coll = bpy.data.collections.new("src_" + asset)
    bpy.context.scene.collection.children.link(coll)
    f = next((PH / asset).glob("*.gltf"))
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(f))
    new = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new if o.type == "MESH"]
    bpy.context.view_layer.update()
    for o in meshes:
        mw = o.matrix_world.copy()
        o.parent = None
        o.data = o.data.copy() if o.data.users > 1 else o.data
        o.data.transform(mw)
        o.matrix_world.identity()
        vs = [v.co for v in o.data.vertices]
        cx = (min(v.x for v in vs) + max(v.x for v in vs)) / 2
        cy = (min(v.y for v in vs) + max(v.y for v in vs)) / 2
        z0 = min(v.z for v in vs)
        import mathutils
        o.data.transform(mathutils.Matrix.Translation((-cx, -cy, -z0)))
        for c in list(o.users_collection):
            c.objects.unlink(o)
        coll.objects.link(o)
    for o in new:
        if o.type != "MESH":
            bpy.data.objects.remove(o)
    if keep is not None:
        for i, o in enumerate(sorted(coll.objects, key=lambda o: o.name)):
            if i not in keep:
                bpy.data.objects.remove(o)
    lc = bpy.context.view_layer.layer_collection.children.get(coll.name)
    if lc:
        lc.exclude = True
    return coll


def scatter_modifier(bpy, terrain, layers, seed=1):
    """Geometry-nodes scatter on the terrain. layers: [(density_attribute, collection, scale_min, scale_max, tilt)]
    Each layer distributes points by the per-vertex density attribute and instances a random variant
    from the collection with random heading, scale and a little tilt."""
    ng = bpy.data.node_groups.new("land_scatter", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N = ng.nodes
    gin, gout = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    join = N.new("GeometryNodeJoinGeometry")
    ng.links.new(gin.outputs[0], join.inputs[0])
    for k, (attr, coll, s0, s1, tilt) in enumerate(layers):
        dist = N.new("GeometryNodeDistributePointsOnFaces")
        dist.distribute_method = "RANDOM"
        na = N.new("GeometryNodeInputNamedAttribute")
        na.data_type = "FLOAT"
        na.inputs["Name"].default_value = attr
        ng.links.new(gin.outputs[0], dist.inputs["Mesh"])
        ng.links.new(na.outputs[0], dist.inputs["Density"])
        dist.inputs["Seed"].default_value = seed * 101 + k
        ci = N.new("GeometryNodeCollectionInfo")
        ci.inputs["Collection"].default_value = coll
        ci.inputs["Separate Children"].default_value = True
        ci.inputs["Reset Children"].default_value = True
        inst = N.new("GeometryNodeInstanceOnPoints")
        ng.links.new(dist.outputs["Points"], inst.inputs["Points"])
        ng.links.new(ci.outputs[0], inst.inputs["Instance"])
        inst.inputs["Pick Instance"].default_value = True
        ri = N.new("FunctionNodeRandomValue")
        ri.data_type = "INT"
        ri.inputs["Min"].default_value, ri.inputs["Max"].default_value = 0, max(0, len(coll.objects) - 1)
        ri.inputs["Seed"].default_value = seed * 7 + k
        ng.links.new(ri.outputs[0], inst.inputs["Instance Index"])
        rr = N.new("FunctionNodeRandomValue")
        rr.data_type = "FLOAT_VECTOR"
        rr.inputs["Min"].default_value = (-tilt, -tilt, 0)
        rr.inputs["Max"].default_value = (tilt, tilt, 2 * math.pi)
        rr.inputs["Seed"].default_value = seed * 13 + k
        ng.links.new(rr.outputs[0], inst.inputs["Rotation"])
        rs = N.new("FunctionNodeRandomValue")
        rs.data_type = "FLOAT"
        rs.inputs["Min"].default_value, rs.inputs["Max"].default_value = s0, s1
        rs.inputs["Seed"].default_value = seed * 17 + k
        ng.links.new(rs.outputs[0], inst.inputs["Scale"])
        ng.links.new(inst.outputs[0], join.inputs[0])
    ng.links.new(join.outputs[0], gout.inputs[0])
    mod = terrain.modifiers.new("scatter", "NODES")
    mod.node_group = ng
    return mod


def place(bpy, coll, spots, name):
    """Instance random variants of `coll` at explicit spots [(x, y, scale, heading)] standing on the ground."""
    variants = sorted(coll.objects, key=lambda o: o.name)
    out = []
    for i, (x, y, sc, rot) in enumerate(spots):
        src = variants[i % len(variants)]
        o = bpy.data.objects.new(f"{name}_{i}", src.data)
        o.location = (x, y, ground_z(x, y) - 0.15 * sc)
        o.scale = (sc, sc, sc)
        o.rotation_euler[2] = rot
        bpy.context.scene.collection.objects.link(o)
        out.append(o)
    return out


def build_far(bpy, rnd):
    """Distant hills to the horizon (a ring of low-res terrain), scanned mountainsides for skyline peaks."""
    import bmesh
    mat = bpy.data.materials.get("land_ground")
    me = bpy.data.meshes.new("land_far")
    bm = bmesh.new()
    rings = [0, 1, 2, 3.5, 5.5, 8, 12, 18, 26]          # x 100 m beyond the near terrain
    angs = 160
    cx, cy = 0.0, 120.0
    verts = []
    for r in rings:
        row = []
        for a in range(angs):
            t = 2 * math.pi * a / angs
            rad = 140 + r * 100
            x, y = cx + rad * math.cos(t), cy + rad * 1.15 * math.sin(t)
            hill = (r / 26) ** 0.7 * (55 + 45 * math.sin(t * 3 + 1.2) + 30 * math.sin(t * 7 + 0.4)
                                      + 18 * math.sin(t * 13 + 2.2)) if r > 0 else 0
            z = land_h(max(-XW, min(XW, x)), max(Y0, min(Y1, y))) - 2 + hill
            row.append(bm.verts.new((x, y, z)))
        verts.append(row)
    for j in range(len(rings) - 1):
        for a in range(angs):
            b = (a + 1) % angs
            bm.faces.new((verts[j][a], verts[j][b], verts[j + 1][b], verts[j + 1][a]))
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    far = bpy.data.objects.new("land_far", me)
    bpy.context.scene.collection.objects.link(far)
    me.materials.append(mat)
    # skyline cliffs: the scanned mountainside, scaled up, on the far left and right
    coll = import_variants(bpy, "mountainside")
    src = sorted(coll.objects, key=lambda o: o.name)[0]
    for i, (x, y, sc, rot) in enumerate([(-700, 1150, 24, 0.6), (-260, 1400, 30, 2.4), (520, 1250, 28, 3.6),
                                         (900, 800, 20, 4.4), (150, 1600, 34, 1.3), (-1000, 700, 22, 5.1)]):
        o = bpy.data.objects.new(f"far_peak_{i}", src.data)
        o.location = (x, y, -25)
        o.scale = (sc * 1.4, sc * 1.4, sc * 0.85)
        o.rotation_euler[2] = rot
        bpy.context.scene.collection.objects.link(o)
    # the cliff on the right of the painting
    o = bpy.data.objects.new("cliff", src.data)
    o.location = (CLIFF[0], CLIFF[1], ground_z(CLIFF[0], CLIFF[1]) - 4)
    o.scale = (3.6, 3.6, 2.6)
    o.rotation_euler[2] = 4.0
    bpy.context.scene.collection.objects.link(o)
    return far


def setup_world(bpy, sc):
    """8k late-afternoon sky (CC0), rotated so the sun stands ahead-left of the footpath."""
    hdr = next((PH / "hdri").glob("qwantani_late_afternoon_puresky*.hdr"))     # other places keep their skies there too
    w = bpy.data.worlds.new("land_sky")
    sc.world = w
    nt = w.node_tree
    bg = nt.nodes["Background"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str(hdr), check_existing=True)
    # the sun in this sky is at plan angle -36.1 deg (= 143.9 + 180; atan2(y, x)); turn it to SUN_DIR
    want = math.degrees(math.atan2(SUN_DIR[1], SUN_DIR[0]))
    mp.inputs["Rotation"].default_value = (0, 0, math.radians(143.9 - want + 180.0))   # verified by rendering
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    warm = nt.nodes.new("ShaderNodeMix")
    warm.data_type, warm.blend_type = "RGBA", "MULTIPLY"
    warm.inputs["Factor"].default_value = 1.0
    warm.inputs[7].default_value = (1.0, 0.86, 0.66, 1)      # golden late-afternoon grade
    nt.links.new(env.outputs["Color"], warm.inputs[6])
    nt.links.new(warm.outputs[2], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.0
    w.mist_settings.start, w.mist_settings.depth, w.mist_settings.falloff = 15.0, 520.0, "QUADRATIC"
    ang = math.radians(19.1)
    n = math.hypot(*SUN_DIR)
    return (SUN_DIR[0] / n * math.cos(ang), SUN_DIR[1] / n * math.cos(ang), math.sin(ang))


def compositor(bpy, sc, haze=(0.95, 0.82, 0.6)):
    """Lens and atmosphere: aerial haze from the mist pass, bloom around bright light, sun beams,
    faint lens ghosts, slight chromatic aberration and a vignette. Returns the sun-beams glare node."""
    sc.view_layers[0].use_pass_mist = True
    sc.render.compositor_device = "CPU"     # headless helpers have no GPU: the default device aborts
    ng = bpy.data.node_groups.new("land_comp", "CompositorNodeTree")
    sc.compositing_node_group = ng
    ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    N, L = ng.nodes, ng.links
    rl = N.new("CompositorNodeRLayers")
    out = N.new("NodeGroupOutput")
    # haze on the land only: the film is transparent, the sky comes from the environment pass behind it
    sc.render.film_transparent = True
    sc.view_layers[0].use_pass_environment = True
    ao = N.new("CompositorNodeAlphaOver")
    L.new(rl.outputs["Environment"], ao.inputs["Background"])
    L.new(rl.outputs["Image"], ao.inputs["Foreground"])
    hz = N.new("ShaderNodeMix")
    hz.data_type = "RGBA"
    mm = N.new("ShaderNodeMath")
    mm.operation = "MULTIPLY"
    L.new(rl.outputs["Mist"], mm.inputs[0])
    L.new(rl.outputs["Alpha"], mm.inputs[1])
    mm2 = N.new("ShaderNodeMath")
    mm2.operation = "MULTIPLY"
    mm2.inputs[1].default_value = 0.6
    L.new(mm.outputs[0], mm2.inputs[0])
    # the Erdtree (object index ERD_INDEX) keeps more of its own colour through the haze ...
    sc.view_layers[0].use_pass_object_index = True
    idm = N.new("CompositorNodeIDMask")
    if "Index" in idm.inputs:
        idm.inputs["Index"].default_value = ERD_INDEX
    else:
        idm.index = ERD_INDEX
    for k in ("Anti-Alias", "Anti-Aliasing"):
        if k in idm.inputs:
            idm.inputs[k].default_value = True
    L.new(rl.outputs["Object Index"], idm.inputs[0])
    keep = N.new("ShaderNodeMath")
    keep.operation = "MULTIPLY_ADD"                 # 1 - 0.7 * tree
    keep.inputs[1].default_value, keep.inputs[2].default_value = -0.7, 1.0
    L.new(idm.outputs[0], keep.inputs[0])
    mm3 = N.new("ShaderNodeMath")
    mm3.operation = "MULTIPLY"
    L.new(mm2.outputs[0], mm3.inputs[0])
    L.new(keep.outputs[0], mm3.inputs[1])
    L.new(mm3.outputs[0], hz.inputs["Factor"])
    L.new(ao.outputs["Image"], hz.inputs[6])
    hz.inputs[7].default_value = (*haze, 1)
    # ... and a wide golden aura glows around it, over the sky and the hills in front
    ab = N.new("CompositorNodeBlur")
    r = 0.22 * sc.render.resolution_x * sc.render.resolution_percentage / 100   # same look at any size
    ab.inputs["Size"].default_value = (r, r)
    L.new(idm.outputs[0], ab.inputs[0])
    tint = N.new("ShaderNodeMix")
    tint.data_type, tint.blend_type = "RGBA", "MULTIPLY"
    tint.inputs["Factor"].default_value = 1.0
    L.new(ab.outputs[0], tint.inputs[6])
    tint.inputs[7].default_value = (1.0, 0.72, 0.26, 1)
    aura = N.new("ShaderNodeMix")
    aura.data_type, aura.blend_type = "RGBA", "ADD"
    aura.inputs["Factor"].default_value = ERD_AURA
    gold = N.new("ShaderNodeMix")                   # grade the tree itself toward warm gold
    gold.data_type, gold.blend_type = "RGBA", "MULTIPLY"
    gm = N.new("ShaderNodeMath")
    gm.operation = "MULTIPLY"
    gm.inputs[1].default_value = 0.5
    L.new(idm.outputs[0], gm.inputs[0])
    L.new(gm.outputs[0], gold.inputs["Factor"])
    L.new(hz.outputs[2], gold.inputs[6])
    gold.inputs[7].default_value = (1.0, 0.86, 0.46, 1)
    L.new(gold.outputs[2], aura.inputs[6])
    L.new(tint.outputs[2], aura.inputs[7])
    # inner glow: the tree's own light bleeding out of the crown (blur of the tree pixels only)
    only = N.new("ShaderNodeMix")
    only.data_type, only.blend_type = "RGBA", "MULTIPLY"
    L.new(idm.outputs[0], only.inputs["Factor"])
    L.new(gold.outputs[2], only.inputs[6])
    only.inputs[7].default_value = (0, 0, 0, 1)
    keepc = N.new("ShaderNodeMix")                  # tree pixels, black elsewhere
    keepc.data_type, keepc.blend_type = "RGBA", "SUBTRACT"
    keepc.inputs["Factor"].default_value = 1.0
    L.new(gold.outputs[2], keepc.inputs[6])
    L.new(only.outputs[2], keepc.inputs[7])
    ib = N.new("CompositorNodeBlur")
    ri = 0.045 * sc.render.resolution_x * sc.render.resolution_percentage / 100
    ib.inputs["Size"].default_value = (ri, ri)
    L.new(keepc.outputs[2], ib.inputs[0])
    ig = N.new("ShaderNodeMix")
    ig.data_type, ig.blend_type = "RGBA", "MULTIPLY"
    ig.inputs["Factor"].default_value = 1.0
    L.new(ib.outputs[0], ig.inputs[6])
    ig.inputs[7].default_value = (1.0, 0.78, 0.36, 1)
    glow = N.new("ShaderNodeMix")
    glow.data_type, glow.blend_type = "RGBA", "ADD"
    glow.inputs["Factor"].default_value = ERD_GLOW
    L.new(aura.outputs[2], glow.inputs[6])
    L.new(ig.outputs[2], glow.inputs[7])
    img = glow.outputs[2]

    def glare(src, kind, **kw):
        g = N.new("CompositorNodeGlare")
        g.inputs["Type"].default_value = kind
        g.inputs["Quality"].default_value = "High"
        for k, v in kw.items():
            g.inputs[k].default_value = v
        L.new(src, g.inputs["Image"])
        return g
    bloom = glare(img, "Bloom", Threshold=1.2, Strength=0.35, Size=0.85)
    beams = glare(bloom.outputs["Image"], "Sun Beams", Threshold=2.0, Strength=0.0, Size=0.35)
    ld = N.new("CompositorNodeLensdist")
    L.new(beams.outputs["Image"], ld.inputs["Image"])
    for k, v in (("Distortion", -0.012), ("Dispersion", 0.012)):
        if k in ld.inputs:
            ld.inputs[k].default_value = v
    # vignette: a soft ellipse; outside it the picture darkens by up to 40 %
    em = N.new("CompositorNodeEllipseMask")
    if "Size" in em.inputs:
        em.inputs["Size"].default_value = (1.25, 1.1)
    bl = N.new("CompositorNodeBlur")
    if "Size" in bl.inputs:
        bl.inputs["Size"].default_value = (260, 260)
    L.new(em.outputs[0], bl.inputs["Image"])
    vinv = N.new("ShaderNodeMath")
    vinv.operation, vinv.use_clamp = "MULTIPLY_ADD", True
    vinv.inputs[1].default_value, vinv.inputs[2].default_value = -0.4, 0.4
    L.new(bl.outputs[0], vinv.inputs[0])
    vg = N.new("ShaderNodeMix")
    vg.data_type = "RGBA"
    L.new(vinv.outputs[0], vg.inputs["Factor"])
    L.new(ld.outputs["Image"], vg.inputs[6])
    vg.inputs[7].default_value = (0.0, 0.0, 0.0, 1)
    L.new(vg.outputs[2], out.inputs[0])
    return beams


# ------------------------------------------------------------------ the whole landscape
def _spots(rnd, n, x0, x1, y0, y1, s0, s1, avoid=(), min_gap=4.0, tries=4000):
    pts = []
    for _ in range(tries):
        if len(pts) >= n:
            break
        x, y = rnd.uniform(x0, x1), rnd.uniform(y0, y1)
        if any(_seg_dist(x, y, *seg) < r for seg, r in avoid):
            continue
        if any(math.hypot(x - px, y - py) < min_gap for px, py, _, _ in pts):
            continue
        pts.append((x, y, rnd.uniform(s0, s1), rnd.uniform(0, 2 * math.pi)))
    return pts


def _seg_dist(x, y, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    t = _clamp(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy or 1e-9))
    return math.hypot(x - ax - t * dx, y - ay - t * dy)


# sight lines from the walk that trees must not block: (segment, clearance radius)
VIEWS = [((0, 44, -13, 84), 4.0), ((0.2, 47, 18, 86), 4.0), ((0.2, 49, 20, 160), 7.0), ((0, 41, 0, 75), 5.0),
         ((-6, 100, 10, 125), 3.0)]


def mix_collection(bpy, name, colls):
    c = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(c)
    for src in colls:
        for o in src.objects:
            c.objects.link(o)
    bpy.context.view_layer.layer_collection.children[name].exclude = True
    return c


def far_erdtree(bpy, objs, view=(0.0, 48.0)):
    """Move the tree out into the distance (ERD_DIST along the TREE bearing) and scale it up, so it stands
    over the hills in the aerial haze like a far-off landmark instead of a nearby object. Its trunk glows a
    deeper gold, a soft halo hangs behind the crown, and it lights nothing but itself (it still shades itself)."""
    dx, dy = TREE[0] - view[0], TREE[1] - view[1]
    n = math.hypot(dx, dy)
    ux, uy = dx / n, dy / n
    base = (view[0] + ux * ERD_DIST, view[1] + uy * ERD_DIST, -40.0)
    root = bpy.data.objects.new("Erdtree_far", None)
    bpy.context.scene.collection.objects.link(root)
    root.location = base
    root.scale = (ERD_SCALE,) * 3
    root.rotation_euler[2] = math.atan2(uy, ux) - math.pi / 2     # crown spread across the view
    for o in objs:
        o.parent = root
        o.visible_diffuse = o.visible_glossy = o.visible_transmission = o.visible_volume_scatter = False
        o.pass_index = ERD_INDEX
    # trunk: more inner glow so it reads gold through the haze, not white
    bark = bpy.data.materials.get("erdtree_bark")
    if bark:
        for nd in bark.node_tree.nodes:
            if nd.type == "BSDF_PRINCIPLED":
                nd.inputs["Emission Color"].default_value = (1.0, 0.5, 0.12, 1)
            elif nd.type == "MATH" and nd.operation == "MULTIPLY_ADD" and abs(nd.inputs[2].default_value - 0.04) < 1e-6:
                nd.inputs[1].default_value, nd.inputs[2].default_value = 2.0, 1.0
    # halo: a camera-facing card behind the crown with a soft radial golden glow
    w, h = 260.0 * ERD_SCALE, 190.0 * ERD_SCALE
    me = bpy.data.meshes.new("erd_halo")
    me.from_pydata([(-w / 2, 0, -h / 2), (w / 2, 0, -h / 2), (w / 2, 0, h / 2), (-w / 2, 0, h / 2)], [], [(0, 1, 2, 3)])
    me.uv_layers.new()
    for i, uv in enumerate([(0, 0), (1, 0), (1, 1), (0, 1)]):
        me.uv_layers[0].data[i].uv = uv
    halo = bpy.data.objects.new("Erdtree_halo", me)
    bpy.context.scene.collection.objects.link(halo)
    halo.location = (base[0] + ux * 90 * ERD_SCALE, base[1] + uy * 90 * ERD_SCALE, base[2] + 70 * ERD_SCALE)
    halo.rotation_euler[2] = math.atan2(uy, ux) - math.pi / 2
    for a in ("visible_diffuse", "visible_glossy", "visible_transmission", "visible_volume_scatter", "visible_shadow"):
        setattr(halo, a, False)
    m = bpy.data.materials.new("erd_halo")
    m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    N.clear()
    out = N.new("ShaderNodeOutputMaterial")
    tc = N.new("ShaderNodeTexCoord")
    mp = N.new("ShaderNodeMapping")
    mp.inputs["Location"].default_value = (-1.0, -1.0, 0)
    mp.inputs["Scale"].default_value = (2.0, 2.0, 1)
    L.new(tc.outputs["UV"], mp.inputs["Vector"])
    gr = N.new("ShaderNodeTexGradient")
    gr.gradient_type = "SPHERICAL"
    L.new(mp.outputs["Vector"], gr.inputs["Vector"])
    pw = N.new("ShaderNodeMath")
    pw.operation = "POWER"
    pw.inputs[1].default_value = 1.4
    L.new(gr.outputs["Fac"], pw.inputs[0])
    em = N.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (1.0, 0.5, 0.12, 1)
    em.inputs["Strength"].default_value = 4.0
    tr = N.new("ShaderNodeBsdfTransparent")
    mx = N.new("ShaderNodeMixShader")
    pm = N.new("ShaderNodeMath")
    pm.operation = "MULTIPLY"
    pm.inputs[1].default_value = 0.7
    L.new(pw.outputs[0], pm.inputs[0])
    L.new(pm.outputs[0], mx.inputs["Fac"])
    L.new(tr.outputs[0], mx.inputs[1])
    L.new(em.outputs[0], mx.inputs[2])
    L.new(mx.outputs[0], out.inputs["Surface"])
    me.materials.append(m)
    return root


def build_land(bpy, sc, quality="final", with_tree=True):
    """Build everything beyond the end wall. Returns {"sun": unit sun direction, "beams": sun-beam glare node}."""
    rnd = random.Random(11)
    sun = setup_world(bpy, sc)
    ground = ground_material(bpy)
    terrain = build_terrain(bpy, ground, fine=0.22 if quality == "final" else 0.6)
    build_pond(bpy)
    build_ruins(bpy, rnd)
    build_far(bpy, rnd)
    if with_tree:
        try:
            import erdtree
            erdtree.LEAF_GLOW, erdtree.MOTE_GLOW = 2.8, 6.0
            erdtree.LEAF_EMIT = (1.0, 0.42, 0.05)                 # deep gold: bright light washes toward white      # bright enough to shine gold through 2 km of haze
            before = set(bpy.data.objects)
            far_erdtree(bpy, erdtree.build_erdtree(bpy, base=(0.0, 0.0, 0.0), seed=7))
            for o in set(bpy.data.objects) - before:        # leaf variants too: instances keep their own index
                if o.name != "Erdtree_halo":
                    o.pass_index = ERD_INDEX
        except ImportError:
            print("erdtree.py not found: no tree")
    # trees
    firs = import_variants(bpy, "fir_tree_01")
    saps = import_variants(bpy, "fir_sapling_medium")
    broad = import_variants(bpy, "island_tree_02")
    place(bpy, firs, _spots(rnd, 34, 17, 62, 64, 112, 0.85, 1.35, VIEWS, 5.5), "fir_wood_r")
    place(bpy, firs, _spots(rnd, 26, -88, -40, 70, 190, 0.9, 1.5, VIEWS, 7.0), "fir_wood_l")
    place(bpy, firs, _spots(rnd, 14, -45, -2, 122, 160, 0.9, 1.4, VIEWS, 6.0), "fir_behind_ruins")
    place(bpy, firs, _spots(rnd, 16, 35, 88, 120, 210, 1.0, 1.6, VIEWS, 7.0), "fir_far_r")
    place(bpy, saps, _spots(rnd, 12, 9, 22, 58, 84, 0.8, 1.2, VIEWS, 4.0), "sapling_r")
    place(bpy, saps, _spots(rnd, 10, -30, -11, 60, 98, 0.8, 1.2, VIEWS, 4.0), "sapling_l")
    place(bpy, broad, _spots(rnd, 9, -26, 26, 55, 100, 2.4, 3.4, VIEWS, 9.0), "oak")
    # rocks: scanned boulders by the path and around the meadow, mossy rock sets near the ruins
    boulders = mix_collection(bpy, "mix_boulders", [import_variants(bpy, a) for a in
                                                    ("boulder_01", "namaqualand_boulder_02")])
    mossy = mix_collection(bpy, "mix_mossy", [import_variants(bpy, a) for a in ("rock_moss_set_01", "rock_moss_set_02")])
    near_rocks = [(-1.7, 46.2, 0.55, 0.4), (2.1, 51.5, 0.8, 2.0), (-3.0, 55.0, 1.2, 1.1), (3.4, 44.2, 0.45, 2.7),
                  (-2.4, 62.0, 1.5, 0.3), (5.5, 58.5, 0.9, 4.0), (13.2, 63.5, 0.9, 1.0), (7.0, 64.6, 0.6, 5.0)]
    place(bpy, boulders, near_rocks, "rock_near")
    place(bpy, boulders, _spots(rnd, 18, -40, 40, 58, 130, 1.0, 2.6, VIEWS, 6.0), "rock_field")
    place(bpy, mossy, _spots(rnd, 10, -48, 10, 98, 122, 1.0, 2.0, (), 5.0), "rock_ruins")
    stump = import_variants(bpy, "dead_tree_trunk")
    place(bpy, stump, [(-6.5, 66.0, 1.0, 0.8), (16.0, 72.0, 1.2, 2.1)], "deadwood")
    # ground cover, by per-vertex density
    grass = mix_collection(bpy, "mix_grass", [import_variants(bpy, "grass_medium_01"), import_variants(bpy, "grass_medium_02")])
    tall = import_variants(bpy, "grass_bermuda_01")
    flowers = import_variants(bpy, "dandelion_01")
    shrubs = mix_collection(bpy, "mix_shrubs", [import_variants(bpy, a) for a in ("shrub_02", "shrub_04", "fern_02")])
    pebbles = mix_collection(bpy, "mix_pebbles", [import_variants(bpy, a) for a in ("rock_07", "rock_09", "stone_01")])
    layers = [("d_grass", grass, 0.8, 1.5, 0.12), ("d_tall", grass, 1.7, 2.6, 0.18), ("d_flower", flowers, 0.9, 1.5, 0.15),
              ("d_shrub", shrubs, 0.7, 1.4, 0.05), ("d_pebble", pebbles, 0.25, 0.9, 0.5)]
    if quality != "final":
        for a in me_attrs(terrain):
            pass
    scatter_modifier(bpy, terrain, layers)
    beams = compositor(bpy, sc)
    return {"sun": sun, "beams": beams, "terrain": terrain}


def me_attrs(o):
    return [a.name for a in o.data.attributes if a.name.startswith("d_")]
