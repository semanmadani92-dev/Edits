"""The places the rider passes through: swamp, red waste, golden hills, snow, and the lake with the academy gate.

Every place uses the same frame: the ride goes along +Y through x = 0, starting at y = 0. build() makes one of them and
returns {"sun", "beams", "z"(x, y), ...}. All scans and skies are CC0 (Poly Haven); the buildings are original.
"""
import math
import random

import numpy as np

import painting_land as pl

PH = pl.PH
SKIES = {"swamp": "kloofendal_misty_morning_puresky", "red": "wasteland_clouds_puresky", "gold": "qwantani_sunset_puresky",
         "snow": "snow_field_puresky", "lake": "qwantani_dusk_2_puresky", "vista": "kloofendal_48d_partly_cloudy_puresky"}
ASSETS = ("cracked_red_ground red_dirt_mud_01 forest_leaves_03 snow_02 brown_mud coast_sand_rocks_02 dark_rock rock_face_03 tree_small_02 "
          "island_tree_01 root_cluster_01 namaqualand_cliff_02 namaqualand_boulders_01 namaqualand_boulder_04 "
          "dry_branches_medium_01 cobblestone_floor_03").split()
# sun bearing (degrees from the ride direction, + = right), sky strength and tint, haze colour, haze start / depth, exposure
LOOK = {"swamp": dict(sun=-38, sky=.80, tint=(.80, 1.0, .82), haze=(.40, .50, .42), mist=(3, 120), keep=.95),
        "red": dict(sun=52, sky=.95, tint=(1.35, .62, .42), haze=(.72, .26, .14), mist=(12, 420), keep=.85),
        "gold": dict(sun=-28, sky=1.15, tint=(1.12, .92, .70), haze=(1.0, .72, .38), mist=(15, 520), keep=.65),
        "snow": dict(sun=64, sky=1.0, tint=(.90, .97, 1.08), haze=(.72, .80, .92), mist=(10, 900), keep=.80),
        "lake": dict(sun=24, sky=1.5, tint=(.78, .88, 1.22), haze=(.30, .40, .62), mist=(14, 420), keep=.80),
        "vista": dict(sun=-64, sky=.62, tint=(.58, .74, 1.12), haze=(.40, .54, .84), mist=(70, 3300), keep=.84)}
EDGE_Y, DEEP = 54.0, -92.0                  # the cliff over the great lake: where it breaks off, and the water level below
ACAD = (4.0, 780.0)                       # the academy rock in the middle of that lake
GATE_Y = 96.0                               # the academy gate stands across the causeway here


def fetch():
    import getassets
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(6) as p:
        jobs = [p.submit(getassets.fetch_hdri, s, "4k") for s in SKIES.values()] + [p.submit(getassets.fetch, a, "1k") for a in ASSETS]
        for j in jobs:
            j.result()


def ss(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ ground shape (numpy: works on arrays)
def height(name, x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ax = np.abs(x)
    side = ss(1.6, 14, ax)
    far0 = np.hypot(x, y - 40)
    roll = np.sin(x * .11 + 1.3) * np.cos(y * .083) + .7 * np.sin(x * .23 + y * .17) + .4 * np.cos(x * .41 - y * .29)
    broad = np.sin(x * .013 + .8) * np.cos(y * .011) + .6 * np.sin(x * .027 + y * .019 + 2) + .35 * np.sin(x * .049 - y * .041)   # far hills: too wide to alias
    roll = roll * ss(220, 60, far0) + broad * ss(60, 220, far0)
    small = (.5 * np.sin(x * .9 + y * .41) * np.cos(y * .73 - x * .31) + .22 * np.sin(x * 2.3 + 1.7) * np.sin(y * 1.9 + .4)) * ss(110, 50, far0)
    path = .05 * np.sin(y * .7) + .03 * np.sin(y * 1.9 + x)
    far = far0
    if name == "swamp":
        return path + .02 - side * (.10 + .30 * np.sin(x * .31 + 2) * np.sin(y * .27)) + .16 * small * side + ss(70, 260, far) * 14 * (1 + .5 * roll)
    if name == "red":
        dune = 2.2 * np.abs(np.sin(x * .045 + y * .012 + .6)) ** 1.5
        return path + side * (.6 * roll + .30 * small + dune * ss(12, 60, ax)) + ss(120, 420, far) * 38 * (1 + .6 * roll)
    if name == "gold":
        return path + side * (1.1 * roll + .28 * small) + ss(18, 110, ax) * 9 * (1 + .45 * np.sin(y * .031 + x * .01)) + ss(110, 420, far) * 26 * (1 + .6 * roll)
    if name == "snow":
        return path + side * (.9 * roll + .10 * small) + ss(25, 160, ax) * 20 * (1 + .4 * np.sin(y * .024)) + ss(150, 420, far) * 55 * (1 + .7 * roll)
    if name == "vista":
        edge = EDGE_Y + 2.2 * np.sin(x * .17 + .5) + 1.2 * np.sin(x * .43) + 26 * ss(9, 60, ax) * (.6 + .5 * np.sin(x * .05 + 1))
        top = path * .6 + 3.8 * np.exp(-((y - 32) / 10.5) ** 2) + .055 * np.clip(y, -80, 60) + side * (.55 * roll + .22 * small) + 5 * ss(16, 60, ax)
        drop = ss(0, 1, (y - edge) / 13)
        bed = DEEP - 1.2 + 2.0 * np.sin(x * .021 + 1) * np.sin(y * .017) + 1.1 * np.sin(x * .047) * np.cos(y * .039 + 2)
        ridge = 1 - np.abs(np.sin(x * .0062 + 1.3 * np.sin(y * .0017))) * .55 - np.abs(np.sin(x * .017 + y * .006)) * .22 - np.abs(np.sin(x * .041 - y * .013)) * .10
        shore = ridge * 330 * ss(620, 1250, np.abs(x + 40 + 120 * np.sin(y * .0021))) * (1 + .35 * broad * .5) + (300 + 110 * np.sin(x * .0034 + 1) + 60 * np.sin(x * .0081) + 28 * np.sin(x * .019 + 2)) * 1.35 * ridge * ss(2100, 3300, y)
        ang = np.arctan2(y - ACAD[1], x - ACAD[0])
        crag = .08 * np.sin(ang * 5 + 1) + .05 * np.sin(ang * 11 + .4) + .035 * np.abs(np.sin(ang * 23 + 2)) + .02 * np.sin(ang * 41)
        # headlands closing the view on both sides, broken into steps and gullies
        jag = 16 * np.sin(y * .031 + 1) + 9 * np.sin(y * .083 + 2) + 6 * np.abs(np.sin(y * .17)) + 4 * np.abs(np.sin(y * .31 + 1))
        lh = ss(-94, -108, x + jag - .10 * (y - 330)) * ss(258, 272, y + .5 * jag + .16 * np.abs(x + 100)) * ss(640, 560, y)
        rh = ss(88, 101, x + jag - .13 * (y - 230)) * ss(178, 190, y - .6 * jag) * ss(560, 470, y)
        rf = ss(196, 216, x + 1.4 * jag - .05 * (y - 800)) * ss(700, 760, y) * ss(1500, 1300, y)
        rug = 1 + .10 * np.sin(x * .09 + y * .05) + .06 * np.sin(x * .21 - y * .17) - .16 * np.abs(np.sin(x * .16 + y * .29)) ** 6 - .10 * np.abs(np.sin(x * .37 - y * .23 + 1)) ** 4
        heads = (np.maximum(np.maximum(92 * lh, 62 * rh), 150 * rf)) * rug
        rk = np.hypot(x - ACAD[0], y - ACAD[1]) * (1 + crag)
        rock = 30 * ss(124, 106, rk) + 34 * ss(100, 88, rk) + 26 * ss(92, 30, rk) + 5 * np.sin(x * .19 + 1) * np.sin(y * .23) * ss(140, 110, rk)
        return top * (1 - drop) + (np.maximum(bed + shore, bed + heads) + rock) * drop
    # lake: a drowned causeway through shallow water, deeper to the sides, one rock island far behind the gate
    d = -.16 - 1.5 * ss(3.2, 9, ax) + .25 * small * ss(3, 8, ax)
    isle = 34 * ss(95, 25, np.hypot(x * .85, y - 215)) * (1 + .12 * roll)
    shore = ss(150, 330, ax) * 30 * (1 + .5 * roll)
    court = ss(6.0, 0, np.abs(y - GATE_Y - 14) - 12) * ss(30, 22, ax) * 1.75
    return d + isle + shore + court + .03 * np.sin(y * 1.1)


def _axis(lo, hi, a, b, s0, grow):
    """Sample positions: spacing s0 between a and b, growing outside."""
    out = list(np.arange(a, b, s0))
    v, s = b, s0
    while v < hi:
        out.append(v)
        s *= grow
        v += s
    v, s = a, s0
    while v > lo:
        s *= grow
        v -= s
        out.insert(0, v)
    return np.array(out)


def terrain(bpy, name, mat, quality):
    f = .22 if quality == "final" else .45
    if name == "vista":
        fy = np.concatenate([_axis(-120, 82, -8, 80, f * 1.3, 1.05), np.arange(84, 640, 3.5), np.arange(640, 1080, 3.0), np.arange(1080, 4200, 26.0)])
        xs = _axis(-2600, 2600, -9, 9, f, 1.045)
        xs = np.unique(np.concatenate([xs[np.abs(xs) < 60], np.arange(-260, 262, 3.0)[np.abs(np.arange(-260, 262, 3.0)) >= 60], np.arange(-2600, -260, 22.0), np.arange(262, 2600, 22.0)]))
    xs, ys = (xs, fy) if name == "vista" else (_axis(-420, 420, -8, 8, f, 1.045), _axis(-120, 620, -8, 74 if name != "lake" else 120, f * 1.3, 1.05))
    X, Y = np.meshgrid(xs, ys)
    Z = height(name, X, Y)
    nx, ny = len(xs), len(ys)
    me = bpy.data.meshes.new("ground")
    i = np.arange(nx * ny).reshape(ny, nx)
    q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    me.vertices.add(nx * ny)
    me.vertices.foreach_set("co", np.stack([X, Y, Z], -1).astype("f4").ravel())
    me.loops.add(q.size)
    me.loops.foreach_set("vertex_index", q.ravel().astype("i4"))
    me.polygons.add(len(q))
    me.polygons.foreach_set("loop_start", np.arange(0, q.size, 4, dtype="i4"))
    me.update(calc_edges=True)
    me.polygons.foreach_set("use_smooth", np.ones(len(q), bool))
    me.materials.append(mat)
    o = bpy.data.objects.new("ground", me)
    bpy.context.scene.collection.objects.link(o)
    return o, X.ravel(), Y.ravel(), Z.ravel()


def density(o, name, v):
    a = o.data.attributes.new(name, "FLOAT", "POINT")
    a.data.foreach_set("value", np.maximum(0, v).astype("f4"))


# ------------------------------------------------------------------ materials
def ground_mat(bpy, a, b, sa, sb, lo=.42, hi=.62, ta=None, tb=None, wet=None, bump=.7):
    """Two scanned grounds mixed by soft noise; wet = (height below which it turns dark and glossy, softness)."""
    m = bpy.data.materials.new("ground")
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    ca, ra, na = texture(bpy, nt, a, sa, ta)
    cb, rb, nb = texture(bpy, nt, b, sb, tb)
    w = pl._world_vec(bpy, nt, 1.0)
    f = pl._ramp(nt, pl._noise(nt, w, .16, 6, .6), lo, hi)
    col, rough, nrm = pl._mix(nt, f, ca, cb), pl._mix(nt, f, ra, rb), pl._mix(nt, f, na, nb)
    broad = pl._ramp(nt, pl._noise(nt, w, .035, 3), .2, .8)          # large light and dark areas hide the tiling
    sc = nt.nodes.new("ShaderNodeVectorMath")
    sc.operation = "SCALE"
    nt.links.new(col, sc.inputs[0])
    nt.links.new(pl._math(nt, "ADD", pl._math(nt, "MULTIPLY", broad, .5), .72), sc.inputs["Scale"])
    col = sc.outputs[0]
    if wet:
        sep, geo = nt.nodes.new("ShaderNodeSeparateXYZ"), nt.nodes.new("ShaderNodeNewGeometry")
        nt.links.new(geo.outputs["Position"], sep.inputs[0])
        k = pl._ramp(nt, sep.outputs[2], wet[0] + wet[1], wet[0])
        dk = nt.nodes.new("ShaderNodeVectorMath")
        dk.operation = "SCALE"
        nt.links.new(col, dk.inputs[0])
        nt.links.new(pl._math(nt, "SUBTRACT", 1.0, pl._math(nt, "MULTIPLY", k, .55)), dk.inputs["Scale"])
        col = dk.outputs[0]
        rough = pl._math(nt, "MULTIPLY", rough, pl._math(nt, "SUBTRACT", 1.0, pl._math(nt, "MULTIPLY", k, .72)))
    nt.links.new(col, p.inputs["Base Color"])
    nt.links.new(rough, p.inputs["Roughness"])
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = bump
    nt.links.new(nrm, nm.inputs["Color"])
    nt.links.new(nm.outputs[0], p.inputs["Normal"])
    return m


def texture(bpy, nt, folder, scale, tint=None):
    vec = pl._world_vec(bpy, nt, scale)
    if (PH / folder / "textures").is_dir():
        return pl.pbr_nodes(bpy, nt, folder, vec, tint)
    if not (PH / folder / "diff.jpg").exists():
        import getassets
        getassets.fetch(folder, "1k")
        if (PH / folder / "textures").is_dir():
            return pl.pbr_nodes(bpy, nt, folder, vec, tint)
    d = pl._img(bpy, nt, PH / folder / "diff.jpg", vec=vec).outputs[0]
    if tint:
        v = nt.nodes.new("ShaderNodeVectorMath")
        v.operation = "MULTIPLY"
        nt.links.new(d, v.inputs[0])
        v.inputs[1].default_value = tint
        d = v.outputs[0]
    return d, pl._img(bpy, nt, PH / folder / "rough.jpg", True, vec).outputs[0], pl._img(bpy, nt, PH / folder / "nor_gl.jpg", True, vec).outputs[0]


def flat(bpy, name, col, rough=.8, emit=0.0, ecol=None):
    m = bpy.data.materials.new(name)
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value, b.inputs["Roughness"].default_value = (*col, 1), rough
    if emit:
        b.inputs["Emission Color"].default_value, b.inputs["Emission Strength"].default_value = (*(ecol or col), 1), emit
    return m


def retint(bpy, coll, fn):
    """Run fn(node_tree, principled, colour socket) on every material of an imported collection; fn returns a new colour."""
    done = set()
    for o in coll.objects:
        for m in o.data.materials:
            if not m or m.name in done:
                continue
            done.add(m.name)
            nt = m.node_tree
            p = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if p and p.inputs["Base Color"].is_linked:
                nt.links.new(fn(nt, p, p.inputs["Base Color"].links[0].from_socket, m.name.lower()), p.inputs["Base Color"])


def multiply(nt, col, c):
    v = nt.nodes.new("ShaderNodeVectorMath")
    v.operation = "MULTIPLY"
    nt.links.new(col, v.inputs[0])
    v.inputs[1].default_value = c
    return v.outputs[0]


def snowy(nt, p, col, name):
    """Snow lying on everything that faces up."""
    g, s = nt.nodes.new("ShaderNodeNewGeometry"), nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(g.outputs["Normal"], s.inputs[0])
    n = pl._noise(nt, g.outputs["Position"], 3.0, 4)
    f = pl._ramp(nt, pl._math(nt, "ADD", s.outputs[2], pl._math(nt, "MULTIPLY", n, .7)), .45, .85)
    w = nt.nodes.new("ShaderNodeRGB")
    w.outputs[0].default_value = (.80, .85, .92, 1)
    return pl._mix(nt, f, multiply(nt, col, (.6, .66, .75)), w.outputs[0])


def water(bpy, z, col=(.012, .018, .014), rough=.03, ripple=.10, size=900, y=100):
    m = pl.water_material(bpy)
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value, b.inputs["Roughness"].default_value = (*col, 1), rough
    b.inputs["Transmission Weight"].default_value = .55
    bump = next(n for n in m.node_tree.nodes if n.type == "BUMP")
    bump.inputs["Strength"].default_value = ripple
    bpy.ops.mesh.primitive_plane_add(size=size, location=(0, y, z))
    o = bpy.context.object
    o.name = "water"
    o.data.materials.append(m)
    return o


# ------------------------------------------------------------------ things that are built, not scanned
class Stones:
    """Collects rough stone blocks into one mesh."""
    def __init__(s, seed=3):
        s.v, s.f, s.r = [], [], random.Random(seed)

    def box(s, c, size, rot=0.0, jit=.012, tilt=0.0, taper=1.0):
        n, (w, d, h) = len(s.v), (q / 2 for q in size)
        ca, sa = math.cos(rot), math.sin(rot)
        ct, st = math.cos(tilt), math.sin(tilt)
        for x, y, z in ((-w, -d, -h), (w, -d, -h), (w, d, -h), (-w, d, -h), (-w, -d, h), (w, -d, h), (w, d, h), (-w, d, h)):
            if z > 0:
                x, y = x * taper, y * taper
            x, y, z = (q + s.r.gauss(0, jit) for q in (x, y, z))
            x, z = x * ct - z * st, x * st + z * ct
            s.v.append((c[0] + x * ca - y * sa, c[1] + x * sa + y * ca, c[2] + z))
        s.f += [tuple(n + q for q in f) for f in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))]

    def wall(s, a, b, z0, z1, thick, course=.55, broken=0.0, gap=None):
        """Coursed wall from plan point a to b; broken eats away the top; gap(u, z) True leaves a stone out."""
        L, rot = math.dist(a, b), math.atan2(b[1] - a[1], b[0] - a[0])
        z, k = z0, 0
        while z < z1 - .05:
            h, u = min(course * s.r.uniform(.9, 1.1), z1 - z), -course * (k % 2) * .9
            while u < L:
                w = course * s.r.uniform(1.5, 2.3)
                u0, u1 = max(0, u), min(L, u + w)
                um = (u0 + u1) / 2
                top = z1 - broken * (z1 - z0) * (.5 + .5 * math.sin(um * .9 + z1) * math.sin(um * .37 + 1)) * s.r.uniform(.8, 1.1)
                if u1 - u0 > .15 and z < top and not (gap and gap(um, z + h / 2)):
                    s.box((a[0] + (b[0] - a[0]) * um / L, a[1] + (b[1] - a[1]) * um / L, z + h / 2),
                          (u1 - u0 - .015, thick * s.r.uniform(.95, 1.05), h - .015), rot)
                u += w
            z, k = z + h, k + 1

    def arch(s, c, span, spring, thick, rot=0.0, ring=.6, pointed=1.25, upto=1.0, n=17):
        """Voussoirs of a pointed arch standing over plan point c, springing at height `spring`; upto < 1 = broken off."""
        r = span / 2 * pointed
        off = r - span / 2
        end = math.acos(off / r)
        for sd in (-1, 1):
            for i in range(n):
                if sd > 0 and i / n > upto:
                    break
                a = end * (i + .5) / n
                x, z = sd * (r * math.cos(a) - off), r * math.sin(a)
                x += sd * math.cos(a) * ring / 2
                z += math.sin(a) * ring / 2
                px, pz = c[0] + x * math.cos(rot), c[1] + x * math.sin(rot)
                s.box((px, pz, spring + z), (ring, thick, r * end / n * 1.06), rot, tilt=sd * a)
        return spring + r * math.sin(end)

    def tower(s, c, r, z0, z1, sides=12, course=.6, broken=0.0, slits=(), flare=0.0):
        for i in range(sides):                                     # a solid core behind the stones
            a = 2 * math.pi * i / sides
            s.box((c[0] + r * .62 * math.cos(a), c[1] + r * .62 * math.sin(a), (z0 + z1 - broken) / 2), (r * .4, 4.4 * r / sides, z1 - broken - z0), a, 0)
        z, k = z0, 0
        while z < z1:
            h = min(course * s.r.uniform(.92, 1.08), z1 - z)
            rr = r * (1 + flare * max(0, (z - z1 + 1.6)) / 1.6)
            for i in range(sides):
                a = 2 * math.pi * (i + .5 * (k % 2)) / sides
                if broken and z > z1 - broken * (.5 + .5 * math.sin(a * 2 + c[0])) * s.r.uniform(.8, 1.2):
                    continue
                if any(abs(((a - q + math.pi) % (2 * math.pi)) - math.pi) < math.pi / sides and lo < z < hi for q, lo, hi in slits):
                    continue
                s.box((c[0] + rr * math.cos(a), c[1] + rr * math.sin(a), z + h / 2), (r * .34 * s.r.uniform(.9, 1.12), 2 * math.pi * rr / sides * 1.0, h - .012), a, .022)
            z, k = z + h, k + 1

    def build(s, bpy, name, mat, bevel=.02):
        me = bpy.data.meshes.new(name)
        me.from_pydata(s.v, [], s.f)
        me.materials.append(mat)
        o = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(o)
        if bevel:
            b = o.modifiers.new("bevel", "BEVEL")
            b.width, b.segments = bevel, 2
        return o


def bare_tree(bpy, seed, mat, tall=7.0, r0=.30, twist=.5):
    """A dead tree: crooked trunk, forking limbs, twigs. One mesh, standing on the origin, in its own hidden collection."""
    rnd, v, f = random.Random(seed), [], []
    from mathutils import Vector

    def limb(p, d, ln, r, lvl):
        n = 9 if lvl < 2 else 6
        sides = (12, 8, 6, 4, 3)[min(lvl, 4)]
        base, kids = len(v), []
        for i in range(n + 1):
            t = i / n
            q = r * (1 - .62 * t) * (1 + (.7 * (1 - t) ** 6 if lvl == 0 else 0))
            x = d.orthogonal().normalized()
            y = d.cross(x)
            for k in range(sides):
                a = 2 * math.pi * k / sides
                e = q * (1 + .16 * math.sin(a * 3 + i * .8 + seed))
                v.append(p + x * e * math.cos(a) + y * e * math.sin(a))
            if i and lvl < 4 and (lvl or t > .35) and rnd.random() < (.75, .8, .7, .55)[lvl]:
                kids.append((p.copy(), d.copy(), q, t))
            d = (d + Vector([rnd.gauss(0, 1) for _ in range(3)]) * twist * .34 + Vector((0, 0, .06))).normalized()
            p = p + d * (ln / n)
        for i in range(n):
            for k in range(sides):
                a, b = base + i * sides, base + (i + 1) * sides
                f.append((a + k, a + (k + 1) % sides, b + (k + 1) % sides, b + k))
        kids.append((p, d, r * .38, 1.0))
        for kp, kd, kr, t in kids:
            side = Vector([rnd.gauss(0, 1) for _ in range(3)])
            side = (side - kd * side.dot(kd)).normalized()
            limb(kp, (kd * .55 + side * .85 + Vector((0, 0, .15))).normalized(), ln * rnd.uniform(.38, .62) * (1.1 - .4 * t), kr * .62, lvl + 1) if lvl < 4 else None
    limb(Vector((0, 0, -.2)), Vector((rnd.gauss(0, .1), rnd.gauss(0, .1), 1)).normalized(), tall, r0, 0)
    me = bpy.data.meshes.new(f"bare_{seed}")
    me.from_pydata(v, [], f)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.materials.append(mat)
    o = bpy.data.objects.new(f"bare_{seed}", me)
    return o


def hidden(bpy, name, objs):
    c = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(c)
    for o in objs:
        c.objects.link(o)
    bpy.context.view_layer.layer_collection.children[name].exclude = True
    return c


def motes(bpy, mat, n, r, box, wind, sway=.4, seed=1, frames=(0, 1)):
    """Drifting specks (ash, snow, fireflies) in groups that move with the wind."""
    rnd = random.Random(seed)
    import bmesh
    for g in range(6):
        bm = bmesh.new()
        for _ in range(n // 6):
            c = [rnd.uniform(*b) for b in box]
            if abs(c[0]) < 2.3:
                continue
            s = r * rnd.uniform(.5, 1.5)
            vs = [bm.verts.new((c[0] + s * a, c[1] + s * b, c[2] + s * q)) for a, b, q in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
            for a, b, q in ((0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)):
                bm.faces.new((vs[a], vs[b], vs[q]))
        me = bpy.data.meshes.new("motes")
        bm.to_mesh(me)
        bm.free()
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        me.materials.append(mat)
        o = bpy.data.objects.new(f"motes_{g}", me)
        o.modifiers.new("round", "SUBSURF").render_levels = 2
        bpy.context.scene.collection.objects.link(o)
        for f in range(frames[0] - 2, frames[1] + 3, 3):
            t = (f - frames[0]) / 30
            k = .7 + .12 * g
            o.location = [w * t * k + sway * math.sin(t * (1.1 + .23 * g) + g * 1.7 + i) for i, w in enumerate(wind)]
            o.keyframe_insert("location", frame=f)


def spots(rnd, n, xr, yr, sr, keep=4.0, gap=5.0, cond=None):
    out = []
    for _ in range(n * 60):
        if len(out) >= n:
            break
        x, y = rnd.uniform(*xr), rnd.uniform(*yr)
        if abs(x) < keep or any(math.hypot(x - q[0], y - q[1]) < gap for q in out) or (cond and not cond(x, y)):
            continue
        out.append((x, y, rnd.uniform(*sr), rnd.uniform(0, 6.283)))
    return out


# ------------------------------------------------------------------ sky
def sky(bpy, sc, name):
    L = LOOK[name]
    hdr = next((PH / "hdri").glob(SKIES[name] + "*.hdr"))
    im = bpy.data.images.load(str(hdr), check_existing=True)
    w, h = im.size
    px = np.empty(w * h * 4, "f4")
    im.pixels.foreach_get(px)
    lum = px.reshape(h, w, 4)[:, :, :3].sum(-1)
    s = 8
    b = lum[: h // s * s, : w // s * s].reshape(h // s, s, w // s, s).mean((1, 3))
    b[: int(h / s * .5)] = 0                                       # rows run from the bottom: only look above the horizon
    j, i = np.unravel_index(b.argmax(), b.shape)
    alpha, elev = (.5 - (i + .5) * s / w) * 2 * math.pi, ((j + .5) * s / h - .5) * math.pi
    beta = math.radians(90 - L["sun"])
    wd = bpy.data.worlds.new("sky_" + name)
    sc.world = wd
    nt = wd.node_tree
    bg = nt.nodes["Background"]
    tc, mp, env = (nt.nodes.new(t) for t in ("ShaderNodeTexCoord", "ShaderNodeMapping", "ShaderNodeTexEnvironment"))
    env.image = im
    mp.inputs["Rotation"].default_value = (0, 0, alpha - beta)
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
    nt.links.new(mp.outputs[0], env.inputs["Vector"])
    nt.links.new(multiply(nt, env.outputs[0], L["tint"]), bg.inputs["Color"])
    bg.inputs["Strength"].default_value = L["sky"]
    m = wd.mist_settings
    m.start, m.depth, m.falloff = *L["mist"], "LINEAR" if name in ("swamp", "lake", "vista") else "QUADRATIC"
    print(f"{name}: sun {math.degrees(elev):.0f} deg high, sky mean {b[b > 0].mean() / 3:.2f}")
    e = max(elev, .05)
    return (math.cos(beta) * math.cos(e), math.sin(beta) * math.cos(e), math.sin(e))


# ------------------------------------------------------------------ the places
def build(bpy, sc, name, quality="final", frames=(0, 120)):
    rnd = random.Random({"swamp": 4, "red": 5, "gold": 6, "snow": 7, "lake": 8, "vista": 9}[name])
    sun = sky(bpy, sc, name)
    keep_gz, pl.ground_z = pl.ground_z, lambda x, y: float(height(name, x, y))
    try:
        out = globals()["_" + name](bpy, sc, rnd, quality, frames) or {}
    finally:
        pl.ground_z = keep_gz
    beams = pl.compositor(bpy, sc, haze=LOOK[name]["haze"])
    k = next(n for n in sc.compositing_node_group.nodes if n.type == "MATH" and n.operation == "MULTIPLY" and abs(n.inputs[1].default_value - .6) < 1e-6 and not n.inputs[1].is_linked)
    k.inputs[1].default_value = LOOK[name]["keep"]
    if name == "vista":                                                 # small trees: a close glow, not the wide aura of the giant one
        for m in sc.compositing_node_group.nodes:
            if m.type == "MIX" and m.blend_type == "ADD":
                m.inputs["Factor"].default_value *= .16 if abs(m.inputs["Factor"].default_value - pl.ERD_AURA) < 1e-6 else .55
    return {"sun": sun, "beams": beams, "z": lambda x, y: float(height(name, x, y)), **out}


def _scatter(bpy, o, layers):
    pl.scatter_modifier(bpy, o, layers, seed=3)


def _grass(bpy, tint=None):
    g = pl.mix_collection(bpy, "mix_grass", [pl.import_variants(bpy, a) for a in ("grass_medium_01", "grass_medium_02")])
    if tint:
        retint(bpy, g, lambda nt, p, c, n: multiply(nt, c, tint))
    return g


def _bark(bpy, tint):
    m = bpy.data.materials.new("bark")
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    c, r, n = texture(bpy, nt, "dark_rock", .9, tint)
    nt.links.new(c, p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = .85
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(n, nm.inputs["Color"])
    nt.links.new(nm.outputs[0], p.inputs["Normal"])
    return m


def _swamp(bpy, sc, rnd, quality, frames):
    o, X, Y, Z = terrain(bpy, "swamp", ground_mat(bpy, "brown_mud_leaves_01", "brown_mud", .45, .5, ta=(.6, .68, .5), tb=(.5, .52, .42), wet=(-.02, .16)), quality)
    water(bpy, -.13, (.010, .020, .012), .04, .12)
    near = ss(60, 12, np.abs(X)) * ss(-20, -5, Y) * ss(130, 90, Y)
    dry, off = ss(-.12, .0, Z), ss(.7, 2.0, np.abs(X))
    patch = .5 + .5 * np.sin(X * .7 + 1) * np.sin(Y * .53)
    density(o, "d_grass", near * dry * off * (8 + 26 * patch))
    density(o, "d_fern", near * dry * off * .35 * patch)
    density(o, "d_glow", near * dry * off * .5 * ss(.6, .9, patch))
    glow = flat(bpy, "glow_bud", (.1, .5, .5), .4, 9, (.15, .85, 1))
    buds = []
    for i in range(3):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=.018, segments=10, ring_count=8, location=(0, 0, 0))
        b = bpy.context.object
        for q in b.data.vertices:
            q.co.z += .10 + .05 * i
        b.data.materials.append(glow)
        bpy.context.scene.collection.objects.unlink(b)
        buds.append(b)
    _scatter(bpy, o, [("d_grass", _grass(bpy, (1.1, 1.3, .7)), .8, 1.9, .2), ("d_fern", pl.import_variants(bpy, "fern_02"), 1.0, 2.0, .1),
                      ("d_glow", hidden(bpy, "buds", buds), .7, 1.5, .1)])
    bark = _bark(bpy, (.55, .52, .42))
    dead = hidden(bpy, "dead_trees", [bare_tree(bpy, s, bark, t, r, w) for s, t, r, w in ((1, 9, .42, .55), (2, 11, .5, .5), (5, 7, .34, .7), (8, 10, .4, .6))])
    pl.place(bpy, dead, spots(rnd, 60, (-60, 60), (-10, 130), (.8, 1.5), 4.5, 5.0), "dead")
    pl.place(bpy, pl.import_variants(bpy, "root_cluster_01"), spots(rnd, 16, (-14, 14), (0, 75), (1.2, 2.4), 2.6, 4), "roots")
    # a drowned colonnade on the right, where the rider looks
    st, stone = Stones(4), pl.stone_material(bpy, "swamp_stone")
    for i in range(7):
        y = 8 + i * 7.2
        for x in (17,):
            sink = rnd.uniform(-.5, .1)
            st.tower((x, y - 3.6), .62, -1.2, 5.2 + sink - (2.6 if i == 3 else 0), 9, .55)
            if i not in (3, 4):
                st.arch((x, y), 6.0, 5.1 + sink, 1.0, math.pi / 2, .7, 1.2, 1.0 if i != 5 else .35)
    st.wall((27, 0), (27, 60), -1, 11, 1.4, .8, .75, lambda u, z: abs((u % 9) - 4.5) < 1.6 and 2 < z < 7.5)
    st.build(bpy, "colonnade", stone, .03)
    motes(bpy, flat(bpy, "firefly", (.3, .9, .7), .5, 14, (.35, 1, .75)), 260, .010, ((-14, 14), (-2, 80), (.2, 3.2)), (.12, .05, .06), .5, 2, frames)


def _red(bpy, sc, rnd, quality, frames):
    o, X, Y, Z = terrain(bpy, "red", ground_mat(bpy, "cracked_red_ground", "red_dirt_mud_01", .22, .3, ta=(1.0, .55, .42), tb=(1.0, .52, .38)), quality)
    near = ss(50, 10, np.abs(X)) * ss(-20, -5, Y) * ss(140, 90, Y) * ss(.9, 2.6, np.abs(X))
    patch = ss(.45, .9, .5 + .5 * np.sin(X * .5 + 2) * np.sin(Y * .41))
    density(o, "d_dry", near * 7 * patch)
    density(o, "d_peb", near * 2.2)
    density(o, "d_twig", near * .05)
    peb = pl.mix_collection(bpy, "mix_pebbles", [pl.import_variants(bpy, a) for a in ("rock_07", "rock_09", "stone_01")])
    retint(bpy, peb, lambda nt, p, c, n: multiply(nt, c, (.95, .45, .33)))
    _scatter(bpy, o, [("d_dry", _grass(bpy, (1.1, .42, .22)), .6, 1.3, .25), ("d_peb", peb, .3, 1.5, .5),
                      ("d_twig", pl.import_variants(bpy, "dry_branches_medium_01"), .8, 1.5, .2)])
    red = lambda nt, p, c, n: multiply(nt, c, (1.0, .46, .32))
    cl, bo = pl.import_variants(bpy, "namaqualand_cliff_02"), pl.import_variants(bpy, "namaqualand_boulder_04")
    for c in (cl, bo):
        retint(bpy, c, red)
    big = max(max(q.dimensions) or 1 for q in cl.objects)
    pl.place(bpy, cl, [(x, y, k / big, r) for x, y, k, r in ((-46, 60, 46, .4), (-70, 110, 70, 2.2), (58, 95, 60, 3.6), (95, 40, 80, 1.2), (30, 210, 110, .2), (-60, 240, 120, 2.9))], "cliff")
    pl.place(bpy, bo, spots(rnd, 34, (-45, 45), (0, 120), (.6, 2.4), 3.2, 4), "boulder")
    bark = _bark(bpy, (.38, .20, .17))
    dead = hidden(bpy, "dead_trees", [bare_tree(bpy, s, bark, t, r, w) for s, t, r, w in ((11, 6, .3, .9), (12, 8, .36, .8), (14, 5, .28, 1.0))])
    pl.place(bpy, dead, spots(rnd, 26, (-50, 50), (0, 130), (.8, 1.5), 5, 8), "dead")
    # the ribs of something enormous, on the left where the rider looks
    bone = flat(bpy, "bone", (.42, .25, .17), .7)
    nt = bone.node_tree
    c, r, n = texture(bpy, nt, "rock_face_03", .35, (1.9, 1.35, 1.05))
    nt.links.new(c, nt.nodes["Principled BSDF"].inputs["Base Color"])
    import horse
    for i in range(9):
        y, k = 14 + i * 4.6, math.sin(math.pi * (i + 1.4) / 10.5)
        for sd in (-1, 1):
            if (i, sd) in ((3, 1), (6, 1)):
                continue
            cut = .62 if (i, sd) == (7, 1) else 1.0
            pts = []
            for q in range(25):
                a = math.pi * .56 * cut * q / 24
                pts.append((-23 + sd * (6.8 * k * math.sin(a * 1.5 + .25) + .3), y + 1.4 * math.sin(a) + .3 * sd, 11.5 * k * math.cos(a) - 1.4))
            horse._tube(bpy, f"rib_{i}_{sd}", pts, [.44 * k * (1 - .72 * (q / 24) ** 1.5) for q in range(25)], bone)
    spine = [(-23, 8 + q * 1.1, 11.2 * max(.12, math.sin(math.pi * (q + 4) / 50)) - 1.2) for q in range(42)]
    horse._tube(bpy, "spine", spine, [(.34, .52, .46)[q % 3] * (1 - .5 * abs(q / 20.5 - 1) ** 3) for q in range(42)], bone)
    motes(bpy, flat(bpy, "ember", (1, .3, .1), .5, 16, (1, .32, .08)), 420, .009, ((-16, 16), (-10, 95), (.1, 5)), (.22, -.9, .30), .5, 3, frames)


def _gold(bpy, sc, rnd, quality, frames):
    o, X, Y, Z = terrain(bpy, "gold", ground_mat(bpy, "forest_leaves_03", "aerial_grass_rock", .4, .12, .40, .60, (1.35, .92, .45), (1.25, 1.0, .5)), quality)
    near = ss(70, 10, np.abs(X)) * ss(-20, -5, Y) * ss(160, 100, Y)
    off, patch = ss(.7, 1.8, np.abs(X)), .5 + .5 * np.sin(X * .37 + 1.1) * np.cos(Y * .29)
    density(o, "d_grass", near * off * (16 + 30 * patch))
    density(o, "d_flower", near * off * 1.2 * ss(.5, .9, patch))
    density(o, "d_shrub", near * ss(2.5, 6, np.abs(X)) * .05)
    shr = pl.mix_collection(bpy, "mix_shrubs", [pl.import_variants(bpy, a) for a in ("shrub_02", "shrub_04")])
    retint(bpy, shr, lambda nt, p, c, n: multiply(nt, c, (2.0, .9, .3)))
    _scatter(bpy, o, [("d_grass", _grass(bpy, (3.6, 2.2, .75)), .9, 2.2, .16), ("d_flower", pl.import_variants(bpy, "dandelion_01"), .9, 1.5, .15), ("d_shrub", shr, .8, 1.7, .05)])
    leaf = lambda k: (lambda nt, p, c, n: c if "bark" in n or "trunk" in n else multiply(nt, c, k))
    a, b = pl.import_variants(bpy, "island_tree_02"), pl.import_variants(bpy, "tree_small_02")
    retint(bpy, a, leaf((3.4, 1.65, .30)))
    retint(bpy, b, leaf((3.2, 1.05, .25)))
    pl.place(bpy, a, spots(rnd, 46, (-75, 75), (-10, 170), (2.2, 3.8), 6.5, 8), "oak")
    pl.place(bpy, b, spots(rnd, 26, (-45, 45), (0, 120), (1.2, 2.0), 5.5, 7), "tree")
    pl.place(bpy, pl.import_variants(bpy, "namaqualand_boulder_02"), spots(rnd, 18, (-40, 40), (0, 110), (.6, 2.0), 3, 6), "boulder")
    # a watch-tower with a broken bridge on the hill to the right
    st, z = Stones(6), float(height("gold", 34, 40))
    st.tower((34, 40), 3.4, z - 2, z + 19, 18, .7, 3.5, [(math.pi, z + 6, z + 8), (math.pi, z + 12, z + 14)], .16)
    for i in range(3):
        y = 50 + i * 9
        st.wall((34, y - 1), (34, y + 1), z - 6, z + 6, 2.2, .7)
        if i < 2:
            st.arch((34, y + 4.5), 7, z + 6, 2.2, math.pi / 2, .8, 1.05, 1.0 if i == 0 else .3)
    st.wall((34, 43), (34, 58), z + 10, z + 11.6, 2.4, .7)
    st.build(bpy, "watch_tower", pl.stone_material(bpy, "gold_stone"), .03)
    m = flat(bpy, "leaf_mote", (.9, .42, .06), .6, .5, (1, .5, .1))
    motes(bpy, m, 500, .017, ((-18, 18), (-8, 95), (.1, 6)), (.20, -.7, -.35), .7, 4, frames)


def _snow(bpy, sc, rnd, quality, frames):
    o, X, Y, Z = terrain(bpy, "snow", ground_mat(bpy, "snow_02", "snow_02", .35, .11, ta=(.92, .97, 1.05), tb=(.88, .94, 1.04)), quality)
    near = ss(45, 8, np.abs(X)) * ss(-20, -5, Y) * ss(130, 90, Y) * ss(1.2, 3, np.abs(X))
    density(o, "d_grass", near * 2.6 * ss(.55, .95, .5 + .5 * np.sin(X * .6) * np.sin(Y * .5)))
    _scatter(bpy, o, [("d_grass", _grass(bpy, (1.3, 1.25, 1.2)), .5, 1.0, .25)])
    fir, sap, bo = (pl.import_variants(bpy, a) for a in ("fir_tree_01", "fir_sapling_medium", "namaqualand_boulder_04"))
    for c in (fir, sap, bo):
        retint(bpy, c, snowy)
    pl.place(bpy, fir, spots(rnd, 70, (-85, 85), (-15, 180), (.8, 1.5), 7, 6.5), "fir")
    pl.place(bpy, sap, spots(rnd, 26, (-24, 24), (0, 90), (.8, 1.4), 4.5, 4), "sapling")
    pl.place(bpy, bo, spots(rnd, 22, (-40, 40), (0, 120), (.7, 2.6), 3.4, 5), "boulder")
    mt = pl.import_variants(bpy, "mountainside")
    retint(bpy, mt, snowy)
    src = sorted(mt.objects, key=lambda q: q.name)[0]
    for i, (x, y, k, r) in enumerate(((-260, 420, 13, .6), (210, 520, 16, 2.4), (-420, 120, 14, 4.0), (380, 180, 13, 1.1), (0, 640, 18, 3.4))):
        q = bpy.data.objects.new(f"peak_{i}", src.data)
        q.location, q.scale, q.rotation_euler[2] = (x, y, 10), (k * 1.2, k * 1.2, k * 1.15), r
        sc.collection.objects.link(q)
    # an aqueduct striding through the valley on the left
    st = Stones(7)
    stone = pl.stone_material(bpy, "snow_stone")
    p = next(n for n in stone.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    if p.inputs["Base Color"].is_linked:
        stone.node_tree.links.new(snowy(stone.node_tree, p, p.inputs["Base Color"].links[0].from_socket, ""), p.inputs["Base Color"])
    for i in range(9):
        y = -4 + i * 10.0
        z = float(height("snow", -27, y))
        st.wall((-27, y - 1.3), (-27, y + 1.3), z - 2, 14, 2.6, .85)
        if i < 8 and i != 5:
            t = st.arch((-27, y + 5), 7.4, 14, 2.6, math.pi / 2, .9, 1.0, 1.0 if i != 4 else .4)
            st.wall((-27, y - .2), (-27, y + 10.2), t + .7, t + 2.6, 2.9, .8, 0 if i != 4 else .8)
    st.build(bpy, "aqueduct", stone, .035)
    motes(bpy, flat(bpy, "flake", (.95, .97, 1), .5, .35, (.8, .9, 1)), 2400, .008, ((-16, 16), (-10, 95), (0, 9)), (.20, -.8, -1.0), .5, 5, frames)


def spire(bpy, c, r, z, h, mat, sides=8):
    bpy.ops.mesh.primitive_cone_add(vertices=sides, radius1=r, radius2=.04 * r, depth=h, location=(c[0], c[1], z + h / 2))
    o = bpy.context.object
    o.data.materials.append(mat)
    return o


def _lake(bpy, sc, rnd, quality, frames):
    o, X, Y, Z = terrain(bpy, "lake", ground_mat(bpy, "coast_sand_rocks_02", "cobblestone_floor_03", .3, .35, .35, .5, (.42, .46, .5), (.5, .52, .56), wet=(.1, .5)), quality)
    W = water(bpy, 0.0, (.010, .020, .032), .035, .16, 1600, 200)
    st, stone, roof = Stones(9), pl.stone_material(bpy, "gate_stone"), flat(bpy, "slate", (.035, .045, .070), .55)
    win = flat(bpy, "window", (.2, .5, 1), .4, 11, (.30, .58, 1))
    warm = flat(bpy, "window_warm", (1, .6, .2), .4, 9, (1, .62, .25))
    dark, seal = flat(bpy, "gate_door", (.020, .024, .032), .45), flat(bpy, "seal", (.2, .55, 1), .4, 16, (.22, .58, 1))
    G = GATE_Y
    # gatehouse: two towers, a pointed arch between them, curtain walls into the water
    for s in (-1, 1):
        st.tower((s * 7.4, G), 2.9, -2, 23, 16, .75, 0, [(-math.pi / 2, 8, 10.5), (-math.pi / 2, 14.5, 17)], .18)
        spire(bpy, (s * 7.4, G), 3.7, 23, 13, roof, 16)
        st.wall((s * 9.6, G + .5), (s * 40, G + 4), -2, 10.5, 1.6, .85, .10)
        for x, h in ((21, 15), (40, 17)):
            st.tower((s * x, G + 1.5 + x * .06), 2.0, -2, h, 13, .8, 0, (), .16)
            spire(bpy, (s * x, G + 1.5 + x * .06), 2.6, h, 7.5, roof, 13)
        for z in (9.2, 15.7):
            bpy.ops.mesh.primitive_cube_add(size=1, location=(s * 7.4, G - 2.2, z))
            q = bpy.context.object
            q.scale = (.62, .3, 2.0)
            q.data.materials.append(win)
        # lantern posts along the drowned road
        for i in range(7):
            y = 26 + i * 9.5
            st.box((s * 3.6, y, .9), (.42, .42, 3.4), rnd.uniform(-.1, .1), taper=.7)
            st.box((s * 3.6, y, 2.7), (.62, .62, .22))
            bpy.ops.mesh.primitive_uv_sphere_add(radius=.13, location=(s * 3.6, y, 2.98), segments=16, ring_count=10)
            bpy.context.object.data.materials.append(seal)
            if i % 2 == 0:
                li = bpy.data.objects.new("lantern", bpy.data.lights.new("lantern", "POINT"))
                li.data.energy, li.data.color, li.data.shadow_soft_size = 55, (.35, .62, 1), .13
                li.location = (s * 3.6, y - .05, 3.15)
                sc.collection.objects.link(li)
    top = st.arch((0, G - .6), 7.0, 6.2, 2.6, 0, 1.0, 1.25)
    st.wall((-4.8, G), (4.8, G), 6.2, 18, 2.0, .7, 0, lambda u, z: z < top + .6 and abs(u - 4.8) < 3.9 * math.sqrt(max(0, 1 - max(0, z - 6.2) / (top - 5.4))))
    for i in range(9):
        st.box((-4.6 + i * 1.15, G - .2, 18.6), (.62, 2.2, 1.2))
    for i in range(6):                                                      # steps out of the water
        st.box((0, G - 5.6 + i * .8, -.35 + i * .30), (11.5 - i * .3, 1.0, .45), jit=.02)
    st.build(bpy, "gatehouse", stone, .035)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, G + .7, 5.6))
    d = bpy.context.object
    d.scale = (7.2, .35, 11.0)
    d.data.materials.append(dark)
    # the seal of light on the closed gate: rings and a star
    import horse
    ring = lambda r, w: horse._tube(bpy, "seal_ring", [(r * math.cos(q * math.pi / 48), G + .42, 6.0 + r * math.sin(q * math.pi / 48)) for q in range(97)], w, seal)
    for r, w in ((2.5, .035), (2.25, .018), (1.15, .025)):
        ring(r, w)
    for i in range(8):
        a, b = i * math.pi / 4, (i + 3) * math.pi / 4
        horse._tube(bpy, "seal_star", [(2.25 * math.cos(a), G + .42, 6 + 2.25 * math.sin(a)), (2.25 * math.cos(b), G + .42, 6 + 2.25 * math.sin(b))], .014, seal)
    li = bpy.data.objects.new("seal_light", bpy.data.lights.new("seal_light", "AREA"))
    li.data.energy, li.data.color, li.data.size = 900, (.30, .60, 1), 5
    li.location, li.rotation_euler = (0, G - .9, 6), (math.radians(-90), 0, 0)
    li.visible_glossy = li.visible_camera = False
    sc.collection.objects.link(li)
    # the academy on its rock: a crowd of towers climbing to one great hall
    ac = Stones(10)
    lit = []
    T = [(0, 205, 9, 74), (-13, 198, 5, 58), (14, 200, 5.5, 62), (-24, 206, 4, 46), (26, 208, 4.2, 49), (-7, 186, 3.4, 44), (8, 184, 3.2, 41),
         (-35, 214, 3.4, 37), (37, 216, 3.6, 39), (-18, 184, 2.8, 36), (20, 186, 2.8, 35), (3, 176, 2.4, 33)]
    for x, y, r, h in T:
        z = float(height("lake", x, y)) - 3
        ac.tower((x, y), r, z, z + h * .62, 14, 1.9, 0, (), .14)
        spire(bpy, (x, y), r * 1.3, z + h * .62, h * .42, roof, 14)
        for k in range(int(r * 2.6)):
            a = -math.pi / 2 + rnd.uniform(-1.1, 1.1)
            lit.append((x + r * 1.18 * math.cos(a), y + r * 1.18 * math.sin(a), z + h * rnd.uniform(.25, .58), a, rnd.random() < .3))
    for a, b in ((1, 0), (0, 2), (3, 1), (2, 4), (7, 3), (4, 8), (5, 6)):
        z = float(height("lake", *T[a][:2]))
        ac.wall(T[a][:2], T[b][:2], z - 4, z + 15 + 4 * (a % 3), 3.0, 1.9)
    ac.build(bpy, "academy", stone, .05)
    for x, y, z, a, w in lit:
        bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y, z), rotation=(0, 0, a))
        q = bpy.context.object
        q.scale = (.3, .7, 1.8)
        q.data.materials.append(warm if w else win)
    rocks = pl.import_variants(bpy, "namaqualand_boulder_04")
    pl.place(bpy, rocks, spots(rnd, 40, (-70, 70), (0, 150), (.8, 2.6), 6, 7, lambda x, y: abs(y - G) > 9), "lake_rock")
    motes(bpy, flat(bpy, "glint", (.4, .7, 1), .5, 12, (.35, .65, 1)), 240, .010, ((-14, 14), (-2, 100), (.2, 5)), (.1, .05, .10), .5, 6, frames)
    return {"water": W}


def mist_sheet(bpy, z, y0, y1, half, strength, seed, col=(.74, .82, .95)):
    """One soft layer of low mist: a wide sheet whose opacity is drifting noise, fading out at its rim."""
    me = bpy.data.meshes.new("mist")
    me.from_pydata([(-half, y0, z), (half, y0, z), (half, y1, z), (-half, y1, z)], [], [(0, 1, 2, 3)])
    o = bpy.data.objects.new("mist", me)
    bpy.context.scene.collection.objects.link(o)
    m = bpy.data.materials.new("mist")
    nt = m.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    vec = pl._world_vec(bpy, nt, 1.0, 0, (seed * 37.0, seed * 11.0, 0))
    mp = next(n for n in nt.nodes if n.type == "MAPPING")
    sp = N("ShaderNodeSeparateXYZ")
    L(N("ShaderNodeNewGeometry").outputs["Position"], sp.inputs[0])
    n = pl._ramp(nt, pl._noise(nt, vec, .0052, 6, .58), .34, .62)
    rim = pl._math(nt, "MULTIPLY", pl._ramp(nt, sp.outputs[1], y0, y0 + 160), pl._ramp(nt, sp.outputs[1], y1, y1 - 500))
    a = pl._math(nt, "MULTIPLY", pl._math(nt, "MULTIPLY", n, rim), strength)
    em, tr, mx, out = N("ShaderNodeEmission"), N("ShaderNodeBsdfTransparent"), N("ShaderNodeMixShader"), N("ShaderNodeOutputMaterial")
    em.inputs["Color"].default_value, em.inputs["Strength"].default_value = (*col, 1), .62
    L(a, mx.inputs[0])
    L(tr.outputs[0], mx.inputs[1])
    L(em.outputs[0], mx.inputs[2])
    L(mx.outputs[0], out.inputs["Surface"])
    me.materials.append(m)
    o.visible_shadow = o.visible_diffuse = False
    return mp.inputs["Location"]


def _vista(bpy, sc, rnd, quality, frames):
    """The cliff top over the great misty lake: the academy on its rock far out, drowned ruins, the golden tree beyond."""
    o, X, Y, Z = terrain(bpy, "vista", ground_mat(bpy, "aerial_grass_rock", "rock_face_03", .12, .10, .45, .68, (.80, .92, .74), (.62, .66, .70), wet=(DEEP, 3.0)), quality)
    nt = o.data.materials[0].node_tree                          # everything out in the lake is bare grey rock, not meadow
    p = nt.nodes["Principled BSDF"]
    sp = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(nt.nodes.new("ShaderNodeNewGeometry").outputs["Position"], sp.inputs[0])
    c, bw, hs = p.inputs["Base Color"].links[0].from_socket, nt.nodes.new("ShaderNodeRGBToBW"), nt.nodes.new("ShaderNodeCombineColor")
    nt.links.new(c, bw.inputs[0])
    for i, k in enumerate((.40, .47, .56)):
        nt.links.new(pl._math(nt, "MULTIPLY", bw.outputs[0], k), hs.inputs[i])
    nt.links.new(pl._mix(nt, pl._ramp(nt, sp.outputs[1], 75, 130), c, hs.outputs[0]), p.inputs["Base Color"])
    water(bpy, DEEP, (.030, .055, .080), .07, .05, 7000, 1800)
    edge = EDGE_Y + 2.2 * np.sin(X * .17 + .5) + 1.2 * np.sin(X * .43) + 26 * ss(9, 60, np.abs(X)) * (.6 + .5 * np.sin(X * .05 + 1))
    near = ss(60, 10, np.abs(X)) * ss(-20, -5, Y) * ss(2.5, -.5, Y - edge)
    off, patch = ss(.7, 1.9, np.abs(X)), .5 + .5 * np.sin(X * .37 + 1.1) * np.cos(Y * .29)
    ahead = ss(43.4, 45.5, Y)                       # past the horse the path runs out into grass
    density(o, "d_grass", near * np.maximum(off, ahead) * (24 + 34 * patch))
    density(o, "d_flower", near * np.maximum(off, ahead) * .4 * ss(.45, .9, patch))
    density(o, "d_shrub", near * ss(2, 5, np.abs(X)) * .22)
    shr = pl.mix_collection(bpy, "mix_shrubs", [pl.import_variants(bpy, a) for a in ("shrub_02", "shrub_04")])
    retint(bpy, shr, lambda nt, p, c, n: multiply(nt, c, (2.6, 1.05, .28)))
    _scatter(bpy, o, [("d_grass", _grass(bpy, (1.9, 1.6, .95)), .9, 2.3, .18), ("d_flower", pl.import_variants(bpy, "dandelion_01"), .9, 1.5, .15), ("d_shrub", shr, .7, 1.5, .05)])
    fir, bo = pl.import_variants(bpy, "fir_tree_01"), pl.import_variants(bpy, "namaqualand_boulder_04")
    def slate(nt, p, c, n):                                             # dark blue-grey rock, whatever colour the scan had
        bw, hs = nt.nodes.new("ShaderNodeRGBToBW"), nt.nodes.new("ShaderNodeCombineColor")
        nt.links.new(c, bw.inputs[0])
        for i, k in enumerate((.36, .40, .48)):
            nt.links.new(pl._math(nt, "MULTIPLY", bw.outputs[0], k), hs.inputs[i])
        return hs.outputs[0]
    cl = pl.import_variants(bpy, "namaqualand_cliff_02")               # real scanned cliffs clad the academy rock and the headlands
    retint(bpy, bo, slate)
    retint(bpy, cl, slate)
    big = max(max(q.dimensions) or 1 for q in cl.objects)

    def crag(x, y, z, k, tall, a, name):
        q = pl.place(bpy, cl, [(x, y, 1, 0)], name)[0]
        q.location.z, q.scale, q.rotation_euler[2] = z, (k / big, k / big, k / big * tall), a
    for i in range(17):
        a = math.radians(178 + i * 11.5)
        for lv, (rad, zz) in enumerate(((106, 0), (92, 30))):
            crag(ACAD[0] + rad * math.cos(a), ACAD[1] + rad * math.sin(a), DEEP - 6 + zz, (62 if i % 2 else 78) * rnd.uniform(.9, 1.15), 1.6, a + math.pi / 2 + rnd.uniform(-.3, .3), f"acad_cliff_{i}_{lv}")
    hz = lambda x, y: float(height("vista", x, y))
    for sd, ys, x0 in ((-1, range(262, 600, 24), -140), (1, range(180, 520, 22), 130)):
        for i, y in enumerate(ys):                                       # clad each headland where it falls to the water
            x = next((sd * v for v in range(40, 260, 3) if hz(sd * v, y) > DEEP + 30), None)
            if x:
                crag(x - sd * 7, y, DEEP - 5, 74 * rnd.uniform(.85, 1.25), 1.75 if sd < 0 else 1.2, math.pi / 2 * sd + rnd.uniform(-.4, .4), f"head_{sd}_{i}")
    for i in range(16):                                                  # and their faces towards the rider
        sd = -1 if i % 2 else 1
        x = sd * (104 + 9.5 * i)
        y = next((v for v in range(150, 420, 3) if hz(x, v) > DEEP + 26), None)
        if y:
            crag(x, y - 5, DEEP - 5, 76 * rnd.uniform(.85, 1.2), 1.7 if sd < 0 else 1.2, rnd.uniform(-.4, .4), f"face_{i}")
    # needles of rock: tall splinters on the headlands, in the water and close by on both sides of the ledge
    import mathutils
    vs = []
    for sd in range(5):
        r2, bm_v, bm_f = random.Random(40 + sd), [], []
        lean, sides, nl = (r2.uniform(-.16, .16), r2.uniform(-.16, .16)), 44, 110
        fr = mathutils.noise.fractal
        for j in range(nl + 1):
            t = j / nl
            for k in range(sides):
                a = 2 * math.pi * k / sides
                p = mathutils.Vector((math.cos(a) * .9 + sd * 7, math.sin(a) * .9, t * 2.6))
                rib = abs(mathutils.noise.noise(mathutils.Vector((math.cos(a) * 2.4, math.sin(a) * 2.4 + sd * 5, t * 1.1))))      # upright cracks
                step = .10 * math.floor(3.2 * mathutils.noise.noise(p * 1.3) + 5 * t) / 5                                      # broken ledges
                rr = .17 * (1 - t) ** .62 * (1.08 + .75 * fr(p * 1.6, .9, 2.1, 6) - .55 * rib - step) + .003
                rr = max(.003, rr)
                bm_v.append((rr * math.cos(a) + lean[0] * t * t, .8 * rr * math.sin(a) + lean[1] * t * t, t))
        for j in range(nl):
            for k in range(sides):
                bm_f.append((j * sides + k, j * sides + (k + 1) % sides, (j + 1) * sides + (k + 1) % sides, (j + 1) * sides + k))
        me = bpy.data.meshes.new(f"needle_{sd}")
        me.from_pydata(bm_v, [], bm_f)
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        vs.append(bpy.data.objects.new(f"needle_{sd}", me))
    nm = bpy.data.materials.new("needle")
    nn = nm.node_tree
    c, rg, nr = texture(bpy, nn, "rock_face_03", .16)
    pp = nn.nodes["Principled BSDF"]
    nn.links.new(slate(nn, pp, c, ""), pp.inputs["Base Color"])
    nk = nn.nodes.new("ShaderNodeNormalMap")
    nn.links.new(nr, nk.inputs["Color"])
    nn.links.new(nk.outputs[0], pp.inputs["Normal"])
    for q in vs:
        q.data.materials.append(nm)
    needles = [(-2.5, 51.2, 2.3), (-3.3, 51.9, 3.9), (-2.1, 52.3, 1.2), (3.0, 51.6, 2.6), (2.4, 52.5, 1.3), (3.9, 51.0, 1.9), (-8.2, 50.5, 7.5), (-9.6, 53.0, 10.5), (-11.5, 49.0, 6.0), (-7.0, 54.0, 4.2), (9.0, 52.5, 5.0), (10.6, 50.0, 7.6), (12.5, 54.0, 5.6)]
    for _ in range(150):
        k = rnd.random()
        x, y = (rnd.uniform(-190, -70), rnd.uniform(262, 600)) if k < .36 else (rnd.uniform(75, 210), rnd.uniform(178, 520)) if k < .72 else (rnd.uniform(180, 420), rnd.uniform(700, 1300)) if k < .9 else (rnd.uniform(-160, 170), rnd.uniform(200, 620))
        needles.append((x, y, rnd.uniform(14, 40) if k < .72 else rnd.uniform(40, 95) if k < .9 else rnd.uniform(10, 22)))
    for i, (x, y, h) in enumerate(needles):
        q = bpy.data.objects.new(f"needle_i{i}", vs[i % 5].data)
        q.location, q.scale, q.rotation_euler[2] = (x, y, hz(x, y) - .06 * h), (h * rnd.uniform(.8, 1.3), h * .9, h), rnd.uniform(0, 6.28)
        sc.collection.objects.link(q)
    on_top = lambda x, y: y < float(EDGE_Y + 2.2 * math.sin(x * .17 + .5) + 1.2 * math.sin(x * .43)) - 3
    pl.place(bpy, fir, spots(rnd, 24, (-62, 62), (-15, 62), (.8, 1.35), 13, 6.5, on_top), "fir")
    pl.place(bpy, bo, spots(rnd, 12, (-24, 24), (4, 52), (.5, 1.7), 4.2, 5, on_top), "boulder")
    pl.place(bpy, bo, [(-4.6, 52.2, 1.5, .6), (5.4, 53.4, 1.1, 2.2), (7.6, 51.6, 1.9, 4.1)], "edge_rock")
    stone, roof = pl.stone_material(bpy, "vista_stone"), flat(bpy, "slate", (.040, .055, .085), .6)
    win, warm = flat(bpy, "window", (.2, .5, 1), .4, 16, (.35, .62, 1)), flat(bpy, "window_warm", (1, .6, .2), .4, 14, (1, .62, .25))
    # a broken gateway on the cliff, to ride past on the right
    st = Stones(12)
    for x in (7.0, 13.0):
        z = float(height("vista", x, 33))
        st.wall((x - .9, 33), (x + .9, 33), z - 1, z + (5.6 if x < 10 else 4.4), 1.5, .55, 0 if x < 10 else .2)
    st.arch((10, 33), 4.3, float(height("vista", 10, 33)) + 5.4, 1.3, 0, .7, 1.2, .3)
    st.wall((14, 33), (24, 35), float(height("vista", 18, 34)) - 1, float(height("vista", 18, 34)) + 3.2, 1.2, .55, .8)
    st.build(bpy, "cliff_gate", stone, .025)
    # the academy: towers crowded on the rock, climbing to the great hall
    ac, lit, (cx, cy) = Stones(10), [], ACAD
    T = [(14, 4, 7.5, 214), (33, 8, 10, 168), (24, -8, 6, 142), (-6, 6, 14, 122), (4, -14, 6, 118), (-28, 4, 11, 104), (-20, -16, 5.5, 98), (-48, 8, 8, 86), (-41, -14, 4.6, 92),
         (52, 12, 11, 112), (46, -10, 6, 96), (66, 6, 7, 78), (-64, 4, 6, 64), (-58, -14, 4, 58), (12, -30, 5, 74), (-8, -32, 4.4, 62), (34, -28, 5, 70)]
    for x, y, r, h in T:
        z = float(height("vista", cx + x, cy + y)) - 8
        ac.tower((cx + x, cy + y), r, z, z + h * .84, 12, 3.4, 0, (), .10)
        spire(bpy, (cx + x, cy + y), r * 1.14, z + h * .84, h * .10 + r * 1.5, roof, 12)
        for q_ in range(6):                                       # buttress fins and pinnacles around each tower
            a = -math.pi + q_ * math.pi / 5
            fx, fy = cx + x + r * 1.18 * math.cos(a), cy + y + r * 1.18 * math.sin(a)
            ac.box((fx, fy, z + h * .36), (r * .34, r * .16, h * .72), a, .05, taper=.7)
            spire(bpy, (fx, fy), r * .16, z + h * .72, h * .09, roof, 5)
        for _ in range(int(r * .55)):
            a = -math.pi / 2 + rnd.uniform(-1.1, 1.1)
            lit.append((cx + x + r * 1.18 * math.cos(a), cy + y + r * 1.18 * math.sin(a), z + h * rnd.uniform(.24, .56), a, rnd.random() < .45))
    for a, b in ((0, 1), (0, 3), (3, 5), (5, 7), (7, 12), (1, 9), (9, 11), (2, 4), (4, 6), (6, 8), (8, 13), (2, 10), (14, 15), (14, 16)):
        z = float(height("vista", cx + T[a][0], cy + T[a][1]))
        ac.wall((cx + T[a][0], cy + T[a][1]), (cx + T[b][0], cy + T[b][1]), z - 14, z + .52 * min(T[a][3], T[b][3]), 9, 3.4)
    # the long bridge from the right-hand shore, on tall arches, broken once
    x0, x1, by, bz = cx + 96, 560, cy + 30, DEEP + 40
    n = 24
    w = (x1 - x0) / n
    for i in range(n + 1):
        x = x0 + i * w
        ac.wall((x - 3.6, by), (x + 3.6, by), DEEP - 8, bz, 9, 4.0)
        if i < n and i != 9:
            t = ac.arch((x + w / 2, by), w - 7.2, bz, 8, 0, 3.0, 1.0, 1.0 if i != 8 else .45, 13)
            if i != 8:
                ac.wall((x - 1, by), (x + w + 1, by), t + 2, t + 8, 9, 3.0)
    ac.build(bpy, "academy", stone, .10)
    for x, y, z, a, wm in lit:
        bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y, z), rotation=(0, 0, a))
        q = bpy.context.object
        q.scale = (.6, 1.5, 4.0)
        q.data.materials.append(warm if wm else win)
    # drowned chapels, walls and lone towers all over the shallows
    ru = Stones(13)
    for i in range(46):
        x, y = rnd.uniform(-420, 460), rnd.uniform(230, 1500)
        if math.hypot(x - cx, y - cy) < 190 or abs(y - by) < 30 and x > cx:
            continue
        a, z, k = rnd.uniform(0, 6.28), DEEP - 2, rnd.random()
        u = (math.cos(a), math.sin(a))
        if k < .45:
            ru.tower((x, y), rnd.uniform(3, 5), z, z + rnd.uniform(14, 34), 11, 2.2, rnd.uniform(3, 9))
        elif k < .8:
            L = rnd.uniform(16, 30)
            for sd in (0, 11):
                p = (x - u[1] * sd, y + u[0] * sd)
                ru.wall(p, (p[0] + u[0] * L, p[1] + u[1] * L), z, z + rnd.uniform(10, 17), 1.8, 1.9, .55, lambda uu, zz: abs(uu % 7 - 3.5) < 1.3 and z + 5 < zz < z + 11)
        else:
            for j in range(3):
                c = (x + u[0] * 11 * j, y + u[1] * 11 * j)
                ru.tower((c[0] - u[0] * 5.5, c[1] - u[1] * 5.5), 1.3, z, z + 11, 8, 1.8)
                ru.arch(c, 9.4, z + 11, 2.2, a, 1.2, 1.1, 1.0 if j < 2 else .3)
    ru.build(bpy, "drowned", stone, .06)
    # groves standing in the shallow water
    c = [(rnd.uniform(-150, 160) * (.5 + yy / 700), yy) for yy in (rnd.uniform(95, 1000) for _ in range(46))]
    sp = [(gx + rnd.gauss(0, 13), gy + rnd.gauss(0, 15), rnd.uniform(1.8, 3.2), rnd.uniform(0, 6.28)) for gx, gy in c for _ in range(5) if math.hypot(gx - cx, gy - cy) > 150]
    sp = [q for q in sp if hz(q[0], q[1]) < DEEP + 6]
    broad_ = pl.import_variants(bpy, "island_tree_02")
    for i, q in enumerate(pl.place(bpy, broad_, [(x, y, k * 3.0, h) for x, y, k, h in sp], "grove")):
        q.location.z = DEEP - .3
    for i, (z, k) in enumerate(((2, .94), (5, .84), (8.5, .72), (12, .56), (17, .38), (26, .20))):
        loc = mist_sheet(bpy, DEEP + z, 62 + 30 * i, 3000, 1500, k, i + 1, (.60, .74, 1.0))
        for f in frames:                                         # the mist creeps along
            loc.default_value[0] += (0 if f == frames[0] else 14 + 5 * i) * 1.0
            loc.node.inputs["Location"].keyframe_insert("default_value", frame=f)
    import erdtree
    erdtree.LEAF_GLOW, erdtree.MOTE_GLOW, erdtree.LEAF_EMIT = 2.2, 4.0, (1.0, 0.62, 0.16)
    keep, before = (pl.TREE, pl.ERD_DIST, pl.ERD_SCALE), set(bpy.data.objects)
    gx, gy = -122.0, 455.0
    d = math.hypot(gx, gy - 48)
    pl.TREE, pl.ERD_DIST, pl.ERD_SCALE = (gx, gy), d, keep[2] * .062
    try:
        root = pl.far_erdtree(bpy, erdtree.build_erdtree(bpy, base=(0.0, 0.0, 0.0), seed=7))
    finally:
        pl.TREE, pl.ERD_DIST, pl.ERD_SCALE = keep
    new = [q for q in bpy.data.objects if q not in before]
    halo = bpy.data.objects["Erdtree_halo"]
    lift = hz(gx, gy) - 3 - root.location.z
    root.location.z += lift
    halo.location.z += lift
    for q in new:
        if q != halo:
            q.pass_index = pl.ERD_INDEX
    bk = bpy.data.materials.get("erdtree_bark")
    for nd in bk.node_tree.nodes if bk else ():                           # a pale trunk, not a burning one
        if nd.type == "BSDF_PRINCIPLED":
            nd.inputs["Emission Color"].default_value = (1.0, .70, .30, 1)
        elif nd.type == "MATH" and nd.operation == "MULTIPLY_ADD" and abs(nd.inputs[2].default_value - 1.0) < 1e-6:
            nd.inputs[1].default_value, nd.inputs[2].default_value = .5, .22
    halo.hide_render = True                                             # so near, the tree's own light is enough
    r2 = root.copy()                                                    # its sibling, half out of view on the right
    r2.location, r2.scale = (142.0, 440.0, hz(142, 440) - 3), [v * 1.1 for v in root.scale]
    r2.rotation_euler[2] += 1.9
    sc.collection.objects.link(r2)
    for q in [q for q in new if q.parent == root]:
        e = q.copy()
        e.parent = r2
        sc.collection.objects.link(e)
    motes(bpy, flat(bpy, "glint", (1, .8, .45), .5, 5, (1, .75, .35)), 260, .008, ((-14, 14), (-2, 62), (1.5, 8)), (.20, -.1, .08), .6, 6, frames)
