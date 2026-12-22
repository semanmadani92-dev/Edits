"""Puts the baked sword fight (fight_motion.py -> fight_cache.npz) into the open landscape scene."""
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(path=None):
    import numpy as np
    return dict(np.load(path or HERE / "fight_cache.npz"))


def add_fighters(bpy, D, f0, frames=None):
    """Both fighters keyed on every frame; film frame = f0 + row. Only `frames` (first, last) are keyed when given."""
    import fighter
    E, P = fighter.make_dark_knight(bpy), fighter.make_our_arms(bpy)
    names = [str(n) for n in D["names"]]
    n = len(D["pos"])
    a, b = (0, n - 1) if frames is None else (max(0, frames[0] - f0 - 2), min(n - 1, frames[1] - f0 + 2))
    for prefix, parts in (("E_", E), ("P_", P)):
        for k, ob in parts.items():
            j = names.index(prefix + k)
            for i in range(a, b + 1):
                ob.location, ob.rotation_quaternion = D["pos"][i, j].tolist(), D["quat"][i, j].tolist()
                ob.keyframe_insert("location", frame=f0 + i)
                ob.keyframe_insert("rotation_quaternion", frame=f0 + i)
    em = bpy.data.materials["ember_eyes"].node_tree.nodes["ember"].inputs["Strength"]
    for i in range(a, b + 1):
        em.default_value = 14.0 * float(D["eyes"][i])
        em.keyframe_insert("default_value", frame=f0 + i)
    return E, P


# ------------------------------------------------------------------ anything whose points move on their own: a PC2 point cache
def write_cache(path, frames, start):
    """frames: (F, N, 3) world positions, one row per film frame from `start`."""
    import struct
    import numpy as np
    with open(path, "wb") as f:
        f.write(b"POINTCACHE2\0" + struct.pack("<iiffi", 1, frames.shape[1], float(start), 1.0, frames.shape[0]))
        f.write(np.asarray(frames, "<f4").tobytes())


def cached_mesh(bpy, name, frames, faces, mats, start, tmp, uv=None, smooth=True, mi=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata(frames[0].tolist(), [], faces)
    for m in mats:
        me.materials.append(m)
    me.polygons.foreach_set("use_smooth", [smooth] * len(me.polygons))
    if mi is not None:
        me.polygons.foreach_set("material_index", mi)
    if uv is not None:
        lay = me.uv_layers.new(name="UVMap")
        lv = [0] * len(me.loops)
        me.loops.foreach_get("vertex_index", lv)
        lay.data.foreach_set("uv", [c for v in lv for c in uv[v]])
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    p = Path(tmp) / f"{name}.pc2"
    write_cache(p, frames, start)
    m = ob.modifiers.new("cache", "MESH_CACHE")
    m.cache_format, m.filepath = "PC2", str(p)
    m.frame_start, m.interpolation = start, "LINEAR"
    m.forward_axis, m.up_axis = "POS_Y", "POS_Z"
    return ob


def _uv_cloth(bpy, name, base, dark, hem, tint):
    """Heavy wool woven in the cloth's own coordinates (metres), its hem frayed and torn away."""
    import armor

    def fn(g, m):
        armor._wool_fn(g, m, base=base, dark=dark)
        nt = m.node_tree
        tc = next(n for n in nt.nodes if n.type == "TEX_COORD")
        for l in list(tc.outputs["Object"].links):
            nt.links.new(tc.outputs["UV"], l.to_socket)
        uv = tc.outputs["UV"]
        p = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        p.inputs["Sheen Tint"].default_value = tint
        p.inputs["Sheen Weight"].default_value = 0.35
        sep = g.n("ShaderNodeSeparateXYZ", Vector=uv)
        strands = g.noise(g.vscale(uv, (70.0, 5.0, 1.0)), 1.0, 4.0, 0.7)
        rags = g.noise(g.vscale(uv, (9.0, 2.2, 1.0)), 1.0, 3.0, 0.6)
        edge = g.math("ADD", g.math("MULTIPLY", g.remap(rags, 0.35, 0.68), hem[1]), g.math("MULTIPLY", strands, 0.05))
        gone = g.math("GREATER_THAN", sep.outputs["Y"], g.math("SUBTRACT", hem[0], edge))
        holes = g.math("GREATER_THAN", g.math("ADD", g.noise(g.vscale(uv, (1.0, 0.7, 1.0)), 13.0, 3.0, 0.65), g.math("MULTIPLY", g.remap(sep.outputs["Y"], hem[0] * .45, hem[0]), 0.16)), 0.86)
        clear = g.nt.nodes.new("ShaderNodeBsdfTransparent")
        mix = g.nt.nodes.new("ShaderNodeMixShader")
        g.set(mix.inputs[0], g.math("MAXIMUM", gone, holes))
        g.set(mix.inputs[1], p.outputs[0])
        g.set(mix.inputs[2], clear.outputs[0])
        out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
        nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return armor._new_mat(bpy, name, fn)


def add_cloth(bpy, f0, tmp, path=None):
    import numpy as np
    z = np.load(path or HERE / "fight_cloth.npz")
    out = []
    for w, hem, base, dark in (("cape", (1.27, .20), (.030, .012, .014), (.012, .006, .008)), ("front", (.56, .07), (.105, .012, .014), (.045, .006, .008)),
                               ("back", (.56, .07), (.105, .012, .014), (.045, .006, .008))):
        X = z[f"{w}_rel"].astype(np.float32) / float(z["scale"]) + z[f"{w}_org"][:, None, None]
        F, R_, C = X.shape[:3]
        faces = [(r * C + c, r * C + c + 1, (r + 1) * C + c + 1, (r + 1) * C + c) for r in range(R_ - 1) for c in range(C - 1)]
        uv = z[f"{w}_rest"].reshape(-1, 2)
        ob = cached_mesh(bpy, "dk_" + w, X.reshape(F, -1, 3), faces, [_uv_cloth(bpy, "dk_" + ("cape" if w == "cape" else "tabard"), base, dark, hem, (.75, .45, .42, 1))], f0, tmp, uv)
        s = ob.modifiers.new("smooth", "SUBSURF")
        s.levels = s.render_levels = 2
        s = ob.modifiers.new("thick", "SOLIDIFY")
        s.thickness, s.offset = .0035, 0
        out.append(ob)
    return out


# ------------------------------------------------------------------ sparks, flying earth, embers and leaves
def _emit(bpy, name, col, strength):
    import armor
    return armor._new_mat(bpy, name, lambda g, m: g.out(g.n("ShaderNodeEmission", Color=(*col, 1), Strength=strength).outputs[0]))


def _streaks(p, d, w, alive):
    """Three-sided needles: p, d (F, N, 3) head and direction*length, w (F, N) half width. Dead ones shrink to a point."""
    import numpy as np
    n = d / (np.linalg.norm(d, axis=-1, keepdims=True) + 1e-9)
    a = np.cross(n, np.array([.31, .52, .79]))
    a /= np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9
    b = np.cross(n, a)
    w = (w * alive)[..., None]
    mid = p - d * .35 * alive[..., None]
    v = [p, mid + a * w, mid + (-.5 * a + .866 * b) * w, mid + (-.5 * a - .866 * b) * w, p - d * alive[..., None]]
    v = np.stack(v, 2).reshape(len(p), -1, 3)
    f = [tuple(5 * i + k for k in t) for i in range(p.shape[1]) for t in ((0, 1, 2), (0, 2, 3), (0, 3, 1), (4, 2, 1), (4, 3, 2), (4, 1, 3))]
    return v, f


def add_effects(bpy, sc, D, f0, tmp):
    import math
    import numpy as np
    from painting_land import ground_z
    rng = np.random.default_rng(23)
    F, fps = len(D["pos"]), float(D["fps"])
    tf = np.arange(F) / fps
    names = [str(x) for x in D["names"]]
    G = np.array([0, 0, -9.81])

    # sparks
    P0, V0, T0, L0, W0 = [], [], [], [], []
    for t, p, n, al, pw, k in zip(D["ct"], D["cp"], D["cn"], D["ca"], D["cw"], D["ck"]):
        if k == "ground":
            continue
        m = int({"blade": 120, "armour": 170, "slide": 60}[str(k)] * pw)
        d = rng.normal(size=(m, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        lead = al if k == "armour" else n * np.sign(rng.uniform(-1, 1, (m, 1)))
        d = d * .75 + lead * .75 + np.array([0, 0, .35])
        sp = rng.gamma(2.2, 1.25, (m, 1)) * (1.15 if k == "armour" else 1.0) + .4
        P0.append(np.broadcast_to(p, (m, 3)) + rng.normal(size=(m, 3)) * .006)
        V0.append(d * sp)
        T0.append(np.full(m, t) + rng.uniform(0, .02 if k != "slide" else .05, m))
        L0.append(rng.gamma(2.5, .13, m) + .08)
        W0.append(rng.uniform(.0005, .0012, m))
    P0, V0, T0, L0, W0 = (np.concatenate(a) for a in (P0, V0, T0, L0, W0))
    age = np.clip(tf[:, None] - T0[None], 0, L0[None])
    drag = 1.7
    dec = (1 - np.exp(-drag * age))[..., None] / drag
    pos = P0 + V0 * dec + G * .5 * (age ** 2)[..., None] * .8
    vel = V0 * np.exp(-drag * age)[..., None] + G * age[..., None] * .8
    alive = ((tf[:, None] > T0[None]) & (tf[:, None] < T0[None] + L0[None])).astype(float) * (1 - (age / L0[None]) ** 3)
    v, f = _streaks(pos, vel * .011 + 1e-6, np.broadcast_to(W0, alive.shape), alive)
    hot = rng.uniform(size=len(P0)) < .45
    cached_mesh(bpy, "sparks", v, f, [_emit(bpy, "spark_gold", (1.0, .40, .09), 34.0), _emit(bpy, "spark_white", (1.0, .66, .30), 60.0)], f0, tmp, smooth=False,
                mi=[int(h) for h in np.repeat(hot, 6)])

    # the flash of light each blow throws on the armour
    for t, p, n, pw, k in zip(D["ct"], D["cp"], D["cn"], D["cw"], D["ck"]):
        if k == "ground" or (k == "slide" and pw < .3):
            continue
        l = bpy.data.lights.new("clash", "POINT")
        l.color, l.shadow_soft_size = (1.0, .56, .22), .02
        o = bpy.data.objects.new("clash", l)
        sc.collection.objects.link(o)
        cam = D["pos"][min(F - 1, int(t * fps)), names.index("cam")]
        o.location = (np.array(p) + (cam - p) * .06 + np.array([0, 0, .02])).tolist()
        o.visible_camera = False
        i = int(math.ceil(t * fps - 1e-6))
        for a, e in ((-1, 0), (0, 9 * pw), (1, 5 * pw), (2, 2 * pw), (4, 0)):
            l.energy = float(e)
            l.keyframe_insert("energy", frame=f0 + i + a)

    # his greatsword bites into the ground: clods, grass and a breath of dust
    j = [str(k) for k in D["ck"]].index("ground")
    t, p = float(D["ct"][j]), np.array(D["cp"][j])
    m = 260
    ang, spd = rng.uniform(0, 2 * math.pi, m), rng.gamma(3.0, .62, m)
    vv = np.stack([np.cos(ang) * spd * .55, np.sin(ang) * spd * .55 - .35, spd * 1.05 + .5], 1)
    pp = p + np.stack([rng.normal(size=m) * .07, rng.normal(size=m) * .07, np.zeros(m)], 1)
    age = np.maximum(tf[:, None] - t, 0)
    pos = pp + vv * age[..., None] + G * .5 * (age ** 2)[..., None]
    rest = np.array([ground_z(*(q[:2] + w[:2] * (2 * w[2] / 9.81))) for q, w in zip(pp, vv)]) + .004
    down = (age > .02) & (pos[..., 2] < rest)
    first = np.where(down.any(0), down.argmax(0), F - 1)
    for c in range(m):
        pos[first[c]:, c] = np.r_[pos[first[c], c, :2], rest[c]]
    pos[tf < t] = pp - np.array([0, 0, .25])
    size = rng.gamma(2.0, .0045, m) + .003
    octa = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1.0]])
    shape = octa[None] * rng.uniform(.5, 1.25, (m, 6, 1)) * size[:, None, None]
    ax = rng.normal(size=(m, 3))
    ax /= np.linalg.norm(ax, axis=1, keepdims=True)
    spin = np.minimum(age, (first / fps - t)[None].clip(0)) * rng.uniform(4, 22, m)
    c_, s_ = np.cos(spin)[..., None, None], np.sin(spin)[..., None, None]
    a3 = ax[None, :, None]
    sh = shape[None]
    v = sh * c_ + np.cross(np.broadcast_to(a3, sh.shape), sh) * s_ + a3 * (sh * a3).sum(-1, keepdims=True) * (1 - c_)
    v = (v + pos[:, :, None]).reshape(F, -1, 3)
    tri = ((0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5))
    import armor
    earth = armor._new_mat(bpy, "clods", lambda g, m_: g.out(g.n("ShaderNodeBsdfPrincipled", **{"Base Color": (.050, .032, .018, 1), "Roughness": .95}).outputs[0]))
    cached_mesh(bpy, "clods", v, [tuple(6 * i + k for k in q) for i in range(m) for q in tri], [earth], f0, tmp, smooth=False)

    def dust(g, m_):
        tc = g.n("ShaderNodeTexCoord")
        uv = tc.outputs["UV"]
        gr = g.n("ShaderNodeVectorMath")
        gr.operation = "LENGTH"
        g.set(gr.inputs[0], uv)
        r = g.remap(gr.outputs["Value"], 0.0, 1.0, 1.0, 0.0)
        a = g.math("MULTIPLY", g.math("MULTIPLY", r, r), g.remap(g.noise(uv, 2.6, 5.0, .65), .32, .72))
        k = g.n("ShaderNodeValue")
        k.name = "fade"
        a = g.math("MULTIPLY", a, k.outputs[0], clamp=True)
        d = g.n("ShaderNodeBsdfDiffuse", Color=(.34, .27, .18, 1))
        tl = g.n("ShaderNodeBsdfTranslucent", Color=(.38, .30, .19, 1))
        add = g.nt.nodes.new("ShaderNodeMixShader")
        add.inputs[0].default_value = .6
        g.set(add.inputs[1], d.outputs[0])
        g.set(add.inputs[2], tl.outputs[0])
        mix = g.nt.nodes.new("ShaderNodeMixShader")
        g.set(mix.inputs[0], a)
        g.set(mix.inputs[1], g.nt.nodes.new("ShaderNodeBsdfTransparent").outputs[0])
        g.set(mix.inputs[2], add.outputs[0])
        g.out(mix.outputs[0])
    dm = armor._new_mat(bpy, "strike_dust", dust)
    fade = dm.node_tree.nodes["fade"].outputs[0]
    for a, e in ((-.04, 0), (.05, .55), (.3, .40), (.8, .20), (1.9, 0)):
        fade.default_value = e
        fade.keyframe_insert("default_value", frame=f0 + (t + a) * fps)
    m = 9
    cam = D["pos"][int(t * fps), names.index("cam")]
    fw = p - cam
    fw /= np.linalg.norm(fw)
    rt = np.cross(fw, [0, 0, 1.0])
    rt /= np.linalg.norm(rt)
    up = np.cross(rt, fw)
    age = np.maximum(tf - t, 0)
    vs, uv, fc = [], [], []
    for c in range(m):
        d = rng.normal(size=3) * [.30, .22, .10] + [-.10, 0, .16]
        s = (.10 + (.34 + .2 * rng.uniform()) * (1 - np.exp(-2.6 * age)))[:, None]
        q = p + d * (1 - np.exp(-2.2 * age))[:, None] * 1.5
        o = rng.uniform(0, 9, 2)
        for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            vs.append(q + (rt * x + up * y) * s)
            uv.append((x * 1.0, y * 1.0))
        fc.append(tuple(4 * c + k for k in range(4)))
    ob = cached_mesh(bpy, "strike_dust", np.stack(vs, 1), fc, [dm], f0, tmp, uv, smooth=False)
    ob.visible_shadow = False

    # golden leaves of the Erdtree on the wind, all through the fight and thicker at the end; embers rise from the beaten knight
    U = np.array([.1351, .9908, 0])
    Vr = np.array([U[1], -U[0], 0])
    m = 150
    late = rng.uniform(size=m) < .55
    t0 = np.where(late, rng.uniform(20.5, 28.5, m), rng.uniform(-3, 22, m))
    life = rng.uniform(5, 8, m)
    start = np.array([.2, 49.16, 0]) + U * rng.uniform(3.5, 15, m)[:, None] + Vr * rng.uniform(1.5, 6.5, m)[:, None] + np.stack([0 * t0, 0 * t0, rng.uniform(-.6, 3.6, m)], 1)
    age = np.clip(tf[:, None] - t0, 0, life)
    ph = rng.uniform(0, 6.28, (4, m))
    drift = -Vr * (1.25 * age)[..., None] - U * (.35 * age)[..., None] + np.array([0, 0, -.16]) * age[..., None]
    wob = np.stack([.22 * np.sin(1.7 * age + ph[0]), .22 * np.sin(1.3 * age + ph[1]), .16 * np.sin(2.3 * age + ph[2])], -1)
    c = start + drift + wob
    c[..., 2] = np.maximum(c[..., 2], np.array([[ground_z(x, y) for x, y in q[:, :2]] for q in c[::15]]).repeat(15, 0)[:F] + .02)
    alive = np.clip(np.minimum(age / .4, (life - age) / .4), 0, 1)
    a1, a2 = 2.4 * age + ph[3], 1.5 * age + ph[0]
    e1 = np.stack([np.cos(a1), np.sin(a1) * np.cos(a2), np.sin(a1) * np.sin(a2)], -1)
    e2 = np.cross(e1, np.stack([np.sin(a2), np.cos(a2) * .4, np.cos(a2)], -1))
    e2 /= np.linalg.norm(e2, axis=-1, keepdims=True) + 1e-9
    e3 = np.cross(e1, e2)
    s = (rng.uniform(.012, .024, m) * alive)[..., None]
    v = np.stack([c - e1 * s, c + e2 * s * .45 + e3 * s * .15, c + e1 * s, c - e2 * s * .45 + e3 * s * .15], 2).reshape(F, -1, 3)

    def leaf(g, m_):
        d = g.n("ShaderNodeBsdfTranslucent", Color=(.95, .55, .10, 1))
        e = g.n("ShaderNodeEmission", Color=(1.0, .56, .12, 1), Strength=1.6)
        a = g.nt.nodes.new("ShaderNodeAddShader")
        g.set(a.inputs[0], d.outputs[0])
        g.set(a.inputs[1], e.outputs[0])
        g.out(a.outputs[0])
    cached_mesh(bpy, "gold_leaves", v, [q for i in range(m) for q in ((4 * i, 4 * i + 1, 4 * i + 2), (4 * i, 4 * i + 2, 4 * i + 3))], [armor._new_mat(bpy, "gold_leaf", leaf)], f0, tmp)

    m = 420
    t0 = 21.9 + rng.beta(1.3, 1.6, m) * 6.8
    life = rng.uniform(1.6, 3.4, m)
    ch, pe = D["pos"][:, names.index("E_chest")], D["pos"][:, names.index("E_pelvis")]
    row = np.clip((t0 * fps).astype(int), 0, F - 1)
    u = rng.uniform(-.2, 1.5, (m, 1))
    start = pe[row] * (1 - u) + ch[row] * u + rng.normal(size=(m, 3)) * [.17, .13, .10]
    age = np.clip(tf[:, None] - t0, 0, life)
    ph = rng.uniform(0, 6.28, (3, m))
    rise = rng.uniform(.35, .85, m)
    c = start + np.stack([.10 * np.sin(2.1 * age + ph[0]) * age, .10 * np.sin(1.8 * age + ph[1]) * age, rise * age + .05 * np.sin(3 * age + ph[2])], -1) - Vr * (.10 * age ** 2)[..., None]
    alive = np.clip(np.minimum(age / .25, (life - age) / .9), 0, 1)
    v, f = _streaks(c + np.array([0, 0, .004]), np.broadcast_to(np.array([0, 0, .008]), c.shape), np.broadcast_to(rng.uniform(.0012, .0034, m), alive.shape), alive)
    cached_mesh(bpy, "embers", v, f, [_emit(bpy, "ember_rise", (1.0, .50, .12), 28.0)], f0, tmp, smooth=False)


def add_fill(bpy, sc, D, f0, energy=70.0):
    """Soft sky bounce on the dark knight only (he stands against the sun): a wide light above our left shoulder."""
    import numpy as np
    names = [str(x) for x in D["names"]]
    ch, cam = D["pos"][:, names.index("E_chest")], D["pos"][:, names.index("cam")]
    col = bpy.data.collections.new("dark_knight")
    for o in bpy.data.objects:
        if o.type == "MESH" and (o.name.startswith(("E_", "dk_")) or (o.parent and o.parent.name.startswith("E_"))):
            col.objects.link(o)
    for nm, side, up, dist, size, k, tint in (("fill", -1.5, 1.5, 2.6, 2.4, 1.0, (.80, .88, 1.0)), ("warm_edge", 1.9, 1.1, -.9, 1.1, .8, (1.0, .72, .38))):
        l = bpy.data.lights.new(nm, "AREA")
        l.size, l.color, l.energy = size, tint, energy * k
        o = bpy.data.objects.new(nm, l)
        sc.collection.objects.link(o)
        o.visible_camera = False
        o.light_linking.receiver_collection = col
        import mathutils
        o.rotation_mode = "QUATERNION"
        for i in range(0, len(ch)):
            d = (cam[i] - ch[i]) * [1, 1, 0]
            d = d / np.linalg.norm(d)
            q = ch[i] + np.array([0, 0, .25])
            p = q + d * dist + np.array([-d[1], d[0], 0]) * side + np.array([0, 0, up])
            o.location = p.tolist()
            o.rotation_quaternion = mathutils.Vector((q - p).tolist()).to_track_quat("-Z", "Y")
            o.keyframe_insert("location", frame=f0 + i)
            o.keyframe_insert("rotation_quaternion", frame=f0 + i)


def add_fight(bpy, sc, f0, tmp, frames=None, tuck_plates=True):
    """Everything of the fight; returns the baked table. Film frame of row 0 = f0."""
    import tuck
    D = load()
    Path(tmp).mkdir(parents=True, exist_ok=True)
    add_fighters(bpy, D, f0, frames)
    add_cloth(bpy, f0, tmp)
    if tuck_plates:
        tuck.tuck_tassets(bpy, D, f0, tmp)
    add_effects(bpy, sc, D, f0, tmp)
    add_fill(bpy, sc, D, f0)
    return D
