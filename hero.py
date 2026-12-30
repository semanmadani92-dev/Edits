"""Our knight seen from outside: a full figure that rides the spirit horse or stands in the fight, with a long red cape."""
import math

import numpy as np

from fight_motion import frame, ik2, norm, perp, solve_arms
from fight_motion_const import ANK, FORE, HIP, KNEE, NECK, PELV, SHO, UP, WAIST

PELV, WAIST, NECK = (np.array(v, float) for v in (PELV, WAIST, NECK))
THIGH, SHIN = HIP[2] - KNEE[2], KNEE[2] - ANK[2]


def rx(a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rz(a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def make(bpy):
    import armor
    import fighter
    armor._init()
    return fighter.make_dark_knight(bpy, "H_", armor._materials(bpy), False)


def torso(pelvis, lean, twist=0.0, head=(0, 0)):
    """World frames of pelvis, chest and head for a pelvis position, a forward lean and a twist (degrees). Faces -Y."""
    Rp, Rc = rz(twist * .3) @ rx(lean * .45), rz(twist) @ rx(lean)
    c = pelvis + Rp @ (WAIST - PELV)
    h = c + Rc @ (NECK - WAIST)
    return {"pelvis": (pelvis, Rp), "chest": (c, Rc), "head": (h, rz(twist * .4 + head[0]) @ rx(lean * .25 + head[1]))}


def legs(P, knees_out, ankles, toes=(0, 0), toe_down=0.0):
    """Both legs from the hips to given ankle positions; knees_out = pole direction per side."""
    p, Rp = P["pelvis"]
    for s, n in ((-1, "R"), (1, "L")):
        hip = p + Rp @ (np.array([HIP[0] * s, HIP[1], HIP[2]]) - PELV)
        k, a = ik2(hip[None], np.asarray(ankles[s], float)[None], THIGH, SHIN, np.asarray(knees_out[s], float)[None])
        k, a = k[0], a[0]
        z1, z2 = norm(hip - k), norm(k - a)
        front = perp(np.asarray(knees_out[s], float), norm(a - hip))
        P["thigh" + n] = (hip, frame(z=z1, y=-front))
        P["shin" + n] = (k, frame(z=z2, y=-front))
        P["knee" + n] = (k, frame(z=norm(z1 + z2), y=-front))
        P["foot" + n] = (a, rz(toes[0 if s < 0 else 1]) @ rx(toe_down))
        t0 = p + Rp @ (np.array([.12 * s, -.08, .895]) - PELV)
        P["tasset" + n] = (t0, frame(z=norm(z1 * .75 + Rp[:, 2] * .45), y=norm(-front * .7 + Rp[:, 1] * .5)))
    return P


def arms(P, guard, blade, edge, grips=None):
    c, Rc = P["chest"]
    sho = {s: (c + Rc @ (np.array([SHO[0] * s, SHO[1], SHO[2]]) - WAIST))[None] for s in (-1, 1)}
    down = {s: np.array([[.55 * s, .55, -.75]]) for s in (-1, 1)}
    for s, n in ((-1, "R"), (1, "L")):
        o = solve_arms(sho, np.asarray(guard[s], float)[None], norm(np.asarray(blade[s], float))[None], norm(np.asarray(edge[s], float))[None], down, grips or {-1: 0., 1: 0.})[s]
        for part in ("upper", "elbow", "fore", "hand"):
            P[part + n] = (o[part][0][0], o[part][1][0])
    return P


def riding(horse, bounce=0.0, lean=20.0, look=(0, 0), hands=None, sword_up=0.0):
    """Seated pose in the horse's own frame. sword_up 0..1: the right arm raises the sword."""
    import horse as hs
    seat = np.array(hs.SEAT) + [0, 0, .115 + bounce]
    P = torso(seat, lean, 0, look)
    out = {s: np.array([.80 * s, -.75, .12]) for s in (-1, 1)}
    ank = {s: np.array([.40 * s, -.06, 1.12 + bounce * .3]) for s in (-1, 1)}
    P = legs(P, out, ank, (-14, 14), -12)
    g = {-1: np.array([-.11, -.34, 2.03 + bounce * .6]), 1: np.array([.12, -.33, 2.02 + bounce * .6])}
    if hands:
        g = hands
    bl, ed = {s: np.array([-.16 * s, -.42, .86]) for s in (-1, 1)}, {s: np.array([0, -.9, -.42]) for s in (-1, 1)}
    if sword_up:
        up = np.array([-.34, -.16, 2.92])
        g[-1] = g[-1] * (1 - sword_up) + up * sword_up
        bl[-1] = norm(bl[-1] * (1 - sword_up) + np.array([-.10, -.32, 1.0]) * sword_up)
        ed[-1] = np.array([0, -1, -.3])
    P = arms(P, g, bl, ed)
    if sword_up:
        P["sword"] = (np.array(g[-1]), frame(z=norm(bl[-1]), y=np.array([1., 0, 0])))
    else:                                                    # at the left hip, in its scabbard's place
        p, Rp = P["pelvis"]
        P["sword"] = (p + Rp @ np.array([.21, -.06, .10]), frame(z=norm(np.array([.18, .75, -.62])), y=np.array([1., 0, 0])))
    return P


def put(parts, P, key=None):
    """Set (and key) all parts; key = frame number."""
    from scipy.spatial.transform import Rotation as R
    for n, (p, M) in P.items():
        o = parts.get(n)
        if o is None:
            continue
        q = R.from_matrix(np.asarray(M)).as_quat()
        q = (q[3], q[0], q[1], q[2])
        if key is not None and sum(a * b for a, b in zip(q, o.rotation_quaternion)) < 0:
            q = tuple(-v for v in q)
        o.location, o.rotation_quaternion = np.asarray(p).tolist(), q
        if key is not None:
            o.keyframe_insert("location", frame=key)
            o.keyframe_insert("rotation_quaternion", frame=key)


class Cape:
    """A heavy red cloak: hangs from the shoulders, streams back with the wind. Points are set per frame, with their speed."""
    NU, NV = 44, 60

    def __init__(s, bpy, parent=None):
        import armor
        me = bpy.data.meshes.new("cape")
        idx = lambda i, j: j * (s.NU + 1) + i
        me.from_pydata([(0, 0, 0)] * ((s.NU + 1) * (s.NV + 1)), [], [(idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)) for j in range(s.NV) for i in range(s.NU)])
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        me.materials.append(armor._new_mat(bpy, "hero_cape", lambda g, m: armor._wool_fn(g, m, (.34, .018, .022), (.16, .008, .012))))
        s.o = bpy.data.objects.new("cape", me)
        bpy.context.scene.collection.objects.link(s.o)
        s.o.parent = parent
        d = s.o.modifiers.new("thick", "SOLIDIFY")
        d.thickness = .006

    def points(s, chest, t, wind=1.0, length=1.55, gust=1.0):
        c, Rc = chest
        u, v = np.meshgrid(np.linspace(-1, 1, s.NU + 1), np.linspace(0, 1, s.NV + 1))
        top = np.stack([.235 * np.sin(u * 1.45), .085 + .075 * np.cos(u * 1.45), .475 - .05 * np.abs(u) ** 2], -1)       # round the back of the gorget
        T = c + top @ Rc.T
        out = np.zeros(T.shape)
        # direction of each strip: down close to the shoulders, then carried back by the wind
        p, step = T[0].copy(), length / s.NV
        rows = [p.copy()]
        for j in range(1, s.NV + 1):
            k = j / s.NV
            w = wind * (1 - math.exp(-k * 5))
            phase = t * 9.0 - k * 6.5
            wave = np.sin(phase + u[0] * 1.3) * .42 + np.sin(phase * 1.73 + u[0] * 2.9 + 1) * .22
            fold = np.cos(u[0] * 9 + np.sin(t * 2.2) * .8 + k * 1.5) * .30
            d = np.stack([u[0] * (.20 + .25 * k) + .30 * w * np.sin(t * 5.1 - k * 4 + u[0]) * gust * .5,
                          .16 + 1.55 * w + fold * .25 * (1 - .5 * w),
                          -1.0 + .62 * w + wave * w * gust + .12 * fold], -1)
            p = p + norm(d) * step
            rows.append(p.copy())
        out[:] = np.array(rows)
        out[..., 1] += .035 * np.cos(u * 9 + v * 2) * v                                                            # pleats
        return out.reshape(-1, 3)

    def set(s, now, vel=None):
        me = s.o.data
        me.vertices.foreach_set("co", now.astype("f4").ravel())
        if vel is not None:
            a = me.attributes.get("velocity") or me.attributes.new("velocity", "FLOAT_VECTOR", "POINT")
            a.data.foreach_set("vector", vel.astype("f4").ravel())
        me.update()
