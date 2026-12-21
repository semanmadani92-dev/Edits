"""Choreography of the sword fight that continues the castle walk (numpy only, no Blender).

The dark knight moves with real motion capture (CMU Graphics Lab database, mocap.cs.cmu.edu: 02_07 swordplay and
104_28 stern walk) retargeted to the armour of armor.py; feet are planted on the real ground, elbows and knees are
solved, and every blade contact is solved so the two swords truly meet. The result is one table of world transforms
per frame (parts of both fighters, camera, swords, contacts) that fighter.py puts into the Blender scene.
"""
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

from fight_motion_const import ANK, FORE, GRIP, GSW, HIP, LSW, NECK, PELV, SHO, UP, WAIST
from mocap.bvh import BVH
from painting_land import ground_z

HERE = Path(__file__).resolve().parent
FPS = 30
SUB = 4                         # samples per frame while solving
T0 = 55.8                       # the walk ends here; tau = film time - T0
DUR = 29.2
CAM0 = np.array([0.2, 49.16])   # last camera position of the walk
EYE = 1.7
U = np.array([0.1351, 0.9908])  # plan direction from the camera to the Erdtree: the knight stands against it
K = 0.0564                      # metres per CMU unit for this knight's leg length
ARM = 1.22                      # his reach compared with the actor's
GRIP = np.array(GRIP)
Z = np.array([0.0, 0.0, 1.0])
A = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)      # CMU (Y up, facing +Z) -> armour (Z up, facing -Y)
MIR = np.diag([-1.0, 1, 1])


def norm(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def perp(v, n):
    return norm(v - n * np.sum(v * n, -1, keepdims=True))


def smooth01(x):
    x = np.clip(x, 0, 1)
    return x * x * x * (x * (6 * x - 15) + 10)


def track(keys, t):
    """Eased curve through (time, value) keys: no overshoot, soft at every turn."""
    ts = np.array([k[0] for k in keys], float)
    v = np.array([k[1] for k in keys], float)
    return PchipInterpolator(ts, v, axis=0, extrapolate=False)(np.clip(t, ts[0], ts[-1]))


def frame(x=None, y=None, z=None):
    """Rotation matrices from two axes; the first given in z, x order is kept exactly."""
    if z is not None and x is not None:
        x = perp(x, z)
        return np.stack([x, np.cross(z, x), z], -1)
    if z is not None:
        y = perp(y, z)
        return np.stack([np.cross(y, z), y, z], -1)
    raise ValueError


def slerp(Ra, Rb, w):
    d = R.from_matrix(np.swapaxes(Ra, -1, -2) @ Rb).as_rotvec()
    return Ra @ R.from_rotvec(d * np.asarray(w)[..., None]).as_matrix()


def smooth_rot(M, s):
    """Gaussian smoothing of a rotation track."""
    q = R.from_matrix(M).as_quat()
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    return R.from_quat(norm(gaussian_filter1d(q, s, axis=0))).as_matrix()


def follow(raw, axis, rate, dt):
    """A direction square to `axis` that chases `raw` without ever snapping: carried along as the axis turns, then
    rolled towards the target at most `rate` degrees per second. A short (ill-defined) raw vector pulls only weakly."""
    out = np.empty_like(raw)
    e = perp(raw[0], axis[0])
    top = math.radians(rate) * dt
    vel = 0.0
    for i in range(len(raw)):
        a = axis[i]
        e = e - a * (e @ a)
        e = e / (math.sqrt(e @ e) + 1e-12)
        v = raw[i] - a * (raw[i] @ a)
        m = math.sqrt(v @ v)
        want = 0.0
        if m > 1e-6:
            c = np.array([a[1] * e[2] - a[2] * e[1], a[2] * e[0] - a[0] * e[2], a[0] * e[1] - a[1] * e[0]])
            want = max(-top, min(top, math.atan2(v @ c, v @ e) * min(1.0, 14 * dt) * min(1.0, m / .45)))
        vel += (want - vel) * min(1.0, 30 * dt)          # eased, so the roll starts and stops softly
        if m > 1e-6:
            e = e * math.cos(vel) + c * math.sin(vel)
        out[i] = e
    return out


# ------------------------------------------------------------------ motion capture -> poses in the knight's own frame
class Clip:
    """Poses (origin on the ground between the feet, facing -Y) sampled at any clip time."""

    def __init__(self, name, mirror=False, sword=False, local=True):
        b = BVH(HERE / "mocap" / f"{name}.bvh")
        self.t = np.arange(b.n) * b.dt
        P, Q = b.pos @ A.T * K, A @ b.rot @ A.T
        if mirror:
            P, Q = P @ MIR, MIR @ Q @ MIR
        sw = {"Left": "Right", "Right": "Left"}

        def ix(n):
            if mirror:
                for a_, b_ in sw.items():
                    if n.startswith(a_):
                        return b.ix[b_ + n[len(a_):]]
            return b.ix[n]
        sm = lambda v, s=3.0: gaussian_filter1d(v, s, axis=0)
        ank = {s: sm(P[:, ix(n + "Foot")]) for s, n in ((1, "Left"), (-1, "Right"))}
        toe = {s: sm(P[:, ix(n + "ToeBase")]) for s, n in ((1, "Left"), (-1, "Right"))}
        self.org = org = np.zeros((b.n, 3))
        if local:
            org[:, :2] = 0.5 * (ank[1] + ank[-1])[:, :2]
        self.pelvis = sm(P[:, 0]) - org + [0, 0, 0.0]
        self.Rp, self.Rc, self.Rh = (smooth_rot(Q[:, ix(n)], 3.0) for n in ("Hips", "Spine1", "Head"))
        self.ank = {s: ank[s] - org for s in ank}
        self.foot_yaw = {s: np.unwrap(np.arctan2((toe[s] - ank[s])[:, 0], -(toe[s] - ank[s])[:, 1])) for s in ank}
        self.foot_pitch = {s: np.arctan2((ank[s] - toe[s])[:, 2], np.linalg.norm((toe[s] - ank[s])[:, :2], axis=1)) for s in ank}
        self.floor = {s: np.percentile(ank[s][:, 2], 5) for s in ank}
        ctr = 0.5 * (P[:, ix("LeftArm")] + P[:, ix("RightArm")])
        h = {s: sm(P[:, ix(n + "HandIndex1")]) for s, n in ((1, "Left"), (-1, "Right"))}
        elb = {s: sm(P[:, ix(n + "ForeArm")]) for s, n in ((1, "Left"), (-1, "Right"))}
        self.hand = {s: (h[s] - ctr) * ARM for s in h}            # relative to the middle of the shoulders
        self.elb = {s: (elb[s] - ctr) for s in h}
        if sword:
            v = h[-1] - h[1]                                       # pommel hand -> guard hand
            g = np.linalg.norm(v, axis=1, keepdims=True)
            w = np.clip(g / 0.2, 0, 1) ** 3 + 1e-3                  # trust the direction when the hands are apart
            self.blade = norm(gaussian_filter1d(v / g * w, 5, axis=0) / gaussian_filter1d(w, 5, axis=0))
            fore = 0.5 * (h[1] + h[-1]) - 0.5 * (elb[1] + elb[-1])
            f = gaussian_filter1d(norm(fore), 6, axis=0)
            self.edge = follow(f - self.blade * np.sum(f * self.blade, -1, keepdims=True), self.blade, 420, b.dt)
            self.guard = 0.5 * (self.hand[1] + self.hand[-1]) + self.blade * 0.14

    def at(self, arr, m):
        i = np.clip(np.asarray(m) / (self.t[1]), 0, len(self.t) - 1.001)
        k = i.astype(int)
        f = (i - k).reshape((-1,) + (1,) * (arr.ndim - 1))
        if arr.ndim == 3:
            return slerp(arr[k], arr[k + 1], (i - k))
        return arr[k] * (1 - f) + arr[k + 1] * f



# ------------------------------------------------------------------ small solvers
def ik2(a, c, l1, l2, pole):
    """Middle joint of a two-bone limb from a to c (arrays), bending towards `pole`; c is pulled in if out of reach."""
    d = c - a
    L = np.linalg.norm(d, axis=1, keepdims=True)
    Lc = np.clip(L, abs(l1 - l2) + 0.02, (l1 + l2) * 0.9985)
    n = d / np.maximum(L, 1e-9)
    c = a + n * Lc
    x = (l1 * l1 - l2 * l2 + Lc * Lc) / (2 * Lc)
    h = np.sqrt(np.maximum(l1 * l1 - x * x, 0))
    return a + n * x + perp(pole, n) * h, c


def hand_frames(side, blade, edge, fore):
    """Closed gauntlet on the hilt: rigid along the blade, free to roll a little towards the forearm (wrist -> elbow)."""
    f = norm(fore)
    zz = follow(1.1 * (f - blade * np.sum(f * blade, -1, keepdims=True)) - 0.9 * edge, blade, 420, 1 / (FPS * SUB))
    xx = blade * (1 if side > 0 else -1)            # side +1 = left hand
    H = np.stack([xx, np.cross(zz, xx), zz], -1)
    # a real grip lies diagonally in the palm: let the hand tip towards the forearm by up to 38 degrees
    f = norm(fore)
    ax = np.cross(zz, f)
    ax = ax + np.cross(blade, zz) * 1e-6
    ang = np.arccos(np.clip(np.sum(zz * f, -1), -1, 1))
    lim = math.radians(38)
    turn_ = lim * np.tanh(ang * .8 / lim)
    return R.from_rotvec(norm(ax) * turn_[:, None]).as_matrix() @ H


def solve_arms(sho, guard, blade, edge, poles, grips, free=None, gw=None, out_dir=None):
    """Wrists, elbows and frames of both arms holding a sword (free/gw: other wrist targets and the grip weight)."""
    out = {}
    for s in (-1, 1):
        g = guard - blade * grips[s]
        off = GRIP * [1 if s < 0 else -1, 1, 1]
        fore = norm(sho[s] - g)
        for _ in range(4):
            H = hand_frames(s, blade, edge, fore)
            w = g - H @ off
            if gw is not None:
                w = free[s] * (1 - gw[s][:, None]) + w * gw[s][:, None]
            e, w = ik2(sho[s], w, UP, FORE, poles[s])
            fore = norm(e - w)
        if gw is not None:                          # an open arm: the hand simply follows the forearm
            Hf = frame(z=norm(e - w), y=out_dir * s)     # knuckles outwards, thumb forward
            H = slerp(Hf, H, gw[s])
        zu, zf = norm(sho[s] - e), norm(e - w)
        pol = perp(e - 0.5 * (sho[s] + w), norm(w - sho[s]))
        out[s] = {"upper": (sho[s], frame(z=zu, y=pol)), "fore": (w, frame(z=zf, y=H[..., 1])), "hand": (w, H),
                  "elbow": (e, slerp(frame(z=zu, y=pol), frame(z=zf, y=pol), np.full(len(e), 0.5)))}
    return out


def spring(hits, t, freq=3.2, damp=5.5):
    """Sum of decaying kicks: hits = [(time, vector)]."""
    out = np.zeros((len(t), len(hits[0][1])))
    for h, v in hits:
        u = np.maximum(t - h, 0)
        out += (np.exp(-damp * u) * np.sin(2 * np.pi * freq * u) * (t > h))[:, None] * np.asarray(v, float)
    return out


# ------------------------------------------------------------------ the fight


def yawm(a):
    return R.from_rotvec(np.multiply.outer(np.asarray(a, float), [0, 0, 1.0])).as_matrix()


def rx(a, deg=False):
    return R.from_rotvec(np.multiply.outer(np.asarray(a, float), [1.0, 0, 0]), degrees=deg).as_matrix()


def gz(p):
    return np.array([ground_z(x, y) for x, y in p[:, :2]])


# The battle track ("Black Knight", 90 BPM) slams in on the first clash; every later blow is moved onto its beat grid:
# (time as choreographed, half beats after the first clash). The whole scene is retimed smoothly, never cut.
BEAT, CLASH1 = 0.666, 8.30
ON_BEAT = [(9.42, 4), (11.73, 10), (12.75, 13), (13.65, 16), (14.95, 20), (16.80, 26), (18.95, 32), (19.45, 34), (20.55, 38)]


def solve():
    return retime(choreograph())


def retime(D):
    old = np.array([0, 5.0, CLASH1] + [a for a, _ in ON_BEAT] + [23.5, DUR])
    new = np.array([0, 5.0, CLASH1] + [CLASH1 + k * BEAT / 2 for _, k in ON_BEAT] + [23.75, DUR])
    to_old, to_new = PchipInterpolator(new, old), PchipInterpolator(old, new)
    t = D["t"]
    x = np.clip(to_old(t), 0, t[-1]) / t[1]
    i = np.minimum(x.astype(int), len(t) - 2)
    f = x - i
    lerp = lambda a: a[i] * (1 - f).reshape((-1,) + (1,) * (a.ndim - 1)) + a[i + 1] * f.reshape((-1,) + (1,) * (a.ndim - 1))
    D["parts"] = {k: (lerp(p), slerp(M[i], M[i + 1], f)) for k, (p, M) in D["parts"].items()}
    for k in ("fov", "eyes", "root", "face"):
        D[k] = lerp(D[k])
    for c in D["contacts"]:
        c["t"] = float(to_new(c["t"]))
    D["steps"] = [(float(to_new(a)), b, p) for a, b, p in D["steps"]]
    D["to_new"] = to_new
    return D


def choreograph():
    n = int(round(DUR * FPS)) * SUB + 1
    t = np.arange(n) / (FPS * SUB)
    sg = FPS * SUB                                           # samples per second
    S = Clip("02_07", mirror=True, sword=True)
    W = Clip("104_28", local=False)

    # ---- where the two of them stand: distance along the line towards the Erdtree (U) and to its right (V)
    V = np.array([U[1], -U[0]])
    line = lambda k: CAM0 + track([(a, (d, s)) for a, d, s in k], t) @ np.stack([U, V])
    eye_xy = line([(0, 0, 0), (2.7, 0, 0), (3.6, .7, 0), (4.6, 1.9, 0), (5.6, 3.1, 0), (6.6, 4.15, 0), (7.4, 4.55, 0), (8.2, 4.62, 0), (8.55, 4.42, .02),
                   (9.3, 4.45, .05), (9.7, 4.28, .08), (10.4, 4.25, .06), (10.75, 4.10, .02), (11.6, 4.22, 0), (12.0, 4.12, 0), (12.7, 4.62, .02), (13.1, 4.62, .02),
                   (13.65, 4.88, 0), (14.4, 4.80, 0), (15.0, 4.72, 0), (15.35, 4.55, 0), (16.5, 4.78, 0), (17.0, 5.10, 0), (17.7, 5.12, 0),
                   (18.3, 5.10, -.02), (18.85, 5.22, -.52), (19.45, 5.68, -.46), (20.05, 5.72, -.40), (20.60, 6.18, -.32), (21.6, 5.86, -.30),
                   (23.5, 5.55, -.22), (26.5, 5.30, -.12), (29.2, 5.26, -.10)])
    eye_xy = gaussian_filter1d(eye_xy, 0.10 * sg, axis=0)
    kn = line([(0, 11.35, 0), (7.2, 7.18, 0), (7.7, 7.0, 0), (8.3, 6.52, 0), (8.9, 6.6, 0), (9.42, 6.40, 0), (10.0, 6.45, 0), (10.62, 6.15, 0), (11.73, 6.12, 0),
               (12.2, 6.35, 0), (12.75, 6.58, 0), (13.1, 6.70, 0), (13.65, 6.88, 0), (14.2, 6.92, 0), (14.95, 6.34, 0), (15.5, 6.26, 0), (16.75, 6.24, 0),
               (17.35, 7.25, 0), (17.8, 7.40, 0), (18.6, 7.10, 0), (18.95, 6.95, 0), (19.4, 6.98, 0), (20.0, 7.42, 0), (20.5, 7.42, 0), (21.2, 7.52, 0), (29.2, 7.52, 0)])
    kn = gaussian_filter1d(kn, 0.06 * sg, axis=0)
    yaw0 = math.atan2(U[0], -U[1]) + math.pi                 # facing down the line, towards us
    yaw0 = math.atan2(-(U[0]), U[1])
    face = np.arctan2((eye_xy - kn)[:, 0], -(eye_xy - kn)[:, 1])
    face = gaussian_filter1d(face, 0.12 * sg)

    # ---- his body: sword-play clip, retimed so that every blow lands on its beat
    seq = [  # (film from, crossfade, [(film time, clip time)...])
        (0.0, 0.0, [(0, 18.0), (7.6, 18.2)]),
        (7.35, 0.55, [(7.35, 0.30), (7.7, 0.62), (8.02, 0.95), (8.30, 1.25), (8.42, 1.14), (8.8, 1.10)]),
        (8.55, 0.40, [(8.55, 8.42), (8.85, 8.72), (9.15, 8.98), (9.42, 9.23), (9.54, 9.12), (9.9, 9.08)]),
        (9.62, 0.50, [(9.62, 10.2), (10.1, 10.45), (10.4, 10.68), (10.62, 10.90), (10.85, 11.13), (11.15, 11.45), (11.45, 11.80), (11.73, 12.09), (11.86, 11.97), (12.3, 11.95)]),
        (12.0, 0.45, [(12.0, 18.0), (14.2, 18.2)]),
        (13.85, 0.50, [(13.85, 2.30), (14.15, 2.50), (14.55, 2.92), (14.95, 3.25), (15.2, 3.22), (16.6, 3.27), (17.1, 2.95), (17.6, 2.9)]),
        (17.3, 0.60, [(17.3, 0.40), (17.8, 0.62), (18.3, 0.93), (18.62, 1.26), (18.95, 1.62), (19.3, 1.74), (19.45, 1.76), (20.0, 2.12), (20.6, 2.2), (29.2, 2.25)]),
    ]
    src = {"pel": S.pelvis, "Rp": S.Rp, "Rc": S.Rc, "Rh": S.Rh, "g": S.guard, "b": S.blade, "e": S.edge, "elR": S.elb[-1], "elL": S.elb[1]}
    P = None
    for t_in, xf, keys in seq:
        m = gaussian_filter1d(track(keys, t), 0.012 * sg)
        cur = {k: S.at(v, m) for k, v in src.items()}
        if P is None:
            P = cur
            continue
        w = smooth01((t - t_in) / xf)
        for k in P:
            P[k] = slerp(P[k], cur[k], w) if P[k].ndim == 3 else P[k] * (1 - w[:, None]) + cur[k] * w[:, None]
    Rsw = frame(z=norm(P["b"]), x=P["e"])

    # authored poses: sword planted in front of him (start), one knee down on his sword (end)
    def rot(x=0, y=0, z=0):
        return R.from_euler("xyz", [x, y, z], degrees=True).as_matrix()
    down = np.stack([[0, -1, 0], np.cross([0, 0, -1], [0, -1, 0]), [0, 0, -1]], -1).astype(float)
    plant = dict(pel=[0, 0.03, .955], Rp=rot(2, 0, 3), Rc=rot(5, 0, 1), g=[0, -.42, 1.13], sw=down)
    kneel = dict(pel=[0.02, .14, .53], Rp=rot(14, 0, 6), Rc=rot(33, 3, 2), g=[-.04, -.43, .93], sw=down)
    ctr = lambda Rp_, Rc_, pel: pel + np.einsum("nij,j->ni", Rp_, np.array(WAIST) - PELV) + np.einsum("nij,j->ni", Rc_, np.array([0, 0, SHO[2]]) - WAIST)
    pel, Rp, Rc = P["pel"] * [1, 1, 1] + [0, 0, -.055], P["Rp"], P["Rc"]
    # recoil of the body when he is hit or blocked (degrees about x = backwards, z = twist)
    rec = spring([(8.30, (5, 0, 5)), (9.42, (3, 0, -7)), (11.73, (4, 0, 6)), (12.75, (-9, 0, -9)), (13.65, (-9, 0, 11)), (14.95, (4, 0, 0)), (16.80, (-20, 0, 0)),
                  (19.45, (-26, 4, 16)), (20.55, (24, -10, -10))], t, 1.5, 4.2)
    Rk = R.from_euler("xyz", rec, degrees=True).as_matrix()
    Rc, Rp = Rk @ Rc, slerp(np.broadcast_to(np.eye(3), Rk.shape), Rk, np.full(n, .35)) @ Rp
    g = ctr(Rp, Rc, pel) + P["g"]

    def blend(pose, w):
        nonlocal pel, Rp, Rc, g, Rsw
        one = lambda M: np.broadcast_to(M, (n, 3, 3))
        W1 = w[:, None]
        pel = pel * (1 - W1) + np.array(pose["pel"]) * W1
        Rp, Rc, Rsw = slerp(Rp, one(pose["Rp"]), w), slerp(Rc, one(pose["Rc"]), w), slerp(Rsw, one(pose["sw"]), np.clip(w * 1.0, 0, 1))
        g = g * (1 - W1) + np.array(pose["g"]) * W1
    wk = smooth01((t - 20.62) / 1.35)
    blend(kneel, wk)
    breath = np.sin(2 * np.pi * t / 3.6)
    pel = pel + np.stack([0 * t, 0 * t, .004 * breath], 1)
    Rc = Rc @ rx(0.9 * breath, True)

    # to the world
    Y = yawm(face)
    root = np.c_[kn, gaussian_filter1d(gz(kn), .15 * sg)]
    to_w = lambda v: root + np.einsum("nij,nj->ni", Y, v)
    pelw, Rpw, Rcw, gw_, Rsww = to_w(pel), Y @ Rp, Y @ Rc, to_w(g), Y @ Rsw

    # the walk in: whole-body clip, straight down the line
    wt = track([(0, 0.45), (3.75, 0.55), (4.2, 0.85), (7.1, 3.62), (7.6, 3.9), (29.2, 4.0)], t)
    wo = 0.5 * (W.ank[1][60] + W.ank[-1][60]) * [1, 1, 0]
    turn = yawm(yaw0) @ yawm(-math.pi / 2)
    st = np.r_[CAM0 + U * 11.35, 0]
    ww = lambda v: st + (W.at(v, wt) - wo) @ turn.T
    wrot = lambda M: turn @ W.at(M, wt)
    walk = {"pel": ww(W.pelvis), "Rp": wrot(W.Rp), "Rc": wrot(W.Rc)}
    walk["pel"][:, 2] += gaussian_filter1d(gz(walk["pel"]), .12 * sg) - .045
    # planted first, then the sword is swung up and carried low at his right side
    wp = 1 - smooth01((t - 3.2) / 1.1)
    Yl = np.broadcast_to(yawm(yaw0), (n, 3, 3))
    base = np.c_[np.broadcast_to((CAM0 + U * 11.35), (n, 2)), np.full(n, ground_z(*(CAM0 + U * 11.35)))]
    walk["pel"] = walk["pel"] * (1 - wp[:, None]) + (base + np.array(plant["pel"]) @ yawm(yaw0).T) * wp[:, None]
    walk["Rp"], walk["Rc"] = slerp(walk["Rp"], Yl @ plant["Rp"], wp), slerp(walk["Rc"], Yl @ plant["Rc"], wp)
    wctr = ctr(walk["Rp"], walk["Rc"], walk["pel"])
    sway = 0.5 * np.sin(2 * np.pi * (wt - 1.0) / 1.12)
    carry_g = wctr + np.stack([np.full(n, -.36), -.16 + .05 * sway, np.full(n, -.60)], 1) @ yawm(yaw0).T
    cb = norm(np.stack([-.34 + .05 * sway, -.80 + 0 * t, -.42 + .05 * sway], 1)) @ yawm(yaw0).T
    carry = frame(z=cb, x=np.broadcast_to(np.array([0, -.4, -1.0]) @ yawm(yaw0).T, cb.shape))
    lift = [(3.0, 0), (3.35, .25), (3.75, .75), (4.3, 1), (29.2, 1)]
    wl = gaussian_filter1d(track(lift, t), .05 * sg)
    plant_g = base + np.array(plant["g"]) @ yawm(yaw0).T
    walk["g"] = plant_g * (1 - wl[:, None]) + carry_g * wl[:, None] + np.outer(np.sin(np.pi * wl) * .22, Z)
    walk["sw"] = slerp(Yl @ down, carry, wl)
    b_ = {}
    ww_ = smooth01((t - 6.75) / .85)                          # walk -> fighting guard
    W1 = ww_[:, None]
    pelw = walk["pel"] * (1 - W1) + pelw * W1
    Rpw, Rcw, Rsww = slerp(walk["Rp"], Rpw, ww_), slerp(walk["Rc"], Rcw, ww_), slerp(walk["sw"], Rsww, ww_)
    gw_ = walk["g"] * (1 - W1) + gw_ * W1

    # ---- his feet: clip feet while walking, then planted steps that follow the body
    stance = {-1: np.array([-.13, -.21, 0]), 1: np.array([.13, .20, 0])}
    fyaw = {-1: 0.12, 1: 0.62}
    ank, fR = {}, {}
    for s in (-1, 1):
        a = ww(W.ank[s])
        lift_z = np.maximum(W.at(W.ank[s], wt)[:, 2] - W.floor[s], 0)
        ank[s] = np.c_[a[:, :2], gz(a) + ANK[2] + lift_z]
        fy = W.at(W.foot_yaw[s][:, None], wt)[:, 0] + (yaw0 - math.pi / 2)
        fp = W.at(W.foot_pitch[s][:, None], wt)[:, 0] - math.radians(14)
        fR[s] = yawm(fy) @ rx(np.clip(fp, -.35, 1.2))
    i0 = int(7.2 * sg)
    pos = {s: ank[s][i0].copy() for s in ank}
    yw = {s: math.atan2(fR[s][i0][0, 1] * -1, fR[s][i0][1, 1]) for s in ank}
    des = {s: np.c_[kn, 0 * t] + np.einsum("nij,j->ni", Y, stance[s]) for s in ank}
    sw = {s: None for s in ank}
    steps = []
    for i in range(i0, n):
        for s in (-1, 1):
            if sw[s]:
                j0, dur, p0, p1, y0, y1 = sw[s]
                u = (i - j0) / dur
                if u >= 1:
                    pos[s], yw[s], sw[s] = p1, y1, None
                    steps.append((t[i], s, p1.copy()))
        if t[i] < 20.6:
            la, ld = int(.13 * sg), int(.30 * sg)
            err = {s: np.linalg.norm(des[s][min(i + la, n - 1)][:2] - pos[s][:2]) if not sw[s] else -1 for s in ank}
            s = max(err, key=err.get)
            o = sw[-s]
            if err[s] > .13 and (not o or i - o[0] > .17 * sg):
                j = min(i + ld, n - 1)
                p1 = des[s][j].copy()
                p1[2] = ground_z(p1[0], p1[1]) + ANK[2]
                sw[s] = (i, ld, pos[s].copy(), p1, yw[s], face[j] + fyaw[s])
        elif t[i] >= 20.75 and not sw[1] and not any(abs(x[0] - 21.35) < .3 and x[1] == 1 for x in steps):
            if t[i] < 21.2:                                   # the left foot slides back and he sinks onto that knee
                j = n - 1
                p1 = np.r_[kn[j], 0] + Y[j] @ np.array([.12, .52, 0])
                p1[2] = ground_z(p1[0], p1[1]) + .135
                sw[1] = (i, int(.62 * sg), pos[1].copy(), p1, yw[1], face[j] + .1)
        for s in (-1, 1):
            p, y, pit = pos[s], yw[s], 0.0
            if sw[s]:
                j0, dur, p0, p1, y0, y1 = sw[s]
                u = (i - j0) / dur
                e = smooth01(np.array(u))
                p = p0 * (1 - e) + p1 * e + Z * (.075 * math.sin(math.pi * u) ** 1.3)
                y = y0 + (y1 - y0) * e
                pit = .35 * math.sin(math.pi * min(1, u * 1.25)) * (1 - u)
            kw = float(smooth01(np.array((t[i] - 20.9) / .8))) if s > 0 else 0
            pit = pit * (1 - kw) + math.radians(62) * kw
            ank[s][i] = p
            fR[s][i] = yawm(y) @ R.from_euler("x", pit).as_matrix()
    for s in ank:
        ank[s][i0:] = gaussian_filter1d(ank[s], .015 * sg, axis=0)[i0:]

    # ---- camera: eyes, then the look
    ez = gaussian_filter1d(gz(eye_xy), .18 * sg) + EYE
    z0 = 1.3419672
    ez = ez + (z0 - ez[0]) * (1 - smooth01(t / 4.0))
    ez = ez + track([(0, 0), (9.95, 0), (10.42, -.42), (10.78, -.44), (11.25, -.04), (11.5, 0), (14.7, 0), (15.3, -.07), (16.6, -.03), (17, 0), (18.4, 0), (18.75, -.12), (19.2, -.04), (19.5, 0),
                     (20.2, 0.02), (20.6, -.08), (21.4, 0), (29.2, 0)], t)
    sp = np.linalg.norm(np.gradient(eye_xy, 1 / sg, axis=0), axis=1)
    ph = np.cumsum(np.clip(sp, 0, 1.3) / 1.3 * 1.85 + 0) / sg
    amp = gaussian_filter1d(np.clip(sp / 1.0, 0, 1), .2 * sg)
    eye = np.c_[eye_xy, ez + .020 * amp * np.cos(2 * np.pi * ph)]
    rt = lambda d: norm(np.cross(d, Z))
    eye += rt(np.broadcast_to(np.r_[U, 0], eye.shape)) * (.014 * amp * np.sin(np.pi * ph))[:, None]
    head = pelw + np.einsum("nij,j->ni", Rpw, np.array(WAIST) - PELV) + np.einsum("nij,j->ni", Rcw, np.array([0, 0, 1.52]) - WAIST)
    tgt = gaussian_filter1d(head, .14 * sg, axis=0) + track([(0, (0, 0, -.35)), (6, (0, 0, -.25)), (8, (0, 0, .02)), (14, (0, 0, .0)), (15.5, (0, 0, .08)), (18.4, (0, 0, .05)), (19.0, (0, 0, -.25)), (20, (0, 0, -.05)),
                                                           (21.6, (0, 0, -.05)), (24, (0, 0, .05)), (29.2, (0, 0, .3))], t)
    tree = np.array([16.0, 165.0, 60.7]) - np.array([0.2, 49.16, z0])
    dk = norm(tgt - eye)
    # polar blend between the tree and the knight
    az = lambda d: np.arctan2(d[..., 0], d[..., 1])
    el = lambda d: np.arcsin(np.clip(d[..., 2], -1, 1))
    td = norm(tree)
    tend = norm(np.array([16.0, 165.0, 52.0]) - np.r_[eye[-1][:2], eye[-1][2]])
    w1, w2 = smooth01((t - 1.0) / 2.1), smooth01((t - 24.0) / 3.4)
    a_ = az(td) * (1 - w1) + az(dk) * w1
    e_ = el(td) * (1 - w1) + el(dk) * w1
    a_, e_ = a_ * (1 - w2) + az(tend) * w2, e_ * (1 - w2) + el(tend) * w2
    # impacts shake the head a little: (right, up, forward) metres and roll
    kick = spring([(8.30, (.0, -.030, -.035)), (9.42, (.030, .0, -.030)), (11.73, (-.030, -.01, -.030)), (12.75, (-.010, .0, -.014)), (13.65, (.010, .0, -.014)), (14.95, (0, -.045, -.05)),
                   (16.80, (0, .01, .03)), (18.95, (0, .035, 0)), (19.45, (-.01, 0, -.012)), (20.55, (0, -.018, .01))], t, 4.2, 7.5)
    tremble = np.clip(track([(0, 0), (14.95, 0), (15.3, 1), (16.7, 1.2), (16.9, 0), (29.2, 0)], t), 0, None)
    rng = np.random.default_rng(5)
    noise = lambda s, k: (lambda z: z / z.std())(gaussian_filter1d(rng.standard_normal((n, k)), s * sg, axis=0))
    jit = noise(.028, 3) * tremble[:, None]
    drift = noise(.55, 3)
    a_ = a_ + math.radians(.22) * drift[:, 0] * smooth01(t / 1.5) * (1 - .6 * w2) + math.radians(.10) * jit[:, 0]
    e_ = e_ + math.radians(.18) * drift[:, 1] * smooth01(t / 1.5) * (1 - .6 * w2) + math.radians(.10) * jit[:, 1]
    fwd = np.stack([np.sin(a_) * np.cos(e_), np.cos(a_) * np.cos(e_), np.sin(e_)], 1)
    right = rt(fwd)
    up = np.cross(right, fwd)
    eye = eye + right * kick[:, :1] + up * kick[:, 1:2] + fwd * kick[:, 2:3]
    roll = np.radians(spring([(8.30, (1.6,)), (9.42, (-2.6,)), (11.73, (2.6,)), (12.75, (-1.0,)), (13.65, (1.0,)), (14.95, (1.4,)), (18.95, (1.2,)), (20.55, (-1.2,))], t, 2.6, 5.5)[:, 0]
                      + track([(0, 0), (10, 0), (10.6, -4.5), (11.3, 0), (18.4, 0), (18.75, 3.5), (19.4, 0), (29.2, 0)], t))
    cr, sr = np.cos(roll)[:, None], np.sin(roll)[:, None]
    camR = np.stack([right * cr + up * sr, up * cr - right * sr, -fwd], -1)
    fov = track([(0, 62), (3, 62), (6, 58), (8, 62), (14.5, 62), (16.4, 57), (17, 62), (20.5, 62), (23, 57), (25, 57), (29.2, 62)], t)

    # ---- his head keeps watching us
    lw = track([(0, 0), (2.5, 0), (3.1, .8), (20.5, .8), (21.4, 0), (29.2, 0)], t)
    nk = pelw + np.einsum("nij,j->ni", Rpw, np.array(WAIST) - PELV) + np.einsum("nij,j->ni", Rcw, np.array(NECK) - WAIST)
    back = norm(nk - eye)
    Rlook = frame(z=np.broadcast_to(Z, back.shape) + 0, y=back)
    pitch = np.arcsin(np.clip(back[:, 2], -.6, .6))
    Rlook = Rlook @ rx(pitch)
    bow = track([(0, 24), (2.6, 24), (3.2, 0), (20.5, 0), (20.8, -14), (21.7, 6), (23, 14), (29.2, 15)], t)
    Rhw = smooth_rot(slerp(Rcw @ rx(bow, True), Rlook, lw), .05 * sg)

    # ---- our body frame: under the eyes, turning with the look but not tilting with it
    by = gaussian_filter1d(a_, .10 * sg)
    bf = np.stack([np.sin(by), np.cos(by), 0 * by], 1)
    br = rt(bf)
    bp = np.radians(track([(0, 0), (24.0, 0), (27.5, 0), (29.2, 0)], t))
    B = np.stack([br, np.broadcast_to(Z, br.shape), bf], -1)          # columns: right, up, forward
    borg = gaussian_filter1d(eye, .02 * sg, axis=0)
    # follow part of the look's pitch, so the hands stay in the picture
    ep = gaussian_filter1d(np.clip(e_, -.6, .25), .10 * sg) * .6
    ce, se = np.cos(ep)[:, None], np.sin(ep)[:, None]
    B = np.stack([br, Z * ce - bf * se, bf * ce + Z * se], -1)
    toB = lambda i, p: B[i].T @ (p - borg[i])
    fromB = lambda i, p: borg[i] + B[i] @ np.asarray(p, float)

    # ---- blade contacts
    def eb(i, u):
        return gw_[i] + Rsww[i][:, 2] * u
    contacts = []
    keys = []                                                   # our sword: (time, guard, blade, edge) in the body frame

    def key(tt, h, b, e):
        keys.append((tt, np.array(h, float), norm(np.array(b, float)), np.array(e, float)))
    key(0.0, (-.30, -.95, .05), (-.1, -.9, -.4), (0, -.4, 1))
    key(3.5, (-.28, -.90, .08), (-.15, -.9, -.4), (0, -.4, 1))
    key(4.15, (-.10, -.46, .34), (-.75, -.55, .15), (.1, -.7, .6))
    key(4.65, (.10, -.24, .50), (-.80, .35, .50), (.3, .6, .6))
    key(5.15, (.17, -.22, .48), (-.30, .93, .15), (.2, .1, 1))
    key(5.7, (.15, -.27, .46), (-.26, .92, .22), (.1, 0, 1))
    key(6.6, (.13, -.31, .44), (-.30, .50, .81), (.2, -.8, .6))
    key(7.7, (.13, -.31, .43), (-.32, .52, .79), (.2, -.8, .6))

    def parry(tc, h, u=.68, pre=None, out=None, hold=0.0):
        """Our blade meets his at u metres from his guard; h = our guard then."""
        i = int(round(tc * sg))
        C = eb(i, u)
        v = eb(i, u) - eb(i - 3, u)
        c = toB(i, C)
        h = np.array(h, float)
        d = norm(c - h)
        ed = B[i].T @ (-norm(v))
        for a, w in ((-.045, .10), (0, 0)):
            key(tc + a, h + np.array([0, -.02, -.02]) * (w * 10) * .6, norm(d + np.array([0, -1, 0]) * w * .8), ed)
        contacts.append(dict(t=tc, p=C, n=norm(np.cross(Rsww[i][:, 2], B[i] @ d)), power=1.0, kind="blade", ours=float(np.linalg.norm(c - h))))
        key(tc + .09, h + np.array([0, -.03, -.05]), norm(d + B[i].T @ norm(v) * .22), ed)
        return h, d
    parry(8.30, (-.17, -.12, .50), u=.60)
    key(8.85, (.14, -.30, .43), (-.26, .60, .75), (.2, -.7, .7))
    parry(9.42, (-.05, -.27, .47), u=.72)
    key(9.95, (.02, -.36, .42), (-.18, .60, .78), (.1, -.7, .7))
    key(10.6, (.10, -.42, .36), (-.75, .35, .55), (.1, .6, .6))
    key(11.25, (.12, -.33, .42), (-.28, .60, .75), (.2, -.7, .7))
    parry(11.73, (.10, -.24, .48), u=.70)
    # our two cuts, caught on his blade
    his = []

    def cut(tc, c, wind, h, hisg, power=1.0):
        i = int(round(tc * sg))
        C = fromB(i, c)
        key(tc - .42, *wind)
        d = norm(np.array(c) - h)
        sweep = norm(np.array(c) - (np.array(wind[0]) + norm(np.array(wind[1], float)) * .75))
        key(tc - .06, np.array(h) - sweep * .09, norm(d - sweep * .42), sweep)
        key(tc, h, d, sweep)
        key(tc + .10, np.array(h) - sweep * .04, norm(d - sweep * .20), sweep)
        G = root[i] + Y[i] @ np.array(hisg, float)
        his.append((tc, G, norm(C - G), B[i] @ -sweep))
        contacts.append(dict(t=tc, p=C, n=norm(np.cross(B[i] @ d, C - G)), power=power, kind="blade", ours=float(np.linalg.norm(np.array(c) - h))))
    cut(12.75, (.02, .02, 1.06), ((.30, -.02, .30), (.55, .80, -.15), (-.4, .3, 1)), (.10, -.17, .50), (.10, -.52, 1.18))
    cut(13.65, (.00, -.02, 1.08), ((-.18, -.04, .32), (-.62, .75, -.10), (.4, .3, 1)), (.00, -.17, .52), (-.34, -.50, 1.20))
    key(14.35, (.12, -.30, .43), (-.26, .58, .77), (.2, -.7, .7))
    # the bind: blades locked, sliding slowly towards the guards while both push
    bind = np.arange(14.95, 16.76, .05)
    for q, tc in enumerate(bind):
        i = int(round(tc * sg))
        f = (tc - bind[0]) / (bind[-1] - bind[0])
        u = .21 - .08 * smooth01(np.array(f)) + .02 * math.sin(f * 14)
        h = np.array([-.12, -.25, .45]) * (1 - f) + np.array([-.08, -.25, .42]) * f + B[i].T @ (jit[i] * .0025)
        c = toB(i, eb(i, u))
        v = eb(int(14.95 * sg), .7) - eb(int(14.95 * sg) - 3, .7)
        key(tc, h, c - h, B[i].T @ -norm(v))
        contacts.append(dict(t=tc, p=eb(i, u), n=norm(np.cross(Rsww[i][:, 2], B[i] @ norm(c - h))), power=1.4 if q == 0 else .16 + .2 * (q % 5 == 0), kind="blade" if q == 0 else "slide",
                             ours=float(np.linalg.norm(c - h))))
    key(16.95, (-.02, -.08, .56), (.05, .85, .50), (0, .1, 1))
    key(17.5, (.13, -.30, .43), (-.30, .52, .80), (.2, -.8, .6))
    key(18.4, (.14, -.28, .42), (-.20, .70, .68), (.2, -.7, .7))
    key(18.98, (.27, -.10, .32), (.65, .72, -.25), (-.5, .2, 1))
    contacts.append(dict(t=18.95, p=np.zeros(3), n=Z, power=1.6, kind="ground", ours=0))

    def chest(i, p):
        w0 = pelw[i] + Rpw[i] @ (np.array(WAIST) - PELV)
        return w0 + Rcw[i] @ (np.array(p) - WAIST)

    def hit(tc, spot, h, wind, thru, power=1.3, back=.10):
        """A blow that lands on his armour: the outer blade skims the plate, then swings through."""
        i = int(round(tc * sg))
        C = chest(i, spot)
        c = toB(i, C)
        d = norm(c - h)
        sweep = norm(np.array(thru[0]) + norm(np.array(thru[1], float)) * .7 - np.array(wind[0]) - norm(np.array(wind[1], float)) * .7)
        key(tc - .36, *wind)
        key(tc - .07, np.array(h) - sweep * .10, norm(d - sweep * .45), sweep)
        key(tc, h, d, sweep)
        key(tc + .10, np.array(h) + sweep * .09 - np.array([0, 0, back]) * .5, norm(d + sweep * .45 - np.array([0, 0, back])), sweep)
        key(tc + .30, *thru)
        contacts.append(dict(t=tc, p=C, n=norm(eye[i] - C), power=power, kind="armour", ours=float(np.linalg.norm(c - h)), along=B[i] @ sweep))
    hit(19.45, (.03, -.155, 1.30), np.array([.08, -.20, .52]), ((.28, -.05, .32), (.70, .62, -.20), (-.6, .1, 1)), ((-.20, -.30, .38), (-.88, .05, .35), (-.8, -.2, .4)))
    hit(20.55, (.17, -.05, 1.555), np.array([.06, -.12, .55]), ((.06, .16, .30), (.10, .62, -.70), (0, .4, 1)), ((-.02, -.42, .44), (-.25, -.15, .95), (0, -1, .1)), 1.6)
    key(21.6, (.02, -.44, .42), (-.30, -.10, .95), (0, -1, .1))
    key(22.8, (.14, -.52, .36), (-.42, -.35, .82), (0, -1, -.2))
    key(24.4, (.20, -.72, .28), (-.30, -.62, .70), (0, -1, -.5))
    key(26.0, (.24, -.95, .20), (-.2, -.8, .5), (0, -.5, -.8))
    key(29.2, (.24, -.98, .20), (-.2, -.8, .5), (0, -.5, -.8))
    keys.sort(key=lambda k: k[0])
    kt = np.array([k[0] for k in keys])
    hB = PchipInterpolator(kt, np.array([k[1] for k in keys]), axis=0)(np.clip(t, 0, kt[-1]))
    q = R.from_matrix(frame(z=np.array([k[2] for k in keys]), x=np.array([k[3] for k in keys]))).as_quat()
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    RB = R.from_quat(norm(PchipInterpolator(kt, q, axis=0)(np.clip(t, 0, kt[-1])))).as_matrix()
    # soften everything except the instant of the blow
    soft = np.ones(n)
    for c in contacts:
        soft = np.minimum(soft, smooth01(np.abs(t - c["t"]) / .10))
    soft[(t > 14.9) & (t < 16.8)] = 0
    hs, Rs = gaussian_filter1d(hB, .030 * sg, axis=0), smooth_rot(RB, .030 * sg)
    hB = hB * (1 - soft[:, None]) + hs * soft[:, None]
    RB = slerp(RB, Rs, soft)
    sway_ = drift * .004
    our_g = borg + np.einsum("nij,nj->ni", B, hB + sway_ * soft[:, None])
    ourR = B @ RB
    # B is (right, up, forward), left-handed: use proper rotations for the sword
    ourR = frame(z=norm(np.einsum("nij,nj->ni", B, RB[..., 2])), x=np.einsum("nij,nj->ni", B, RB[..., 0]))

    # his parries: bend his sword towards the solved contact pose around the beat
    for tc, G, b, e in his:
        w = smooth01((t - (tc - .34)) / .30) * (1 - smooth01((t - (tc + .10)) / .34))
        M = np.broadcast_to(frame(z=b[None], x=e[None])[0], (n, 3, 3))
        push = np.outer(np.clip(np.exp(-9 * np.maximum(t - tc, 0)) * np.sin(16 * np.maximum(t - tc, 0)), 0, 1) * .10, -norm(e))
        gw_ = gw_ * (1 - w[:, None]) + (G + push) * w[:, None]
        Rsww = slerp(Rsww, M, w)
    # his arm shudders in the bind
    gw_ = gw_ + jit * .0022
    i = int(18.95 * sg)
    tip = eb(i, GSW["blade"])
    contacts[[c["kind"] for c in contacts].index("ground")]["p"] = np.r_[tip[:2], ground_z(*tip[:2])]
    # the point must not dig deep into the soil while swinging, but may stand in it when planted
    lim = np.where((t < 3.2) | (t > 18.9), .30, .03)
    tipz = gw_[:, 2] + Rsww[:, 2, 2] * GSW["blade"] - gz(gw_ + Rsww[:, :, 2] * GSW["blade"])
    lift_ = gaussian_filter1d(np.maximum(-lim - tipz, 0), .03 * sg)
    gw_[:, 2] += lift_

    # ---- limbs
    parts = {}
    parts["E_pelvis"] = (pelw, Rpw)
    waist = pelw + np.einsum("nij,j->ni", Rpw, np.array(WAIST) - PELV)
    parts["E_chest"] = (waist, Rcw)
    parts["E_head"] = (nk, Rhw)
    for s in (-1, 1):
        n_ = "L" if s > 0 else "R"
        hip = pelw + np.einsum("nij,j->ni", Rpw, np.array(HIP) * [s, 1, 1] - PELV)
        toe = -fR[s][..., 1] * .7 - Rpw[..., 1] * .5 + Rpw[..., 0] * (.12 * s)
        knee, an = ik2(hip, ank[s], .400, .440, toe)
        x = Rpw[..., 0] * .6 + fR[s][..., 0] * .4            # the knee is a hinge: its axis points sideways, whatever the leg does
        th, sh = frame(z=norm(hip - knee), x=x), frame(z=norm(knee - an), x=x)
        parts[f"E_thigh{n_}"], parts[f"E_shin{n_}"] = (hip, th), (knee, sh)
        parts[f"E_knee{n_}"] = (knee, slerp(th, sh, np.full(n, .5)))
        parts[f"E_tasset{n_}"] = (pelw + np.einsum("nij,j->ni", Rpw, np.array([.12 * s, -.08, .895]) - PELV), slerp(Rpw, th, np.full(n, .62)))
        parts[f"E_foot{n_}"] = (an, fR[s])
    sho = {s: waist + np.einsum("nij,j->ni", Rcw, np.array(SHO) * [s, 1, 1] - WAIST) for s in (-1, 1)}
    polE = {s: norm(np.einsum("nij,j->ni", Rcw, np.array([.62 * s, .35, -.70]))) for s in (-1, 1)}
    # left hand off the hilt while he walks
    free = {s: sho[s] + np.einsum("nij,j->ni", Rcw, np.array([.07 * s, -.10, -.50])) - np.outer(sway * (-.13), np.r_[U, 0]) for s in (-1, 1)}
    gwL = 1 - smooth01((t - 3.15) / .55) * (1 - smooth01((t - 6.55) / .75))
    arms = solve_arms(sho, gw_, Rsww[..., 2], Rsww[..., 0], polE, GSW["grips"], free, {-1: np.ones(n), 1: gwL}, Rcw[..., 0])
    for s in (-1, 1):
        for k, v in arms[s].items():
            parts[f"E_{k}{'L' if s > 0 else 'R'}"] = v
    parts["E_sword"] = (gw_, Rsww)

    shoP = {s: borg + np.einsum("nij,j->ni", B, np.array([-.19 * s, -.25, -.06])) for s in (-1, 1)}
    polP = {s: np.einsum("nij,j->ni", B, norm(np.array([-.75 * s, -.65, -.10]))) for s in (-1, 1)}
    freeP = {s: borg + np.einsum("nij,j->ni", B, np.array([-.22 * s, -.80, .12])) for s in (-1, 1)}
    gwP = smooth01((t - 4.75) / .7) * (1 - smooth01((t - 22.0) / .9))
    armsP = solve_arms(shoP, our_g, ourR[..., 2], ourR[..., 0], polP, LSW["grips"], freeP, {-1: np.ones(n), 1: gwP}, -br)
    for s in (-1, 1):
        for k, v in armsP[s].items():
            parts[f"P_{k}{'L' if s > 0 else 'R'}"] = v
    parts["P_sword"] = (our_g, ourR)
    parts["cam"] = (eye, camR)
    eyes = track([(0, 0), (2.45, 0), (2.9, 1), (20.5, 1), (21.2, .8), (22.2, .5), (23.4, 0), (29.2, 0)], t)
    return {"t": t, "parts": parts, "fov": fov, "contacts": contacts, "steps": steps, "eyes": eyes, "root": root, "face": face, "SUB": SUB}


def check_smooth(D, limit=62):
    """No part may change its turning speed by more than `limit` degrees per frame between two film frames."""
    ok = True
    for k, (p, M) in D["parts"].items():
        M = M[::SUB]
        w = np.degrees(R.from_matrix(np.swapaxes(M[:-1], -1, -2) @ M[1:]).magnitude())
        d = np.abs(np.diff(w))
        if d.max() > limit * .5:
            i = int(d.argmax())
            print(f"  fastest change {k:10s} {d[i]:.0f} deg at {(i + 1) / FPS:.2f}s (turning {w.max():.0f} deg/frame)")
        ok &= d.max() < limit
    return ok


def bake(D, path):
    """One row per film frame: positions and quaternions of every part, camera, contacts."""
    sel = slice(0, None, SUB)
    names = list(D["parts"])
    pos = np.stack([D["parts"][k][0][sel] for k in names], 1).astype(np.float32)
    q = np.stack([R.from_matrix(D["parts"][k][1][sel]).as_quat(scalar_first=True) for k in names], 1)
    for i in range(1, len(q)):
        q[i] = np.where(np.sum(q[i] * q[i - 1], -1, keepdims=True) < 0, -q[i], q[i])
    C = D["contacts"]
    along = [c.get("along", c["n"]) for c in C]
    np.savez_compressed(path, names=names, pos=pos, quat=q.astype(np.float32), fov=D["fov"][sel].astype(np.float32), eyes=D["eyes"][sel].astype(np.float32),
                        ct=[c["t"] for c in C], cp=[c["p"] for c in C], cn=[c["n"] for c in C], ca=along, cw=[c["power"] for c in C], ck=[c["kind"] for c in C],
                        steps=np.array([[a, b, *p] for a, b, p in D["steps"]]), fps=FPS, t0=T0)


# ------------------------------------------------------------------ quick line preview through the real camera
def preview(D, out, every=2, size=(360, 640), t0=0, t1=DUR):
    from PIL import Image, ImageDraw
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    P = D["parts"]
    W_, H_ = size
    k = 0
    for f in range(int(t0 * FPS), int(t1 * FPS), every):
        i = f * SUB
        eye, M = P["cam"][0][i], P["cam"][1][i]
        foc = H_ / 2 / math.tan(math.radians(D["fov"][i]) / 2)
        im = Image.new("RGB", size, (190, 200, 205))
        d = ImageDraw.Draw(im)

        def ln(a, b, r, col):
            a, b = M.T @ (a - eye), M.T @ (b - eye)
            if a[2] > -.06 and b[2] > -.06:
                return
            for p, q in ((a, b), (b, a)):
                if p[2] > -.06:
                    u = (-.06 - q[2]) / (p[2] - q[2])
                    p[:] = q + (p - q) * u
            pa, pb = [(W_ / 2 - foc * v[0] / v[2], H_ / 2 + foc * v[1] / v[2]) for v in (a, b)]
            w = max(1, int(2 * r * foc / max(.06, -(a[2] + b[2]) / 2)))
            d.line([pa, pb], fill=col, width=min(w, 120))
        # ground grid
        c = eye[:2]
        for gx in np.arange(-3, 4, 1.0):
            for gy in range(0, 14):
                a, b = np.array([.8 + gx, 48. + gy]), np.array([.8 + gx, 49. + gy])
                ln(np.r_[a, ground_z(*a)], np.r_[b, ground_z(*b)], .008, (120, 140, 100))
                b = np.array([1.8 + gx, 48. + gy])
                ln(np.r_[a, ground_z(*a)], np.r_[b, ground_z(*b)], .008, (120, 140, 100))
        J = lambda n_, v=(0, 0, 0): P[n_][0][i] + P[n_][1][i] @ np.array(v, float)
        dark, red, blue = (45, 45, 55), (120, 40, 40), (40, 50, 120)
        for s, col in (("R", red), ("L", blue)):
            ln(J("E_thigh" + s), J("E_shin" + s), .07, col)
            ln(J("E_shin" + s), J("E_foot" + s), .05, col)
            ln(J("E_foot" + s), J("E_foot" + s, (0, -.2, -.06)), .04, col)
        ln(J("E_pelvis"), J("E_chest"), .13, dark)
        ln(J("E_chest"), J("E_chest", (0, 0, .45)), .15, dark)
        ln(J("E_head", (0, 0, .02)), J("E_head", (0, 0, .2)), .10, (80, 80, 90))
        ln(J("E_head", (-.05, -.13, .11)), J("E_head", (.05, -.13, .11)), .012, (255, 150, 40))
        for who, L in (("E_", GSW), ("P_", LSW)):
            ln(J(who + "sword"), J(who + "sword", (0, 0, L["blade"])), .022, (225, 225, 235) if who == "E_" else (255, 235, 170))
            ln(J(who + "sword", (.11, 0, 0)), J(who + "sword", (-.11, 0, 0)), .012, (150, 120, 60))
            ln(J(who + "sword"), J(who + "sword", (0, 0, -L["grips"][1] - .07)), .014, (90, 60, 40))
            for s, col in (("R", red), ("L", blue)):
                ln(J(who + "upper" + s), J(who + "elbow" + s), .05, col)
                ln(J(who + "elbow" + s), J(who + "fore" + s), .04, tuple(min(255, v + 40) for v in col))
                ln(J(who + "hand" + s), J(who + "hand" + s, (0, 0, -.09)), .035, tuple(min(255, v + 80) for v in col))
        for c_ in D["contacts"]:
            if 0 <= f / FPS - c_["t"] < .1:
                p = M.T @ (c_["p"] - eye)
                x, y = W_ / 2 - foc * p[0] / p[2], H_ / 2 + foc * p[1] / p[2]
                r = 18 * c_["power"]
                d.ellipse([x - r, y - r, x + r, y + r], outline=(255, 120, 0), width=4)
        d.text((6, 6), f"{f / FPS:.2f}", fill=(0, 0, 0))
        im.save(out / f"p_{k:04d}.png")
        k += 1


if __name__ == "__main__":
    import sys
    D = solve()
    for c in D["contacts"]:
        if c["kind"] != "slide":
            print(f"{c['t']:.2f} {c['kind']:7s} at {c['p'].round(2)} {c['ours']:.2f} m along our blade")
    print(len(D["steps"]), "steps")
    print("smooth:", check_smooth(D))
    bake(D, HERE / "fight_cache.npz")
    if len(sys.argv) > 1:
        a, b = (float(v) for v in sys.argv[2].split("-")) if len(sys.argv) > 2 else (0, DUR)
        preview(D, sys.argv[1], t0=a, t1=b)
