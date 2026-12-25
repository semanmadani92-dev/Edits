"""The ride (numpy only): from the last frame of the sword fight, the knight finds the spirit horse, mounts, gallops
through five more places (each appears as he turns his head) and stops on the cliff over the academy lake.

solve() returns one row per film frame: which place(s) to render, the camera, the horse and the two hands.
"""
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

import painting_land as pl
import places

HERE = Path(__file__).resolve().parent
FPS, F0 = 30, 2552                          # film frame of row 0: the fight's last frame is 2551
DUR = 40.0
MOUNTED, GO = 6.9, 7.3                      # sitting in the saddle; the horse moves off
# (place, time its head turn starts, side he turns to: +1 right, -1 left)
STOPS = [("swamp", 12.0, 1), ("red", 16.3, -1), ("gold", 20.6, 1), ("snow", 24.9, -1), ("vista", 29.2, 1)]
TURN, LOOK = .62, 1.55                      # seconds to swing the head out, seconds spent looking there
SEAT_EYE = np.array([0.0, .06, 2.50])       # eye above the horse's feet, horse frame (it faces -Y; +y is behind)
HORSE0 = np.array([2.75, 55.75])            # where the horse appears, right of the last camera position
STOP_Y = 46.5                               # last stand of the horse, just before the cliff breaks off


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * x * (x * (6 * x - 15) + 10)


def curve(keys, t):
    ts, v = np.array([k[0] for k in keys], float), np.array([k[1] for k in keys], float)
    return PchipInterpolator(ts, v, axis=0)(np.clip(t, ts[0], ts[-1]))


def look(yaw, pitch, roll=0.0):
    """Camera rotation: yaw clockwise from +Y, pitch up, roll (degrees). Blender camera: looks along -Z, Y up."""
    return R.from_euler("z", -yaw, degrees=True) * R.from_euler("x", 90 + pitch, degrees=True) * R.from_euler("z", roll, degrees=True)


def yaw_pitch(q):
    d = q.apply([0, 0, -1])
    return math.degrees(math.atan2(d[0], d[1])), math.degrees(math.asin(d[2]))


def solve():
    n = round(DUR * FPS)
    t = (np.arange(n) + 1) / FPS
    D = np.load(HERE / "fight_cache.npz", allow_pickle=True)
    c = [str(s) for s in D["names"]].index("cam")
    p0, q = D["pos"][-1, c].astype(float), D["quat"][-1, c]
    r0 = R.from_quat([q[1], q[2], q[3], q[0]])
    y0, pt0 = yaw_pitch(r0)
    up = r0.apply([0, 1, 0])
    flat = look(y0, pt0)
    roll0 = math.degrees(math.atan2(-up @ flat.apply([1, 0, 0]), up @ flat.apply([0, 1, 0])))
    fov0 = float(D["fov"][-1])

    # ---- speed of the horse (m/s) and the stride phase that belongs to it
    v = curve([(0, 0), (GO, 0), (GO + .9, 1.6), (GO + 2.0, 6.5), (GO + 3.4, 12.2), (12, 13), (29.2, 13), (31.0, 12.5), (33.6, 7.0), (35.4, 2.0), (36.5, 0), (DUR, 0)], t)
    run = np.interp(v, [0, 1.5, 4, 9, 13], [0, .33, .55, .92, 1.0])
    stride = np.interp(v, [0, 1.5, 4, 9, 13], [1.2, 1.6, 2.6, 4.6, 6.0])
    phase = np.cumsum(v / stride) / FPS
    s = np.cumsum(v) / FPS

    # ---- place of every frame; a turning head shows two of them for a few frames
    where = np.zeros(n, int)
    other = np.full(n, -1)
    seam = np.zeros(n)
    yaw, side = np.zeros(n), np.zeros(n)
    for k, (name, ts, sd) in enumerate(STOPS):
        out, back = ts + TURN, ts + TURN + LOOK
        ang = {"swamp": 74, "red": 70, "gold": 58, "snow": 72, "vista": 46}[name]
        w = ease((t - ts) / TURN) - ease((t - back) / (.95 if name != "vista" else 1.3))
        yaw += sd * ang * w * (1 + .07 * np.sin(np.clip((t - out) / LOOK, 0, 1) * math.pi))
        # a small look the other way first, like a head really turns
        yaw -= sd * 3.0 * np.exp(-((t - ts + .16) / .13) ** 2)
        a = ang * ease((t - ts) / TURN)
        m = t > ts + TURN * .5
        where[m] = k + 1
        # the new place begins at a bearing just outside the old view and stays there while the head sweeps past it
        b = 26.0
        both = (t > ts) & (a > b - 24) & (a < b + 26) & (t < out + .02)
        other[both & ~m], other[both & m] = k + 1, k
        seam[both] = sd * b
    starts = {0: 0.0}
    along = np.zeros(n)
    for k, (name, ts, sd) in enumerate(STOPS):
        starts[k + 1] = s[np.searchsorted(t, ts)] - 2.0
    # the last place: end exactly at the edge
    starts[5] = s[-1] - STOP_Y

    # ---- the horse's feet in each place
    def path(k, dist):
        """Plan position and heading (degrees clockwise from +Y) after `dist` metres of the ride, in place k."""
        if k:
            y = dist - starts[k]
            return np.array([0.0, y]), 0.0
        y = HORSE0[1] + dist
        f = lambda yy: pl.trail_x(yy) + (HORSE0[0] - pl.trail_x(HORSE0[1])) * float(1 - ease((yy - HORSE0[1]) / 22))
        dx = (f(y + .6) - f(y - .6)) / 1.2
        return np.array([f(y), y]), math.degrees(math.atan(dx))
    gz = lambda k, x, y: pl.ground_z(x, y) if k == 0 else float(places.height(STOPS[k - 1][0], x, y))

    def ground(k, p, h):
        """Height under the horse and its slope along the way, from fore and hind feet."""
        d = np.array([math.sin(math.radians(h)), math.cos(math.radians(h))])
        a, b = p + d * .75, p - d * .75
        za, zb = gz(k, *a), gz(k, *b)
        return (za + zb) / 2, math.degrees(math.atan2(za - zb, 1.5))

    rows = {k: [] for k in range(6)}
    for k in range(6):
        for i in range(n):
            if where[i] == k or other[i] == k:
                p, h = path(k, s[i])
                rows[k].append((i, *p, h, *ground(k, p, h)))
    pos, head, slope = np.full((6, n, 3), np.nan), np.full((6, n), np.nan), np.full((6, n), np.nan)
    for k, r in rows.items():
        r = np.array(r)
        i = r[:, 0].astype(int)
        z, sl = r[:, 4], r[:, 5]
        if len(i) > 20:                      # legs even out the small bumps
            z, sl = gaussian_filter1d(z, 4, mode="nearest"), gaussian_filter1d(sl, 6, mode="nearest")
        pos[k, i], head[k, i], slope[k, i] = np.stack([r[:, 1], r[:, 2], z], -1), r[:, 3], sl

    # ---- the rider's eyes in the horse's frame (x right, y forward, z up), with the gallop in them
    two = 2 * math.pi
    ride = ease((t - MOUNTED + .3) / .6)
    bob = np.stack([.018 * np.sin(two * phase / 2) * run, .045 * np.sin(two * (phase + .30)) * run ** 1.5, (.060 * np.sin(two * (phase + .10)) + .012 * np.sin(2 * two * phase)) * run ** 1.3], -1)
    lean = curve([(0, 0), (GO, 0), (GO + 3, 1), (31, 1), (35, .1), (DUR, 0)], t)
    seat = np.array([0, -SEAT_EYE[1], SEAT_EYE[2]]) + bob * ride[:, None] + np.stack([0 * t, .16 * lean, -.05 * lean], -1)
    pitch_r = (-11.0 + 1.9 * np.sin(two * (phase + .36)) * run + 1.5 * lean) + .5 * np.sin(t * 1.3)
    roll_r = 1.3 * np.sin(two * phase / 2 + .6) * run + yaw * -.035
    # looking around: chin follows the sights; the end: up along the gate, then to the academy above it
    pitch_r += np.interp(np.abs(yaw), [0, 20, 70], [0, 3, 8.5])
    pitch_r += curve([(0, 0), (30.8, 0), (32.6, 4), (34.6, 2), (35.8, 1.5), (DUR, 8.5)], t)

    cam, rot = np.full((2, n, 3), np.nan), [[None] * n, [None] * n]

    def rider(k, i):
        h = math.radians(head[k, i])
        f, rt = np.array([math.sin(h), math.cos(h), 0]), np.array([math.cos(h), -math.sin(h), 0])
        e = seat[i]
        return pos[k, i] + rt * e[0] + f * e[1] + np.array([0, 0, e[2]]), (head[k, i] + yaw[i], pitch_r[i] + .35 * slope[k, i], roll_r[i])

    # ---- on foot: hold the last view, hear him, turn, walk over, mount from his left side
    hp, hh = pos[0, 0], math.radians(head[0, 0])
    fwd, rgt = np.array([math.sin(hh), math.cos(hh), 0]), np.array([math.cos(hh), -math.sin(hh), 0])
    def at(r, f, z):
        return hp + rgt * r + fwd * f + np.array([0, 0, z])
    end, _ = rider(0, int(MOUNTED * FPS))
    g0 = p0[2]
    foot = curve([(0, p0), (1.55, p0), (2.6, p0 + [.10, .10, 0]), (3.5, p0 + [.35, .35, .02]), (4.35, at(-1.62, -.12, 1.66)), (4.95, at(-1.36, -.14, 1.66)), (5.35, at(-1.22, -.12, 1.58)),
                  (5.95, at(-.55, -.02, 2.32)), (6.35, at(-.16, -.04, 2.66)), (MOUNTED, end)], t)
    walk = np.clip(curve([(0, 0), (2.7, 0), (3.2, 1), (4.2, 1), (4.6, 0), (DUR, 0)], t), 0, 1)
    foot[:, 2] += .024 * np.sin(two * 1.9 * t) * walk
    bear = lambda q: math.degrees(math.atan2(q[0] - p0[0], q[1] - p0[1]))
    face = at(.0, .95, 1.55)                 # his neck and head from where we stand
    yk = [(0, y0), (.75, y0), (1.05, y0 - 1.5), (2.05, bear(face) - 6), (2.5, bear(face)), (3.3, bear(at(0, .7, 1.5))), (4.4, 70), (5.0, 68), (5.5, 66), (6.0, 34), (6.5, 6), (MOUNTED + .2, math.degrees(hh)), (DUR, math.degrees(hh))]
    pk = [(0, pt0), (.9, pt0), (2.1, -7), (3.3, -3), (4.4, -2), (5.0, 3), (5.5, 1), (6.0, -20), (6.5, -20), (MOUNTED + .3, pitch_r[int(MOUNTED * FPS)]), (DUR, 0)]
    yf, pf = gaussian_filter1d(curve(yk, t), 2.0, mode="nearest"), gaussian_filter1d(curve(pk, t), 2.0, mode="nearest")
    rf = curve([(0, roll0), (1, roll0), (2, 0), (5.4, 0), (5.95, 7), (6.4, -3), (MOUNTED, 0), (DUR, 0)], t)
    hold = ease((t - .55) / .6)
    yf, pf = y0 + (yf - y0) * hold, pt0 + (pf - pt0) * hold

    w = ease((t - MOUNTED + .30) / .55)
    for i in range(n):
        for j, k in enumerate((where[i], other[i])):
            if k < 0:
                continue
            cp, (a, b, c_) = rider(k, i)
            if k == 0 and w[i] < 1:
                cp = foot[i] * (1 - w[i]) + cp * w[i]
                a, b, c_ = (u * (1 - w[i]) + v_ * w[i] for u, v_ in zip((yf[i], pf[i], rf[i]), (a, b, c_)))
            cam[j, i], rot[j][i] = cp, look(a, b, c_)
    cam[0, 0], rot[0][0] = p0 + (cam[0, 0] - p0) * 0, r0
    fov = curve([(0, fov0), (1, fov0), (2.6, 58), (MOUNTED, 64), (GO + 1, 64), (GO + 4, 70), (30.5, 70), (36.5, 62), (DUR, 60)], t)

    # ---- fists on the reins, in the horse's frame: together over the withers; the left one takes the pommel to mount
    sway = np.stack([.010 * np.sin(two * phase / 2 + 1), .035 * np.sin(two * (phase + .22)) * run, .018 * np.sin(two * (phase + .4)) * run], -1)
    hand = {-1: np.array([.165, .66, 2.13]) + sway, 1: np.array([-.155, .68, 2.14]) + sway * [1, .9, .9]}
    pull = curve([(0, 0), (33.0, 0), (35.6, 1), (36.8, .4), (DUR, .2)], t)[:, None]
    for sd in hand:
        hand[sd] = hand[sd] + pull * [0, -.13, .07]
    qs = lambda j: np.array([(r.as_quat()[[3, 0, 1, 2]] if r is not None else [np.nan] * 4) for r in rot[j]])
    return dict(t=t, fov=fov, where=where, other=other, seam=seam, cam=cam, quat=np.stack([qs(0), qs(1)]), horse=pos, head=head, slope=slope, phase=phase, run=run, v=v,
                yaw=yaw, handR=hand[-1], handL=hand[1], names=np.array(["plain"] + [q[0] for q in STOPS]), lean=lean)


if __name__ == "__main__":
    D = solve()
    w = D["where"]
    print("frames", len(w), "film", F0, "-", F0 + len(w) - 1, "| double frames", int((D["other"] >= 0).sum()))
    for k, nme in enumerate(D["names"]):
        i = np.where((w == k) | (D["other"] == k))[0]
        print(f"{nme:6s} rows {i[0]}-{i[-1]}  y {D['horse'][k, i[0], 1]:.1f} -> {D['horse'][k, i[-1], 1]:.1f}")
    q = D["quat"][0]
    r = R.from_quat(q[:, [1, 2, 3, 0]])
    a = np.degrees((r[1:] * r[:-1].inv()).magnitude())
    print("fastest turn (deg/frame)", a.max().round(1), "at row", a.argmax(), "| first steps", a[:5].round(3))
    st = np.linalg.norm(np.diff(D["cam"][0], axis=0), axis=1)
    same = w[1:] == w[:-1]
    print("camera step max (m)", st[same].max().round(3), "first steps", st[:5].round(4))
