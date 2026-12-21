"""Cape and tabard of the dark knight: a small cloth simulation (extended position based dynamics, numpy only) driven by
the solved body motion, with gusting wind, body collisions and the real ground. Writes fight_cloth.npz, which every
machine replays exactly, so clips rendered in different places always join."""
import math
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d

import fight_motion as fm
from fight_motion_const import NECK, PELV, SHO, WAIST
from painting_land import ground_z

SUBSTEPS = 3                                  # per motion sample (120 per second)
SCALE = 8000.0                                # stored as 1/8 mm steps


def cape_rest():
    """Pins on the chest (torso frame) and the flat cloth: wide at the hem, gathered at the shoulders."""
    R_, C = 40, 31
    s = np.linspace(-1, 1, C)
    pins = np.stack([.262 * s, .040 + .098 * (1 - np.abs(s) ** 2.4), 1.572 - .020 * (1 - s * s) + .006 * np.cos(s * 15)], 1) - WAIST
    v = np.linspace(0, 1, R_)[:, None]
    width = .66 + .58 * v ** .8
    x, y = s[None] * width / 2, np.broadcast_to(1.27 * v, (R_, C))
    return pins, np.stack([np.broadcast_to(x, (R_, C)), y], -1)


def tabard_rest(sign):
    R_, C = 19, 13
    s = np.linspace(-1, 1, C)
    pins = np.stack([.120 * s, sign * (.158 - .035 * s * s), np.full(C, .968)], 1) - PELV
    v = np.linspace(0, 1, R_)[:, None]
    x = s[None] * (.13 + .05 * v)
    return pins, np.stack([np.broadcast_to(x, (R_, C)), np.broadcast_to(.56 * v, (R_, C))], -1)


def simulate(D, which, sel=None):
    P = D["parts"]
    dt = 1.0 / (fm.FPS * fm.SUB * SUBSTEPS)
    if which == "cape":
        pins, rest = cape_rest()
        anchor = P["E_chest"]
    else:
        pins, rest = tabard_rest(-1 if which == "front" else 1)
        anchor = P["E_pelvis"]
    R_, C = rest.shape[:2]
    X = np.zeros((R_, C, 3))
    pinw = lambda i, f=0.0: ((anchor[0][i] + pins @ anchor[1][i].T) * (1 - f) + (anchor[0][min(i + 1, n - 1)] + pins @ anchor[1][min(i + 1, n - 1)].T) * f)
    n = len(D["t"])
    p0 = pinw(0)
    back = anchor[1][0][:, 1] * (.10 if which != "front" else -.10)
    for r in range(R_):
        fan = (rest[r, :, :1] - rest[0, :, :1]) * anchor[1][0][:, 0]
        X[r] = p0 + fan * .7 + np.array([0, 0, -1.0]) * rest[r, 0, 1] * .985 + back * min(1, r / 6)
    V = np.zeros_like(X)

    # distance constraints as vectorised, independent batches: threads, shear, then the softer bending links
    def batch(dr, dc, k, comp):
        out = []
        for a in range(2 if dr else 1):
            for b in range(2 if (dc or not dr) else 1):
                r0 = np.arange(R_ - dr) if not dr else np.array([r for r in range(R_ - dr) if (r // dr) % 2 == a])
                cc = np.arange(max(0, -dc), C - max(0, dc))
                if dc and not dr:
                    cc = np.array([c for c in cc if (c // abs(dc)) % 2 == b])
                elif dc:
                    if b:
                        continue
                elif b:
                    continue
                if len(r0) == 0 or len(cc) == 0:
                    continue
                i, j = np.ix_(r0, cc)
                i2, j2 = np.ix_(r0 + dr, cc + dc)
                L = np.linalg.norm(rest[i, j] - rest[i2, j2], axis=-1)[..., None]
                w1, w2 = (i > 0) * 1.0, (i2 > 0) * 1.0
                out.append((i, j, i2, j2, L, w1[..., None], w2[..., None], comp))
        return out
    bend = 2.0e-3 if which == "cape" else 1.0e-3
    cons = batch(0, 1, 1, 0) + batch(1, 0, 1, 0) + batch(1, 1, 1, 4e-6) + batch(1, -1, 1, 4e-6) + batch(0, 2, 1, bend) + batch(2, 0, 1, bend * .7)
    mass = .0006 if which == "cape" else .0006

    # wind: mostly across the path, swelling in slow gusts, never quite still
    U3 = np.r_[fm.U, 0]
    side = np.array([-U3[1], U3[0], 0])            # towards the left of the picture
    rng = np.random.default_rng(11)
    t = D["t"]
    ns = lambda s, amp: amp * (lambda z: (z - z.mean()) / z.std())(gaussian_filter1d(rng.standard_normal(n), s * fm.FPS * fm.SUB, mode="wrap"))
    base = np.interp(t, [0, 6, 14, 17, 21, 24, 29.2], [3.4, 2.6, 2.4, 3.2, 2.2, 3.6, 4.4])
    wind = np.outer(base * (1 + ns(.55, .30) + ns(.16, .12)), side + U3 * .30) + np.outer(ns(.8, .5), U3) + np.outer(ns(.5, .35), [0, 0, 1.0])

    chest, pel, head = P["E_chest"], P["E_pelvis"], P["E_head"]
    W_ = np.array(WAIST)
    lo = lambda T, i, p: T[0][i] + T[1][i] @ np.asarray(p, float)

    def caps(i):
        c = [(lo(chest, i, (0, .0, .02)), lo(chest, i, (0, .0, .34)), .150), (lo(pel, i, (0, 0, -.12)), lo(pel, i, (0, 0, .06)), .172),
             (lo(chest, i, np.array([-.10, 0, 1.40]) - W_), lo(chest, i, np.array([.10, 0, 1.40]) - W_), .140), (lo(head, i, (0, 0, -.03)), lo(head, i, (0, 0, .11)), .135)]
        for s, m in ((-1, "R"), (1, "L")):
            q = lo(chest, i, np.array(SHO) * [s, 1, 1] - W_)
            c.append((q, q + 1e-4, .126))
            c.append((P["E_upper" + m][0][i], P["E_elbow" + m][0][i], .064))
            c.append((P["E_thigh" + m][0][i], P["E_shin" + m][0][i], .104 if which == "cape" else .112))
            c.append((P["E_shin" + m][0][i], P["E_foot" + m][0][i], .072))
        return np.array([a for a, _, _ in c]), np.array([b for _, b, _ in c]), np.array([r for _, _, r in c])

    foot = lambda i: 0.5 * (P["E_footL"][0][i] + P["E_footR"][0][i])

    def plane(i):
        q = foot(i)[:2] + anchor[1][i][:2, 1] * .25
        h = .3
        z = ground_z(*q)
        return q, z, (ground_z(q[0] + h, q[1]) - ground_z(q[0] - h, q[1])) / (2 * h), (ground_z(q[0], q[1] + h) - ground_z(q[0], q[1] - h)) / (2 * h)

    a2 = 1.0 / dt ** 2
    out = np.zeros((n // fm.SUB + 1, R_, C, 3))
    settle = 260
    g = np.array([0, 0, -9.81])
    A0, B0, rad = caps(0)
    A0, B0 = A0.copy(), B0.copy()
    for i in range(-settle, n):
        k = max(i, 0)
        A1, B1, _ = caps(min(k + 1, n - 1) if i >= 0 else 0)
        q, gz_, gx, gy = plane(k)
        w = wind[k]
        for ss in range(SUBSTEPS):
            f = (ss + 1) / SUBSTEPS
            # wind pressure on every patch of cloth
            du = np.empty_like(X)
            du[:, 1:-1] = X[:, 2:] - X[:, :-2]
            du[:, 0], du[:, -1] = X[:, 1] - X[:, 0], X[:, -1] - X[:, -2]
            dv = np.empty_like(X)
            dv[1:-1] = X[2:] - X[:-2]
            dv[0], dv[-1] = X[1] - X[0], X[-1] - X[-2]
            nn = np.cross(du, dv)
            nn /= np.sqrt((nn * nn).sum(-1, keepdims=True)) + 1e-9
            rel = w - V
            fn = (rel * nn).sum(-1, keepdims=True)
            acc = g + nn * fn * np.abs(fn) * 1.05 + rel * .35
            V += acc * dt
            old = X.copy()
            X = X + V * dt
            X[0] = pinw(k, f) if i >= 0 else p0
            for (i1, j1, i2, j2, L, w1, w2, comp) in cons:
                d = X[i2, j2] - X[i1, j1]
                l = np.sqrt((d * d).sum(-1, keepdims=True)) + 1e-9
                s_ = (l - L) / (l * (w1 + w2 + comp * a2 * mass + 1e-12))
                d *= s_
                X[i1, j1] += d * w1
                X[i2, j2] -= d * w2
            # body: push out of the capsules, with a little drag along the plates
            a, b = A0 + (A1 - A0) * f, B0 + (B1 - B0) * f
            Y_ = X[1:]
            ab = b - a
            for c in range(len(rad)):
                r = Y_ - a[c]
                h = np.clip((r @ ab[c]) / (ab[c] @ ab[c]), 0, 1)[..., None]
                r = r - h * ab[c]
                l = np.sqrt((r * r).sum(-1, keepdims=True)) + 1e-9
                push = np.maximum(rad[c] + .008 - l, 0)
                hit = push > 0
                Y_ += r / l * push
                old[1:] = np.where(hit, old[1:] + (Y_ - old[1:]) * .12, old[1:])
            zg = gz_ + (Y_[..., 0] - q[0]) * gx + (Y_[..., 1] - q[1]) * gy + .02
            low = Y_[..., 2] < zg
            Y_[..., 2] = np.where(low, zg, Y_[..., 2])
            old[1:, :, :2] = np.where(low[..., None], old[1:, :, :2] + (Y_[..., :2] - old[1:, :, :2]) * .4, old[1:, :, :2])
            V = (X - old) / dt * .9985
            sp = np.sqrt((V * V).sum(-1, keepdims=True))
            V *= np.minimum(1, 14 / (sp + 1e-9))
        A0, B0 = A1, B1
        if i >= 0 and i % fm.SUB == 0:
            out[i // fm.SUB] = X
    org = np.stack([anchor[0][j * fm.SUB] for j in range(len(out))])
    rel = gaussian_filter1d(out - org[:, None, None], .45, axis=0)
    assert np.isfinite(rel).all() and np.abs(rel).max() < 4, (which, np.abs(rel).max())
    return org.astype(np.float32), np.round(rel * SCALE).astype(np.int16), rest


if __name__ == "__main__":
    # `fight_cloth.py cape|front|back` simulates one piece; `fight_cloth.py join` collects them
    what = sys.argv[1]
    if what == "join":
        d = {}
        for w in ("cape", "front", "back"):
            z = np.load(fm.HERE / f"_cloth_{w}.npz")
            d.update({f"{w}_{k}": z[k] for k in z.files})
        np.savez_compressed(fm.HERE / "fight_cloth.npz", scale=SCALE, **d)
    else:
        o, r, rest = simulate(fm.solve(), what)
        np.savez(fm.HERE / f"_cloth_{what}.npz", org=o, rel=r, rest=rest)
        s = r / SCALE
        gap = np.linalg.norm(np.diff(s, axis=1), axis=-1)
        print(what, r.shape, "stretch max", (gap / np.linalg.norm(np.diff(rest, axis=0), axis=-1)).max().round(3), "reach", np.abs(s).max().round(2))
