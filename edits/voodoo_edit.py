"""Cut the shots to the beat of the user's own copy of the song (never committed).

    python3 edits/voodoo_edit.py --work DIR --song song.wav --film castle_fight_ride.mp4 --ride ride_picture.mp4 --out edit.mp4 [--scale .5]
DIR/new holds the rendered shots SHOT_NNNN.png; missing pictures are replaced by the nearest one there is.
"""
import argparse
import glob
import math
import os
import re
import subprocess
from functools import lru_cache
from multiprocessing import Pool

import cv2
import numpy as np

FPS, BEAT, DROP = 60, 60 / 154.0, 123.12
A0, A1, B0, B1 = 11.90, 25.00, 25.00 + 245 * 60 / 154.0, 144.75     # song: verse, then 245 beats later the last chorus
cv2.setNumThreads(1)
b = lambda n: DROP + n * BEAT
v = lambda n: 14.02 + n * BEAT
FILM, RIDE = "film", "ride"
R = lambda t: (t - 85.03) * 30                                      # film time -> picture of the ride
F = lambda t: (t - 63.0) * 30                                       # film time -> picture of the fight

# (song time, shot, first picture, last picture, speed curve 0 even / 1 rush at the end / -1 slam then slow)
CUTS = [(A0, "hang", 0, 118, 0), (v(12), "pull", 0, 59, 0), (v(17), "eyes", 0, 26, 0), (v(19), "palm", 0, 61, 0), (v(24), "pull", 6, 59, 0),
        (B0, "eyes", 22, 47, 0), (b(-5), "eyes", 47, 68, 0), (b(-4), "yank", 0, 34, 0), (b(-1), "cut", .3, 12, 0), (b(0), "cut", 12, 20, 0), (b(1), "cut", 20, 47, -1), (b(2), "orbit", 0, 47, 0)]
HITS = [(5, 64.95), (6, 65.43), (8, 67.43), (10, 68.43), (12, 69.43), (14, 70.76), (18, 72.70), (20, 74.76), (22, 75.42), (24, 76.75), (26, 77.6)]
CUTS += [(b(p), FILM, F(s), F(t), 1) for (p, s), (_, t) in zip(HITS, HITS[1:])]
CUTS += [(b(19), "yank", 4, 20, 0), (b(19.5), FILM, F(74.35), F(74.76), 1), (b(26), "side", 0, 53, 0), (b(30), "front", 0, 39, 0)]
CUTS += [(b(33 + 1.75 * i), RIDE, R(t - .55), R(t + .75), 0) for i, t in enumerate((97.34, 101.64, 105.94, 110.24))]
CUTS += [(b(36), "pull", 13, 20, 0), (b(36.5), RIDE, R(105.94 + .05), R(105.94 + .75), 0)]
CUTS += [(b(40 + .5 * i), k, p, q, 0) for i, (k, p, q) in enumerate([("yank", 6, 14), (FILM, F(68.35), F(68.6)), ("eyes", 34, 42), (FILM, F(70.7), F(70.95)),
                                                                  ("cut", 9, 18), ("orbit", 20, 30), ("front", 24, 34), (FILM, F(76.7), F(76.95))])]
CUTS += [(b(44), "free", 0, 131, 0)]
CUTS.sort()
IMPACT = [b(n) for n in (0, 2, 6, 8, 10, 12, 14, 20, 22, 24, 26, 30, 40, 44, 47, 48, 50, 51, 52)]
SOFT = [v(n) for n in (4, 8, 12, 13, 14, 15, 16, 17, 20, 24)] + [B0, b(-6), b(-4), b(-3), b(-2)] + [b(n) for n in range(1, 44)]
LEN = (A1 - A0) + (B1 - B0)
N = int(LEN * FPS)
song_t = lambda e: A0 + e if e < A1 - A0 else B0 + e - (A1 - A0)
edit_t = lambda s: s - A0 if s < 60 else s - B0 + A1 - A0


def index(work):
    out = {}
    for p in glob.glob(f"{work}/new/*.png"):
        m = re.match(r"([a-z]+)_(\d+)\.png$", os.path.basename(p))
        if m:
            out.setdefault(m[1], {})[int(m[2])] = p
    for d in ("t21", "t10", "t9", "t4", "t1", "draft"):                           # rough stand-ins, only for shots with no good picture close by
        for p in sorted(glob.glob(f"{work}/{d}/*.png")):
            m = re.match(r"([a-z]+)_(\d+)\.png$", os.path.basename(p))
            if m and not any(abs(k - int(m[2])) < 3 for k in out.get(m[1], {})):
                out.setdefault(m[1], {})[int(m[2])] = p
    for d in (FILM, RIDE):
        out[d] = {int(p[-8:-4]) - 1: p for p in glob.glob(f"{work}/cache/{d}/*.jpg")}
    return out


@lru_cache(12)
def load(p):
    return cv2.resize(cv2.imread(p), (W, H), interpolation=cv2.INTER_AREA)


@lru_cache(8)
def flow(p, q):
    s = 432 / W
    g = [cv2.cvtColor(cv2.resize(load(x), None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) for x in (p, q)]
    d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return [cv2.resize(d.calc(g[i], g[1 - i], None), (W, H)) / s for i in (0, 1)]


def picture(shot, x):
    have = IDX[shot]
    ks = KEYS[shot]
    x = min(max(x, ks[0]), ks[-1])
    i = max(0, np.searchsorted(ks, x, "right") - 1)
    k0 = ks[i]
    k1 = ks[min(i + 1, len(ks) - 1)]
    t = 0 if k1 == k0 else (x - k0) / (k1 - k0)
    if k1 - k0 > 1:                                                 # a gap: no guessing in between
        return load(have[k0 if t < .5 else k1])
    if t < .04 or t > .96:
        return load(have[k0 if t < .5 else k1])
    A, B = load(have[k0]), load(have[k1])
    fab, fba = flow(have[k0], have[k1])
    a = cv2.remap(A, GX - t * fab[..., 0], GY - t * fab[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    c = cv2.remap(B, GX - (1 - t) * fba[..., 0], GY - (1 - t) * fba[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = cv2.addWeighted(a, 1 - t, c, t, 0)
    if shot == "free":                                              # thin swinging strings: where both directions disagree, no guessing
        back = cv2.remap(fba, GX + fab[..., 0], GY + fab[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        off = np.linalg.norm(fab + back, axis=2) * 1080 / W + .25 * np.abs(a.astype("f4") - c).max(2)
        w = cv2.GaussianBlur(np.clip((off - 6) / 8, 0, 1), (0, 0), 6 * W / 1080)[..., None]
        out = (out * (1 - w) + (A if t < .5 else B) * w).astype("u1")
    return out


def project(shot, n, pts):
    """Where points of the scene (around his spot on the ground) are in the picture, in shares of width and height."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    import voodoo_shots as vs
    p, to, fov, roll = vs.string_state(shot, n)[2]
    f = (to - p) / np.linalg.norm(to - p)
    x = np.cross(f, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    a = math.radians(roll)
    x, y = x * math.cos(a) + y * math.sin(a), y * math.cos(a) - x * math.sin(a)
    out = []
    for q in pts:
        d = np.asarray(q, float) - p
        s = .5 / math.tan(math.radians(fov) / 2) / (d @ f)
        out.append((.5 + (d @ x) * s * 16 / 9, .5 - (d @ y) * s))
    return out


def blade(n):
    """Hilt and tip of the sword in the picture of the shot "cut" at time n, in shares of width and height."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    import voodoo_shots as vs
    c, M = (np.asarray(q, float) for q in vs.string_pose("cut", n)["sword"])
    p, to, fov, roll = vs.string_state("cut", n)[2]
    f = (to - p) / np.linalg.norm(to - p)
    x = np.cross(f, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    a = math.radians(roll)
    x, y = x * math.cos(a) + y * math.sin(a), y * math.cos(a) - x * math.sin(a)
    out = []
    for r in (.30, 1.10):
        d = c + M[:, 2] * r - p
        s = .5 / math.tan(math.radians(fov) / 2) / (d @ f)
        out.append((.5 + (d @ x) * s * 16 / 9, .5 - (d @ y) * s))
    return out


def slash(f, n):
    """A burning crescent where the sword has just been, and sparks where it cut the strings."""
    if not 7 <= n < 30:
        return f
    m = np.linspace(7, min(n, 17.5), 60)
    P = np.array([blade(q) for q in m]) * [W, H]
    age = n - m
    glow = np.zeros((H, W), "f4")
    core = np.zeros((H, W), "f4")
    fade = min(1.0, max(0.0, (30 - n) / 11))
    for i in range(len(m) - 1):
        a = math.exp(-age[i] / 5.5) * fade
        if a < .01:
            continue
        (h0, t0), (h1, t1) = P[i], P[i + 1]
        thin = .02 + .15 * math.exp(-age[i] / 3.5)               # broad at the blade, a hair at the tail
        for lo, img, k in ((1 - 4.2 * thin, glow, .16 * a), (1 - 2.9 * thin, glow, .32 * a), (1 - 1.9 * thin, glow, .55 * a), (1 - thin, core, a)):
            q = np.array([h0 + (t0 - h0) * lo, t0, t1, h1 + (t1 - h1) * lo])
            lay = np.zeros((H, W), "u1")
            cv2.fillConvexPoly(lay, (q * 16).round().astype(int), 255, cv2.LINE_AA, 4)
            np.maximum(img, lay.astype("f4") / 255 * k, out=img)
    s = W / 1080
    glow = cv2.GaussianBlur(glow, (0, 0), 7 * s + .3)
    core = cv2.GaussianBlur(core, (0, 0), 1.6 * s + .3)
    halo = cv2.resize(cv2.GaussianBlur(cv2.resize(core, (W // 4, H // 4)), (0, 0), 14 * s + .3), (W, H))
    sp = np.zeros((H, W), "f4")
    rng = np.random.default_rng(5)
    for i in range(110):
        b0 = rng.uniform(10.5, 16.5)
        t = (n - b0) / 30
        vx, vy, life, r = rng.normal(0, .55), rng.uniform(-.75, .15), rng.uniform(.18, .5), rng.uniform(.62, 1)
        if not 0 < t < life:
            continue
        (h0, t0) = np.array(blade(b0))
        x, y = h0 + (t0 - h0) * r
        at = lambda q: (int((x + vx * q) * W * 16), int((y + (vy * q + 1.1 * q * q) * .6) * H * 16))
        cv2.line(sp, at(t), at(max(0, t - .035)), 1 - t / life, max(1, int(3 * s)), cv2.LINE_AA, 4)
    halo2 = cv2.GaussianBlur(sp, (0, 0), 6 * s + .3)
    for img, col, k in ((glow, (.10, .42, 1.0), 1.0), (halo, (.08, .34, 1.0), 1.5), (core, (.80, .95, 1.0), 1.5), (sp, (.45, .8, 1.0), 1.3), (halo2, (.05, .3, 1.0), 1.4)):
        f = f + img[..., None] * np.array(col, "f4") * k
    return f


def through(f, n):
    """Flying in through the slit of the helmet: the next scene waits in the dark behind it.
    The opening was measured in the pictures (upper and lower edge, shares of the height); it is kept in the middle and flown through."""
    N_ = [47, 60, 61, 62, 63, 64, 65, 66, 67]
    top = np.interp(n, N_, [.500, .522, .510, .498, .481, .450, .397, .325, .180])
    low = np.interp(n, N_, [.575, .596, .596, .591, .584, .572, .548, .505, .433])
    if n <= 56:
        return f
    k = min(1.0, (n - 56) / 6)
    z = float(np.exp(np.interp(n, [56, 63, 64, 65, 66, 67, 68], np.log([1, 1.0, 1.03, 1.12, 1.32, 1.85, 7.5]))))
    c = (top + low) / 2
    to = c + (.5 - c) * k * k * (3 - 2 * k)                          # where the middle of the slit is shown
    f = cv2.warpAffine(f.astype("f4"), np.array([[z, 0, W / 2 * (1 - z)], [0, z, (to - c * z) * H]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    half, soft = (low - top) / 2 * z, .004 + .012 * max(0.0, n - 63) / 5
    y = np.abs(GY / H - to)
    M = np.clip((half - y) / soft, 0, 1)
    a = min(1.0, max(0.0, (n - 57) / 7))
    g = picture("yank", 0).astype("f4") / 255
    q = .72 + .28 * min(1.0, (n - 56) / 12)
    g = cv2.warpAffine(g, cv2.getRotationMatrix2D((W / 2, H / 2), 0, q), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    clear = max(0.0, (n - 66) / 2)                                    # past the edge only the next scene is left
    f = f * (1 - (M * clear)[..., None])
    return 1 - (1 - np.clip(f, 0, 1)) * (1 - g * (M * a)[..., None])


def ghost(f, n, work):
    """The dark knight's face in the sky behind our knight: thin as smoke, red eyes that flare on the last hit (picture 94)."""
    k = min(1.0, max(0.0, (n - 44) / 26))
    k = k * k * (3 - 2 * k)
    if k <= 0:
        return f
    def layer(d, ch):
        lo, t = int(n), n - int(n)
        out = 0
        for q, w in ((lo, 1 - t), (min(131, lo + 1), t)):
            p = f"{work}/{d}_{q:04d}.png"
            if w > 0 and os.path.exists(p):
                im = cv2.imread(p, cv2.IMREAD_UNCHANGED).astype("f4") / 255
                out = out + (im[..., 2] if ch == 1 else im[..., :3]) * w
        return out
    g, m = layer("ghost/ghost", 3), layer("mask/mask", 1)
    if isinstance(g, int) or isinstance(m, int):
        return f
    h, w = g.shape[:2]
    x, y = np.meshgrid(np.arange(w, dtype="f4"), np.arange(h, dtype="f4"))
    t = n / 30
    s = w / 540
    dx = (np.sin(y / (31 * s) + t * 2.1) * 2.6 + np.sin(y / (13 * s) - t * 3.3 + x / (60 * s)) * 1.3) * s       # it wavers like heat
    g = cv2.remap(g, x + dx, y + dx * .4, cv2.INTER_LINEAR)
    ca, sa = math.cos(math.radians(31)), math.sin(math.radians(31))                                              # as in ghost.py
    eyes = np.zeros((h, w), "f4")
    for ex, ey in project("free", n, [(12.5 * sx * .034, 4.8 + 12.5 * (-.116 * ca - .1185 * sa), 3.35 + 12.5 * (-.116 * sa + .1185 * ca)) for sx in (-1, 1)]):
        near = ((x - ex * w) / (34 * s)) ** 2 + ((y - ey * h) / (17 * s)) ** 2 < 1
        eyes = np.maximum(eyes, near * np.clip((g[..., 2] - .55) * 3, 0, 1))
    fog = np.random.default_rng(9).normal(0, 1, (24, 14)).astype("f4")
    fog = cv2.resize(np.roll(fog, 0, 0), (w, h + int(160 * s)), interpolation=cv2.INTER_CUBIC)
    o = int((t * 26 * s) % (160 * s))
    fog = np.clip(.78 + .30 * fog[o:o + h], .25, 1.15)
    lum = g @ np.array([.114, .587, .299], "f4")
    body = lum[..., None] * np.array([1.0, .74, .70], "f4") * .55 + g * .45                                       # pale and cold, a little of its own colour
    soft = cv2.GaussianBlur(body, (0, 0), 5 * s)
    flare = 1 + 1.6 * math.exp(-max(0, n - 94) / 14) * (n >= 93)
    red = np.zeros((h, w), "f4")
    e = cv2.GaussianBlur(np.maximum(eyes, 0), (0, 0), 1.2 * s)
    for sig, a in ((2, .9), (9, 1.6), (34, 3.2)):
        red += cv2.GaussianBlur(e, (0, 0), sig * s) * a
    L = (body * .62 + soft * .38) * fog[..., None] * 1.25 * k
    L = .42 * (1 - np.exp(-L / .42))                                                                              # never brighter than smoke
    L = L * (1 - np.clip(eyes * 1.5, 0, 1))[..., None]
    re = min(1.0, max(0.0, (n - 56) / 16))
    L = L + (red * flare * re)[..., None] * np.array([.020, .016, .62], "f4") + (np.clip(eyes * 2, 0, 1) * re)[..., None] * np.array([.05, .07, 1.0], "f4")
    L = L * (1 - np.clip(m * 1.05, 0, 1))[..., None]
    L = cv2.resize(L, (W, H), interpolation=cv2.INTER_CUBIC)
    return 1 - (1 - np.clip(f, 0, 1)) * (1 - np.clip(L, 0, 1))


def init(work, w, h, fonts=None):
    global WORDS, MANE, WORK, IDX, KEYS, W, H, GX, GY, VIG, NOISE
    W, H, WORK = w, h, work
    cv2.setNumThreads(1)
    IDX = index(work)
    WORDS = None
    if fonts:
        import sys
        sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
        import voodoo_shots as vs
        import words
        WORDS, MANE = words.Words(work, fonts, w, h, lambda shot, n: vs.string_state(shot, n)[2]), words.find_mane(work)
    KEYS = {k: sorted(x) for k, x in IDX.items()}
    GX, GY = np.meshgrid(np.arange(W, dtype="f4"), np.arange(H, dtype="f4"))
    VIG = (1 - .42 * np.clip(((GX / W - .5) ** 2 * 1.5 + (GY / H - .5) ** 2 * 1.7) * 1.6, 0, 1) ** 1.2)[..., None]
    NOISE = np.random.default_rng(3).normal(0, 1, (H + 64, W + 64, 1)).astype("f4")


def frame(n):
    s = song_t(n / FPS)
    i = max(j for j, c in enumerate(CUTS) if c[0] <= s + 1e-4)
    t0, shot, p, q, kind = CUTS[i]
    t1 = CUTS[i + 1][0] if i + 1 < len(CUTS) else B1
    if t0 < 60 < t1:
        t1 = A1
    u = min(1, max(0, (s - t0) / (t1 - t0)))
    if kind == 1:
        u = .22 * u + .78 * u ** 2.4
    elif kind == -1:
        u = 1 - (1 - u) ** 1.5
    img = picture(shot, min(67, p + (q - p) * u) if shot == "eyes" else p + (q - p) * u)
    if shot == "cut" and s > b(-1.01) and s < b(3):
        img = (np.clip(slash(img.astype("f4") / 255, p + (q - p) * u), 0, 1) * 255).astype("u1")
    if shot == "eyes" and p >= 47:
        img = (np.clip(through(img.astype("f4") / 255, p + (q - p) * u), 0, 1) * 255).astype("u1")
    if shot == "free":
        img = (ghost(img.astype("f4") / 255, p + (q - p) * u, WORK) * 255).astype("u1")
    if WORDS:
        x = p + (q - p) * u
        g = img.astype("f4") / 255
        if shot == "hang" and s < v(12):                            # PUPPET drops into view on its threads
            g = WORDS.gold(g, "words/puppet/hang", max(60, x), 119, min(1, max(0, (x - 74) / 6)))
        elif shot == "palm":
            g = WORDS.toy(g, x)
        elif shot == "yank" and b(-4) <= s < b(-1):
            g = WORDS.gold(g, "words/up/yank", x, 35, min(1, max(0, (s - b(-3.8)) / .12)), WORDS.front(g, "mask_yank/mask", x, 35, .30))
        elif shot == "cut" and b(-1) <= s < b(2):
            g = WORDS.free(g, x, s - b(0))
        elif shot == "side":
            g = WORDS.run(g, x, MANE)
        elif shot == "free":
            g = WORDS.watching(g, x)
        img = (np.clip(g, 0, 1) * 255).astype("u1")
    ago = lambda L: min((s - x for x in L if x <= s + 1e-3), default=9)
    hard, soft = ago(IMPACT), ago(SOFT)
    loud = s > b(-.02)
    k = math.exp(-hard * 9) if loud else 0
    ks = math.exp(-soft * 10)
    push = 1.03 + .16 * k + (.035 if loud else .022) * ks + .05 * u * (not loud)
    rng = np.random.default_rng(n)
    amp = W * (.016 * k + .002 * ks * loud)
    dx, dy, ro = rng.normal(0, 1, 3) * [amp, amp, 1.1 * k]
    into, left = s - t0, t1 - s
    whip = 0.0
    if shot == RIDE:                                                # whip pans between the places
        whip = max(0, 1 - into / .09) - max(0, 1 - left / .09)
    M = cv2.getRotationMatrix2D((W / 2, H / 2), ro, push)
    M[:, 2] += [dx + whip * W * .30, dy]
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if abs(whip) > .02:
        img = cv2.blur(img, (max(1, int(abs(whip) * W * .16)), 1))
    split = int(round(W * (.014 * k + .003 * ks * loud)))
    if split:
        img = np.dstack([np.roll(img[..., 0], split, 1), img[..., 1], np.roll(img[..., 2], -split, 1)])
    f = img.astype("f4") / 255
    lum = f @ np.array([.114, .587, .299], "f4")
    if not loud:                                                    # cold and quiet before the drop, fire stays warm
        warm = np.clip((f[..., 2] - f[..., 0]) * 2.2, 0, 1)[..., None]
        f = f * (.45 + .55 * warm) + lum[..., None] * (1 - (.45 + .55 * warm)) * np.array([1.12, 1.0, .92], "f4")
    else:
        f = lum[..., None] + (f - lum[..., None]) * 1.16
        f = f + .10 * (f - .5) * (1 - np.abs(2 * f - 1))
    if hard < 1.5 / FPS and loud and shot == FILM:           # one inverted ink frame on the hits
        g = np.clip((lum - .30) * 3.2, 0, 1)[..., None]
        f = np.repeat(1 - g, 3, 2)
    elif loud:
        f = f + (.16 if shot == "cut" else .55) * math.exp(-hard * 16)            # the slash must stay visible
    small = cv2.resize(np.clip(f - .72, 0, 1), (W // 8, H // 8), interpolation=cv2.INTER_AREA)
    f = f + .9 * cv2.resize(cv2.GaussianBlur(small, (0, 0), 7 * W / 1080 + 1), (W, H))
    f = f * VIG
    a, c = rng.integers(0, 64, 2)
    f = f + NOISE[a:a + H, c:c + W] * .013
    e = n / FPS
    f = f * min(1, e / .7) * min(1, max(0, (LEN - e) / .9)) 
    if B0 - .001 < s < B0 + .05:
        f = f * 0
    return (np.clip(f, 0, 1) * 255 + .5).astype("u1").tobytes()


def sound(a, work):
    """The two pieces of the song on one grid, with a little real steel under it."""
    sr = 48000
    rd = lambda p, ss=0, t=999: np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-ss", str(ss), "-t", str(t), "-i", p, "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"], capture_output=True, check=True).stdout, "f4").reshape(-1, 2).astype("f8")
    x = .012
    p, q = rd(a.song, A0, A1 - A0 + x), rd(a.song, B0, B1 - B0)
    m = int(x * sr)
    r = np.linspace(0, 1, m)[:, None]
    n0 = len(p) - m
    y = np.zeros((n0 + len(q), 2))
    y[:len(p)] += np.vstack([p[:-m], p[-m:] * np.cos(r * math.pi / 2)])
    q = q.copy()
    q[:m] *= np.sin(r * math.pi / 2)
    y[n0:] += q
    hits = sorted(glob.glob(a.steel)) if a.steel else []
    for i, n in enumerate((0, 2, 6, 8, 10, 12, 14, 20, 22, 24)):
        if hits:
            h = rd(hits[i % len(hits)], 0, 1.6)
            on = int(np.argmax(np.abs(h).max(1) > .3 * np.abs(h).max()))
            h = h[max(0, on - 200):] / np.abs(h).max() * .20
            o = int(edit_t(b(n)) * sr)
            y[o:o + len(h)] += h[:len(y) - o]
    if hits:                                                        # air rushing past on the way into the helmet
        h = rd(os.path.join(os.path.dirname(hits[0]), "swish2.flac"), 0, 1.2)
        pk = int(np.abs(h).max(1).argmax())
        o = max(0, int(edit_t(b(-4.15)) * sr) - pk)
        y[o:o + len(h)] += h / np.abs(h).max() * .16
    fi, fo = int(.25 * sr), int(.8 * sr)
    y[:fi] *= np.linspace(0, 1, fi)[:, None]
    y[-fo:] *= np.linspace(1, 0, fo)[:, None] ** 1.5
    y = y[:int(LEN * sr)]
    (y * .82).astype("f4").tofile(f"{work}/cache/mix.raw")


def main():
    ap = argparse.ArgumentParser()
    for x in ("work", "song", "film", "ride", "out"):
        ap.add_argument("--" + x, required=True)
    ap.add_argument("--words", help="folder with the fonts: add the words")
    ap.add_argument("--steel", default="")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--stills", help="comma list of edit times: write pictures only")
    a = ap.parse_args()
    for d, src, extra in ((FILM, a.film, ["-ss", "63.0", "-t", "15"]), (RIDE, a.ride, ["-t", "28"])):
        c = f"{a.work}/cache/{d}"
        if not os.path.isdir(c):
            os.makedirs(c + "_part", exist_ok=True)
            subprocess.run(["ffmpeg", "-v", "error", "-y", *extra, "-i", src, "-q:v", "2", c + "_part/%04d.jpg"], check=True)
            os.rename(c + "_part", c)
    w, h = (int(round(x * a.scale / 2)) * 2 for x in (1080, 1920))
    with Pool(4, init, (a.work, w, h, a.words)) as pool:
        if a.stills:
            for t, f in zip(a.stills.split(","), pool.imap(frame, [int(float(t) * FPS) for t in a.stills.split(",")])):
                cv2.imwrite(f"{a.out}_{float(t):05.2f}.png", np.frombuffer(f, "u1").reshape(h, w, 3))
            return
        sound(a, a.work)
        P = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
                              "-f", "f32le", "-ar", "48000", "-ac", "2", "-i", f"{a.work}/cache/mix.raw", "-af", "alimiter=limit=.89:level=false",
                              "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-maxrate", "45M", "-bufsize", "60M", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                              "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:a", "aac", "-b:a", "320k", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
        for f in pool.imap(frame, range(N), 8):
            P.stdin.write(f)
        P.stdin.close()
        assert P.wait() == 0


if __name__ == "__main__":
    main()
