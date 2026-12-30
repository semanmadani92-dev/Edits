"""Words that live inside the shots (our own words, not the song's): hanging in torn gold, burnt into metal, cut in half, riding along.

put(img, shot, n, s, ...) draws what belongs to picture n of a shot at song time s, before shake and flashes, so words move with the scene.
"""
import math
import os
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BW, BH = 1080, 1920
ease = lambda x: (lambda q: q * q * (3 - 2 * q))(min(1.0, max(0.0, x)))
blur = lambda a, s: cv2.GaussianBlur(a, (0, 0), max(.3, s))


@lru_cache(64)
def glyph(font, size, ch):
    f = ImageFont.truetype(font, size)
    b = f.getbbox(ch)
    im = Image.new("L", (max(1, b[2] - b[0]) + 40, b[3] - b[1] + 40))
    ImageDraw.Draw(im).text((20 - b[0], 20 - b[1]), ch, font=f, fill=255)
    return np.asarray(im, "f4") / 255


def line(font, size, txt, cx, by, gap=8, path=lambda i, x: (0, 0, 0)):
    """White letters on black in 1080 x 1920; path gives dx, dy and turn for every letter."""
    out = np.zeros((BH, BW), "f4")
    gs = [glyph(font, size, c) if c != " " else None for c in txt]
    ws = [g.shape[1] - 40 + gap if g is not None else size * .28 for g in gs]
    x = cx - sum(ws) / 2
    for i, (g, w) in enumerate(zip(gs, ws)):
        if g is not None:
            dx, dy, r = path(i, x + w / 2)
            h, q = g.shape
            M = cv2.getRotationMatrix2D((q / 2, h - 20), r, 1)
            M[:, 2] += [x + w / 2 + dx - q / 2, by + dy - h + 20]
            np.maximum(out, cv2.warpAffine(g, M, (BW, BH)), out=out)
        x += w
    return out


def see(pts, cam):
    """Points in shares of the picture for a camera (place, target, angle, roll)."""
    p, to, fov, roll = cam
    f = (to - p) / np.linalg.norm(to - p)
    x = np.cross(f, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y, a = np.cross(x, f), math.radians(roll)
    x, y = x * math.cos(a) + y * math.sin(a), y * math.cos(a) - x * math.sin(a)
    d = np.asarray(pts, float) - p
    s = .5 / math.tan(math.radians(fov) / 2) / (d @ f)
    return np.stack([.5 + (d @ x) * s * 16 / 9, .5 - (d @ y) * s], -1)


class Words:
    def __init__(s, work, fonts, w, h, cam):
        s.dir, s.w, s.h, s.cam = work, w, h, cam                    # cam(shot, n) for the string shots
        s.old, s.bold = f"{fonts}/PirataOne-Regular.ttf", f"{fonts}/Anton-Regular.ttf"
        s.k = w / BW

    def fit(s, a):
        return cv2.resize(a, (s.w, s.h), interpolation=cv2.INTER_AREA if s.k < 1 else cv2.INTER_CUBIC)

    def pic(s, d, n, last):
        lo, t, out = int(n), n - int(n), 0
        for q, w in ((lo, 1 - t), (min(last, lo + 1), t)):
            im = cv2.imread(f"{s.dir}/{d}_{q:04d}.png", cv2.IMREAD_UNCHANGED) if w > 0 else None
            if im is not None:
                out = out + im.astype("f4") / 255 * w
        return None if isinstance(out, int) else cv2.resize(out, (s.w, s.h), interpolation=cv2.INTER_CUBIC).clip(0, 1)

    def front(s, img, d, n, last, warm=.18):
        """What stands before the words: the knight, and strings by their colour."""
        m = s.pic(d, n, last)
        m = np.zeros((s.h, s.w), "f4") if m is None else m[..., 2]
        return np.clip(np.maximum(m * 1.05, (img[..., 2] - img[..., 0] - warm) * 6), 0, 1)

    def gold(s, img, d, n, last, a, mask=None):
        g = s.pic(d, n, last)
        if g is None or a <= 0:
            return img
        k = g[..., 3] * a * (1 if mask is None else 1 - mask)
        g[..., :3] *= np.array([.50, .92, 1.12], "f4")               # the grade of the night scenes takes colour away: give the gold more
        return img * (1 - k[..., None]) + g[..., :3].clip(0, 1) * k[..., None]

    def toy(s, img, n):
        """Burnt into the cuff of the giant gauntlet, letter by letter."""
        G, SY = 14.0, .055 * 14.0
        L = line(s.old, 240, "JUST A TOY", 540, 260, 10)[20:300, 40:1040]
        v, u = np.nonzero(cv2.resize(L, None, fx=2.2, fy=2.2) > .5)
        u, v = u / (2.2 * 1000), v / (2.2 * 280)
        burn = np.clip(((n + 3) / 15 - u) * 6, 0, 1)
        de, t = (u - .5) * 1.22 - .03, .16 + .33 * v
        tp = t ** 2.2
        th = math.pi + de
        pw = lambda q: np.sign(q) * np.abs(q) ** .9
        x, y, z = (.0375 + .004 * t + .024 * tp) * pw(np.sin(th)), .0012 * t + (.0262 + .004 * t + .023 * tp) * pw(np.cos(th)), -(.010 - .084 * t)
        P = np.stack([-x, -z, -y], -1) * G
        a = math.radians(6)
        P = np.stack([P[:, 0], P[:, 1] * math.cos(a) - P[:, 2] * math.sin(a), P[:, 1] * math.sin(a) + P[:, 2] * math.cos(a)], -1)
        k = ease(n / 61)
        q = see(P, (np.array([.95 - 1.15 * k, SY - 3.7 + .75 * k, 2.55 - .55 * k]), np.array([0, SY + .05, .62 + .10 * k]), 46, -3 + 5 * n / 61)) * [s.w, s.h]
        i, j = q[:, 0].round().astype(int), q[:, 1].round().astype(int)
        ok = (i >= 0) & (i < s.w) & (j >= 0) & (j < s.h)
        M = np.zeros((s.h, s.w), "f4")
        np.maximum.at(M, (j[ok], i[ok]), burn[ok].astype("f4"))
        M = blur(cv2.morphologyEx(M, cv2.MORPH_CLOSE, np.ones((3, 3))), .9 * s.k)
        pulse = .9 + .15 * math.sin(n * .5)
        img = img * (1 - .85 * M[..., None])
        return img + (M * pulse)[..., None] * np.array([.05, .40, 1.05], "f4") + (blur(M, 16 * s.k) * .8 * pulse)[..., None] * np.array([0, .13, .55], "f4")

    def free(s, img, n, since):
        """A word behind him that the sword cuts in half; since = seconds after the cut."""
        cx, cy = see([(.15, 1.5, 3.95)], s.cam("cut", n))[0] * [BW, BH]
        a = ease((since + .22) / .12) * (1 - ease((since - .40) / .28))
        if a <= 0:
            return img
        L = line(s.bold, 420, "FREE", 540, 1100, 14)
        y, x = np.mgrid[0:BH, 0:BW].astype("f4")
        top = np.nonzero(L.max(1) > .5)[0]
        cut, mid = (top[0] + top[-1]) / 2 + (x - 540) * -.20, (top[0] + top[-1]) / 2
        g = 1 - math.exp(-max(0.0, since) * 5)
        E, hot = np.zeros((s.h, s.w), "f4"), np.zeros((s.h, s.w), "f4")
        for half, dx, dy, r in ((L * (y < cut), 34, -26, -3), (L * (y >= cut), -24, 30, 2)):
            M = cv2.getRotationMatrix2D((540, float(mid)), r * g, 1)
            M[:, 2] += [cx - 540 + dx * g, cy - mid + dy * g]
            M *= s.k
            np.maximum(E, cv2.warpAffine(half, M, (s.w, s.h), flags=cv2.INTER_AREA), out=E)
            np.maximum(hot, cv2.warpAffine(half * np.clip(1 - np.abs(y - cut) / 26, 0, 1), M, (s.w, s.h)), out=hot)
        f = s.front(img, "mask_cut/mask", n, 30, .22)
        k = E * a * (1 - f)
        img = img + (blur(E, 26 * s.k) * a * .7 * (1 - f))[..., None] * np.array([.05, .2, .6], "f4")
        img = img * (1 - k[..., None]) + k[..., None] * np.array([.90, .95, 1.0], "f4")
        return img + (blur(hot, 3 * s.k) * a * (1 - f) * (since > 0))[..., None] * np.array([-.80, -.35, .2], "f4")

    def watching(s, img, n):
        a = ease((n - 72) / 12)
        if a <= 0:
            return img
        cx, cy = see([(-.42, 4.0, 2.95)], s.cam("free", n))[0] * [BW, BH]      # the gap between the words is where he lifts his sword
        t = n / 30
        wob = lambda i, x: (0, 4 * math.sin(t * 2.2 + i * .9), 1.5 * math.sin(t * 1.7 + i))
        A, B = line(s.old, 138, "STILL", 540, 400, 7, wob), line(s.old, 138, "WATCHING", 540, 400, 3, wob)
        ia, ib = np.nonzero(A.max(0) > .5)[0], np.nonzero(B.max(0) > .5)[0]
        cx = min(max(cx, 38 + ia[-1] - ia[0] + 36), BW - 36 - 38 - (ib[-1] - ib[0]))          # both words stay in the picture
        L = np.maximum(cv2.warpAffine(A, np.array([[1, 0, cx - 38 - ia[-1]], [0, 1, cy - 400]]), (BW, BH)), cv2.warpAffine(B, np.array([[1, 0, cx + 38 - ib[0]], [0, 1, cy - 400]]), (BW, BH)))
        L = s.fit(L)
        f = s.front(img, "mask/mask", n, 131)
        f[int(s.h * .56):] = np.maximum(f[int(s.h * .56):], 0)
        beat = 1 + .5 * math.exp(-max(0, n - 94) / 12) * (n >= 93)
        k = (L * a * (1 - f))[..., None]
        img = img + (blur(L, 24 * s.k) * a * beat * (1 - f))[..., None] * np.array([.02, .01, .60], "f4")
        return img * (1 - k * .92) + k * np.array([.10, .07, .95], "f4") * min(1.15, beat)

    def run(s, img, n, mane):
        """Red blocks that ride on the horse's neck and hop with the gallop."""
        lo = min(len(mane) - 1, int(n))
        hi = min(len(mane) - 1, lo + 1)
        mx, my = mane[lo] * (1 - (n - lo)) + mane[hi] * (n - lo)
        t = n / 30
        hop = lambda i: abs(math.sin(math.pi * (t * 12.5 / 6 * 2 + .12 * i)))
        size = 225
        L = line(s.bold, size, "RUN", min(mx + 20, 800), my - 4, 12, lambda i, x: (0, (0, 8, 52)[i] - 34 * hop(i), (4, -2, -9)[i] + 4 * math.sin(t * 9 + i)))
        pop = ease(n / 7)
        D = np.zeros_like(L)
        for q in range(26, 0, -2):
            np.maximum(D, cv2.warpAffine(L, np.array([[1, 0, q], [0, 1, -q / 3.0]]), (BW, BH)), out=D)
        hi_ = np.clip(L - cv2.warpAffine(L, np.array([[1.0, 0, 3], [0, 1, 4]]), (BW, BH)), 0, 1)
        L, D, hi_ = s.fit(L), s.fit(D), s.fit(hi_)
        img = img * (1 - D[..., None] * pop) + D[..., None] * pop * np.array([.04, .035, .17], "f4")
        img = img * (1 - L[..., None] * pop) + L[..., None] * pop * np.array([.15, .13, .78], "f4")
        return img + hi_[..., None] * .30 * pop


def find_mane(work, last=53):
    """Where the pale blue mane sits in each picture of the gallop (1080 x 1920), smoothed."""
    out = []
    for n in range(last + 1):
        a = cv2.resize(cv2.imread(f"{work}/new/side_{n:04d}.png"), (270, 480), interpolation=cv2.INTER_AREA).astype("f4") / 255
        m = ((a[..., 0] > .55) & (a[..., 0] > a[..., 2] + .07)).astype("u1")
        y, x = np.mgrid[0:480, 0:270]
        m &= ((x > 110) & (y > 160) & (y < 330)).astype("u1")
        up = cv2.resize(cv2.imread(f"{work}/new/side_{n:04d}.png"), (270, 480)).astype("f4") / 255
        m[:, :] = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), "u1"))
        c, lb, st, ce = cv2.connectedComponentsWithStats(m)
        best = max(range(1, c), key=lambda i: st[i, 4] * (st[i, 3] < 60), default=0)
        out.append((st[best, 0] + st[best, 2] / 2, st[best, 1]) if best else (np.nan, np.nan))
    a = np.array(out, float) * 4
    i = np.arange(len(a))
    for c in (0, 1):
        ok = ~np.isnan(a[:, c])
        med = np.array([np.median(a[max(0, q - 4):q + 5, c][ok[max(0, q - 4):q + 5]]) if ok[max(0, q - 4):q + 5].any() else np.nan for q in i])
        good = ok & (np.abs(a[:, c] - med) < 60)
        a[:, c] = np.interp(i, i[good], a[good, c])
        a[:, c] = np.convolve(np.pad(a[:, c], 1, "edge"), [.25, .5, .25], "valid")
    return a
