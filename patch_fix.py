#!/usr/bin/env python3
"""Paste the re-rendered hip plates (render_fight.py --patch) into finished frames, only where the picture really changed.
    python3 patch_fix.py FRAMES_DIR PATCH_DIR OUT_DIR
"""
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing, binary_dilation, binary_opening, binary_propagation, gaussian_filter


def glow(diff, degree=5):
    """Smooth surface through a (H, W) difference, ignoring the outliers (the plates that really moved)."""
    h, w = diff.shape
    y, x = np.mgrid[:h, :w]
    y, x = y / h * 2 - 1, x / w * 2 - 1
    terms = lambda xs, ys: np.stack([xs ** i * ys ** j for i in range(degree + 1) for j in range(degree + 1 - i)], -1)
    s = max(1, min(h, w) // 60)
    a, v = terms(x[::s, ::s].ravel(), y[::s, ::s].ravel()), gaussian_filter(diff, s / 2)[::s, ::s].ravel()
    k = np.ones(len(v))
    for _ in range(25):
        r = v - a @ np.linalg.lstsq(a * k[:, None], v * k, rcond=None)[0]
        k = 1 / (1 + (r / 4) ** 2)
    return (terms(x, y) @ np.linalg.lstsq(a * k[:, None], v * k, rcond=None)[0]).astype(np.float32)


def paste(base, patch, box, limit=16.0):
    """Both (H, W, 3) floats; box = x0, x1, y0, y1 of the rendered area (in patch_####.txt), beyond it the patch is only glow."""
    x0, x1, y0, y1 = box
    b, p = base[y0:y1, x0:x1], patch[y0:y1, x0:x1]
    if np.median(np.abs(p - b)) > 5:  # a bright highlight close by
        p = p + np.stack([glow(b[..., c] - p[..., c]) for c in range(3)], -1)
    # the glow is computed from the whole picture, the patch only sees a part: match the slow brightness difference
    same = np.abs(p - b).max(-1) < 7
    w = gaussian_filter(same.astype(np.float32), 24) + 1e-3
    p = p + np.stack([gaussian_filter((b[..., c] - p[..., c]) * same, 24) / w for c in range(3)], -1)
    d = gaussian_filter(np.abs(p - b).max(-1), 1.5)
    # sure changes, plus the fainter ones that touch them (old plate about as bright as the cloth)
    d = binary_propagation(binary_opening(d > limit, iterations=2), mask=d > 5)
    d = binary_dilation(binary_closing(d, iterations=4), iterations=9)
    inner = np.zeros(d.shape, bool)
    lo = lambda edge: 0 if edge else 12
    inner[lo(y0 == 0):d.shape[0] - lo(y1 == base.shape[0]), lo(x0 == 0):d.shape[1] - lo(x1 == base.shape[1])] = True
    m = np.clip(gaussian_filter((d & inner).astype(np.float32), 4), 0, 1)[..., None]
    out = base.copy()
    out[y0:y1, x0:x1] = b * (1 - m) + p * m
    return np.clip(out + .5, 0, 255).astype(np.uint8), float(d.mean())


def trimmed(base, patch, box, step=12, most=0.6):
    """Shrink the box from any side where its edge cuts through a bright glow (big difference right at the edge leaves a visible line)."""
    box, full = list(box), list(box)
    for side in range(4):
        horiz, first = side < 2, side in (0, 2)
        if box[side] in (0, base.shape[1 if horiz else 0]):
            continue
        size = full[1] - full[0] if horiz else full[3] - full[2]
        while abs(box[side] - full[side]) < most * size:
            x0, x1, y0, y1 = box
            a = box[side] if first else box[side] - 26
            cut = (slice(y0, y1), slice(a, a + 26)) if horiz else (slice(a, a + 26), slice(x0, x1))
            d = np.abs(patch[cut] - base[cut]).max(-1).max(1 if horiz else 0)
            if (d > 30).sum() <= 25:
                break
            box[side] += step if first else -step
        else:
            box[side] = full[side]
    return box


def main():
    src, pat, out = (Path(p) for p in sys.argv[1:4])
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    load = lambda p: np.asarray(Image.open(p).convert("RGB"), np.float32)
    for p in sorted(src.glob("f_*.png")):
        q = pat / f"patch_{re.search(r'[0-9]+', p.name)[0]}.png"
        if q.exists():
            b, r, box = load(p), load(q), [int(v) for v in q.with_suffix(".txt").read_text().split()]
            im, part = paste(b, r, trimmed(b, r, box))
            Image.fromarray(im).save(out / p.name, compress_level=3)
            print(p.name, f"changed {part:.0%} of the area")
            n += 1
        elif src.resolve() != out.resolve():
            shutil.copy(p, out / p.name)
    print(f"{n} frames patched")


if __name__ == "__main__":
    main()
