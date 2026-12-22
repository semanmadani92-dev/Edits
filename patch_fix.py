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
from scipy.ndimage import binary_dilation, binary_opening, gaussian_filter


def paste(base, patch, box, limit=16.0):
    """Both (H, W, 3) floats; box = x0, x1, y0, y1 of the rendered area (in patch_####.txt), beyond it the patch is only glow."""
    x0, x1, y0, y1 = box
    b, p = base[y0:y1, x0:x1], patch[y0:y1, x0:x1]
    # the glow is computed from the whole picture, the patch only sees a part: match the slow brightness difference
    same = np.abs(p - b).max(-1) < 14
    w = gaussian_filter(same.astype(np.float32), 24) + 1e-3
    p = p + np.stack([gaussian_filter((b[..., c] - p[..., c]) * same, 24) / w for c in range(3)], -1)
    d = gaussian_filter(np.abs(p - b).max(-1), 1.5) > limit
    d = binary_dilation(binary_opening(d, iterations=2), iterations=9)
    inner = np.zeros(d.shape, bool)
    lo = lambda edge: 0 if edge else 12
    inner[lo(y0 == 0):d.shape[0] - lo(y1 == base.shape[0]), lo(x0 == 0):d.shape[1] - lo(x1 == base.shape[1])] = True
    m = np.clip(gaussian_filter((d & inner).astype(np.float32), 4), 0, 1)[..., None]
    out = base.copy()
    out[y0:y1, x0:x1] = b * (1 - m) + p * m
    return np.clip(out + .5, 0, 255).astype(np.uint8), float(d.mean())


def main():
    src, pat, out = (Path(p) for p in sys.argv[1:4])
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    load = lambda p: np.asarray(Image.open(p).convert("RGB"), np.float32)
    for p in sorted(src.glob("f_*.png")):
        q = pat / f"patch_{re.search(r'[0-9]+', p.name)[0]}.png"
        if q.exists():
            im, part = paste(load(p), load(q), [int(v) for v in q.with_suffix(".txt").read_text().split()])
            Image.fromarray(im).save(out / p.name, compress_level=3)
            print(p.name, f"changed {part:.0%} of the area")
            n += 1
        elif src.resolve() != out.resolve():
            shutil.copy(p, out / p.name)
    print(f"{n} frames patched")


if __name__ == "__main__":
    main()
