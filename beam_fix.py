#!/usr/bin/env python3
"""Take the pole-like sun-beam streaks off armour highlights out of finished frames.

A small, cheap render of the same frame is saved with and without the beam limit (render_fight.py --beam-pair).
The streaks are smooth, so their difference can be scaled up and added to the full-size frame.
    python3 beam_fix.py FRAMES_DIR PAIRS_DIR OUT_DIR [RAMP_START RAMP_END]
Between RAMP_START and RAMP_END the fix fades in, so the slightly darker sky does not pop.
"""
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), np.float32)


def fix(frame, raw, clean, weight=1.):
    size = (frame.shape[1], frame.shape[0])
    d = (clean - raw) * weight
    out = np.empty_like(frame)
    for c in range(3):
        im = Image.fromarray(d[..., c]).resize(size, Image.BICUBIC)
        out[..., c] = frame[..., c] + np.asarray(im)
    return np.clip(out + .5, 0, 255).astype(np.uint8)


def main():
    src, pairs, out = (Path(p) for p in sys.argv[1:4])
    ramp = [int(a) for a in sys.argv[4:6]]
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(src.glob("f_*.png")):
        k = re.search(r"\d+", p.name)[0]
        raw, clean = pairs / f"raw_{k}.png", pairs / f"f_{k}.png"
        if raw.exists() and clean.exists():
            t = min(max((int(k) - ramp[0]) / (ramp[1] - ramp[0]), 0), 1) if ramp else 1
            Image.fromarray(fix(load(p), load(raw), load(clean), t * t * (3 - 2 * t))).save(out / p.name, compress_level=3)
            n += 1
    print(f"{n} frames fixed")


if __name__ == "__main__":
    main()
