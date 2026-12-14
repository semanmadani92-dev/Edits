#!/usr/bin/env python3
"""Paint weathered words onto the ground of a landscape image, as if carved/painted
into the terrain long ago: ground perspective, eroded strokes, scratches, shaded by the
terrain underneath.

    python paint_words.py painting.jpg out.png --text "FOUL|TARNISHED" \
        [--center 0.5,0.79] [--width 0.26] [--tilt 0.8] [--seed 3] [--mask-out words_alpha.png]

"|" starts a new line (the first line is drawn smaller, further back on the ground).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = Path(__file__).parent / "fonts" / "Cinzel.ttf"


def font(size, weight="Black"):
    f = ImageFont.truetype(str(FONT), size)
    try:
        f.set_variation_by_name(weight)
    except Exception:  # noqa: BLE001
        pass
    return f


def text_mask(lines, width_px):
    """White-on-black mask of the stacked lines; last line spans width_px."""
    big = 400
    rows = []
    for i, ln in enumerate(lines):
        scale = 1.0 if i == len(lines) - 1 else 0.62
        f = font(int(big * scale))
        x0, y0, x1, y1 = f.getbbox(ln)
        im = Image.new("L", (x1 - x0 + 40, y1 - y0 + 40), 0)
        ImageDraw.Draw(im).text((20 - x0, 20 - y0), ln, font=f, fill=255)
        rows.append(np.array(im))
    gap = int(big * 0.18)
    W = max(r.shape[1] for r in rows)
    H = sum(r.shape[0] for r in rows) + gap * (len(rows) - 1)
    m = np.zeros((H, W), np.uint8)
    y = 0
    for r in rows:
        x = (W - r.shape[1]) // 2
        m[y:y + r.shape[0], x:x + r.shape[1]] = r
        y += r.shape[0] + gap
    k = width_px / rows[-1].shape[1]
    return cv2.resize(m, None, fx=k, fy=k, interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def noise(h, w, rng, octaves=((6, 1.0), (20, 0.55), (70, 0.3), (220, 0.18))):
    n = np.zeros((h, w), np.float32)
    tot = 0
    for cells, amp in octaves:
        g = rng.random((max(2, int(cells * h / w)), cells)).astype(np.float32)
        n += amp * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp
    return n / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--text", default="FOUL|TARNISHED")
    ap.add_argument("--center", default="0.5,0.775", help="where the words sit (fractions of width,height)")
    ap.add_argument("--width", type=float, default=0.19, help="width of the longest line, fraction of image width")
    ap.add_argument("--tilt", type=float, default=0.8, help="ground perspective: top edge width / bottom edge width")
    ap.add_argument("--squash", type=float, default=0.8, help="vertical squash of lettering lying on the ground")
    ap.add_argument("--wear", type=float, default=0.5, help="0 = clean, 1 = mostly eroded")
    ap.add_argument("--color", default="214,192,146")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--mask-out", help="also save the final word alpha (for reveal effects)")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    img = cv2.imread(a.image).astype(np.float32) / 255
    H, W = img.shape[:2]
    cx, cy = (float(v) for v in a.center.split(","))

    m = text_mask(a.text.split("|"), int(a.width * W))
    m = cv2.resize(m, (m.shape[1], int(m.shape[0] * a.squash)), interpolation=cv2.INTER_AREA)
    h, w = m.shape
    # ground perspective: narrower at the top (further away)
    pad = int(w * 0.1)
    m = cv2.copyMakeBorder(m, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    hh, ww = m.shape
    inset = (1 - a.tilt) / 2 * ww
    src = np.float32([[0, 0], [ww, 0], [ww, hh], [0, hh]])
    dst = np.float32([[inset, 0], [ww - inset, 0], [ww, hh], [0, hh]])
    m = cv2.warpPerspective(m, cv2.getPerspectiveTransform(src, dst), (ww, hh), flags=cv2.INTER_LINEAR)

    # --- wear: rough edges, erosion patches, chips and scratches
    n1 = noise(hh, ww, rng)
    n2 = noise(hh, ww, rng, ((40, 1.0), (140, 0.6), (400, 0.4)))
    edge = cv2.GaussianBlur(m, (0, 0), max(1.0, ww / 900))
    m = np.clip((edge - 0.5 + (n2 - 0.5) * 0.55) * 6 + 0.5, 0, 1)            # crumbling outline
    erode = np.clip((n1 - a.wear * 0.75) * 5, 0, 1)                               # big faded patches
    pits = (rng.random((hh, ww)) < 0.0012).astype(np.float32)
    pits = cv2.GaussianBlur(cv2.dilate(pits, np.ones((2, 2), np.uint8)), (0, 0), 1.6)
    chips = 1 - np.clip(pits * 6, 0, 0.85)                                         # soft worn pits
    scratches = np.ones((hh, ww), np.float32)
    for _ in range(int(40 * ww / 600)):
        x0, y0 = rng.integers(0, ww), rng.integers(0, hh)
        ang, ln = rng.uniform(-0.5, 0.5), rng.uniform(0.05, 0.3) * ww
        x1, y1 = int(x0 + np.cos(ang) * ln), int(y0 + np.sin(ang) * ln)
        cv2.line(scratches, (int(x0), int(y0)), (x1, y1), float(rng.uniform(0.0, 0.5)), 1, cv2.LINE_AA)
    alpha = m * (0.4 + 0.6 * erode) * chips * scratches
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.7) * 0.92

    # --- place on the image
    x0 = int(cx * W - ww / 2)
    y0 = int(cy * H - hh / 2)
    A = np.zeros((H, W), np.float32)
    ys, xs = max(0, y0), max(0, x0)
    ye, xe = min(H, y0 + hh), min(W, x0 + ww)
    A[ys:ye, xs:xe] = alpha[ys - y0:ye - y0, xs - x0:xe - x0]

    # shade the paint by the terrain under it, so it sits *in* the scene
    lum = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), 6)[..., None]
    col = np.array([float(c) for c in a.color.split(",")][::-1], np.float32)[None, None] / 255
    grain = noise(H, W, rng, ((300, 1.0), (900, 0.7)))[..., None]
    paint = col * (0.45 + 0.9 * lum) * (0.8 + 0.35 * grain)
    paint = np.clip(paint + img * 0.25, 0, 1)                                      # pick up the scene's tint
    # carved look: dark lip below/right of each stroke
    lip = np.clip(np.roll(np.roll(A, 3, 0), 2, 1) - A, 0, 1)[..., None]
    out = img * (1 - 0.45 * lip)
    out = out * (1 - A[..., None]) + paint * A[..., None]
    cv2.imwrite(a.out, np.clip(out * 255, 0, 255).astype(np.uint8))
    if a.mask_out:
        cv2.imwrite(a.mask_out, np.clip(A * 255, 0, 255).astype(np.uint8))
    print("wrote", a.out, f"words box x {x0}-{x0 + ww}  y {y0}-{y0 + hh}")


if __name__ == "__main__":
    main()
