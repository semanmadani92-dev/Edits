#!/usr/bin/env python3
"""Split a still into 3D-ready layers (for blender_shot.py).

  <out>/color.png     original image
  <out>/depth.png     16-bit relative depth (white = near), Depth Anything V2 Small
  <out>/mask.png      character cut-out mask (white = subject), rembg isnet-anime
  <out>/subject.png   RGBA character cut-out
  <out>/plate.png     background with the character painted out (so parallax never shows a ghost)

    python layers.py image.jpg out_dir/ [--max 1600]
Models live in models/ (see README): isnet-anime.onnx, depth_anything_v2_small.onnx
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODELS = Path(__file__).parent / "models"
_sess = {}


def session(name):
    if name not in _sess:
        _sess[name] = ort.InferenceSession(str(MODELS / name), providers=["CPUExecutionProvider"])
    return _sess[name]


def depth_map(img):
    """Relative inverse depth in 0..1 (1 = nearest), same size as img."""
    h, w = img.shape[:2]
    s = 518 / max(h, w)
    nh, nw = max(14, int(round(h * s / 14)) * 14), max(14, int(round(w * s / 14)) * 14)
    x = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (nw, nh), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
    x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    out = session("depth_anything_v2_small.onnx").run(None, {"pixel_values": x.transpose(2, 0, 1)[None].astype(np.float32)})[0]
    d = out.reshape(out.shape[-2], out.shape[-1])
    d = cv2.resize(d, (w, h), interpolation=cv2.INTER_CUBIC)
    lo, hi = np.percentile(d, 1), np.percentile(d, 99)
    return np.clip((d - lo) / (hi - lo + 1e-6), 0, 1)


def subject_mask(img):
    """Soft 0..1 mask of the main (drawn/anime) character."""
    h, w = img.shape[:2]
    x = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (1024, 1024), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    x = (x - [0.485, 0.456, 0.406]) / [1.0, 1.0, 1.0]
    m = session("isnet-anime.onnx").run(None, {"img": x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0, 0]
    m = (m - m.min()) / (m.max() - m.min() + 1e-6)
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip((m - 0.15) / 0.7, 0, 1)


def make_layers(src, out, max_side=1600):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(src))
    if img is None:
        raise SystemExit(f"cannot read {src}")
    s = min(1.0, max_side / max(img.shape[:2]))
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    d = depth_map(img)
    m = subject_mask(img)
    method = "isnet-anime"
    if (m > 0.5).mean() < 0.03 or (m > 0.5).mean() > 0.6:
        # the anime model found no clear character (common on dark / painterly frames):
        # fall back to "the nearest big thing" from the depth map
        lo, hi = np.percentile(d, 62), np.percentile(d, 90)
        m = np.clip((d - lo) / (hi - lo + 1e-6), 0, 1)
        m = cv2.GaussianBlur(m, (0, 0), 3)
        method = "depth"
    hard = (m > 0.5).astype(np.uint8)
    # keep only the biggest blob(s) so stray specks don't float in 3D
    n, lab, stats, _ = cv2.connectedComponentsWithStats(hard)
    if n > 1:
        keep = np.zeros_like(hard)
        areas = stats[1:, cv2.CC_STAT_AREA]
        for i in np.argsort(-areas)[:2]:
            if areas[i] > 0.01 * hard.size:
                keep[lab == i + 1] = 1
        m = m * cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 2)
    cover = float((m > 0.5).mean())
    # background plate: paint the subject out (dilated) so parallax reveals background, not the character
    dil = cv2.dilate((m > 0.2).astype(np.uint8) * 255, np.ones((25, 25), np.uint8))
    small = cv2.resize(img, None, fx=0.5, fy=0.5)
    plate = cv2.inpaint(small, cv2.resize(dil, (small.shape[1], small.shape[0])), 9, cv2.INPAINT_TELEA)
    plate = cv2.resize(plate, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC)
    plate = np.where(dil[..., None] > 0, plate, img)
    alpha = np.clip((m - 0.35) / 0.3, 0, 1)            # solid inside, feathered only at the edge
    rgba = np.dstack([img, (alpha * 255).astype(np.uint8)])
    cv2.imwrite(str(out / "color.png"), img)
    cv2.imwrite(str(out / "plate.png"), plate)
    cv2.imwrite(str(out / "subject.png"), rgba)
    cv2.imwrite(str(out / "mask.png"), (m * 255).astype(np.uint8))
    cv2.imwrite(str(out / "depth.png"), (d * 65535).astype(np.uint16))
    # subject depth (median depth under the mask) helps place the 3D word behind it
    sd = float(np.median(d[m > 0.5])) if cover > 0.001 else 0.6
    (out / "info.txt").write_text(f"w={img.shape[1]}\nh={img.shape[0]}\nsubject_cover={cover:.3f}\n"
                                  f"subject_depth={sd:.3f}\nmask_method={method}\n")
    return dict(w=img.shape[1], h=img.shape[0], cover=round(cover, 3), subject_depth=round(sd, 3), method=method)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--max", type=int, default=1600)
    a = ap.parse_args()
    print(make_layers(a.image, a.out, a.max))
