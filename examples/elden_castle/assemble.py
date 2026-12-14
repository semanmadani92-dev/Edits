#!/usr/bin/env python3
"""Join the gothic-castle walk-through with the push into the final painting,
then add the title, voice lines and music.

    python examples/elden_castle/assemble.py CASTLE_FRAMES_DIR PAINTING.mp4 out.mp4 \
        [--song "music/Witch Waltz.mp3"] [--song-start 0] [--captions examples/elden_castle/castle_captions.json]

The painting clip should be rendered with blender_shot.py from the same image as --final
in gothic_castle.py. The cut into it is a bright "step into the painting" bloom: the
castle zooms + whites out while the painting clip fades in underneath.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from beatedit import radial_blur  # noqa: E402
from captions import Captions  # noqa: E402


def read_clip(path):
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            return out
        out.append(f)


def zoom(img, k):
    if k <= 1.0001:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 0, k)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", help="castle frames folder (f_####.png) or a video of the walk-through")
    ap.add_argument("painting")
    ap.add_argument("out")
    ap.add_argument("--song", default=str(ROOT / "music" / "Witch Waltz.mp3"))
    ap.add_argument("--song-start", type=float, default=0.0)
    ap.add_argument("--song-gain", type=float, default=0.85)
    ap.add_argument("--captions", default=str(ROOT / "examples" / "elden_castle" / "castle_captions.json"))
    ap.add_argument("--size", default="1080x1920")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--overlap", type=float, default=0.6, help="seconds of the bloom transition")
    ap.add_argument("--paint-zoom", type=float, default=1.0,
                    help="extra zoom on the painting clip so its first frame matches the castle's last")
    ap.add_argument("--crf", type=int, default=17)
    a = ap.parse_args()

    W, H = map(int, a.size.split("x"))
    fps = a.fps
    src = Path(a.frames)
    if src.is_dir():                       # a folder of f_####.png frames
        files = sorted(src.glob("f_*.png"))
        n_castle = len(files)
        castle_iter = (cv2.imread(str(f)) for f in files)
    else:                                  # or one video of the whole walk-through
        vcap = cv2.VideoCapture(str(src))
        n_castle = int(vcap.get(cv2.CAP_PROP_FRAME_COUNT))
        def _frames():
            while True:
                ok, fr = vcap.read()
                if not ok:
                    return
                yield fr
        castle_iter = _frames()
    castle = [None] * n_castle             # filled lazily, in order
    paint = read_clip(a.painting)
    ov = int(round(a.overlap * fps))
    n = len(castle) + len(paint) - ov
    dur = n / fps
    print(f"castle {len(castle)} + painting {len(paint)} - overlap {ov} = {n} frames ({dur:.2f}s)")

    cap = Captions(a.captions, W, H)
    vin, fc = cap.audio_args(music_input_index=1)
    fade_st = max(0.0, dur - 1.6)
    if fc:
        fc = fc.replace("[1:a]aformat", f"[1:a]volume={a.song_gain},aformat")
        fc += f";[aout]afade=t=in:d=0.15,afade=t=out:st={fade_st:.2f}:d=1.6[afinal]"
    else:
        fc = f"[1:a]volume={a.song_gain},afade=t=in:d=0.15,afade=t=out:st={fade_st:.2f}:d=1.6[afinal]"
    cmd = ["ffmpeg", "-y", "-v", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
           "-ss", str(a.song_start), "-t", f"{dur:.3f}", "-i", a.song, *vin,
           "-filter_complex", fc, "-map", "0:v", "-map", "[afinal]",
           "-c:v", "libx264", "-preset", "slow", "-crf", str(a.crf), "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", "-shortest", a.out]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def castle_frame(i):
        while castle[i] is None:
            k = next(j for j, v in enumerate(castle) if v is None)
            castle[k] = next(castle_iter)
            if k > 0:
                castle[k - 1] = False      # drop frames we're done with
        return castle[i]

    def up(img):
        return cv2.resize(img, (W, H), interpolation=cv2.INTER_LANCZOS4)

    # gentle vignette + fine grain so the upscaled render doesn't look plasticky
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    vig = (1 - 0.28 * np.clip(r - 0.45, 0, 1) ** 1.5)[..., None]
    rng = np.random.default_rng(7)

    t0 = len(castle) - ov  # first frame of the transition
    for i in range(n):
        t = i / fps
        if i < t0:
            f = up(castle_frame(i))
        else:
            p = (i - t0) / max(1, ov)                   # 0..1 through the transition (>1 after)
            j = i - t0
            pf = up(zoom(paint[j], a.paint_zoom))
            if p < 1:
                cf = up(castle_frame(i))
                cf = radial_blur(zoom(cf, 1 + 0.25 * smooth(p)), 0.12 * smooth(p), steps=6)
                mix = smooth((p - 0.25) / 0.6)
                f = cv2.addWeighted(cf, 1 - mix, pf, mix, 0)
                glow = np.sin(np.pi * min(1.0, p * 1.1)) ** 1.5    # bloom peaks mid-transition
                f = cv2.addWeighted(f, 1.0, cv2.GaussianBlur(f, (0, 0), 25), 0.9 * glow, 18 * glow)
            else:
                f = pf
                q = (i - t0 - ov) / max(1, len(paint) - ov)
                f = radial_blur(f, 0.05 * (1 - smooth(q * 3)), steps=5)
        f = cap.draw(f, t, "title")
        f = (f.astype(np.float32) * vig + rng.normal(0, 3.2, (H, W, 1)).astype(np.float32))
        end_fade = smooth((dur - t) / 0.7)
        f = np.clip(f * end_fade, 0, 255).astype(np.uint8)
        ff.stdin.write(f.tobytes())
    ff.stdin.close()
    ff.wait()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
