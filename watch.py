#!/usr/bin/env python3
"""watch.py: "watch" a video so an AI (or you) can study how an edit is made.

Produces, in an output folder:
  report.md      timeline: every cut, shot lengths, cuts-on-beat %, BPM, flashes, shake,
                 zoom punches, brightness/colour per shot, pacing per section
  shots.jpg      one frame from the middle of every shot, labelled with its time
  moments/*.jpg  frame-by-frame strips around the biggest moments (the drop, flashes)
  frames/*.jpg   a frame every N seconds (default 1) to look through

    python watch.py reel.mp4                 # -> watch_reel/
    python watch.py reel.mp4 --every 0.5 --out study/
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np


def read_frames(path, fps=15, width=270):
    """Decode at a fixed low rate/size (enough to detect cuts, flashes and motion)."""
    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w0, h0 = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    step = max(1, round(src_fps / fps))
    frames, times, i = [], [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            ok, f = cap.retrieve()
            if not ok:
                break
            h = int(f.shape[0] * width / f.shape[1])
            frames.append(cv2.resize(f, (width, h), interpolation=cv2.INTER_AREA))
            times.append(i / src_fps)
        i += 1
    cap.release()
    return frames, np.array(times), src_fps, n_src / src_fps if n_src else (times[-1] if times else 0), (int(w0), int(h0))


def hist(f):
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [16, 8, 8], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(h, h).flatten()


def detect_cuts(frames, times, thresh=0.45):
    hs = [hist(f) for f in frames]
    d = np.array([0.0] + [cv2.compareHist(hs[i - 1], hs[i], cv2.HISTCMP_BHATTACHARYYA) for i in range(1, len(hs))])
    # adaptive: a cut is a spike well above the local level
    med = np.array([np.median(d[max(0, i - 8):i + 8]) for i in range(len(d))])
    cut_idx = [i for i in range(1, len(d)) if d[i] > max(thresh, med[i] * 3) and d[i] >= d[max(0, i - 1)] and d[i] >= d[min(len(d) - 1, i + 1)]]
    out = []
    for i in cut_idx:
        if not out or times[i] - times[out[-1]] > 0.12:
            out.append(i)
    return [float(times[i]) for i in out], d


def motion(frames):
    """Per-frame global shift (shake) and scale change (zoom) between consecutive frames."""
    shifts, scales = [0.0], [0.0]
    prev = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY).astype(np.float32)
    win = cv2.createHanningWindow(prev.shape[::-1], cv2.CV_32F)
    for f in frames[1:]:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        (dx, dy), _ = cv2.phaseCorrelate(prev, g, win)
        shifts.append(float(np.hypot(dx, dy)))
        # zoom: compare log-polar magnitude spectra (scale shows up as a shift along log-r)
        try:
            c = (g.shape[1] / 2, g.shape[0] / 2)
            M = g.shape[1] / np.log(g.shape[1] / 2)
            lp1 = cv2.logPolar(prev, c, M, cv2.INTER_LINEAR)
            lp2 = cv2.logPolar(g, c, M, cv2.INTER_LINEAR)
            (sx, _), _ = cv2.phaseCorrelate(lp1, lp2)
            scales.append(float(np.exp(sx / M) - 1))
        except Exception:  # noqa: BLE001
            scales.append(0.0)
        prev = g
    return np.array(shifts), np.array(scales)


def audio_beats(path):
    """BPM + beat times from the video's soundtrack (None if no audio)."""
    try:
        import librosa
    except ImportError:
        return None, np.array([])
    wav = Path(path).with_suffix(".watch_tmp.wav")
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-vn", "-ac", "1", "-ar", "22050", str(wav)],
                       capture_output=True)
    if r.returncode or not wav.exists() or wav.stat().st_size < 10000:
        wav.unlink(missing_ok=True)
        return None, np.array([])
    y, sr = librosa.load(str(wav), sr=22050)
    wav.unlink(missing_ok=True)
    tempo, fr = librosa.beat.beat_track(y=y, sr=sr, trim=False)
    return float(np.atleast_1d(tempo)[0]), librosa.frames_to_time(fr, sr=sr)


def label(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (len(text) * 9 + 6, 20), (0, 0, 0), -1)
    cv2.putText(img, text, (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    return img


def grid(imgs, cols):
    h, w = imgs[0].shape[:2]
    imgs = [cv2.resize(i, (w, h)) for i in imgs]
    while len(imgs) % cols:
        imgs.append(np.zeros_like(imgs[0]))
    return np.vstack([np.hstack(imgs[i:i + cols]) for i in range(0, len(imgs), cols)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out")
    ap.add_argument("--every", type=float, default=1.0, help="save a frame every N seconds")
    a = ap.parse_args()
    out = Path(a.out or f"watch_{Path(a.video).stem}")
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "moments").mkdir(exist_ok=True)

    frames, times, src_fps, dur, (W, H) = read_frames(a.video)
    if not frames:
        raise SystemExit("could not read any frames")
    cuts, diff = detect_cuts(frames, times)
    shifts, scales = motion(frames)
    lum = np.array([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).mean() for f in frames])
    sat = np.array([cv2.cvtColor(f, cv2.COLOR_BGR2HSV)[..., 1].mean() for f in frames])
    flashes = [float(times[i]) for i in range(1, len(lum) - 1)
               if lum[i] > 200 or (lum[i] - lum[i - 1] > 45 and lum[i] > lum[i + 1])]
    bpm, beats = audio_beats(a.video)

    bounds = [0.0] + cuts + [dur]
    shots = []
    for k in range(len(bounds) - 1):
        t0, t1 = bounds[k], bounds[k + 1]
        m = (times >= t0) & (times < t1)
        idx = np.where(m)[0]
        if not len(idx):
            continue
        mid = idx[len(idx) // 2]
        shots.append(dict(n=len(shots) + 1, start=round(t0, 2), length=round(t1 - t0, 2),
                          brightness=int(lum[idx].mean()), saturation=int(sat[idx].mean()),
                          shake=round(float(np.percentile(shifts[idx], 90)), 2),
                          zoom=round(float(scales[idx].sum()), 3), frame=int(mid)))

    on_beat = None
    if len(beats) and cuts:
        P = float(np.median(np.diff(beats))) if len(beats) > 1 else 0.5
        tol = min(0.09, P * 0.2)
        on_beat = sum(1 for c in cuts if np.min(np.abs(beats - c)) <= tol) / len(cuts)

    # --- images
    sheet = [label(frames[s["frame"]], f"#{s['n']} {s['start']:.2f}s") for s in shots]
    cv2.imwrite(str(out / "shots.jpg"), grid(sheet, 6 if H > W else 4))
    t = 0.0
    while t < dur:
        i = int(np.argmin(np.abs(times - t)))
        cv2.imwrite(str(out / "frames" / f"{t:07.2f}s.jpg"), frames[i])
        t += a.every
    # biggest moments: largest cut-to-cut pacing change + brightest flashes
    lens = [s["length"] for s in shots]
    key = []
    if len(lens) > 4:
        ch = [np.mean(lens[max(0, i - 4):i]) / max(0.05, np.mean(lens[i:i + 4])) for i in range(1, len(lens))]
        key.append(("pace_change", shots[int(np.argmax(ch)) + 1]["start"]))
    key += [("flash", f) for f in flashes[:3]]
    for name, tk in key:
        i = int(np.argmin(np.abs(times - tk)))
        strip = [label(frames[j], f"{times[j]:.2f}s") for j in range(max(0, i - 4), min(len(frames), i + 8))]
        cv2.imwrite(str(out / "moments" / f"{name}_{tk:.2f}s.jpg"), grid(strip, 6))

    # --- report
    L = [f"# Watch report: {Path(a.video).name}", "",
         f"- Length {dur:.1f}s, {W}x{H} ({'vertical' if H > W else 'horizontal'}), {src_fps:.0f} fps",
         f"- **{len(shots)} shots**, average {np.mean(lens):.2f}s, fastest {min(lens):.2f}s, longest {max(lens):.2f}s",
         f"- Music: {f'~{bpm:.0f} BPM, {len(beats)} beats' if bpm else 'no audio found'}"
         + (f"; **{on_beat:.0%} of cuts land on a beat**" if on_beat is not None else ""),
         f"- Flashes (white/bright hits): {len(flashes)} at " + ", ".join(f"{f:.2f}s" for f in flashes[:15]),
         f"- Shake: strongest shots " + ", ".join(f"#{s['n']}" for s in sorted(shots, key=lambda s: -s['shake'])[:5]),
         "", "## Pacing (cuts per 5 s)", ""]
    for t0 in np.arange(0, dur, 5):
        c = sum(1 for c in cuts if t0 <= c < t0 + 5)
        L.append(f"{t0:5.0f}s  {'█' * c} {c}")
    L += ["", "## Shots", "", "| # | start | length | brightness | saturation | shake | zoom |", "|---|---|---|---|---|---|---|"]
    for s in shots:
        L.append(f"| {s['n']} | {s['start']:.2f} | {s['length']:.2f} | {s['brightness']} | {s['saturation']} | {s['shake']} | {s['zoom']:+.3f} |")
    (out / "report.md").write_text("\n".join(L) + "\n")
    (out / "shots.json").write_text(json.dumps(dict(cuts=cuts, beats=[float(b) for b in beats], bpm=bpm,
                                                    flashes=flashes, shots=shots), indent=1))
    print("\n".join(L[:8]))
    print(f"\n-> {out}/report.md, shots.jpg, moments/, frames/")


if __name__ == "__main__":
    main()
