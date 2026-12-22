"""Cut the short pieces used by fight_sound.py out of the full recordings (all CC0, see SOURCES.md).
    python sounds/cut.py RAW_DIR
"""
import glob
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

SR = 48000
# name: (freesound id, start, end) in seconds
CUTS = {
    # single big blade hits, blade rings, hits that slide off
    "hit1": (481956, 41.40, 43.6), "hit2": (481956, 23.35, 25.2), "hit3": (481956, 14.19, 16.0), "hit4": (481956, .68, 2.4), "hit5": (481956, 46.49, 48.4), "hit6": (481956, 5.0, 6.6),
    "ring1": (481959, 40.89, 42.05), "ring2": (481959, 2.50, 4.6), "ring3": (481959, 26.85, 27.46), "ring4": (481959, 8.22, 8.84), "ring5": (481959, 5.29, 7.3), "ring6": (481959, 20.25, 22.0),
    "bright1": (481962, 2.07, 2.90), "bright2": (481962, 4.45, 5.6), "bright3": (481962, 12.94, 14.1), "bright4": (481962, 16.93, 18.4), "bright5": (481962, 18.87, 19.27), "bright6": (481962, 25.73, 26.5),
    "scrape": (481953, .42, 2.72), "grind1": (52199, 1.15, 1.85), "grind2": (52199, 2.15, 2.85), "grind3": (52199, 3.15, 3.95), "grind4": (52199, 4.15, 5.05), "slide": (342393, 0, 1.6),
    "draw": (481960, .72, 2.4), "pull": (481957, 25.45, 26.9),
    "whoosh1": (481954, 17.68, 18.45), "whoosh2": (481954, 9.87, 10.5), "whoosh3": (481954, 11.82, 12.5), "whoosh4": (481954, 5.84, 6.6), "whoosh5": (481954, 15.57, 16.3), "whoosh6": (481954, 13.73, 14.4),
    "swish1": (481951, 14.40, 15.0), "swish2": (481951, 4.60, 5.2), "swish3": (481951, 17.17, 17.8), "swish4": (481951, 19.91, 20.5), "swish5": (481951, 2.41, 3.0),
    "plate1": (1416, 0, .6), "plate2": (1420, 0, .6), "plate3": (1422, 0, .6), "plate4": (1417, 0, .6),
    "gear1": (545675, 1.95, 2.75), "gear2": (545675, 2.95, 3.8), "gear3": (545675, 4.2, 5.0), "gear4": (545675, 6.2, 7.0), "gear5": (545675, 7.7, 8.4), "gear6": (545675, 9.2, 10.0), "gear7": (545675, 13.45, 14.2),
    "clatter": (467120, 11.4, 13.1),
    "earth": (504626, .41, 1.6), "crash": (486263, 11.06, 13.0),
    "cloth1": (481930, 10.9, 11.9), "cloth2": (481930, 14.3, 15.2), "cloth3": (481930, 16.8, 17.7),
    "stepL1": (384900, 0, 2), "stepL2": (384899, 0, 2), "stepL3": (384898, 0, 2), "stepL4": (384902, 0, 2), "stepL5": (384901, 0, 2),
    "stepR1": (384894, 0, 2), "stepR2": (384895, 0, 2), "stepR3": (384896, 0, 2), "stepR4": (384897, 0, 2),
    "wind": (38976, 20, 56),
}


def main(raw):
    out = Path(__file__).parent
    for name, (k, a, b) in CUTS.items():
        f = glob.glob(f"{raw}/{k}_*")[0]
        sr = sf.info(f).samplerate
        x = sf.read(f, start=int(a * sr), stop=min(int(b * sr), sf.info(f).frames), always_2d=True)[0].mean(1)
        x = resample_poly(x, SR, sr) if sr != SR else x
        x = sosfiltfilt(butter(2, 30, "highpass", fs=SR, output="sos"), x)
        n = min(len(x) // 4, int(.12 * SR))
        x[:96] *= np.linspace(0, 1, 96)
        x[-n:] *= np.linspace(1, 0, n) ** 2
        sf.write(out / f"{name}.flac", x / np.abs(x).max() * .9, SR, subtype="PCM_16")
    print(len(CUTS), "pieces")


if __name__ == "__main__":
    main(sys.argv[1])
