"""Cut the recordings of the ride (all CC0, see ../SOURCES.md):   RAW_DIR=... python cut.py   (RAW_DIR holds <id>.wav, 48 kHz mono)"""
import os
from pathlib import Path

import numpy as np
import soundfile as sf

RAW, HERE = Path(os.environ["RAW_DIR"]), Path(__file__).parent
CUTS = {"whinny": (437110, 10.55, 12.75), "snort1": (475483, 0, .7), "snort2": (628978, 1.05, 2.1), "saddle": (481831, .85, 4.5),
        "jingle": (675421, .3, 10.8), "grass": (479704, 2.6, 8.4), "frogs": (828795, 14, 22), "desert": (675710, 4, 12),
        "birds": (663494, 5.5, 14.5), "arctic": (117136, 8, 16), "spirit": (675369, .1, 5.6), "gust1": (459981, 2.6, 5.2), "gust2": (459981, 8.4, 11.6)}
# single hoof beats of one gallop (165532): the clearest ones, each up to the next beat
HOOF = [.59, .73, 1.12, 1.26, 1.50, 1.66, 1.98, 2.17, 2.43, 2.58, 2.90, 3.04, 3.38, 3.52, 3.85, 4.00, 4.33, 4.46, 4.80, 4.85]


def fade(x, a=.004, b=.03, sr=48000):
    x = x.copy()
    a, b = max(1, int(a * sr)), max(1, int(b * sr))
    x[:a] *= np.linspace(0, 1, a)
    x[-b:] *= np.linspace(1, 0, b)
    return x


for n, (i, a, b) in CUTS.items():
    x, sr = sf.read(RAW / f"{i}.wav")
    x = x[int(a * sr):int(b * sr)]
    sf.write(HERE / f"{n}.flac", fade(x / np.abs(x).max() * .7, .02, .06), sr)
x, sr = sf.read(RAW / "165532.wav")
for k, t in enumerate(HOOF, 1):
    y = x[int((t - .022) * sr):int((t + .115) * sr)]
    sf.write(HERE / f"hoof{k}.flac", fade(y / np.abs(y).max() * .7, .003, .05), sr)
