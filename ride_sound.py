"""Soundtrack of the ride: hooves placed from the solved motion, the sound of every place, and the music cut to the head turns.

    python ride_sound.py OUT.wav [SFX_ONLY.wav]        # 48 kHz stereo, starts with film frame 2552

Everything is CC0: recordings in sounds/ and sounds/ride/ (SOURCES.md), "Strength of the Titans" and "Witch Waltz" (music/).
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

import ride_motion as rm

SR, HERE = 48000, Path(__file__).resolve().parent
rng = np.random.default_rng(8)
BEAT, SRC = 4.3 / 6, .703                    # six beats from one head turn to the next; the song's own beat
TURN0 = rm.STOPS[0][1] + rm.TURN / 2         # the moment the first new place appears
HIT = 63                                     # this beat of the song (its strong hit) belongs to the last turn


def filt(x, f, kind, order=2):
    return sosfilt(butter(order, f, kind, fs=SR, output="sos"), x)


def read(name, pitch=1.0, lp=None, hp=None):
    x = sf.read(HERE / "sounds" / f"{name}.flac")[0]
    if pitch != 1:
        x = resample_poly(x, 200, int(round(200 * pitch)))
    x = filt(x, hp, "highpass") if hp else x
    return filt(x, lp, "lowpass") if lp else x


def level(x, ms=60):
    n = int(ms * SR / 1000)
    return np.sqrt(np.convolve(x ** 2, np.ones(n) / n, "same").max() + 1e-12)


def music(name, tempo=1.0):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(HERE / "music" / name), "-af", f"atempo={tempo}", "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True)
    return np.frombuffer(r.stdout, "f4").reshape(-1, 2).T.astype(float)


def main(out, only=None):
    D = rm.solve()
    t, T = D["t"], rm.DUR
    N = int(T * SR)
    ts = np.arange(N) / SR
    dry, far = np.zeros((2, N)), np.zeros((2, N))
    at = lambda v: np.interp(ts, t, v)
    v, run = at(D["v"]), at(D["run"])

    def put(when, x, gain, pan=0.0, room=.15, norm=True):
        x = x / level(x) * .2 * gain if norm else x * gain
        i = int(when * SR)
        if i < 0:
            x, i = x[-i:], 0
        x = x[:max(0, N - i)]
        p = (np.clip(pan, -1, 1) + 1) * np.pi / 4
        s = np.stack([x * np.cos(p), x * np.sin(p)]) * 1.41
        dry[:, i:i + len(x)] += s
        far[:, i:i + len(x)] += s * room

    # which place we are in, as smooth weights
    starts = [0.0] + [s[1] + rm.TURN / 2 for s in rm.STOPS] + [T + 9]
    names = ["plain"] + [s[0] for s in rm.STOPS]
    w = {n: np.clip((ts - a) / .30 + .5, 0, 1) * np.clip((b - ts) / .30 + .5, 0, 1) for n, a, b in zip(names, starts, starts[1:])}
    w["plain"] = np.maximum(w["plain"], (ts < 1).astype(float))
    here = lambda q: next(n for n, a, b in zip(names, starts, starts[1:]) if a <= q < b)

    # ---- hooves: three beats a stride at a gallop, four even ones at a walk
    ph = at(D["phase"])
    side, k = 0, 0
    for stride in range(int(ph[-1]) + 1):
        for j, (g3, g4) in enumerate(((.42, .02), (.58, .27), (.76, .52), (None, .77))):
            i4 = min(N - 1, int(np.searchsorted(ph, stride + g4)))
            fast = run[i4] > .75
            o = g3 if fast else g4
            if o is None or stride + o >= ph[-1]:
                continue
            i = int(np.searchsorted(ph, stride + o))
            r = run[i]
            if r < .06:
                continue
            q, pl = i / SR, here(i / SR)
            k += 1
            side = -side or 1
            g = (.50 + .50 * r) * (1.12 if j == 2 else .95) * rng.uniform(.88, 1.1)
            lp, body, top = {"plain": (5200, .7, 1), "swamp": (2600, .6, .8), "red": (9000, .75, 1), "gold": (5200, .7, 1), "snow": (1900, .8, .9), "vista": (5000, .7, 1)}[pl]
            put(q - .022, read(f"ride/hoof{rng.integers(1, 21)}", rng.uniform(.86, .98), lp=lp), .92 * g * top, .12 * side)
            put(q - .02, read(f"ride/hoof{rng.integers(1, 21)}", .55, lp=170), .85 * g * body, 0, .05)
            if pl == "swamp":                                          # wet ground: a slap of water with every step
                s = filt(rng.standard_normal(int(.16 * SR)), [500, 5200], "bandpass") * np.exp(-np.arange(int(.16 * SR)) / SR / .038) * np.minimum(1, np.arange(int(.16 * SR)) / 300)
                put(q, s, .26 * g, .2 * side)
            elif pl == "snow":                                         # and snow packs down
                s = filt(rng.standard_normal(int(.15 * SR)), [900, 3800], "bandpass") * (.35 + rng.random(int(.15 * SR)) ** 6) * np.hanning(int(.15 * SR))
                put(q - .02, s, .30 * g, .15 * side)
            elif pl in ("plain", "gold", "vista") and k % 2:
                put(q - .05, read(f"step{'LR'[k % 4 // 2]}{rng.integers(1, 5)}", .95, lp=6500), .22 * g, .2 * side)
    # bridle, tack and armour riding along
    x = read("ride/jingle", 1.0, hp=2600)
    x = np.tile(x / level(x) * .2, int(N / len(x)) + 2)[:N] * np.clip((run - .15) / .6, 0, 1) * .16
    dry += np.stack([x, np.roll(x, 700)])
    for q in np.arange(rm.GO + 1.2, 36, .92):
        put(q + rng.uniform(-.1, .1), read(f"gear{rng.integers(1, 7)}", .95), .13, rng.uniform(-.3, .3))

    # ---- the horse comes, we mount
    put(.30, read("ride/whinny", 1.0), .80, .75, .55)
    put(1.15, read("ride/spirit", .92, hp=300), .46, .45, .5)
    put(3.05, read("ride/snort1"), .50, .1, .2)
    for q, g in ((2.95, .30), (3.48, .34), (4.0, .34), (4.42, .30)):
        put(q, read(f"step{'LR'[int(q * 2) % 2]}{1 + int(q * 7) % 4}", .97, lp=7500), g, .1 * (-1) ** int(q * 2))
    put(4.62, read("gear2", 1.0), .36, -.15)
    put(4.95, read("gear5", .95), .34, .2)
    put(5.55, read("cloth2", .95, lp=6000), .32, 0)
    put(6.55 - 2.2, read("ride/saddle", 1.0), .62, 0)
    put(6.60, read("gear4", .92), .42, 0)
    put(rm.GO - .25, read("ride/snort2"), .55, 0, .2)
    put(35.9, read("ride/snort1", .95), .50, .05, .3)
    put(36.7, read("gear1", .95), .24, .1)
    put(37.6, read("ride/snort2", .92), .26, 0, .3)

    # ---- every turn of the head: a gust that carries the old place away
    for q0, (nme, q, sd) in enumerate(rm.STOPS):
        x = read("ride/gust1", 1.5, lp=5200)
        put(q + rm.TURN / 2 - int(np.argmax(np.abs(x))) / SR, x, .50, -.35 * sd, .25)
        x = read("whoosh6", .55, lp=2600)
        put(q + rm.TURN / 2 - int(np.argmax(np.abs(x))) / SR, x, .40, .35 * sd, .2)
        b = np.sin(2 * np.pi * np.cumsum(46 + 40 * np.exp(-np.arange(int(1.1 * SR)) / SR / .05)) / SR) * np.exp(-np.arange(int(1.1 * SR)) / SR / .30)
        put(q + rm.TURN / 2, b, .62 if q0 < 3 else .8, 0, 0)

    # open air
    n = int(1.6 * SR)
    ir = np.stack([filt(rng.standard_normal(n) * np.exp(-np.arange(n) / SR / .32), [200, 4000], "bandpass") for _ in range(2)])
    ir /= np.sqrt((ir ** 2).sum(1, keepdims=True))
    y = dry + .42 * np.stack([fftconvolve(a, b)[:N] for a, b in zip(far, ir)])

    # ---- the places themselves, and the wind of the ride in our ears
    def bed(name, gain, lp=None, hp=None, pitch=1.0):
        x = read(name, pitch, lp, hp)
        x = x / np.sqrt((x ** 2).mean())
        c = int(.4 * SR)
        loop = x[:-c].copy()
        loop[:c] = loop[:c] * np.linspace(0, 1, c) + x[-c:] * np.linspace(1, 0, c)
        L = np.tile(loop, int(N / len(loop)) + 2)
        return np.stack([L[:N], L[len(loop) // 2:len(loop) // 2 + N]]) * gain
    air = bed("wind", .010, 5000, 90) * (w["plain"] + .6 * w["gold"] + .3 * w["swamp"])
    air += bed("ride/frogs", .026, None, 250) * w["swamp"]
    air += bed("ride/desert", .015, 5000, 80) * w["red"]
    air += bed("ride/birds", .020, None, 700) * w["gold"]
    air += bed("ride/arctic", .022, 6500, 90) * w["snow"]
    air += bed("wind", .020, 4500, 70, .85) * w["vista"] * (1 + .5 * np.clip((ts - 33) / 3, 0, 1))
    speed = bed("ride/arctic", .020, 2200, 160, 1.15) * np.clip(v / 13, 0, 1) ** 1.6
    y += air + speed

    # ---- music: a soft waltz while we find the horse, then the song from the first jump to its last hit above the lake
    m = np.zeros((2, N))
    a = music("Witch Waltz.mp3")[:, int(.2 * SR):]
    n = int(7.6 * SR)
    m[:, :n] += a[:, :n] * .34 * np.clip(ts[:n] / 1.2, 0, 1) * np.clip((7.55 - ts[:n]) / 1.3, 0, 1)
    b = music("Strength of the Titans.mp3", SRC / BEAT)
    last = TURN0 + 4.3 * 4                                             # film time of beat HIT
    j = int((HIT * BEAT - (last - rm.GO) + .035) * SR)                        # where in the song the horse jumps off
    i = int(rm.GO * SR)
    seg = b[:, j:j + N - i]
    e = np.minimum(1, np.arange(seg.shape[1]) / SR / .05)
    m[:, i:i + seg.shape[1]] += seg * e * .64 * (1 + .22 * np.clip((ts[i:i + seg.shape[1]] - last) / .1, 0, 1))
    # the song makes room for the hooves for a moment after each turn, and rings out at the end
    end = np.clip((T - ts) / 1.1, 0, 1)
    mix = (y * 1.0 + m) * end
    peak = np.abs(mix).max()
    mix = np.where(np.abs(mix) > .60, np.sign(mix) * (.60 + .22 * np.tanh((np.abs(mix) - .60) / .22)), mix)
    sf.write(out, mix.T, SR, subtype="PCM_24")
    if only:
        sf.write(only, (y * end).T, SR, subtype="PCM_24")
    rms = lambda z: 20 * np.log10(np.sqrt((z ** 2).mean()) + 1e-9)
    print(f"peak before limiting {peak:.2f}")
    for nme, a_, b_ in zip(names, starts, starts[1:]):
        s = slice(int(a_ * SR), int(min(b_, T) * SR))
        print(f"{nme:6s} effects {rms(y[:, s]):.1f} dB  music {rms(m[:, s]):.1f} dB")


if __name__ == "__main__":
    main(*sys.argv[1:])
