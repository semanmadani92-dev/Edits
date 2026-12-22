"""Sound effects of the sword fight: real recordings (sounds/*.flac, all CC0) placed from the solved motion.

    python fight_sound.py fight_sfx.wav        # 48 kHz stereo, starts with the first fight frame
"""
import sys
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

import fight_motion as fm

SR = 48000
rng = np.random.default_rng(5)
DIR = Path(__file__).parent / "sounds"


def filt(x, f, kind, order=2):
    return sosfilt(butter(order, f, kind, fs=SR, output="sos"), x)


def loud(x, ms):
    n = int(ms * SR / 1000)
    return np.sqrt(np.convolve(x ** 2, np.ones(n) / n, "same") + 1e-12)


def smp(name, pitch=1.0, lp=None, hp=None):
    """A recording at a common loudness; pitch below 1 = slower and heavier. Returns samples and the moment of the hit in it."""
    x = sf.read(DIR / f"{name}.flac")[0]
    if pitch != 1:
        a, b = 200, int(round(200 * pitch))
        g = gcd(a, b)
        x = resample_poly(x, a // g, b // g)
    x = filt(x, hp, "highpass") if hp else x
    x = filt(x, lp, "lowpass") if lp else x
    x = x / loud(x, 40).max() * .2
    e = loud(x, 4)
    return x, (int(np.argmax(e > .4 * e.max())), int(np.argmax(loud(x, 30))))


def main(out):
    D = fm.solve()
    N = int((fm.DUR + 1.5) * SR)
    dry, far = np.zeros((2, N)), np.zeros((2, N))

    def put(t, name, gain, pan=0.0, pitch=1.0, at="hit", room=1.0, **kw):
        x, (hit, top) = smp(name, pitch, **kw)
        i = int(t * SR) - (hit if at == "hit" else top)
        x = x * gain
        if i < 0:
            x, i = x[-i:], 0
        x = x[:N - i]
        p = (np.clip(pan, -1, 1) + 1) * np.pi / 4
        s = np.stack([x * np.cos(p), x * np.sin(p)]) * 1.41
        dry[:, i:i + len(x)] += s
        far[:, i:i + len(x)] += s * room

    B = lambda t: float(D["to_new"](t))
    hits = [c for c in D["contacts"] if c["kind"] == "blade"]
    # every clash: one big blade hit, one ringing blade, one bright edge, and a little weight underneath. Never the same three twice.
    sets = [("hit1", "ring1", "bright2", 1.35), ("hit2", "ring5", "bright1", .82), ("hit3", "ring2", "bright6", .86), ("hit4", "ring6", "bright3", .74), ("hit5", "ring4", "bright5", .78), ("hit6", "ring3", "bright4", 1.0)]
    for c, (h, r, b, g), pan in zip(hits, sets, (-.12, .15, -.18, .20, -.10, 0)):
        put(c["t"], h, 1.55 * g, pan, .94)
        put(c["t"], r, .85 * g, pan + .15, .97)
        put(c["t"], b, .60 * g, pan - .15, 1.0, hp=900)
        put(c["t"], "earth", .75 * g, 0, .9, room=.2, lp=170)
    # blades through the air: the loudest part of the swing comes just before the hit
    for t, name, g, pan, pitch in ((8.30, "whoosh1", .55, -.3, .95), (9.63, "swish3", .42, -.4, .95), (11.63, "whoosh4", .85, -.1, .92), (12.63, "swish1", .40, .3, 1), (13.63, "swish4", .42, -.3, 1),
                                   (14.96, "whoosh5", .70, -.3, .95), (18.95, "whoosh1", .8, 0, .85), (19.62, "swish2", .55, .3, .98), (20.95, "whoosh3", .70, .2, .95)):
        put(t - .17, name, .45 * g, pan, pitch, at="top")
    for t, g in ((11.45, .28), (14.80, .22), (18.55, .28)):
        put(t, "cloth2" if t > 12 else "cloth1", g, -.2, .95, at="top", lp=5000)
    # the sword lock: one long scrape, with the blades biting as they are pushed about
    a, b = B(14.95), B(16.78)
    x, _ = smp("scrape", .78, hp=140, lp=7500)
    n = int((b - a - .10) * SR)
    x = x[int(.26 * SR):][:n]
    k = np.arange(len(x)) / len(x)
    x = x / np.sqrt(loud(x, 120) * loud(x, 120).max()) * .16  # even it out
    x = x * (.55 + .45 * k) * np.minimum(1, k / .06) * np.minimum(1, (1 - k) / .04)
    i = int((a + .10) * SR)
    dry[:, i:i + len(x)] += x * .62
    far[:, i:i + len(x)] += x * .62
    for t, name, g, pan in ((15.42, "grind1", .42, -.1), (15.86, "grind3", .38, .15), (16.30, "grind2", .46, -.05), (16.72, "grind4", .56, .1)):
        put(t, name, g, pan, .80, at="top", lp=9000)
    for t in (15.25, 15.70, 16.12, 16.55):  # plates shifting under the strain
        put(t, f"gear{(1, 5, 6, 3)[int(t * 2) % 4]}", .30, rng.uniform(-.2, .2), .9)
    put(b, "slide", .75, .05, 1.0)
    put(b, "bright6", .55, -.1, .97)
    put(b + .06, "swish5", .35, .2)
    # his sword leaves the ground; ours leaves the scabbard
    put(B(3.25), "pull", .34, 0, .92, at="top", lp=7000)
    put(B(3.25), "gear3", .22, 0)
    put(B(4.60), "draw", .95, .18, .97, at="top")
    # the miss: his sword goes into the earth
    g = [c["t"] for c in D["contacts"] if c["kind"] == "ground"][0]
    put(g, "crash", 1.5, 0, .92, room=.5, lp=3200)
    put(g, "earth", 2.4, 0, .80, room=.4, lp=1400)
    put(g, "hit4", .85, .05, .80, lp=4500)
    # our two cuts into his armour
    for c, p, s, w in zip([c for c in D["contacts"] if c["kind"] == "armour"], (("plate1", "plate3"), ("plate2", "plate4")), ("gear4", "gear1"), (1.35, 1.15)):
        put(c["t"], p[0], 1.15 * w, .05, .88)
        put(c["t"], p[1], .80 * w, -.05, .80)
        put(c["t"], "hit2" if s == "gear4" else "hit5", .62 * w, .1, 1.04)
        put(c["t"], "earth", 1.0 * w, 0, .9, room=.2, lp=190)
        put(c["t"] + .09, s, .60 * w, -.1, .95)
        put(c["t"] + .02, "clatter", .32 * w, .1, 1.0, at="top")
    # footsteps in chainmail: his walk towards us (louder as he comes), his steps in the fight, and ours, softer
    sub = fm.FPS * fm.SUB
    cam = D["parts"]["cam"][0]
    turn = {"L": 0, "R": 0}

    def step(t, side, gain, pan, pitch=.95, **kw):
        k = 5 if side == "L" else 4
        put(t, f"step{side}{turn[side] % k + 1}", gain, pan, pitch * rng.uniform(.97, 1.03), at="top", **kw)
        turn[side] += 1

    gear = 0
    for s in "RL":
        p, _ = D["parts"]["E_foot" + s]
        h = np.linalg.norm(np.gradient(p, 1 / sub, axis=0)[:, :2], axis=1)
        still = h < .35
        for i in range(int(3.8 * sub), int(8.0 * sub)):
            if still[i] and not still[i - 1] and (h[max(0, i - 25):i] > .8).any():
                q = float(np.clip(2.2 / np.linalg.norm(p[i] - cam[i]), .16, 1))
                step(i / sub, s, .62 * q, 0, .90, lp=3000 + 9000 * q)
                gear += 1
                put(i / sub + .05, f"gear{(1, 5, 6, 4, 3)[gear % 5]}", .22 * q, 0, .92, lp=2500 + 8000 * q)
    last = -1
    for t, s, p in D["steps"]:
        if t > 8 and t - last > .16:
            step(t, "L" if s > 0 else "R", .50, -.15 * s, .90)
            last = t
            gear += 1
            if gear % 2:
                put(t + .06, f"gear{(1, 5, 6, 4, 3)[gear % 5]}", .20, -.1 * s, .95)
    e = cam[:, :2]
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(e, axis=0), axis=1))]
    for k in range(1, int(dist[-1] / .72)):
        i = int(np.searchsorted(dist, k * .72))
        step(i / sub, "LR"[k % 2], .30, .15 * (-1) ** k, 1.0, lp=6000)
    # down on one knee: weight, plates, and the point of the sword in the ground
    k = B(21.35)
    put(k, "earth", .95, 0, .95, lp=900)
    put(k, "gear4", .75, -.1, .9)
    put(k + .10, "clatter", .55, .1, .95, at="top")
    put(k + .34, "gear1", .45, .15, .95)
    put(k + .36, "pull", .22, .1, .85, at="top", lp=4000)
    # open air: a short, soft tail
    n = int(1.1 * SR)
    ir = np.stack([filt(rng.standard_normal(n) * np.exp(-np.arange(n) / SR / .20), [220, 4200], "bandpass") for _ in range(2)])
    ir /= np.sqrt((ir ** 2).sum(1, keepdims=True))
    y = dry + .13 * np.stack([fftconvolve(a, b)[:N] for a, b in zip(far, ir)])
    # bring the body of the sounds up and hold the sharp peaks down (looks 3 ms ahead, lets go over 90 ms)
    y *= 9.5 * .2 / np.sqrt(np.sort(loud(y.mean(0), 50)[::480] ** 2)[-60:].mean())
    e = np.abs(y).max(0)
    e = np.array([m.max() for m in np.lib.stride_tricks.sliding_window_view(np.pad(e, (144, 144)), 289)[::48]])
    g, k = np.ones(len(e)), np.exp(-1 / 90)
    env = 0.
    for i, v in enumerate(e):
        env = max(v, env * k)
        g[i] = min(1, (env / .30) ** -.45) if env > .30 else 1
    y *= np.interp(np.arange(N), np.arange(len(g)) * 48, g)
    y = np.where(np.abs(y) > .65, np.sign(y) * (.65 + .32 * np.tanh((np.abs(y) - .65) / .32)), y)
    # wind over the meadow (left and right from different moments of the recording)
    w = filt(filt(sf.read(DIR / "wind.flac")[0], 5000, "lowpass", 1), 90, "highpass")
    w = np.stack([w[:N], w[4 * SR:4 * SR + N]])
    w = w / np.sqrt((w ** 2).mean()) * .012
    t = np.arange(w.shape[1]) / SR
    y[:, :w.shape[1]] += w * np.minimum(1, t / 1.5) * (1 + .8 * np.clip((t - 21) / 4, 0, 1))
    y[:, -int(1.5 * SR):] *= np.linspace(1, 0, int(1.5 * SR))
    sf.write(out, y.T, SR, subtype="PCM_24")
    print(out, "peak", np.abs(y).max().round(2), "rms", np.sqrt((y ** 2).mean()).round(3))


if __name__ == "__main__":
    main(sys.argv[1])
