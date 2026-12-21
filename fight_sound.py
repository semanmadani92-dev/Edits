"""Sound effects of the sword fight, synthesised from scratch and placed from the solved motion (no samples).

    python fight_sound.py fight_sfx.wav        # 48 kHz stereo, starts with the first fight frame
"""
import sys
import wave

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

import fight_motion as fm

SR = 48000
rng = np.random.default_rng(3)


def band(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, hi], "bandpass", fs=SR, output="sos"), x)


def low(x, f, order=2):
    return sosfilt(butter(order, f, "lowpass", fs=SR, output="sos"), x)


def modes(f0, ratios, decay, dur, bright=.6, spread=.006):
    """Struck metal: inharmonic partials, the high ones dying first, each split in two so it beats like a real blade."""
    t = np.arange(int(dur * SR)) / SR
    y = np.zeros_like(t)
    for k, r in enumerate(ratios):
        f = f0 * r * (1 + rng.normal() * spread)
        if f > 17000:
            continue
        a = bright ** k * rng.uniform(.6, 1.1)
        d = decay / (1 + .16 * k * r ** .35)
        for m in (1, 1 + rng.uniform(.0012, .004)):
            y += a * np.sin(2 * np.pi * f * m * t + rng.uniform(0, 6.28)) * np.exp(-t / d) * .5
    return y * np.minimum(1, t / .0006)


BAR = [1, 2.756, 5.404, 8.933, 13.34, 18.64]
PLATE = [1, 1.59, 2.14, 2.30, 2.65, 2.92, 3.16, 3.5, 3.6, 4.06, 4.6, 5.13]


def noise(dur):
    return rng.standard_normal(int(dur * SR))


def env(n, att, dec):
    t = np.arange(n) / SR
    return np.minimum(1, t / att) * np.exp(-np.maximum(t - att, 0) / dec)


def add(*xs):
    n = max(len(x) for x in xs)
    y = np.zeros(n)
    for x in xs:
        y[:len(x)] += x
    return y


def clash(p):
    f = rng.uniform(430, 560)
    n = noise(.25)
    return p * add(.85 * modes(f, BAR, .75, 2.2, .82), .6 * modes(f * 1.37, BAR, .50, 1.8, .84), .35 * modes(f * 3.1, PLATE, .22, .9, .86),
                   1.3 * band(n, 2500, 12000) * env(len(n), .0005, .012), .5 * band(n, 900, 3500) * env(len(n), .0008, .035),
                   .9 * np.sin(2 * np.pi * np.cumsum(60 + 90 * np.exp(-np.arange(int(.2 * SR)) / SR / .02)) / SR) * env(int(.2 * SR), .001, .05))


def armour(p):
    f = rng.uniform(150, 200)
    n = noise(.5)
    return p * add(1.0 * modes(f, PLATE, .16, .8, .90, .02), .55 * modes(f * 4.3, PLATE, .10, .5, .9, .02), .40 * modes(rng.uniform(600, 700), BAR, .45, 1.4, .8),
                   1.5 * band(n, 1200, 9000) * env(len(n), .0005, .022), 1.1 * low(n, 420) * env(len(n), .002, .07) * 2,
                   1.4 * np.sin(2 * np.pi * np.cumsum(45 + 80 * np.exp(-np.arange(int(.35 * SR)) / SR / .03)) / SR) * env(int(.35 * SR), .001, .10))


def whoosh(dur, top, p):
    """Air torn by a blade: band of noise whose pitch rises and falls with the swing."""
    n = int(dur * SR)
    x, t = rng.standard_normal(n), np.linspace(0, 1, n)
    shape = np.exp(-((t - .62) / .17) ** 2)
    y = sum(w * band(x, max(80, c * .6), c * 1.5) * np.exp(-((shape * top - c) / (top * .22)) ** 2) for c, w in [(top * k, 1 / (.4 + k)) for k in (.15, .3, .5, .75, 1.0)])
    return p * y * shape * 1.6


def grass(p):
    n = noise(.32)
    g = band(n, 700, 7000) * (rng.uniform(0, 1, len(n)) ** 6 * 2.2) * env(len(n), .02, .07)
    return p * add(g, .9 * low(noise(.2), 130) * env(int(.2 * SR), .003, .04) * 3)


def jingle(p):
    y = np.zeros(int(.5 * SR))
    for _ in range(5):
        i = int(rng.uniform(0, .10) * SR)
        m = modes(rng.uniform(900, 2600), PLATE, .05, .3, .8, .02) * rng.uniform(.2, .8)
        y[i:i + len(m)] += m[:len(y) - i]
    return p * y * .5


def main(out):
    D = fm.solve()
    N = int((fm.DUR + 1.5) * SR)
    L, Rr = np.zeros(N), np.zeros(N)

    def put(t, y, pan=0.0, lag=0.0):
        i = int((t - lag) * SR)
        if i < 0:
            y, i = y[-i:], 0
        y = y[:N - i]
        L[i:i + len(y)] += y * np.cos((pan + 1) * np.pi / 4) * 1.2
        Rr[i:i + len(y)] += y * np.sin((pan + 1) * np.pi / 4) * 1.2
    B = D["to_new"]
    for c in D["contacts"]:
        if c["kind"] == "blade":
            put(c["t"], clash(.62 * min(1.25, c["power"])), rng.uniform(-.25, .25))
        elif c["kind"] == "armour":
            put(c["t"], armour(.60 * c["power"]), .05)
    # swings: his (deeper) and ours
    for t, d, f, p, pan in ((8.12, .55, 1700, .50, -.3), (9.30, .5, 1900, .45, -.5), (10.66, .60, 2100, .95, -.1), (11.58, .5, 1900, .5, -.4), (12.66, .4, 2900, .35, .3), (13.55, .42, 2900, .38, -.3),
                            (14.78, .5, 1700, .5, -.3), (18.80, .62, 1600, .85, .0), (19.36, .40, 2800, .5, .3), (20.45, .5, 2500, .55, .2)):
        put(float(B(t)), whoosh(d, f, p), pan, lag=d * .62)
    # blades grinding in the bind
    a, b = float(B(14.95)), float(B(16.78))
    n = int((b - a) * SR)
    x = rng.standard_normal(n)
    t = np.arange(n) / SR
    rough = .45 + .55 * np.clip(low(rng.standard_normal(n), 14) * 22, -1, 1)
    gl = sum(band(x, f * .985, f * 1.015) * w for f, w in ((1130, 9), (1840, 8), (2710, 7), (3960, 6), (5600, 5))) * .22 + band(x, 2000, 9000) * .10
    put(a, gl * rough * np.minimum(1, t / .15) * np.minimum(1, (b - a - t) / .06) * .30)
    put(b, add(clash(.40), jingle(.6)))
    # his sword leaves the ground, ours leaves the scabbard
    d = int(.75 * SR)
    t = np.arange(d) / SR
    draw = sum(band(rng.standard_normal(d), f * .98, f * 1.02) * w for f, w in ((1500, 6), (2350, 6), (3600, 5), (5200, 4))) * (t / .75) ** 1.5
    put(float(B(4.0)), .30 * draw, .2)
    put(float(B(4.72)), .30 * modes(1180, BAR, 1.3, 3.2, .75), .15)
    put(float(B(3.25)), add(.18 * modes(620, BAR, 1.0, 2.2, .7), grass(.5)), 0)
    # the earth-shaking miss
    n = noise(1.2)
    boom = np.sin(2 * np.pi * np.cumsum(32 + 60 * np.exp(-np.arange(len(n)) / SR / .05)) / SR) * env(len(n), .002, .22)
    dirt = band(n, 300, 5000) * (rng.uniform(0, 1, len(n)) ** 5 * 2) * env(len(n), .01, .28)
    put([c["t"] for c in D["contacts"] if c["kind"] == "ground"][0], add(1.25 * boom, .75 * low(n, 260) * env(len(n), .002, .10) * 3, .6 * dirt, .22 * modes(300, BAR, .5, 1.5, .7)))
    # footsteps: his walk (heels of the clip), his fighting steps, and ours
    sub = fm.FPS * fm.SUB
    cam = D["parts"]["cam"][0]
    for s in "RL":
        p, T = D["parts"]["E_foot" + s]
        h = p[:, 2] - np.array([fm.ground_z(x, y) for x, y in p[::4, :2]]).repeat(4)[:len(p)]
        sp = np.linalg.norm(np.gradient(p, 1 / sub, axis=0)[:, :2], axis=1)
        still = sp < .35
        for i in range(int(3.8 * sub), int(8.0 * sub)):
            if still[i] and not still[i - 1] and (sp[max(0, i - 25):i] > .8).any():
                q = np.clip(2.2 / np.linalg.norm(p[i] - cam[i]), .15, 1)
                put(i / sub, add(grass(.8 * q), jingle(.75 * q), .5 * q * low(noise(.2), 90) * env(int(.2 * SR), .002, .05) * 4))
    for t, s, p in D["steps"]:
        if t > 8:
            put(t, add(grass(.42), jingle(.34)), -.15 * s)
    e = cam[:, :2]
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(e, axis=0), axis=1))]
    for k in range(1, int(dist[-1] / .62)):
        i = int(np.searchsorted(dist, k * .62))
        put(i / sub, add(grass(.34), jingle(.10)), .12 * (-1) ** k)
    # down on one knee: plates settle, the sword bites the ground
    k = float(B(21.35))
    put(k, add(.55 * low(noise(.4), 170) * env(int(.4 * SR), .003, .07) * 4, jingle(1.5), .5 * armour(.35)))
    put(k + .16, jingle(1.0), .2)
    put(k + .30, add(jingle(.7), .10 * modes(520, BAR, 1.2, 2.6, .7)), -.2)
    # embers: faint glass-like motes
    for _ in range(46):
        t = 22.3 + rng.beta(1.4, 1.5) * 6.4
        put(t, .016 * modes(rng.choice([1568, 1865, 2093, 2349, 2794, 3136, 3729]), [1, 2.0, 3.01], .5, 1.6, .4), rng.uniform(-.8, .8))
    y = np.stack([L, Rr])
    # open-air space: a short, dark tail
    ir = np.stack([rng.standard_normal(int(1.6 * SR)) * np.exp(-np.arange(int(1.6 * SR)) / SR / .30) for _ in range(2)])
    ir = np.stack([band(q, 180, 5200) for q in ir])
    ir /= np.sqrt((ir ** 2).sum(1, keepdims=True))
    y = y + .20 * np.stack([fftconvolve(a, b)[:N] for a, b in zip(y, ir)])
    # wind over the meadow
    w = np.stack([low(rng.standard_normal(N), 420, 1) - low(rng.standard_normal(N), 90, 1) for _ in range(2)])
    slow = 1 + .5 * np.interp(np.arange(N) / SR, np.arange(0, 32, 1.3), rng.uniform(-1, 1, len(np.arange(0, 32, 1.3))))
    y = y + w * slow * .035 * np.minimum(1, np.arange(N) / SR / 1.5)
    y = np.tanh(y * 1.05)
    y[:, -int(.6 * SR):] *= np.linspace(1, 0, int(.6 * SR))
    with wave.open(out, "wb") as f:
        f.setnchannels(2), f.setsampwidth(2), f.setframerate(SR)
        f.writeframes((np.clip(y.T, -1, 1) * 32000).astype("<i2").tobytes())
    print(out, "peak", np.abs(y).max().round(2), "rms", np.sqrt((y ** 2).mean()).round(3))


if __name__ == "__main__":
    main(sys.argv[1])
