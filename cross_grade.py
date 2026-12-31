"""Finish the crucifixion still: light rays from the low sun, glow, colour, grain.

python3 cross_grade.py IN.png OUT.png
"""
import sys

import cv2
import numpy as np

im = cv2.imread(sys.argv[1]).astype(np.float32) / 255
h, w = im.shape[:2]
lum = im.max(2)
soft = cv2.GaussianBlur(lum, (0, 0), w / 45)
sx, sy = np.unravel_index(np.argmax(soft[int(h * .4):]), soft[int(h * .4):].shape)[::-1]
sy += int(h * .4)                                   # where the sun is
hot = np.clip((im - .62) / .38, 0, 1) ** 1.5
rays = hot.copy()
for k in range(5):                                  # smear outwards from the sun
    m = cv2.getRotationMatrix2D((float(sx), float(sy)), 0, 1 + .055 * 2 ** k)
    rays = .5 * rays + .5 * cv2.warpAffine(rays, m, (w, h))
glow = sum(cv2.GaussianBlur(hot, (0, 0), w / d) for d in (90, 28, 9)) / 3
warm = np.array([.42, .72, 1.0], np.float32)
out = 1 - (1 - np.clip(im, 0, 1)) * (1 - np.clip(rays * .5 * warm, 0, 1)) * (1 - np.clip(glow * .4 * warm, 0, 1))
g = out.mean(2, keepdims=True)
cool = np.array([1.10, 1.0, .90], np.float32)       # cool shadows, warm lights
hotc = np.array([.86, 1.0, 1.10], np.float32)
out = out * (cool * (1 - g) + hotc * g)
out = out + .10 * (out - .45) * 1.4                 # contrast
y, x = np.mgrid[0:h, 0:w]
v = ((x / w - .5) * 1.25) ** 2 + ((y / h - .5) * 1.05) ** 2
out *= (1 - .75 * v)[..., None]
out += np.random.default_rng(1).normal(0, .010, (h, w, 1)).astype(np.float32)
cv2.imwrite(sys.argv[2], (np.clip(out, 0, 1) * 255).astype(np.uint8))
print("sun at", sx, sy)
