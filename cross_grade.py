"""Put the storm behind the crucifixion render and finish the picture.

python3 cross_grade.py FIGURE.png SKY.hdr --out OUT.png [--yaw -10] [--pitch 23] [--vfov 60]
"""
import argparse

import cv2
import numpy as np

from cross_sky import view

ap = argparse.ArgumentParser()
ap.add_argument("figure")
ap.add_argument("sky")
ap.add_argument("--out", required=True)
ap.add_argument("--yaw", type=float, default=-10)
ap.add_argument("--pitch", type=float, default=23)
ap.add_argument("--vfov", type=float, default=60)
A = ap.parse_args()

fig = cv2.imread(A.figure, -1).astype(np.float32) / 255
assert fig.shape[2] == 4, "the figure needs a see-through background"
h, w = fig.shape[:2]
al, fg = fig[..., 3:], fig[..., :3]
sky = np.maximum(view(cv2.imread(A.sky, -1), w, h, A.yaw, A.pitch, A.vfov), 0)
sky /= np.percentile(sky, 99.7)
dark = np.clip(sky, 0, 1.6) ** 1.25                       # stormier than the photograph
yy = (np.arange(h, dtype=np.float32) / h)[:, None, None]
dark *= .95 - .30 * np.exp(-(yy / .16) ** 2)              # heavy cloud at the top
sat = dark.mean(2, keepdims=True)
dark = np.maximum(sat + (dark - sat) * 1.7, 0) * np.array([1.02, .97, 1.0], np.float32)

lum = cv2.GaussianBlur(dark.max(2), (0, 0), w / 30)
top = lum[: int(h * .55)]
sy, sx = np.unravel_index(np.argmax(top), top.shape)      # where the light breaks through
print("light at", sx, sy)
warm = np.array([.66, .86, 1.0], np.float32)
hot = np.clip((dark - .50) / .5, 0, 1.5) * warm
dark = dark * 1.12 + hot * .45

# light leaking round his edges, then the picture itself
inner = 1 - cv2.GaussianBlur(al, (0, 0), w / 160)[..., None]
wrap = cv2.GaussianBlur(dark, (0, 0), w / 60) * inner * al
im = fg * al + dark * (1 - al) + wrap * .55

seen = (hot * (1 - .7 * al)).astype(np.float32)
rays = seen.copy()
for k in range(6):                                        # shafts, cut by the cross and by him
    m = cv2.getRotationMatrix2D((float(sx), float(sy)), 0, 1 + .035 * 2 ** k)
    rays = .5 * rays + .5 * cv2.warpAffine(rays, m, (w, h))
rays *= 1 - .93 * al                                      # keep his face clear
glow = sum(cv2.GaussianBlur(seen, (0, 0), w / d) for d in (14, 34, 90)) / 3 * (1 - .82 * al)
haze = np.array([.17, .20, .24], np.float32) * np.clip((yy - .66) / .3, 0, 1) * (1 - np.clip((yy - .90) / .1, 0, 1))
out = 1 - ((1 - np.clip(im, 0, 1)) * (1 - np.clip(rays * .8, 0, 1)) * (1 - np.clip(glow * .95, 0, 1))
           * (1 - haze * .55 * (1 - .5 * al)))
out *= 1.12
g = out.mean(2, keepdims=True)
out = out * (np.array([1.08, 1.0, .93], np.float32) * (1 - g) + np.array([.90, 1.0, 1.08], np.float32) * g)
y, x = np.mgrid[0:h, 0:w]
v = ((x / w - .5) * 1.2) ** 2 + ((y / h - .45) * 1.0) ** 2
out *= (1 - .95 * v)[..., None]
grain = np.random.default_rng(1).normal(0, .016, (h, w)).astype(np.float32)
out += cv2.GaussianBlur(grain, (0, 0), .7)[..., None]
cv2.imwrite(A.out, (np.clip(out, 0, 1) * 255).astype(np.uint8))
