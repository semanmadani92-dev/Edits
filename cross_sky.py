"""A framed piece of a panorama sky, as linear light: the view from a camera inside it."""
import cv2
import numpy as np


def view(pano, w, h, yaw, pitch, vfov):
    """yaw, pitch and vertical field of view in degrees; returns h x w x 3 linear BGR."""
    H, W = pano.shape[:2]
    f = h / 2 / np.tan(np.radians(vfov) / 2)
    x, y = np.meshgrid(np.arange(w) - w / 2 + .5, h / 2 - np.arange(h) - .5)
    p = np.radians(pitch)
    fwd = f * np.cos(p) - y * np.sin(p)
    up = f * np.sin(p) + y * np.cos(p)
    lon = np.arctan2(x, fwd) + np.radians(yaw)
    lat = np.arctan2(up, np.hypot(x, fwd))
    u = ((lon / (2 * np.pi) + .5) % 1) * W
    v = (.5 - lat / np.pi) * H
    return cv2.remap(pano, u.astype(np.float32), v.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)
