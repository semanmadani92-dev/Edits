#!/usr/bin/env python3
"""Download CC0 textures and models from Poly Haven (polyhaven.com) for the gothic castle.

    python getassets.py                      # the default castle set -> assets/polyhaven/
    python getassets.py castle_brick_07 Chandelier_01 --res 2k

Textures: diffuse / normal (GL) / roughness JPGs. Models: glTF + their textures.
Everything on Poly Haven is CC0 (public domain): no credit required.
"""
import argparse
import json
import urllib.request
from pathlib import Path

API = "https://api.polyhaven.com"
OUT = Path(__file__).parent / "assets" / "polyhaven"
UA = {"User-Agent": "beatedit-assets/1.0"}
DEFAULT = ["castle_brick_07", "medieval_blocks_02", "medieval_blocks_03", "cobblestone_floor_03",
           "dark_wood", "Chandelier_01", "Chandelier_02", "brass_candleholders", "gothic_statue",
           "GothicCabinet_01", "fancy_picture_frame_01", "kite_shield", "ornate_war_hammer", "Lantern_01"]


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120).read()


def fetch(asset, res):
    files = json.loads(get(f"{API}/files/{asset}"))
    dest = OUT / asset
    dest.mkdir(parents=True, exist_ok=True)
    if "gltf" in files:  # model
        g = files["gltf"][res]["gltf"]
        (dest / Path(g["url"]).name).write_bytes(get(g["url"]))
        for rel, inc in g.get("include", {}).items():
            p = dest / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            if not p.exists():
                p.write_bytes(get(inc["url"]))
        return "model"
    for key, alt in (("Diffuse", "diff"), ("nor_gl", "nor_gl"), ("Rough", "rough"), ("AO", "ao")):
        m = files.get(key) or files.get(alt)
        if not m:
            continue
        u = m[res]["jpg"]["url"]
        p = dest / f"{alt}.jpg"
        if not p.exists():
            p.write_bytes(get(u))
    return "texture"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("assets", nargs="*", default=DEFAULT)
    ap.add_argument("--res", default="1k")
    a = ap.parse_args()
    for asset in a.assets:
        try:
            print(f"{asset:28s} {fetch(asset, a.res)}")
        except Exception as e:  # noqa: BLE001
            print(f"{asset:28s} FAILED: {e}")
