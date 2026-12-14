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
# the landscape inside the final painting (painting_land.py): scanned rocks, trees, grass, ground textures, sky
LAND = ["fir_tree_01", "fir_sapling_medium", "island_tree_02", "grass_medium_01", "grass_medium_02", "grass_bermuda_01",
        "dandelion_01", "shrub_02", "shrub_04", "fern_02", "boulder_01", "rock_moss_set_01", "rock_moss_set_02",
        "namaqualand_boulder_02", "rock_07", "rock_09", "stone_01", "mountainside", "dead_tree_trunk", "tree_stump_01",
        "aerial_grass_rock", "forest_ground_04", "brown_mud_leaves_01", "rocky_terrain_02", "mossy_rock",
        "rabdentse_ruins_wall", "castle_wall_slates", "mossy_stone_wall"]
LAND_RES = {"aerial_grass_rock": "4k", "forest_ground_04": "2k", "brown_mud_leaves_01": "2k", "rocky_terrain_02": "2k",
            "mossy_rock": "2k", "rabdentse_ruins_wall": "2k", "castle_wall_slates": "2k", "mossy_stone_wall": "2k"}
SKY = "qwantani_late_afternoon_puresky"


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=600).read()


def fetch_hdri(asset, res="8k"):
    files = json.loads(get(f"{API}/files/{asset}"))
    u = files["hdri"][res]["hdr"]["url"]
    p = OUT / "hdri" / Path(u).name
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        tmp = p.with_suffix(".part")
        tmp.write_bytes(get(u))
        tmp.rename(p)
    return "hdri"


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
    ap.add_argument("--land", action="store_true", help="the painting landscape set (models 1k, ground textures 2k-4k, 8k sky)")
    a = ap.parse_args()
    if a.land:
        print(f"{SKY:28s} {fetch_hdri(SKY)}")
        a.assets = LAND
    for asset in a.assets:
        res = LAND_RES.get(asset, a.res) if a.land else a.res
        try:
            print(f"{asset:28s} {fetch(asset, res)}")
        except Exception as e:  # noqa: BLE001
            print(f"{asset:28s} FAILED: {e}")
