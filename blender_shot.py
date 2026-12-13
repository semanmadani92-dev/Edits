#!/usr/bin/env python3
"""Render one 2.5D "camera moves through the picture" shot with Blender (bpy, headless, CPU).

Scene (built from layers.py output):
  background  depth-displaced mesh textured with the plate (character painted out)
  word        optional big extruded 3D word, placed BETWEEN background and character
  subject     the cut-out character on its own layer, nearest the camera
  camera      push / drift / pull / rise move, eased, rendered at the shot's exact length

    python blender_shot.py LAYERS_DIR out.mp4 --seconds 2.07 --move push --word MEDUSA
    python blender_shot.py job.json            # {"layers":..., "out":..., "seconds":..., ...}
Renders with Cycles (emission-only materials, so a few samples are noise-free).
"""
import argparse
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

FONT = "/usr/share/fonts/opentype/inter/InterDisplay-Bold.otf"


def read_info(d):
    return {k: float(v) if k != "mask_method" else v for k, v in
            (ln.split("=") for ln in (Path(d) / "info.txt").read_text().split())}


def emission_material(bpy, name, image_path=None, color=None, use_alpha=False, strength=1.0, shade_sides=False):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = strength
    if image_path:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(image_path))
        tex.interpolation = "Cubic"
        tex.extension = "EXTEND"
        nt.links.new(tex.outputs["Color"], em.inputs["Color"])
    else:
        rgb = nt.nodes.new("ShaderNodeRGB")
        rgb.outputs[0].default_value = (*color, 1.0)
        col = rgb.outputs[0]
        if shade_sides:  # darker extrusion sides so the word reads as 3D even without lights
            lw = nt.nodes.new("ShaderNodeLayerWeight")
            lw.inputs["Blend"].default_value = 0.35
            dark = nt.nodes.new("ShaderNodeRGB")
            dark.outputs[0].default_value = (color[0] * 0.25, color[1] * 0.25, color[2] * 0.25, 1)
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            nt.links.new(lw.outputs["Facing"], mix.inputs["Factor"])
            nt.links.new(rgb.outputs[0], mix.inputs[6])
            nt.links.new(dark.outputs[0], mix.inputs[7])
            col = mix.outputs[2]
        nt.links.new(col, em.inputs["Color"])
    if use_alpha and image_path:
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(tex.outputs["Alpha"], mix.inputs["Fac"])
        nt.links.new(tr.outputs[0], mix.inputs[1])
        nt.links.new(em.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], out.inputs["Surface"])
    else:
        nt.links.new(em.outputs[0], out.inputs["Surface"])
    return mat


def depth_grid(bpy, name, depth, W, H, dz, nx=220):
    """Grid mesh W x H (world units) whose z follows the depth map (near = toward camera)."""
    ny = max(8, int(nx * H / W))
    small = depth[np.linspace(0, depth.shape[0] - 1, ny + 1).astype(int)][:, np.linspace(0, depth.shape[1] - 1, nx + 1).astype(int)]
    verts, faces, uvs = [], [], []
    for j in range(ny + 1):
        for i in range(nx + 1):
            u, v = i / nx, j / ny
            verts.append(((u - 0.5) * W, (0.5 - v) * H, float(small[j, i]) * dz))
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            faces.append((a, a + nx + 1, a + nx + 2, a + 1))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    uv = mesh.uv_layers.new()
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            vi = mesh.loops[li].vertex_index
            j, i = divmod(vi, nx + 1)
            uv.data[li].uv = (i / nx, 1 - j / ny)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def image_plane(bpy, name, W, H, z):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(-W / 2, -H / 2, z), (W / 2, -H / 2, z), (W / 2, H / 2, z), (-W / 2, H / 2, z)], [], [(0, 1, 2, 3)])
    uv = mesh.uv_layers.new()
    for li, c in zip(range(4), [(0, 0), (1, 0), (1, 1), (0, 1)]):
        uv.data[li].uv = c
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def ease(t):
    return t * t * (3 - 2 * t)


def render_shot(layers, out, seconds, move="push", word=None, word_color=(1.0, 0.55, 0.12), size=(1080, 1920),
                fps=30, samples=10, threads=0, strength=1.0, seed=0):
    import bpy  # imported here so --help works without Blender
    import cv2
    layers = Path(layers)
    info = read_info(layers)
    depth = cv2.imread(str(layers / "depth.png"), -1).astype(np.float32) / 65535
    mask = cv2.imread(str(layers / "mask.png"), 0).astype(np.float32) / 255
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = False
    sc.cycles.max_bounces = 0
    sc.cycles.transparent_max_bounces = 8
    if threads:
        sc.render.threads_mode = "FIXED"
        sc.render.threads = threads
    sc.render.resolution_x, sc.render.resolution_y = size
    sc.render.fps = fps
    sc.view_settings.view_transform = "Standard"
    sc.world = bpy.data.worlds.new("w")
    sc.world.color = (0, 0, 0)

    H = 2.0
    A = info["w"] / info["h"]
    W = A * H
    dz = 0.55 * strength
    bg = depth_grid(bpy, "background", depth, W, H, dz)
    bg.data.materials.append(emission_material(bpy, "plate", layers / "plate.png"))

    # camera geometry: vertical frame that fits the image height at the background
    aspect = size[0] / size[1]
    cz = 4.0
    vis_h0 = H * 0.9
    fov = 2 * math.atan(vis_h0 / 2 / cz)
    zs = dz * min(0.95, info["subject_depth"] + 0.25) + 0.35 * strength  # subject layer, in front of its own depth
    sub_scale = 1.0  # placed so it lines up exactly from the start camera z
    ys, xs = np.nonzero(mask > 0.5)
    cx_img = (xs.mean() / mask.shape[1] - 0.5) * W if len(xs) else 0.0
    cy_img = (0.5 - ys.mean() / mask.shape[0]) * H if len(ys) else 0.0
    if info["subject_cover"] > 0.003:
        k = (cz - zs) / cz
        sub = image_plane(bpy, "subject", W * k * sub_scale, H * k * sub_scale, zs)
        sub.data.materials.append(emission_material(bpy, "subject", layers / "subject.png", use_alpha=True))
    if word:
        zw = (zs + float(np.median(depth)) * dz) / 2  # between background and character
        curve = bpy.data.curves.new("word", type="FONT")
        curve.body = word.upper()
        curve.font = bpy.data.fonts.load(FONT)
        curve.align_x, curve.align_y = "CENTER", "CENTER"
        curve.extrude = 0.06
        curve.bevel_depth = 0.004
        txt = bpy.data.objects.new("word", curve)
        sc.collection.objects.link(txt)
        bpy.context.view_layer.update()
        vis_w = 2 * (cz - zw) * math.tan(fov / 2) * aspect
        dims = txt.dimensions
        s = 0.74 * vis_w / max(dims.x, 1e-3)
        txt.scale = (s, s, s)
        kx = (cz - zw) / cz
        # put the word in the headroom so its lower part tucks behind the character's head
        # (the signature "text behind the subject" look): find the subject's top edge inside the frame
        x_frame = float(np.clip(cx_img, -W / 2 + vis_h0 * aspect / 2, W / 2 - vis_h0 * aspect / 2))
        c0 = int(((x_frame - vis_h0 * aspect / 2) / W + 0.5) * mask.shape[1])
        c1 = int(((x_frame + vis_h0 * aspect / 2) / W + 0.5) * mask.shape[1])
        rows = np.nonzero((mask[:, max(0, c0):max(c0 + 1, c1)] > 0.5).any(axis=1))[0]
        top_v = rows.min() / mask.shape[0] if len(rows) else 0.5      # 0 = image top
        text_h = dims.y * s
        y_top_world = (0.5 - top_v) * H
        ty = y_top_world + text_h * 0.18                              # ~30 % of the letters hidden behind the head
        ty = min(ty, vis_h0 / 2 - text_h * 0.55)                      # keep it on screen
        if info["subject_cover"] <= 0.003:
            ty = H * 0.15
        txt.location = (x_frame * kx, ty * kx, zw)
        txt.data.materials.append(emission_material(bpy, "gold", color=word_color, strength=1.15, shade_sides=True))

    cam_data = bpy.data.cameras.new("cam")
    cam_data.sensor_fit = "VERTICAL"
    cam_data.angle_y = fov
    cam = bpy.data.objects.new("cam", cam_data)
    sc.collection.objects.link(cam)
    sc.camera = cam
    half_w = vis_h0 * aspect / 2
    xmin, xmax = -W / 2 + half_w * 1.1, W / 2 - half_w * 1.1
    x0 = float(np.clip(cx_img, xmin, xmax)) if xmax > xmin else 0.0
    y0 = float(np.clip(cy_img * 0.3, -H * 0.05, H * 0.05))
    n = max(2, int(round(seconds * fps)))
    sc.frame_start, sc.frame_end = 1, n
    rng = np.random.default_rng(seed)
    side = 1 if rng.random() < 0.5 else -1
    drift = min(half_w * 0.35, max(0.0, (xmax - xmin) / 2)) * strength
    for f in range(1, n + 1):
        t = ease((f - 1) / (n - 1))
        if move == "push":      # dolly in + gentle drift: strong parallax on the cut-out
            z, x, y, tilt = cz - 1.1 * strength * t, x0 + side * drift * (t - 0.5), y0, 0.0
        elif move == "pull":    # start close, pull back to reveal
            z, x, y, tilt = cz - 1.1 * strength * (1 - t), x0 - side * drift * (t - 0.5), y0, 0.0
        elif move == "drift":   # truck sideways (most parallax), slight push
            z, x, y, tilt = cz - 0.35 * strength * t, x0 + side * drift * 2.2 * (t - 0.5), y0, 0.0
        else:                   # "rise": crane up while pushing in, tilting down onto the subject
            z, x, y, tilt = cz - 0.8 * strength * t, x0, y0 - 0.25 * H * (0.5 - t), -4 * (0.5 - t)
        cam.location = (x, y, z)
        cam.rotation_euler = (math.radians(tilt), 0, 0)
        cam.keyframe_insert("location", frame=f)
        cam.keyframe_insert("rotation_euler", frame=f)

    tmp = Path(tempfile.mkdtemp(prefix="bshot_"))
    sc.render.image_settings.file_format = "PNG"
    sc.render.filepath = str(tmp / "f_")
    bpy.ops.render.render(animation=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(fps), "-i", str(tmp / "f_%04d.png"),
                    "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(out)], check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("layers", help="layers dir from layers.py, or a job .json")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--move", choices=["push", "pull", "drift", "rise"], default="push")
    ap.add_argument("--word")
    ap.add_argument("--size", default="1080x1920")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.layers.endswith(".json"):
        job = json.loads(Path(a.layers).read_text())
        size = tuple(int(x) for x in job.get("size", a.size).split("x"))
        render_shot(job["layers"], job["out"], job["seconds"], job.get("move", "push"), job.get("word"),
                    size=size, fps=job.get("fps", a.fps), samples=job.get("samples", a.samples),
                    threads=job.get("threads", a.threads), strength=job.get("strength", 1.0), seed=job.get("seed", 0))
    else:
        render_shot(a.layers, a.out, a.seconds, a.move, a.word, size=tuple(int(x) for x in a.size.split("x")),
                    fps=a.fps, samples=a.samples, threads=a.threads, strength=a.strength, seed=a.seed)


if __name__ == "__main__":
    main()
