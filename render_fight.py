#!/usr/bin/env python3
"""Render the sword fight that continues the castle walk (film frames 1675-2551) on a graphics card.

Runs inside Blender's own Python, no other packages needed:
    blender -b --factory-startup -P render_fight.py -- --out frames --device gpu --resume
or with the bpy module: python render_fight.py --out frames --device cpu
"""
import argparse
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
F0 = 1675                                   # film frame of the first row: the walk's last frame is 1674


def use_gpu(bpy, sc):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
        except Exception:  # noqa: BLE001
            continue
        gpus = [d for d in prefs.devices if d.type == kind]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == kind
            sc.cycles.device = "GPU"
            print("rendering on", kind, [d.name for d in gpus], flush=True)
            return True
    print("no graphics card found, using the processor", flush=True)
    return False


def raw_branch(beams, out):
    """Copy the compositor from the sun beams onwards, so one render also saves raw_####.png without the --beam-max limit."""
    tree = beams.id_data

    def twin(node):
        t = tree.nodes.new(node.bl_idname)
        for k in ("data_type", "blend_type"):
            if hasattr(node, k):
                setattr(t, k, getattr(node, k))
        for i, s in enumerate(node.inputs):
            if s.is_linked:
                tree.links.new(s.links[0].from_socket, t.inputs[i])
            elif hasattr(s, "default_value"):
                t.inputs[i].default_value = s.default_value
        return t
    first, src, node = None, None, beams
    while node.outputs and node.bl_idname != "NodeGroupOutput":
        t = twin(node)
        nxt = next(o for o in node.outputs if o.is_linked)
        if src:
            tree.links.new(src, t.inputs[into])
        first = first or t
        src = next(o for o in t.outputs if o.identifier == nxt.identifier)
        into = list(nxt.links[0].to_node.inputs).index(nxt.links[0].to_socket)
        node = nxt.links[0].to_node
    fo = tree.nodes.new("CompositorNodeOutputFile")
    fo.directory, fo.file_name = str(out), ""
    fo.format.media_type = "IMAGE"
    fo.format.file_format, fo.format.color_mode = "PNG", "RGB"
    item = fo.file_output_items.new("RGBA", "raw_")
    tree.links.new(src, fo.inputs[0])
    return first


def hip_border(sc, cam, D, names, i, margin=.035):
    """Limit the render to where the dark knight's tassets are (this frame and its neighbours). False when out of view."""
    import bpy
    import itertools
    import mathutils
    from bpy_extras.object_utils import world_to_camera_view
    pts = []
    for s in "RL":
        k = names.index("E_tasset" + s)
        for j in (max(0, i - 1), i, min(len(D["pos"]) - 1, i + 1)):
            q, o = mathutils.Quaternion(D["quat"][j, k].tolist()), mathutils.Vector(D["pos"][j, k].tolist())
            for c in itertools.product((-.085, .085), (-.115, .06), (-.20, .0)):
                pts.append(world_to_camera_view(sc, cam, o + q @ mathutils.Vector(c)))
    near = [p for p in pts if p.z > .05]
    if not near:
        return False
    x0, x1, y0, y1 = min(p.x for p in near), max(p.x for p in near), min(p.y for p in near), max(p.y for p in near)
    if len(near) < len(pts):
        y0 = 0.0
    if x1 < 0 or x0 > 1 or y1 < 0 or y0 > 1:
        return False
    r = sc.render
    r.use_border, r.use_crop_to_border = True, False
    r.border_min_x, r.border_max_x = max(0, x0 - margin * 16 / 9), min(1, x1 + margin * 16 / 9)
    r.border_min_y, r.border_max_y = max(0, y0 - margin), min(1, y1 + margin)
    return True


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", help="film frames, e.g. 1675-2551 or 1900,2010,2300 (default: all)")
    ap.add_argument("--frames-file", help="text file with a comma separated frame list (long lists do not fit a command line)")
    ap.add_argument("--need-gpu", action="store_true", help="stop instead of falling back to the processor")
    ap.add_argument("--tile", type=int, help="render in tiles of this size to save graphics memory")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--size", default="1080x1920")
    ap.add_argument("--samples", type=int, default=160)
    ap.add_argument("--noise", type=float, default=0.012, help="adaptive sampling threshold")
    ap.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="skip frames that are already there")
    ap.add_argument("--no-land", action="store_true", help="fighters on a bare ground under the same sky (fast tests)")
    ap.add_argument("--beam-max", type=float, default=0, help="brightest value the sun beams may start from (keeps armour highlights from throwing beams)")
    ap.add_argument("--beam-pair", action="store_true", help="save every frame twice, without (raw_) and with (f_) --beam-max, for beam_fix.py")
    ap.add_argument("--old-plates", action="store_true", help="leave the hip plates cutting through the cloth, as in the first parts")
    ap.add_argument("--patch", action="store_true", help="render only the area around the dark knight's hip plates (patch_####.png), for patch_fix.py")
    a = ap.parse_args(argv)
    import bpy
    import mathutils
    import gothic_castle as gc
    import fight_scene
    import painting_land
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    cy = sc.cycles
    if a.device == "gpu":
        if not use_gpu(bpy, sc) and a.need_gpu:
            sys.exit(4)
    sc.render.resolution_x, sc.render.resolution_y = (int(v) for v in a.size.split("x"))
    sc.view_settings.view_transform = "AgX"
    looks = [l.identifier for l in bpy.types.ColorManagedViewSettings.bl_rna.properties["look"].enum_items]
    for want in ("AgX - Medium High Contrast", "AgX - High Contrast", "Medium High Contrast"):
        if want in looks:
            sc.view_settings.look = want
            break
    sc.view_settings.exposure = 0.25
    sc.world = bpy.data.worlds.new("dark")
    sc.world.use_nodes = True
    if a.threads:
        sc.render.threads_mode, sc.render.threads = "FIXED", a.threads
    cam_data = bpy.data.cameras.new("cam")
    cam_data.sensor_fit, cam_data.clip_end, cam_data.clip_start = "VERTICAL", 8000.0, 0.02
    cam = bpy.data.objects.new("cam", cam_data)
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.rotation_mode = "QUATERNION"

    land = None
    if a.no_land:
        painting_land.setup_world(bpy, sc)
        painting_land.build_terrain(bpy, painting_land.ground_material(bpy), fine=0.6)
    else:
        land = painting_land.build_land(bpy, sc)
    sc.render.fps = 30
    D = fight_scene.add_fight(bpy, sc, F0, out / "_cache", tuck_plates=not a.old_plates)
    names = [str(n) for n in D["names"]]
    n, c, ch = len(D["pos"]), names.index("cam"), names.index("E_chest")
    sc.render.use_motion_blur, sc.render.motion_blur_shutter = True, 0.5
    sc.render.use_persistent_data = True
    cy.samples, cy.use_adaptive_sampling, cy.adaptive_threshold = a.samples, True, a.noise
    cy.use_denoising, cy.denoiser = True, "OPENIMAGEDENOISE"
    cy.denoising_input_passes, cy.denoising_prefilter = "RGB_ALBEDO_NORMAL", "ACCURATE"
    if hasattr(cy, "denoising_use_gpu"):
        cy.denoising_use_gpu = cy.device == "GPU"
    cy.max_bounces, cy.diffuse_bounces, cy.glossy_bounces = 6, 3, 4
    cy.transparent_max_bounces, cy.sample_clamp_indirect, cy.light_sampling_threshold = 16, 8, 0.02
    if a.tile:
        cy.use_auto_tile, cy.tile_size = True, a.tile
    cam_data.dof.use_dof = True
    ease = lambda x: max(0.0, min(1.0, x)) ** 2 * (3 - 2 * max(0.0, min(1.0, x)))
    raw = dict(land, beams=raw_branch(land["beams"], out)) if a.beam_pair else None
    for i in range(n):
        f = F0 + i
        cam.location, cam.rotation_quaternion = D["pos"][i, c].tolist(), D["quat"][i, c].tolist()
        fov = float(D["fov"][i])
        cam_data.angle_y = math.radians(fov)
        # focus: far away while looking at the tree, then on the knight
        t = i / 30.0
        w = ease((t - 1.5) / 1.5) * (1 - ease((t - 24.0) / 2.0))
        dist = (mathutils.Vector(D["pos"][i, ch].tolist()) - cam.location).length
        cam_data.dof.focus_distance = 1.0 / (w / max(1.0, dist - .12) + (1 - w) / 25.0)
        near = w * ease((6.5 - dist) / 4.0)
        cam_data.dof.aperture_fstop = 8.0 + (4.0 - 8.0) * near
        for o, p in ((cam, "location"), (cam, "rotation_quaternion"), (cam_data, "lens"), (cam_data.dof, "focus_distance"), (cam_data.dof, "aperture_fstop")):
            o.keyframe_insert(p, frame=f)
        if land:
            gc.sun_beams(land, cam, fov, sc, cam.location, f)
        if a.beam_pair:
            gc.sun_beams(raw, cam, fov, sc, cam.location, f)
    def beam_limit(on):
        if land and a.beam_max:
            land["beams"].inputs["Clamp"].default_value, land["beams"].inputs["Maximum"].default_value = on, a.beam_max
    beam_limit(True)
    im = sc.render.image_settings
    im.file_format, im.color_mode, im.compression = "PNG", "RGB", 50
    if a.frames_file:
        a.frames = Path(a.frames_file).read_text().strip().strip(",") + ","
    if a.frames and "-" in a.frames:
        x, y = (int(v) for v in a.frames.split("-"))
        todo = list(range(x, y + 1, a.step))
    elif a.frames:
        todo = [int(v) for v in a.frames.split(",") if v.strip()]
    else:
        todo = list(range(F0, F0 + n, a.step))
    for k, f in enumerate(todo):
        p = out / (f"patch_{f:04d}.png" if a.patch else f"f_{f:04d}.png")
        if a.resume and p.exists() and p.stat().st_size > 0:
            continue
        t0 = time.time()
        sc.frame_set(f)
        if a.patch and not hip_border(sc, cam, D, names, f - F0):
            p.with_suffix(".txt").write_text("not in view")
            print(f"FRAME {f} plates not in view ({k + 1}/{len(todo)})", flush=True)
            continue
        tmp = out / f"part_{f:04d}.png"
        sc.render.filepath = str(tmp)
        bpy.ops.render.render(write_still=True)
        if a.beam_pair:
            (out / "raw_.png").replace(out / f"raw_{f:04d}.png")
        if a.patch:
            r, h, w = sc.render, sc.render.resolution_y, sc.render.resolution_x
            p.with_suffix(".txt").write_text(f"{math.ceil(r.border_min_x * w)} {math.floor(r.border_max_x * w)} {math.ceil((1 - r.border_max_y) * h)} {math.floor((1 - r.border_min_y) * h)}")
        tmp.replace(p)
        print(f"FRAME {f} done in {time.time() - t0:.1f}s ({k + 1}/{len(todo)})", flush=True)


if __name__ == "__main__":
    main()
