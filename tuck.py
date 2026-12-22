"""Keeps the dark knight's hip plates (tassets) under his front cloth: where the cloth lies behind a plate, the plate is
pushed back to just behind the cloth, easing out beyond the cloth's edge like metal lying under it. numpy only."""
import numpy as np

CELL, GAP, STEEP, REACH = .005, .009, 2.2, .06
X0, Z0, NX, NZ = -.16, -.26, 65, 61            # the grid in the plate's own frame: x across, z up; y points back into the body


def _mats(q):
    w, x, y, k = q.T
    return np.stack([1 - 2 * (y * y + k * k), 2 * (x * y - k * w), 2 * (x * k + y * w), 2 * (x * y + k * w), 1 - 2 * (x * x + k * k), 2 * (y * k - x * w),
                     2 * (x * k - y * w), 2 * (y * k + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


def _refine(X, k=8):
    """Bilinear subdivision of the cloth grid (F, R, C, 3)."""
    for ax in (1, 2):
        n = X.shape[ax]
        t = np.linspace(0, n - 1, (n - 1) * k + 1)
        i = np.minimum(t.astype(int), n - 2)
        w = (t - i).reshape([-1 if a == ax else 1 for a in range(4)])
        X = np.take(X, i, ax) * (1 - w) + np.take(X, i + 1, ax) * w
    return X


def limits(cloth, pos, quat):
    """(F, NX, NZ): how far back (local y) the front of the plate must lie at every grid cell; -9 where it is free."""
    fine = _refine(cloth)
    R = _mats(quat)
    r = int(REACH / CELL)
    cone = [(a, b, STEEP * CELL * np.hypot(a, b)) for a in range(-r, r + 1) for b in range(-r, r + 1) if np.hypot(a, b) <= r]
    out = np.full((len(cloth), NX, NZ), -9.0)
    for f in range(len(cloth)):
        L = (fine[f].reshape(-1, 3) - pos[f]) @ R[f]
        i, j = np.round((L[:, 0] - X0) / CELL).astype(int), np.round((L[:, 2] - Z0) / CELL).astype(int)
        ok = (i >= 0) & (i < NX) & (j >= 0) & (j < NZ) & (L[:, 1] > -.2) & (L[:, 1] < .03)
        H = np.full((NX, NZ), -9.0)
        np.maximum.at(H, (i[ok], j[ok]), L[ok, 1] + GAP)
        P = np.pad(H, r, constant_values=-9.0)
        for a, b, d in cone:
            out[f] = np.maximum(out[f], P[r + a:r + a + NX, r + b:r + b + NZ] - d)
    return out


def _bil(H, x, z):
    u, v = np.clip((x - X0) / CELL, 0, NX - 1.001), np.clip((z - Z0) / CELL, 0, NZ - 1.001)
    i, j = u.astype(int), v.astype(int)
    a, b = u - i, v - j
    return H[..., i, j] * (1 - a) * (1 - b) + H[..., i + 1, j] * a * (1 - b) + H[..., i, j + 1] * (1 - a) * b + H[..., i + 1, j + 1] * a * b


def front(v):
    """Front-most plate surface on the same grid, from the vertices of plate and rivets (nearest filled cell elsewhere)."""
    p = v[np.argsort(-v[:, 1])]
    H = np.full((NX, NZ), np.nan)
    H[np.round((p[:, 0] - X0) / CELL).astype(int), np.round((p[:, 2] - Z0) / CELL).astype(int)] = p[:, 1]
    for _ in range(NX + NZ):
        hole = np.isnan(H)
        if not hole.any():
            break
        P = np.pad(H, 1, constant_values=np.nan)
        N = np.stack([P[1 + a:1 + a + NX, 1 + b:1 + b + NZ] for a in (-1, 0, 1) for b in (-1, 0, 1)])
        n = (~np.isnan(N)).sum(0)
        H = np.where(hole & (n > 0), np.nansum(N, 0) / np.maximum(n, 1), H)
    return H


def push(H, surf, v):
    """How far back every vertex v (N, 3) of the plate goes on every frame: (F, N)."""
    return np.maximum(_bil(H, v[:, 0], v[:, 2]) - _bil(surf, v[:, 0], v[:, 2]), 0)


def ease(d, n=2):
    """Same or more push, without jumps from frame to frame: widest over 2n+1 frames, then a soft average."""
    P = np.pad(d, ((n, n), (0, 0)), mode="edge")
    d = np.max([P[i:i + len(d)] for i in range(2 * n + 1)], 0)
    w = np.hanning(2 * n + 3)[1:-1]
    P = np.pad(d, ((n, n), (0, 0)), mode="edge")
    return sum(k * P[i:i + len(d)] for i, k in enumerate(w / w.sum()))


def tuck_tassets(bpy, D, f0, tmp):
    """Replace the dark knight's tassets by copies that follow the cloth (they stay children of the same moving empties)."""
    from pathlib import Path
    import fight_scene
    z = np.load(Path(__file__).resolve().parent / "fight_cloth.npz")
    cloth = z["front_rel"].astype(np.float64) / float(z["scale"]) + z["front_org"][:, None, None]
    names = [str(n) for n in D["names"]]
    dg = bpy.context.evaluated_depsgraph_get()
    for s in "RL":
        k = names.index("E_tasset" + s)
        H = limits(cloth, D["pos"][:, k], D["quat"][:, k])
        parts = []
        for ob in [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("dk_") and o.name.endswith("_tasset" + s)]:
            me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
            v = np.empty(len(me.vertices) * 3)
            me.vertices.foreach_get("co", v)
            M = np.array(ob.matrix_parent_inverse @ ob.matrix_basis)
            parts.append((ob, me, v.reshape(-1, 3), M[:3, :3], M[:3, 3]))
        assert len(parts) == 2, [p[0].name for p in parts]
        surf = front(np.concatenate([v @ A.T + b for _, _, v, A, b in parts]))
        for ob, me, v, A, b in parts:
            w = v @ A.T + b
            d = ease(push(H, surf, w))
            d += np.minimum(d, .012)           # and the rivet heads with it
            X = np.repeat(w[None], len(d), 0)
            X[..., 1] += d
            ob.modifiers.clear()
            ob.data = me
            p = Path(tmp) / f"{ob.name}.pc2"
            fight_scene.write_cache(p, (X - b) @ np.linalg.inv(A).T, f0)
            m = ob.modifiers.new("cache", "MESH_CACHE")
            m.cache_format, m.filepath = "PC2", str(p)
            m.frame_start, m.interpolation = f0, "LINEAR"
            m.forward_axis, m.up_axis = "POS_Y", "POS_Z"
