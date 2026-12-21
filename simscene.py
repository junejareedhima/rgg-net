"""Pinhole simulation of a tilted table with a flat-topped object (numpy). Used by test_v3.py and for the audit of the
preprocessing claims. Not used in training."""
import numpy as np

FX = FY = 525.0
CX, CY = 320.0, 240.0
H0, W0 = 480, 640


def scene(tilt_deg=15.0, dist=0.80, obj_h=0.04, obj_cover=0.15, obj_shape="rect", obj_off=(0.0, 0.0), rng=None,
          noise_mm=0.0, crop=300):
    """Returns dict(z, euclid, h_true, table_mask, obj_mask) all (crop,crop) float64 for the central crop (metres)."""
    rng = rng or np.random.default_rng(0)
    r, c = np.mgrid[0:H0, 0:W0].astype(np.float64)
    dirs = np.stack([(c - CX) / FX, (r - CY) / FY, np.ones_like(c)], -1)          # (H,W,3)
    t = np.deg2rad(tilt_deg)
    n = np.array([0.0, -np.sin(t), np.cos(t)])                                     # table normal, camera frame
    e1 = np.array([1.0, 0.0, 0.0])
    e2 = np.cross(n, e1)
    ndir = dirs @ n
    # table plane: n . X = dist * cos-ish -> distance from camera to the plane along n is `dist`
    z_table = dist / ndir
    z_top = (dist - obj_h) / ndir
    X = z_top[..., None] * dirs
    u, v = X @ e1, X @ e2
    cu, cv = np.median(u[240 - 5:240 + 5, 320 - 5:320 + 5]) + obj_off[0], np.median(v[240 - 5:240 + 5, 320 - 5:320 + 5]) + obj_off[1]
    # footprint chosen so that (area on the crop) ~ obj_cover; solve a half-size by bisection on the mask area
    y0, x0 = (H0 - crop) // 2, (W0 - crop) // 2
    sl = (slice(y0, y0 + crop), slice(x0, x0 + crop))

    def mask(half):
        if obj_shape == "rect":
            m = (np.abs(u - cu) < half) & (np.abs(v - cv) < 0.6 * half)
        else:
            m = ((u - cu) ** 2 + (v - cv) ** 2) < half ** 2
        return m

    lo, hi = 1e-3, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if mask(mid)[sl].mean() < obj_cover:
            lo = mid
        else:
            hi = mid
    om = mask(hi)
    z = np.where(om, z_top, z_table)
    if noise_mm > 0:
        z = z + rng.normal(0, noise_mm * 1e-3 * (z / 0.8) ** 2)
    euclid = z * np.sqrt(1 + dirs[..., 0] ** 2 + dirs[..., 1] ** 2)
    out = {"z": z[sl], "euclid": euclid[sl], "h_true": np.where(om, obj_h, 0.0)[sl], "obj": om[sl],
           "table": ~om[sl]}
    return out
