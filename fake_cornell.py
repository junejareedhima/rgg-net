"""Synthetic Cornell-format dataset with a TILTED table, pinhole geometry and PCD files carrying true x,y,z (mm).
Plumbing/geometry test only - says nothing about accuracy on real data."""
import os
import numpy as np
import cornell_data as cd

FX = FY = 525.0
CX, CY = 320.0, 240.0


def make_fake_cornell(root, n=24, seed=0, keep=0.55, tilt_range=(10, 30)):
    rng = np.random.default_rng(seed)
    r, c = np.mgrid[0:480, 0:640].astype(np.float64)
    dirs = np.stack([(c - CX) / FX, (r - CY) / FY, np.ones_like(c)], -1)
    truth = {}
    for k in range(n):
        d = os.path.join(root, f"{k % 4 + 1:02d}"); os.makedirs(d, exist_ok=True)
        t = np.deg2rad(rng.uniform(*tilt_range)); dist = rng.uniform(0.7, 0.9)
        nrm = np.array([0.0, -np.sin(t), np.cos(t)]); e1 = np.array([1.0, 0, 0]); e2 = np.cross(nrm, e1)
        ndir = dirs @ nrm
        z_table = dist / ndir; hgt = rng.uniform(0.025, 0.06)
        z_top = (dist - hgt) / ndir
        X = z_top[..., None] * dirs
        u, v = X @ e1, X @ e2
        cu, cv = np.median(u[235:245, 315:325]) + rng.uniform(-0.08, 0.08), np.median(v[235:245, 315:325]) + rng.uniform(-0.05, 0.05)
        th = rng.uniform(0, np.pi); Lm, Wm = rng.uniform(0.06, 0.10), rng.uniform(0.025, 0.04)
        uu = (u - cu) * np.cos(th) + (v - cv) * np.sin(th); vv = -(u - cu) * np.sin(th) + (v - cv) * np.cos(th)
        obj = (np.abs(uu) < Lm / 2) & (np.abs(vv) < Wm / 2)
        z = np.where(obj, z_top, z_table) + rng.normal(0, 0.0015, z_table.shape)
        valid = rng.random(z.shape) < keep
        valid &= ~((np.abs(r - 20) < 20) & (np.abs(c - 620) < 20))        # structural hole in a corner
        sid = f"pcd{100 + k:04d}"
        with open(os.path.join(d, sid + ".txt"), "w") as f:
            f.write("# .PCD v.7\nVERSION .7\nFIELDS x y z rgb index\nSIZE 4 4 4 4 4\nTYPE F F F F U\nCOUNT 1 1 1 1 1\nWIDTH 1\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS 1\nDATA ascii\n")
            rr, cc = np.nonzero(valid)
            xs, ys, zs = dirs[rr, cc, 0] * z[rr, cc] * 1000, dirs[rr, cc, 1] * z[rr, cc] * 1000, z[rr, cc] * 1000
            f.write("\n".join(f"{a:.3f} {b:.3f} {cz:.3f} 1.0 {i}" for a, b, cz, i in zip(xs, ys, zs, rr * 640 + cc)) + "\n")
        # GT grasps: across the SHORT axis, 3 positions along the long axis
        with open(os.path.join(d, sid + "cpos.txt"), "w") as f:
            for off in (-Lm / 4, 0.0, Lm / 4):
                P = (cu + off * np.cos(th)) * e1 + (cv + off * np.sin(th)) * e2 + dist * nrm      # point on the plane
                zc = P[2]; px = CX + FX * P[0] / zc; py = CY + FY * P[1] / zc
                # grasp axis = short axis of the object, in image coordinates (approx, local)
                p2 = P + (np.cos(th + np.pi / 2) * e1 + np.sin(th + np.pi / 2) * e2) * 0.02
                qx = CX + FX * p2[0] / p2[2]; qy = CY + FY * p2[1] / p2[2]
                ang = np.arctan2(-(qy - py), qx - px)
                Wpx = (Wm * FX / zc) + 12
                rct = cd.grasp_to_rect((py, px), ang, Wpx, 18.0)
                for (a, b) in rct:
                    f.write(f"{b:.2f} {a:.2f}\n")
        truth[sid] = {"z": z * valid, "valid": valid, "obj": obj}
    return truth
