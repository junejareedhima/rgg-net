"""
audit_cornell.py - measures on the REAL data what the preprocessing assumes. Run once, paste the summary back.
    python audit_cornell.py --root kaggle --cache cornell_cache [--limit 885] [--out audit]
Per image (300x300 GT-centred crop unless stated) -> audit/audit.csv, summary printed, 3 PNG figures:
  1  invalid fraction in the crop; mean invalid map over all frames (structural border vs random dropout)
  2  hole sizes (connected components) and fraction of invalid pixels within 5 px of a depth edge (jump > 15 mm)
  3  fraction of the object footprint (union of GT rectangles) that is invalid
  4  table residual (robust sigma, mm) after a plane fit: euclid/z-fit, z/z-fit, z/disparity-fit (ours); tilt estimate
     (assumes fx=fy=525, only to report an angle; the fit itself needs no intrinsics)
  5  object coverage of the crop (fraction of valid pixels > 15 mm above the table); how many exceed 30% / 45%
  6  border-ring contamination (fraction of valid ring pixels > 15 mm above the table)
  7  table noise sigma on the flattest 40x40 patch vs depth
  8  distance between the GT-centred crop centre and the object centroid found without labels (for a no-leakage crop)
"""
import argparse
import csv
import os

import numpy as np
import torch
from scipy import ndimage as ndi

import cornell_data as cd
import depthprep as dp


def robust_sigma(x):
    return 1.4826 * np.median(np.abs(x - np.median(x))) if x.size else float("nan")


def edge_mask(z, v, jump=0.015):
    zz = z * v
    gx = np.abs(zz[:, 1:] - zz[:, :-1]) * v[:, 1:] * v[:, :-1]
    gy = np.abs(zz[1:] - zz[:-1]) * v[1:] * v[:-1]
    e = np.zeros_like(v, bool)
    e[:, 1:] |= gx > jump; e[:, :-1] |= gx > jump; e[1:] |= gy > jump; e[:-1] |= gy > jump
    return e


def fit(z, v, domain):
    d, vv = torch.tensor(z)[None, None].float(), torch.tensor(v.astype(np.float32))[None, None]
    zt, ok = dp.fit_table_plane(d * vv, vv, domain=domain)
    return zt[0, 0].numpy(), bool(ok[0])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="kaggle"); ap.add_argument("--cache", default="cornell_cache")
    ap.add_argument("--limit", type=int, default=None); ap.add_argument("--out", default="audit")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    root = cd.resolve_root(a.root); ids = cd.list_samples(root)[: a.limit]
    inv_sum = np.zeros((cd.H, cd.W)); recs = []; hole_sizes = []
    for n, sid in enumerate(ids):
        rects = cd.load_rects(cd._paths(root, sid)[1])
        ze, ve = cd.load_depth(root, a.cache, sid, "euclid"); z, v = cd.load_depth(root, a.cache, sid, "z")
        inv_sum += ~v
        top, left = cd.crop_origin(rects); sl = (slice(top, top + 300), slice(left, left + 300))
        zc, vc, ec = z[sl], v[sl], ze[sl]
        r = {"id": sid, "invalid_full": float(1 - v.mean()), "invalid_crop": float(1 - vc.mean())}
        lab, nl = ndi.label(~vc); sizes = np.bincount(lab.ravel())[1:] if nl else np.array([])
        hole_sizes += sizes.tolist()
        r["n_holes"], r["max_hole_px"] = int(nl), int(sizes.max()) if nl else 0
        em = ndi.binary_dilation(edge_mask(zc, vc.astype(np.float32)), iterations=5)
        r["invalid_near_edge"] = float((~vc & em).sum() / max(1, (~vc).sum()))
        foot = np.zeros((300, 300), bool)
        for g in rects - np.array([top, left]): foot |= cd.poly_mask(g)
        r["footprint_invalid"] = float((~vc & foot).sum() / max(1, foot.sum()))
        # plane fits
        zt_e, _ = fit(ec, vc, "z"); zt_z, _ = fit(zc, vc, "z"); zt_d, ok = fit(zc, vc, "disparity")
        for name, zt, dd in (("euclid_zfit", zt_e, ec), ("z_zfit", zt_z, zc), ("z_dispfit", zt_d, zc)):
            res = (dd - zt)[vc]; r[f"sigma_{name}_mm"] = float(robust_sigma(res[np.abs(res) < 0.03]) * 1e3)
        r["fit_ok"] = ok
        h = (zt_d - zc) * vc
        r["coverage"] = float(((h > 0.015) & vc).sum() / max(1, vc.sum()))
        ring = np.zeros((300, 300), bool); ring[:25] = ring[-25:] = True; ring[:, :25] = ring[:, -25:] = True
        r["ring_contam"] = float(((h > 0.015) & vc & ring).sum() / max(1, (vc & ring).sum()))
        # table noise: flattest 40x40 window among a coarse grid, residual std in mm
        best = np.inf
        for yy in range(0, 260, 20):
            for xx in range(0, 260, 20):
                w, wv = (zc - zt_d)[yy:yy + 40, xx:xx + 40], vc[yy:yy + 40, xx:xx + 40]
                if wv.mean() > 0.5:
                    s = float(w[wv].std()); best = min(best, s)
        r["noise_flat_mm"] = best * 1e3 if np.isfinite(best) else float("nan"); r["mean_depth_m"] = float(zc[vc].mean())
        # tilt estimate (pixel-coordinate plane fit of 1/z on inliers)
        rr, cc = np.nonzero(vc & (np.abs(zc - zt_d) < 0.012)); disp = 1.0 / zc[rr, cc]
        A = np.c_[np.ones_like(rr), cc - 150.0, rr - 150.0]; coef = np.linalg.lstsq(A, disp, rcond=None)[0]
        nv = np.array([coef[1] * 525.0, coef[2] * 525.0, coef[0] + 0 * coef[1]]); r["tilt_deg"] = float(np.degrees(np.arctan2(np.hypot(nv[0], nv[1]), abs(nv[2]))))
        # label-free object centroid on the full frame
        zt_f, _ = fit(z, v, "disparity"); hf = (zt_f - z) * v
        m = (hf > 0.015) & (hf < 0.15); m[:40] = m[-40:] = False; m[:, :40] = m[:, -40:] = False
        m = ndi.binary_opening(m, iterations=2); lab2, n2 = ndi.label(m)
        if n2:
            big = np.argmax(np.bincount(lab2.ravel())[1:]) + 1; cy, cx = ndi.center_of_mass(lab2 == big)
            gc = rects.reshape(-1, 2).mean(0); r["centroid_dist_px"] = float(np.hypot(cy - gc[0], cx - gc[1]))
        else:
            r["centroid_dist_px"] = float("nan")
        recs.append(r)
        if (n + 1) % 50 == 0: print(f"  {n + 1}/{len(ids)}", flush=True)
    with open(os.path.join(a.out, "audit.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys())); w.writeheader(); w.writerows(recs)
    col = lambda k: np.array([r[k] for r in recs], float)
    q = lambda k: f"mean {np.nanmean(col(k)):.3f}  median {np.nanmedian(col(k)):.3f}  p90 {np.nanpercentile(col(k), 90):.3f}  max {np.nanmax(col(k)):.3f}"
    print("\n=== AUDIT SUMMARY (paste this back) ===")
    print("n images", len(recs))
    for k in ("invalid_full", "invalid_crop", "invalid_near_edge", "footprint_invalid", "sigma_euclid_zfit_mm", "sigma_z_zfit_mm",
              "sigma_z_dispfit_mm", "tilt_deg", "coverage", "ring_contam", "noise_flat_mm", "mean_depth_m", "centroid_dist_px"):
        print(f"{k:22s} {q(k)}")
    print(f"hole sizes px: median {np.median(hole_sizes) if hole_sizes else 0:.0f}, p90 {np.percentile(hole_sizes, 90) if hole_sizes else 0:.0f}, max {max(hole_sizes) if hole_sizes else 0}")
    print(f"crops with coverage > 30%: {(col('coverage') > .3).sum()}, > 45%: {(col('coverage') > .45).sum()} | ring contam > 10%: {(col('ring_contam') > .1).sum()} | plane fit fell back: {int((~col('fit_ok').astype(bool)).sum())}")
    print(f"crops whose disparity-fit table sigma > 3 mm: {(col('sigma_z_dispfit_mm') > 3).sum()}")
    print(f"label-free centroid within 50 px of the GT centre: {np.nanmean(col('centroid_dist_px') < 50):.1%}")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        plt.figure(figsize=(6, 4.5)); plt.imshow(inv_sum / len(ids), cmap="viridis"); plt.colorbar(label="P(missing)"); plt.title("mean missing-depth map")
        plt.savefig(os.path.join(a.out, "fig1_invalid_map.png"), dpi=90); plt.close()
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.5))
        ax[0].hist(col("invalid_crop"), 30); ax[0].set_title("invalid fraction in crop"); ax[1].hist(col("coverage"), 30); ax[1].set_title("object coverage of crop")
        ax[2].hist(hole_sizes, 50, log=True); ax[2].set_title("hole sizes (px)"); fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig2_hist.png"), dpi=90); plt.close(fig)
        plt.figure(figsize=(6, 4)); [plt.hist(col(k), 40, alpha=.5, label=k) for k in ("sigma_euclid_zfit_mm", "sigma_z_zfit_mm", "sigma_z_dispfit_mm")]
        plt.legend(); plt.xlabel("table residual sigma (mm)"); plt.savefig(os.path.join(a.out, "fig3_plane_residual.png"), dpi=90); plt.close()
    except Exception as e:
        print("figures skipped:", e)


if __name__ == "__main__":
    main()
