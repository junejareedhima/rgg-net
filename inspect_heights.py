"""
inspect_heights.py - are the objects ABOVE or BELOW the fitted table plane in your data? (Your overview pictures show
the objects as black = far below the table in the height panel, which a physical object on a table should not be.)
    python inspect_heights.py --root kaggle --cache D:/gg-cc/cornell_cache [--n 80] [--out heights]
Per image: median height h (mm) of the pixels inside the labelled grasp rectangles, the fraction of those pixels
above +15 mm and below -15 mm, and the fraction of valid crop pixels beyond the +-100 mm input clamp.
Writes heights/heights.png (6 crops, diverging colour scale +-150 mm) and heights/heights.csv.
"""
import argparse, csv, os
import numpy as np, torch
import cornell_data as cd, depthprep as dp


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="kaggle"); ap.add_argument("--cache", default="cornell_cache")
    ap.add_argument("--n", type=int, default=80); ap.add_argument("--out", default="heights")
    a = ap.parse_args(argv); os.makedirs(a.out, exist_ok=True)
    root = cd.resolve_root(a.root); ids = cd.list_samples(root)
    pick = np.linspace(0, len(ids) - 1, min(a.n, len(ids))).astype(int)
    recs, shots = [], []
    for k in pick:
        sid = ids[k]; rects = cd.load_rects(cd._paths(root, sid)[1])
        z, v = cd.load_depth(root, a.cache, sid, "z"); top, left = cd.crop_origin(rects)
        zc, vc = z[top:top + 300, left:left + 300], v[top:top + 300, left:left + 300]
        d = torch.tensor(zc)[None, None].float(); vv = torch.tensor(vc.astype(np.float32))[None, None]
        h, ok = dp.height_map(d * vv, vv); h = h[0, 0].numpy()
        foot = np.zeros((300, 300), bool)
        for g in rects - np.array([top, left]): foot |= cd.poly_mask(g)
        f = foot & vc
        r = {"id": sid, "foot_median_mm": float(np.median(h[f]) * 1e3) if f.any() else np.nan,
             "foot_above15": float((h[f] > 0.015).mean()) if f.any() else np.nan, "foot_below15": float((h[f] < -0.015).mean()) if f.any() else np.nan,
             "beyond_clamp": float((np.abs(h[vc]) > 0.1).mean()), "table_level_mm": float(np.median(zc[vc]) * 1e3), "fit_ok": bool(ok[0])}
        recs.append(r)
        if len(shots) < 6 and k % 7 == 0: shots.append((sid, h, vc, rects - np.array([top, left])))
    with open(os.path.join(a.out, "heights.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(recs[0].keys())); w.writeheader(); w.writerows(recs)
    col = lambda k: np.array([r[k] for r in recs], float)
    print("=== HEIGHTS SUMMARY (paste this back) ===")
    print(f"images {len(recs)} | median depth of crop {np.nanmedian(col('table_level_mm')):.0f} mm | plane fit fell back: {int((~col('fit_ok').astype(bool)).sum())}")
    print(f"object-footprint median height: median {np.nanmedian(col('foot_median_mm')):.1f} mm, p10 {np.nanpercentile(col('foot_median_mm'), 10):.1f}, p90 {np.nanpercentile(col('foot_median_mm'), 90):.1f}")
    print(f"images whose footprint is mostly ABOVE the table (median > +15 mm): {(col('foot_median_mm') > 15).sum()}")
    print(f"images whose footprint is mostly BELOW the table (median < -15 mm): {(col('foot_median_mm') < -15).sum()}")
    print(f"mean fraction of footprint pixels above +15 mm {np.nanmean(col('foot_above15')):.2f} | below -15 mm {np.nanmean(col('foot_below15')):.2f}")
    print(f"mean fraction of valid crop pixels beyond the +-100 mm input clamp: {np.nanmean(col('beyond_clamp')):.3f}")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, axs = plt.subplots(2, 3, figsize=(11, 7.5))
        for ax, (sid, h, vc, rr) in zip(axs.ravel(), shots):
            im = ax.imshow(np.where(vc, h, np.nan), cmap="coolwarm", vmin=-0.15, vmax=0.15)
            for g in rr: p = np.vstack([g, g[:1]]); ax.plot(p[:, 1], p[:, 0], "k", lw=0.8)
            ax.set_title(sid[-8:], fontsize=8); ax.axis("off")
        fig.colorbar(im, ax=axs, label="height above fitted table (m)", shrink=0.7); fig.savefig(os.path.join(a.out, "heights.png"), dpi=90)
        print("saved", os.path.join(a.out, "heights.png"))
    except Exception as e:
        print("figure skipped:", e)


if __name__ == "__main__":
    main()
