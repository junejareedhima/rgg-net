"""
diagnose.py - Step 0: WHY does a checkpoint fail? Every failed test image gets exactly ONE category, checked in order:
  no_grasp   smoothed-Q peak < 0.2
  position   the pick is farther than half the predicted length from the centre of every GT rectangle
  angle      some GT rectangle has IoU > 0.25 with the prediction but the angle differs by > 30 deg
  size_small angle fine, IoU <= 0.25 with all GT, predicted length < 0.6 x nearest GT length
  size_large same but > 1.6 x
  size_other same, in between (usually offset / aspect)
Prints counts and saves up to --per-cat example pictures per category.
    python diagnose.py --ckpt runs/rgg_v3/final.pt [--tta 8] [--out diag]
"""
import argparse
import os

import numpy as np
import torch

import cornell_data as cd
import grasp_eval as ge
import tta as T
from evaluate import splits_from_cfg


def categorise(r, gt):
    if r["q_at"] < 0.2 or r["width_px"] <= 1.0:
        return "no_grasp"
    ang, L = r["angle"], r["width_px"]
    rect = cd.grasp_to_rect((r["y"], r["x"]), ang, L, L / 2.0)
    centres = gt.mean(1)
    gl, ga = cd.rect_length(gt), cd.rect_angle(gt)
    if len(gt) == 0 or np.min(np.hypot(*(centres - np.array([r["y"], r["x"]])).T)) > max(L / 2.0, 1.0):
        return "position"
    pm = cd.poly_mask(rect)
    ang_ok = np.abs((ang - ga + np.pi / 2) % np.pi - np.pi / 2) <= np.pi / 6
    # angle error: overlap is fine for some GT but its angle is off
    for g, a_ok in zip(gt, ang_ok):
        gm = cd.poly_mask(g); inter = (pm & gm).sum(); uni = pm.sum() + gm.sum() - inter
        if not a_ok and uni > 0 and inter / uni > 0.25:
            return "angle"
    if ang_ok.any():
        nearest = gl[ang_ok][np.argmin(np.hypot(*(centres[ang_ok] - np.array([r["y"], r["x"]])).T))]
        ratio = L / max(nearest, 1e-6)
        return "size_small" if ratio < 0.6 else ("size_large" if ratio > 1.6 else "size_other")
    return "angle"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--select-cfg", default=None)
    p.add_argument("--tta", type=int, default=0, choices=[0, 4, 8])
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--per-cat", type=int, default=12)
    p.add_argument("--out", default="diag")
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args(argv)
    ge.set_device("cpu" if (a.cpu or not torch.cuda.is_available()) else "cuda")
    model, cfg, ck = ge.load_checkpoint(a.ckpt)
    sp = splits_from_cfg(cfg)
    ds = cd.CornellDataset(cfg["root"], cfg["cache"], sp[a.split], augment=False, depth_mode=cfg.get("depth_mode", "euclid"))
    views = {0: None, 4: T.VIEWS4, 8: T.VIEWS8}[a.tta]
    rows, maps = ge.run_eval(model, ds, cfg, views=views, keep_maps=True, **ge.load_select(a.select_cfg))
    cats = {}
    for i, r in enumerate(rows):
        c = "success" if r["success"] else categorise(r, ds.gt_rects(i))
        cats.setdefault(c, []).append(i)
    n, nf = len(rows), sum(len(v) for k, v in cats.items() if k != "success")
    print(f"{a.split}: n={n} success {len(cats.get('success', [])) / n:.3f} | failures {nf}")
    for k in ("no_grasp", "position", "angle", "size_small", "size_large", "size_other"):
        m = len(cats.get(k, []))
        print(f"  {k:11s} {m:4d}  {100 * m / max(1, nf):5.1f}% of failures  {100 * m / n:5.1f}% of all")
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from visualize import draw_panel
    except Exception as e:
        print("pictures skipped:", e); return
    os.makedirs(a.out, exist_ok=True)
    for k, idxs in cats.items():
        if k == "success": continue
        sel = idxs[:a.per_cat]
        fig, axs = plt.subplots(len(sel), 4, figsize=(10, 2.4 * len(sel)))
        axs = np.atleast_2d(axs)
        for ax_row, i in zip(axs, sel):
            draw_panel(ax_row, ds, i, rows[i], maps[i], cfg)
        fig.suptitle(k); fig.tight_layout(); fig.savefig(os.path.join(a.out, f"{k}.png"), dpi=70); plt.close(fig)
    print("pictures in", a.out)


if __name__ == "__main__":
    main()
