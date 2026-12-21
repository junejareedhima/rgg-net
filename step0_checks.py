"""
step0_checks.py - cheap inference-only checks on a trained checkpoint (no retraining). Reads the TEST fold for
diagnosis only (nothing is tuned here).
    python step0_checks.py --ckpt runs/F/final.pt
Prints four blocks:
  A  does the model use the height values?  (normal / heights zeroed / heights shuffled / valid-mask all ones)
  B  noise beyond severity 5               (sigma = k * z^2 with k = 0.08 (sev 5), 0.16, 0.32, 0.64)
  C  trivial baselines on the same crops   (fixed centre pick; centre-of-object pick with angle from the principal axis)
  D  sign check: raw z of the object footprint minus raw z of the border ring (negative = object CLOSER than the table)
"""
import argparse
import numpy as np
import torch
from scipy import ndimage as ndi

import cornell_data as cd
import depthprep as dp
import grasp_eval as ge
import ggcnn_u as G
from evaluate import splits_from_cfg


def rate(rows):
    s = np.array([r["success"] for r in rows]); lo, hi = ge.boot_ci(s)
    return f"{s.mean():.3f} [{lo:.3f},{hi:.3f}]"


def judge_fixed(ds, picks):
    ok = []
    for i, (y, x, ang, L) in enumerate(picks):
        ok.append(bool(cd.rect_iou_match(cd.grasp_to_rect((y, x), ang, L, L / 2.0), ang, ds.gt_rects(i))))
    return np.array(ok)


def principal_pick(ds, i, across=True):
    d, v, _ = ds.base(i)
    dt, vv = torch.tensor(d * v)[None, None].float(), torch.tensor(v.astype(np.float32))[None, None]
    h = dp.height_map(dt, vv)[0][0, 0].numpy()
    m = ndi.binary_opening((np.abs(h) > 0.015) & v, iterations=2)
    lab, n = ndi.label(m)
    if n == 0:
        return 150, 150, 0.0, 40.0
    best, bd = None, 1e9
    for k in range(1, n + 1):
        ys, xs = np.nonzero(lab == k)
        if len(ys) < 150:
            continue
        dd = np.hypot(ys.mean() - 150, xs.mean() - 150)
        if dd < bd:
            best, bd = k, dd
    if best is None:
        return 150, 150, 0.0, 40.0
    ys, xs = np.nonzero(lab == best)
    pts = np.stack([xs - xs.mean(), -(ys - ys.mean())], 1).astype(float)          # x right, y UP (repo angle convention)
    w, V = np.linalg.eigh(np.cov(pts.T)); major = V[:, 1]; minor = V[:, 0]
    ang_major = float(np.arctan2(major[1], major[0]))
    ang = ang_major + (np.pi / 2 if across else 0.0)
    ang = (ang + np.pi / 2) % np.pi - np.pi / 2
    gdir = np.array([np.cos(ang), np.sin(ang)])
    L = float(np.clip(np.ptp(pts @ gdir), 10, 150))
    return int(round(ys.mean())), int(round(xs.mean())), ang, L


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--cpu", action="store_true"); ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    ge.set_device("cpu" if (a.cpu or not torch.cuda.is_available()) else "cuda")
    model, cfg, _ = ge.load_checkpoint(a.ckpt)
    sp = splits_from_cfg(cfg)
    mk = lambda idx: cd.CornellDataset(cfg["root"], cfg["cache"], idx, augment=False, depth_mode=cfg.get("depth_mode", "euclid"))
    ds, dv = mk(sp["test"]), mk(sp["val"])
    print(f"checkpoint {a.ckpt} | test n={len(ds)}")
    nh = ge.in_channels(cfg) - 1   # height channels; the last channel is the valid mask

    def wrap(kind):
        def f(x):
            x = x.clone()
            if kind == "zero":
                x[:, :nh] = 0
            elif kind == "shuffle":
                g = torch.Generator().manual_seed(0)
                for b in range(x.shape[0]):
                    perm = torch.randperm(x.shape[2] * x.shape[3], generator=g)
                    for c in range(nh):
                        x[b, c] = x[b, c].flatten()[perm.to(x.device)].view(x.shape[2], x.shape[3])
            elif kind == "mask1":
                x[:, nh:] = 1
            return model(x)
        return f

    print("\nA. does the model use the height values?")
    for kind, name in (("normal", "normal"), ("zero", "heights zeroed, mask kept"), ("shuffle", "heights shuffled, mask kept"), ("mask1", "valid-mask set to all ones")):
        print(f"   {name:30s} success {rate(ge.run_eval(wrap(kind), ds, cfg))}", flush=True)

    print("\nB. noise beyond severity 5 (sev 5 is k=0.08, ~51 mm at 0.8 m)")
    old = G._NOISE_K[4]
    try:
        for k in (0.08, 0.16, 0.32, 0.64):
            G._NOISE_K[4] = k
            print(f"   k={k:4.2f} (~{k * 640:.0f} mm)   success {rate(ge.run_eval(model, ds, cfg, kind='noise', severity=5))}", flush=True)
    finally:
        G._NOISE_K[4] = old

    print("\nC. trivial baselines (same GT-centred crops)")
    Ls = np.median(np.concatenate([cd.rect_length(dv.gt_rects(i)) for i in range(len(dv))]))
    best_ang, best_s = 0.0, -1
    for ang in np.radians(np.arange(-90, 90, 15)):
        s = judge_fixed(dv, [(150, 150, ang, Ls)] * len(dv)).mean()
        if s > best_s: best_s, best_ang = s, ang
    ok = judge_fixed(ds, [(150, 150, best_ang, Ls)] * len(ds))
    print(f"   fixed centre, best constant angle {np.degrees(best_ang):.0f} deg (chosen on val), width {Ls:.0f}px: {ok.mean():.3f} [{ge.boot_ci(ok)[0]:.3f},{ge.boot_ci(ok)[1]:.3f}]")
    for across, nm in ((True, "across the object's long axis"), (False, "along the object's long axis")):
        ok = judge_fixed(ds, [principal_pick(ds, i, across) for i in range(len(ds))])
        print(f"   object centroid + principal-axis angle ({nm}): {ok.mean():.3f} [{ge.boot_ci(ok)[0]:.3f},{ge.boot_ci(ok)[1]:.3f}]", flush=True)

    print("\nD. sign check on raw z (mm): object footprint median minus border-ring median")
    diffs = []
    for i in range(len(ds)):
        d, v, _ = ds.base(i); rects = ds.gt_rects(i)
        foot = np.zeros((300, 300), bool)
        for g in rects: foot |= cd.poly_mask(g)
        ring = np.zeros((300, 300), bool); ring[:25] = ring[-25:] = True; ring[:, :25] = ring[:, -25:] = True
        f, r = foot & v, ring & v
        if f.sum() > 20 and r.sum() > 100: diffs.append((np.median(d[f]) - np.median(d[r])) * 1e3)
    diffs = np.array(diffs)
    print(f"   median {np.median(diffs):+.1f} mm | p10 {np.percentile(diffs, 10):+.1f} | p90 {np.percentile(diffs, 90):+.1f} | farther than ring (> +10 mm): {(diffs > 10).sum()} of {len(diffs)}, closer (< -10 mm): {(diffs < -10).sum()}")
    print("   (the ring is NOT the fitted plane, so a tilted table adds a few mm of offset; use inspect_heights.py for the plane-based number)")


if __name__ == "__main__":
    main()
