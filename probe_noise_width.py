"""
probe_noise_width.py - two diagnostics on a trained checkpoint (test fold, single pass, diagnosis only - never tune on it).
    python probe_noise_width.py --ckpt runs\\F\\final.pt
1. NOISE PROBE: does injected noise really change the depth and the network input, and does it change the output?
   (Your noise results were flat even at sigma ~ 400 mm, which should be impossible if the noise reaches the model.)
2. WIDTH DIAGNOSTIC: success when the predicted grasp length is multiplied by 0.6 ... 1.2. Your failures were mostly
   'predicted rectangle too long'; if success moves a lot, the width head is biased.  Diagnostic only.
"""
import argparse
import numpy as np
import torch
import cornell_data as cd
import grasp_eval as ge
import ggcnn_u as G
from evaluate import splits_from_cfg


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--cpu", action="store_true"); ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    ge.set_device("cpu" if (a.cpu or not torch.cuda.is_available()) else "cuda")
    model, cfg, _ = ge.load_checkpoint(a.ckpt)
    ds = cd.CornellDataset(cfg["root"], cfg["cache"], splits_from_cfg(cfg)["test"], augment=False, depth_mode=cfg.get("depth_mode", "euclid"))
    items = [ds[i] for i in range(8)]
    depth = torch.from_numpy(np.stack([it["depth"] for it in items])); valid = torch.from_numpy(np.stack([it["valid"] for it in items]))
    vv = valid > 0
    print("1. NOISE PROBE (8 test images)")
    print(f"   raw depth on valid pixels: min {depth[vv].min():.3f}  median {depth[vv].median():.3f}  max {depth[vv].max():.3f}  dtype {depth.dtype}")
    x0 = ge.make_input(depth.to(ge.DEVICE), valid.to(ge.DEVICE), cfg)
    with torch.no_grad():
        o0 = model(x0)
    for k in (0.005, 0.08, 0.64):
        old = G._NOISE_K[4]; G._NOISE_K[4] = k
        try:
            dn, vn = G.corrupt(depth, valid, "noise", 5, torch.Generator().manual_seed(0))
        finally:
            G._NOISE_K[4] = old
        x1 = ge.make_input(dn.to(ge.DEVICE), vn.to(ge.DEVICE), cfg)
        with torch.no_grad():
            o1 = model(x1)
        dd = (dn - depth)[vv]
        print(f"   k={k:5.3f}: depth change std {dd.std() * 1e3:8.2f} mm | input ch0 change std {(x1[:, 0] - x0[:, 0]).std():.3f} "
              f"| input ch0 std itself {x0[:, 0].std():.3f} | mean |dQ| {(o1['q'] - o0['q']).abs().mean():.4f} | mean Q {o0['q'].mean():.4f}")
    print("   -> if 'depth change std' is ~0 the noise is not being applied; if it is large but 'input change' and |dQ| are ~0 the input pipeline is hiding it.")

    print("\n2. WIDTH DIAGNOSTIC (full test fold, single pass, predicted length x scale)")
    for s in (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2):
        def f(x, s=s):
            o = model(x); o = dict(o); o["w"] = o["w"] * s; return o
        rows = ge.run_eval(f, ds, cfg)
        succ = np.array([r["success"] for r in rows]); lo, hi = ge.boot_ci(succ)
        print(f"   length x {s:.1f}: {succ.mean():.3f} [{lo:.3f},{hi:.3f}]   mean predicted length {np.mean([r['width_px'] for r in rows]):.0f}px")
    gl = np.concatenate([cd.rect_length(ds.gt_rects(i)) for i in range(len(ds))])
    print(f"   GT rectangle length (px): median {np.median(gl):.0f}, p10 {np.percentile(gl, 10):.0f}, p90 {np.percentile(gl, 90):.0f}")


if __name__ == "__main__":
    main()
