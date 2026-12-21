"""
tune_select.py - inference-only: choose HOW the grasp is picked from the predicted maps, using the VALIDATION fold only.
No retraining. Runs the network once per fold (optionally with D4 test-time augmentation and/or several checkpoints
averaged = ensemble), caches the averaged maps, then tries pick settings:
   sigma  Gaussian smoothing of Q before the pick        (baseline 2)
   mode   argmax | plateau (centre of the region Q >= frac * max Q; fixes picks on the EDGE of a saturated Q blob)
   frac   plateau threshold                              win  window used to read angle/width at the pick
A new setting must beat the baseline by >= 2 validation images, otherwise the baseline is kept (the val fold is small;
this guards against picking noise). Test is reported ONCE for the baseline and for the chosen setting.
    python tune_select.py --ckpt runs/F/final.pt --tta 8 --out select_cfg.json
    python tune_select.py --ckpt runs/F/final.pt runs/F2/final.pt runs/F3/final.pt --tta 8   # ensemble
"""
import argparse
import itertools
import json

import numpy as np
import torch

import cornell_data as cd
import grasp_eval as ge
import tta as T
from evaluate import splits_from_cfg
from ggcnn_u import Ensemble, select_grasp, smooth


def judge(maps, ds, sel, q_min=0.2):
    succ = []
    for i, m in enumerate(maps):
        out = {k: torch.from_numpy(v.astype(np.float32))[None, None] for k, v in m.items() if k in ("q", "cos", "sin", "w")}
        r = select_grasp(out, kappa=0.0, sigma=sel["sigma"], win=sel["win"], mode=sel["mode"], frac=sel["frac"])
        y, x, ang, wpx = int(r["y"][0]), int(r["x"][0]), float(r["angle"][0]), float(r["width"][0]) * 150.0
        q_at = float(smooth(out["q"], sel["sigma"])[0, 0, y, x])
        ok = False
        if q_at >= q_min and wpx > 1.0:
            ok = cd.rect_iou_match(cd.grasp_to_rect((y, x), ang, wpx, wpx / 2.0), ang, ds.gt_rects(i))
        succ.append(bool(ok))
    return np.array(succ)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", nargs="+", required=True)
    p.add_argument("--tta", type=int, default=8, choices=[0, 4, 8])
    p.add_argument("--out", default="select_cfg.json")
    p.add_argument("--min-gain", type=int, default=2, help="validation images a new setting must gain over the baseline")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    ge.set_device("cpu" if (a.cpu or not torch.cuda.is_available()) else "cuda")
    loaded = [ge.load_checkpoint(c) for c in a.ckpt]
    cfg = loaded[0][1]
    fn = Ensemble([m for m, _, _ in loaded]).to(ge.DEVICE).eval() if len(loaded) > 1 else loaded[0][0]
    views = {0: None, 4: T.VIEWS4, 8: T.VIEWS8}[a.tta]
    sp = splits_from_cfg(cfg)
    cache = {}
    for name in ("val", "test"):
        ds = cd.CornellDataset(cfg["root"], cfg["cache"], sp[name], augment=False, depth_mode=cfg.get("depth_mode", "euclid"))
        _, maps = ge.run_eval(fn, ds, cfg, views=views, keep_maps=True)
        cache[name] = (ds, [{k: v.astype(np.float16) for k, v in m.items()} for m in maps])
        print(f"{name}: maps cached for {len(maps)} images", flush=True)
    base = {"sigma": 2.0, "mode": "argmax", "frac": 0.9, "win": 5}
    grid = []
    for sigma, win in itertools.product([2.0, 4.0, 6.0, 8.0], [1, 5, 9, 15]):
        grid.append({"sigma": sigma, "mode": "argmax", "frac": 0.9, "win": win})
        for frac in (0.95, 0.9, 0.8, 0.7):
            grid.append({"sigma": sigma, "mode": "plateau", "frac": frac, "win": win})
    ds_v, mv = cache["val"]
    res = [(judge(mv, ds_v, c), c) for c in grid]
    base_v = judge(mv, ds_v, base)
    res.sort(key=lambda t: -t[0].sum())
    print(f"\nvalidation (n={len(mv)}): baseline {base_v.mean():.3f}")
    for s_, c in res[:8]:
        print(f"   {s_.mean():.3f}  {c}")
    best_s, best_c = res[0]
    chosen = best_c if best_s.sum() >= base_v.sum() + a.min_gain else base
    ds_t, mt = cache["test"]
    tb, tc = judge(mt, ds_t, base), judge(mt, ds_t, chosen)
    lo_b, hi_b = ge.boot_ci(tb); lo_c, hi_c = ge.boot_ci(tc)
    print(f"\nTEST (n={len(mt)}, read once):")
    print(f"   baseline {base}: {tb.mean():.3f} [{lo_b:.3f},{hi_b:.3f}]")
    print(f"   chosen   {chosen}: {tc.mean():.3f} [{lo_c:.3f},{hi_c:.3f}]" + ("   (baseline kept: no validation gain >= %d images)" % a.min_gain if chosen is base else ""))
    json.dump(chosen, open(a.out, "w"))
    print(f"saved {a.out}  -> use with:  python evaluate.py ... --select-cfg {a.out}")


if __name__ == "__main__":
    main()
