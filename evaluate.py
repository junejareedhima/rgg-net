"""
evaluate.py (v3). The ONLY script that reads the test fold. Writes one CSV row per (method, corruption, severity).

  single model:             python evaluate.py --method single --ckpt runs/rgg_v3/final.pt
  + D4 test-time augment.:  python evaluate.py --method single --ckpt runs/rgg_v3/final.pt --tta 8
  MC dropout (T passes):    python evaluate.py --method mc  --ckpt runs/mcd/final.pt --T 10
  deep ensemble:            python evaluate.py --method ens --ckpt runs/e0/final.pt runs/e1/final.pt runs/e2/final.pt

Success = Cornell rectangle metric (a geometric label-agreement score, NOT real-world grasp success).

Failure-detection is reported for FIVE separate confidence scores (higher = more reliable), each with AUROC
(does the score rank correct grasps above wrong ones; 0.5 = useless) and AURC (area under the risk-coverage curve,
lower is better) and the success rate when only the top 80% most confident images are answered (sel80):
  q       smoothed Q at the pick                         (what the baseline already has)
  u       -pooled u at the pick                          (the learned uncertainty head)
  disp    -median distance between the views' own Q-peaks (needs --tta; free, no training)
  cal     logistic regression on ALL features            (fitted on the VALIDATION fold, applied to test)
  cal_noq same without q_at                              (does uncertainty add information beyond Q?)
A confidence only earns credit where it beats `q` with a non-overlapping confidence interval (see ci columns of
success and the bootstrap AUROC CI in the printed summary).
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch

import cornell_data as cd
import grasp_eval as ge
import tta as T
from ggcnn_u import KINDS, Ensemble, mc_predict


def splits_from_cfg(cfg):
    ids = cd.list_samples(cd.resolve_root(cfg["root"]))
    groups = cd.load_groups(cfg["groups"], ids) if (cfg.get("split_mode") == "groups" and cfg.get("groups")) else None
    return cd.make_splits(len(ids), cfg.get("fold", 0), cfg.get("folds", 5), cfg.get("split_mode", "contiguous"), cfg.get("seed", 0), groups)


def boot_auroc_ci(conf, succ, n=300, seed=0):
    conf, succ = np.asarray(conf, float), np.asarray(succ, bool)
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        i = rng.integers(0, len(conf), len(conf))
        a = ge.auroc(conf[i], succ[i])
        if np.isfinite(a):
            v.append(a)
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) > 20 else (float("nan"), float("nan"))


def sel_rate(conf, succ, frac=0.8):
    conf, succ = np.asarray(conf, float), np.asarray(succ, float)
    k = max(1, int(round(frac * len(conf))))
    return float(succ[np.argsort(-conf, kind="stable")[:k]].mean())


def confidences(rows, cal_all, cal_noq):
    X = ge.feature_matrix(rows)
    c = {"q": X[:, 0], "u": X[:, 1], "disp": X[:, 2]}
    c["cal"] = cal_all.predict(X) if cal_all is not None else np.full(len(rows), np.nan)
    c["cal_noq"] = cal_noq.predict(X) if cal_noq is not None else np.full(len(rows), np.nan)
    has_u = np.isfinite([r["u_at"] for r in rows]).all()
    has_v = "pick_disp" in rows[0]
    if not has_u:
        c["u"] = np.full(len(rows), np.nan)
    if not has_v:
        c["disp"] = np.full(len(rows), np.nan)
    return c


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True, choices=["single", "mc", "ens"])
    p.add_argument("--ckpt", nargs="+", required=True)
    p.add_argument("--T", type=int, default=10, help="MC-dropout passes")
    p.add_argument("--tta", type=int, default=0, choices=[0, 4, 8], help="number of D4 test-time-augmentation views")
    p.add_argument("--select-cfg", default=None, help="select_cfg.json from tune_select.py (pick mode / sigma / window)")
    p.add_argument("--kappa", type=float, default=0.0, help="S = Q - kappa*U/u_scale for the pick (0 = pick by Q only)")
    p.add_argument("--kinds", nargs="+", default=list(KINDS))
    p.add_argument("--severities", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--cal-severities", type=int, nargs="+", default=[2, 4], help="severities used on the VAL fold to fit the calibrator")
    p.add_argument("--no-calibrate", action="store_true")
    p.add_argument("--no-ema", action="store_true", help="use the raw weights instead of the EMA weights")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--out", default="results.csv")
    p.add_argument("--tag", default=None)
    a = p.parse_args(argv)

    torch.set_num_threads(a.threads)
    ge.set_device("cpu" if (a.cpu or not torch.cuda.is_available()) else "cuda")
    loaded = [ge.load_checkpoint(c, use_ema=not a.no_ema) for c in a.ckpt]
    cfg = loaded[0][1]
    if a.method == "ens":
        model_fn = Ensemble([m for m, _, _ in loaded]).to(ge.DEVICE).eval()
    elif a.method == "mc":
        model = loaded[0][0]
        model_fn = lambda x: mc_predict(model, x, a.T)
    else:
        model_fn = loaded[0][0]
    u_scale = loaded[0][2].get("u_scale", 1.0)
    views = {0: None, 4: T.VIEWS4, 8: T.VIEWS8}[a.tta]
    sp = splits_from_cfg(cfg)
    mk = lambda idx: cd.CornellDataset(cfg["root"], cfg["cache"], idx, augment=False, depth_mode=cfg.get("depth_mode", "euclid"))
    val_ds, test_ds = mk(sp["val"]), mk(sp["test"])
    tag = a.tag or f"{a.method}{'+tta' + str(a.tta) if a.tta else ''}"
    print(f"{tag}: {len(loaded)} model(s) | val {len(val_ds)} test {len(test_ds)} | arch {cfg['arch']} prep {cfg.get('prep')} depth {cfg.get('depth_mode')}")

    sel = ge.load_select(a.select_cfg)
    if sel:
        print('selection settings:', sel)
    run = lambda ds, kind, sev: ge.run_eval(model_fn, ds, cfg, kind=kind, severity=sev, batch=a.batch, kappa=a.kappa,
                                           u_scale=u_scale, limit=a.limit, views=views, **sel)

    # ---- calibrators from the VALIDATION fold
    cal_all = cal_noq = None
    if not a.no_calibrate:
        t0 = time.time()
        vrows = run(val_ds, None, 0)
        for kind in a.kinds:
            for sev in a.cal_severities:
                vrows += run(val_ds, kind, sev)
        X, y = ge.feature_matrix(vrows), np.array([r["success"] for r in vrows])
        keep = [i for i in range(X.shape[1]) if X[:, i].std() > 0]            # drop constant (unavailable) features
        cal_all = ge.Calibrator().fit(X, y, cols=keep)
        cal_noq = ge.Calibrator().fit(X, y, cols=[i for i in keep if i != 0]) if len([i for i in keep if i != 0]) else None
        print(f"calibrator fitted on {len(vrows)} validation predictions ({time.time() - t0:.0f}s), features used: {[ge.FEATS[i] for i in keep]}")

    # ---- test conditions
    conds = [(None, 0)] + [(k, s) for k in a.kinds for s in a.severities]
    fields = ["method", "kind", "severity", "n", "success", "ci_lo", "ci_hi", "invalid_frac"]
    confs = ["q", "u", "disp", "cal", "cal_noq"]
    for c in confs:
        fields += [f"auroc_{c}", f"aurc_{c}", f"sel80_{c}"]
    out_rows = []
    for kind, sev in conds:
        rows = run(test_ds, kind, sev)
        succ = np.array([r["success"] for r in rows])
        lo, hi = ge.boot_ci(succ)
        rec = {"method": tag, "kind": kind or "clean", "severity": sev, "n": len(rows), "success": round(float(succ.mean()), 4),
               "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "invalid_frac": round(float(np.mean([r["invalid_frac"] for r in rows])), 4)}
        cf = confidences(rows, cal_all, cal_noq)
        for c in confs:
            v = cf[c]
            if np.isfinite(v).all() and 0 < succ.sum() < len(succ):
                rec[f"auroc_{c}"] = round(ge.auroc(v, succ), 4)
                rec[f"aurc_{c}"] = round(ge.risk_coverage(v, succ)[2], 4)
                rec[f"sel80_{c}"] = round(sel_rate(v, succ), 4)
            else:
                rec[f"auroc_{c}"] = rec[f"aurc_{c}"] = rec[f"sel80_{c}"] = float("nan")
        out_rows.append(rec)
        print(f"{rec['kind']:8s} sev{sev}: success {rec['success']:.3f} [{lo:.3f},{hi:.3f}] | AUROC " +
              " ".join(f"{c}={rec[f'auroc_{c}']:.3f}" for c in confs), flush=True)

    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerows(out_rows)
    print(f"appended {len(out_rows)} rows to {a.out}")

    # ---- AUROC confidence intervals on the CLEAN condition (the headline comparison)
    rows = run(test_ds, None, 0)
    succ = np.array([r["success"] for r in rows])
    cf = confidences(rows, cal_all, cal_noq)
    print(f"clean test, AUROC with 95% bootstrap CI (n={len(succ)}, {int((~succ).sum())} failures):")
    for c in confs:
        if np.isfinite(cf[c]).all() and 0 < succ.sum() < len(succ):
            lo, hi = boot_auroc_ci(cf[c], succ)
            print(f"   {c:8s} {ge.auroc(cf[c], succ):.3f}  [{lo:.3f}, {hi:.3f}]")


if __name__ == "__main__":
    main()
