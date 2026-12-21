"""
grasp_eval.py (v3) - model building, input pipeline, checkpoint loading and the evaluation loop shared by
train.py / evaluate.py / diagnose.py / visualize.py.

Success = Cornell rectangle metric (IoU > 0.25 AND angle within 30 deg of ANY labelled rectangle) with the smoothed-Q
peak >= 0.2 (as in the official code). It is a geometric label-agreement score, NOT real-world grasp success.

Input pipeline config `cfg` (stored in every checkpoint so evaluation always matches training):
    depth_mode : 'z' | 'euclid'
    prep       : 'h'  -> depthprep.preprocess_h  (disparity plane removal, height input; recommended)
                 'legacy' -> v1/v2 preprocessing (mean-centred depth, plain fill)
    fill       : 'both' | 'softmin' | 'mean' | 'none'   (prep == 'h' only)
"""
import numpy as np
import torch
import torch.nn.functional as F

import cornell_data as cd
import depthprep as dp
import tta as T
from ggcnn_u import GGCNN, GGCNNU, RGGNet, corrupt, preprocess as legacy_preprocess, smooth, select_grasp

DEVICE = torch.device("cpu")


def set_device(dev):
    global DEVICE
    DEVICE = torch.device(dev)


# ------------------------------------------------------------------------------ input pipeline
def in_channels(cfg):
    if cfg.get("prep", "h") == "legacy":
        return 1 if cfg["arch"] == "ggcnn" else 2
    return dp.n_input_channels(cfg.get("fill", "both"))


def make_input(depth, valid, cfg):
    """(B,1,H,W) metres + validity -> model input on the same device as `depth`."""
    if cfg.get("prep", "h") == "legacy":
        x = legacy_preprocess(depth, valid)
        return x[:, :1] if cfg["arch"] == "ggcnn" else x
    return dp.preprocess_h(depth, valid, domain=cfg.get("domain", "disparity"), fill=cfg.get("fill", "both"))


# ------------------------------------------------------------------------------ models
def build_model(cfg):
    arch, unc = cfg["arch"], cfg.get("unc", "none") != "none"
    if arch == "ggcnn":
        return GGCNN()
    if arch == "ggcnnu":
        return GGCNNU(width=cfg.get("width", 1.0), p_drop=cfg.get("p_drop", 0.0), uncertainty=unc, in_ch=in_channels(cfg))
    if arch == "rgg":
        return RGGNet(width=cfg.get("width", 0.75), p_drop=cfg.get("p_drop", 0.0), uncertainty=unc, in_ch=in_channels(cfg))
    raise ValueError(arch)


def load_checkpoint(path, use_ema=True):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    m = build_model(cfg)
    m.load_state_dict(ck["ema"] if (use_ema and ck.get("ema") is not None) else ck["model"])
    m.to(DEVICE).eval()
    return m, cfg, ck


# ------------------------------------------------------------------------------ eval loop
def _stack(items):
    return {k: torch.from_numpy(np.stack([it[k] for it in items])) for k in ("depth", "valid", "q", "cos", "sin", "w")}


def _pick(qs):
    B, _, H, W = qs.shape
    idx = qs.flatten(1).argmax(1)
    return idx // W, idx % W


@torch.no_grad()
def run_eval(model_fn, ds, cfg, kind=None, severity=0, batch=8, seed=1234, kappa=0.0, u_scale=1.0, foot=9,
             sigma=2.0, q_min=0.2, limit=None, views=None, win=5, keep_maps=False, mode="argmax", frac=0.9):
    """
    Evaluate every image of `ds` (CornellDataset, augment=False).
      model_fn : x -> dict(q, cos, sin, w[, u])  (a model, an Ensemble, or a closure doing MC dropout)
      views    : None (single pass) or a list of D4 views (tta.VIEWS8 / VIEWS4): maps are averaged in the original
                 frame and extra confidence features are computed from the disagreement of the views.
    Corruptions are deterministic: batch b uses generator seed+b, so keep `batch` fixed when comparing methods.
    Per-image dict: success, y, x, angle, width_px, score, q_at, u_at, u_img, invalid_frac, and with views:
      pick_disp (median distance in px between each view's own Q-peak and the averaged peak),
      ang_conc  (resultant length of the per-view unit angle vectors at the pick, 1 = all views agree),
      q_std_at  (std of Q over views at the pick).
    """
    n = len(ds) if limit is None else min(limit, len(ds))
    rows, maps = [], []
    for b0 in range(0, n, batch):
        ids = list(range(b0, min(b0 + batch, n)))
        bt = _stack([ds[i] for i in ids])
        depth, valid = bt["depth"], bt["valid"]
        if kind is not None and severity > 0:
            g = torch.Generator().manual_seed(seed + b0 // batch)
            depth, valid = corrupt(depth, valid, kind, severity, g)
        depth, valid = depth.to(DEVICE), valid.to(DEVICE)
        x = make_input(depth, valid, cfg)
        if views:
            outs = T.tta_maps(model_fn, x, views)
            out = T.average_maps(outs)
        else:
            out, outs = model_fn(x), None
        sel = select_grasp(out, kappa=kappa, u_scale=u_scale, foot=foot, sigma=sigma, win=win, mode=mode, frac=frac)
        qs = smooth(out["q"], sigma)
        upool = F.avg_pool2d(out["u"], foot, 1, foot // 2) if "u" in out else None
        if outs is not None:
            vp = [_pick(smooth(o["q"], sigma)) for o in outs]
            cs = [F.avg_pool2d(o["cos"], win, 1, win // 2) for o in outs]
            sn = [F.avg_pool2d(o["sin"], win, 1, win // 2) for o in outs]
            qv = torch.stack([smooth(o["q"], sigma) for o in outs])
        for j, i in enumerate(ids):
            y, xx = int(sel["y"][j]), int(sel["x"][j])
            ang, w_px = float(sel["angle"][j]), float(sel["width"][j]) * 150.0
            q_at = float(qs[j, 0, y, xx])
            ok = False
            if q_at >= q_min and w_px > 1.0:
                rect = cd.grasp_to_rect((y, xx), ang, w_px, w_px / 2.0)
                ok = cd.rect_iou_match(rect, ang, ds.gt_rects(i))
            row = {
                "success": bool(ok), "y": y, "x": xx, "angle": ang, "width_px": w_px,
                "score": float(sel["score"][j]), "q_at": q_at,
                "u_at": float(upool[j, 0, y, xx]) if upool is not None else float("nan"),
                "u_img": float(out["u"][j].mean()) if "u" in out else float("nan"),
                "invalid_frac": float(1 - valid[j].mean()),
            }
            if outs is not None:
                d = [float(torch.hypot((vp[k][0][j] - y).float(), (vp[k][1][j] - xx).float())) for k in range(len(outs))]
                vec = torch.stack([torch.stack([cs[k][j, 0, y, xx], sn[k][j, 0, y, xx]]) for k in range(len(outs))])
                vec = vec / vec.norm(dim=1, keepdim=True).clamp_min(1e-6)
                row["pick_disp"] = float(np.median(d))
                row["ang_conc"] = float(vec.mean(0).norm())
                row["q_std_at"] = float(qv[:, j, 0, y, xx].std())
            rows.append(row)
            if keep_maps:
                maps.append({k: v[j, 0].cpu().numpy() for k, v in out.items()})
    return (rows, maps) if keep_maps else rows


def load_select(path):
    """select_cfg.json written by tune_select.py -> kwargs for run_eval ({} if path is None)."""
    if not path:
        return {}
    import json
    c = json.load(open(path))
    return {"sigma": c["sigma"], "mode": c["mode"], "frac": c["frac"], "win": c["win"]}


def success_rate(rows):
    return float(np.mean([r["success"] for r in rows])) if rows else float("nan")


def risk_coverage(conf, success):
    """conf: higher = more confident. Returns (coverage, risk) arrays and AURC (lower is better)."""
    conf, success = np.asarray(conf, float), np.asarray(success, float)
    order = np.argsort(-conf, kind="stable")
    s = success[order]
    k = np.arange(1, len(s) + 1)
    risk = 1.0 - np.cumsum(s) / k
    return k / len(s), risk, float(risk.mean())


def auroc(conf, success):
    """P(conf of a correct grasp > conf of a wrong one), ties half. nan if one class is missing."""
    conf, success = np.asarray(conf, float), np.asarray(success, bool)
    pos, neg = conf[success], conf[~success]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    sv = allv[order]
    ranks = np.empty(len(allv))
    i = 0
    while i < len(sv):  # average ranks over ties
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(allv))
    r[order] = ranks
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def boot_ci(success, n_boot=1000, seed=0):
    s = np.asarray(success, float)
    rng = np.random.default_rng(seed)
    m = rng.choice(s, (n_boot, len(s))).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


@torch.no_grad()
def estimate_u_scale(model_fn, ds, cfg, foot=9, limit=64, batch=8):
    """Median pooled u at the selected grasp on CLEAN images: the fixed u_scale for S = Q - kappa * U / u_scale."""
    rows = run_eval(model_fn, ds, cfg, kappa=0.0, foot=foot, limit=limit, batch=batch)
    v = np.array([r["u_at"] for r in rows])
    return float(np.median(v[np.isfinite(v)])) if np.isfinite(v).any() else 1.0


# ------------------------------------------------------------------------------ confidence features + calibrator
FEATS = ["q_at", "neg_u", "neg_disp", "ang_conc", "neg_qstd", "neg_inv"]


def feature_matrix(rows):
    """Per-image confidence features (higher = more reliable). Missing ones (no u / no views) are neutral."""
    def g(r, k, default=0.0):
        v = r.get(k, default)
        return default if (v is None or not np.isfinite(v)) else v
    return np.array([[g(r, "q_at"), -g(r, "u_at"), -g(r, "pick_disp") / 50.0, g(r, "ang_conc", 1.0),
                      -g(r, "q_std_at"), -g(r, "invalid_frac")] for r in rows], dtype=np.float64)


class Calibrator:
    """L2-regularised logistic regression P(success | features), fitted on the VALIDATION fold (never on test)."""

    def __init__(self, l2=1.0):
        self.l2, self.mu, self.sd, self.w, self.cols = l2, None, None, None, None

    def fit(self, X, y, cols=None):
        self.cols = list(range(X.shape[1])) if cols is None else list(cols)
        X = X[:, self.cols]
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = np.c_[(X - self.mu) / self.sd, np.ones(len(X))]
        w = np.zeros(Z.shape[1])
        y = np.asarray(y, float)
        reg = np.eye(len(w)) * self.l2
        reg[-1, -1] = 0
        for _ in range(50):  # Newton / IRLS
            p = 1 / (1 + np.exp(-Z @ w))
            g = Z.T @ (p - y) + reg @ w
            Hm = (Z * (p * (1 - p))[:, None]).T @ Z + reg + 1e-6 * np.eye(len(w))
            step = np.linalg.solve(Hm, g)
            w -= step
            if np.abs(step).max() < 1e-7:
                break
        self.w = w
        return self

    def predict(self, X):
        Z = np.c_[(X[:, self.cols] - self.mu) / self.sd, np.ones(len(X))]
        return 1 / (1 + np.exp(-Z @ self.w))
