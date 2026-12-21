"""
depthprep.py - depth preprocessing for GG-CNN-U v3 (torch, batched, device-agnostic).

Why this exists (see report):
  * Cornell tables are tilted and the repo's default depth is EUCLIDEAN distance sqrt(x^2+y^2+z^2), so the table is a
    curved surface that no plane removes. We use z-depth instead.
  * For a pinhole camera looking at a planar table, DISPARITY (1/z) is EXACTLY a linear function of the pixel
    coordinates (row, col), for ANY tilt, with no need for intrinsics. Fitting a plane to z (not 1/z) leaves a
    residual that grows with tilt. So: fit  1/z = a + b*col + c*row  robustly, and define
        h = z_table - z        (metres above the table; objects are positive)
  * Holes are filled in the h domain (not in z) with an "edge-aware soft-min" normalised convolution, and any pixel
    with no valid neighbour becomes table level (h = 0), which is the right prior (no global mean of the scene).
  * The model input is [h * H_SCALE clamped to [-1, 1], valid mask].

Everything takes depth (B,1,H,W) in metres with 0 = missing, and valid (B,1,H,W) float {0,1}.
"""
import torch
import torch.nn.functional as F

H_SCALE = 10.0          # +-10 cm -> +-1.  One place, used everywhere.
RING = 25               # border ring (pixels) used to initialise the plane fit
MIN_INLIERS = 300


def _design(H, W, device, dtype):
    yy = torch.linspace(-1.0, 1.0, H, device=device, dtype=dtype).view(H, 1).expand(H, W)
    xx = torch.linspace(-1.0, 1.0, W, device=device, dtype=dtype).view(1, W).expand(H, W)
    return torch.stack([torch.ones_like(xx), xx, yy], 0).reshape(3, -1)  # (3, HW)


def _wls(A, y, w, ridge=1e-9):
    """Weighted least squares for a batch. A (3,N), y (B,N), w (B,N) -> coef (B,3)."""
    Aw = A.unsqueeze(0) * w.unsqueeze(1)               # (B,3,N)
    M = Aw @ A.t()                                      # (B,3,3)
    M = M + ridge * torch.eye(3, device=A.device, dtype=A.dtype)
    rhs = (Aw * y.unsqueeze(1)).sum(-1)                 # (B,3)
    return torch.linalg.solve(M, rhs.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def fit_table_plane(depth, valid, iters=6, ring=RING, tol_floor=0.006, tol_k=3.0, domain="disparity"):
    """
    Robust plane fit of the table. Returns z_table (B,1,H,W) in metres (the table surface as seen at each pixel)
    and `ok` (B,) bool (False -> fit was not trusted and a constant-depth fallback was used).

    Init: valid pixels in the outer ring only (objects are in the middle, the crop is centred on them).
    Then `iters` IRLS rounds with an ASYMMETRIC adaptive inlier band: sigma is estimated from the far side of the
    residuals only (objects are always closer to the camera than the table, so the far side is clean), inliers are
    -2 sigma ... +3 sigma around the plane (floor tol_floor). Heavy sensor noise widens the band instead of
    discarding everything, and object pixels are rejected sooner than far outliers.
    """
    B, _, H, W = depth.shape
    dev, dt = depth.device, torch.float64
    A = _design(H, W, dev, dt)
    d = depth.reshape(B, -1).to(dt)
    v = valid.reshape(B, -1).to(dt) * (d > 1e-3).to(dt)
    if domain == "disparity":
        yv = torch.where(v > 0, 1.0 / d.clamp_min(1e-3), torch.zeros_like(d))
    else:
        yv = d
    ringmask = torch.zeros(H, W, device=dev, dtype=dt)
    ringmask[:ring], ringmask[-ring:], ringmask[:, :ring], ringmask[:, -ring:] = 1, 1, 1, 1
    w = v * ringmask.reshape(1, -1)
    # if the ring has too few valid pixels, fall back to all valid pixels for the init
    few = w.sum(1) < MIN_INLIERS
    w = torch.where(few.unsqueeze(1), v, w)
    coef = _wls(A, yv, w)
    ok = torch.ones(B, dtype=torch.bool, device=dev)
    for _ in range(iters):
        pred = coef @ A                                      # (B,N)  disparity or z
        z_pred = 1.0 / pred.clamp_min(1e-3) if domain == "disparity" else pred
        res = (d - z_pred) * v                               # metres, + = farther than the plane, - = closer (objects)
        # Noise scale from the FAR side of the current inliers only: objects are always closer than the table, so the
        # far half of the residuals is uncontaminated. For a half-normal, median = 0.6745 sigma.
        far = (w > 0) & (res >= 0)
        sig = _masked_median(res, far) / 0.6745
        sig = torch.clamp(sig, min=tol_floor / tol_k)
        tol_far = (tol_k * sig).unsqueeze(1)
        tol_near = (2.0 * sig).clamp_min(tol_floor).unsqueeze(1)   # tighter on the object side
        new_w = v * ((res < tol_far) & (res > -tol_near)).to(dt)
        enough = new_w.sum(1) >= MIN_INLIERS
        w = torch.where(enough.unsqueeze(1), new_w, w)
        ok = ok & enough
        coef = _wls(A, yv, w)
    pred = coef @ A
    z_table = (1.0 / pred.clamp_min(1e-3)) if domain == "disparity" else pred
    # sanity: a table plane must be in front of nothing weird (positive, bounded) - otherwise fall back to the median
    bad = ~torch.isfinite(z_table).all(1) | (z_table.amin(1) < 0.05) | (z_table.amax(1) > 10.0)
    if bad.any():
        med_all = _masked_median(d, v > 0)
        z_table = torch.where(bad.unsqueeze(1), med_all.unsqueeze(1).expand_as(z_table), z_table)
        ok = ok & ~bad
    return z_table.reshape(B, 1, H, W).to(depth.dtype), ok


def _masked_median(x, m):
    """Median of x over mask m per row. Rows without any True return 0."""
    big = torch.where(m, x, torch.full_like(x, float("inf")))
    s, _ = big.sort(1)
    n = m.sum(1).clamp_min(1)
    idx = ((n - 1) // 2).long().unsqueeze(1)
    out = s.gather(1, idx).squeeze(1)
    return torch.where(m.any(1), out, torch.zeros_like(out))


def _masked_median_abs(x, m):
    return _masked_median(x.abs(), m)


def fill_holes_h(h, valid, iters=24, k=5, tau=0.012, edge_aware=True):
    """
    Fill missing pixels of the height map h (metres above table; 0 = table) by repeated masked normalised
    convolution. edge_aware=True weights neighbours by exp(-h/tau): lower (table-level) neighbours dominate, which
    reproduces the sensor "shadow" next to an object (missing pixels there are the FARTHER surface) while interior
    holes of an object (all neighbours high) are still filled with object height. Pixels that never get a neighbour
    stay at 0 = table.
    """
    # iterative propagation: newly filled pixels become sources with their own (soft) weight
    d, m = h * valid, valid.clone()
    for _ in range(iters):
        w_cur = (torch.exp(-d.clamp(min=0, max=0.08) / tau) if edge_aware else torch.ones_like(d)) * m
        num = F.avg_pool2d(d * w_cur, k, 1, k // 2)
        den = F.avg_pool2d(w_cur, k, 1, k // 2)
        fill = num / den.clamp_min(1e-9)
        newly = ((m == 0) & (den > 1e-9)).float()
        d = d + fill * newly
        m = m + newly
        if bool((m > 0).all()):
            break
    return d


def height_map(depth, valid, domain="disparity"):
    """depth/valid -> (h, ok): h = z_table - z (metres, + = above the table), 0 where invalid (not yet filled)."""
    z_table, ok = fit_table_plane(depth, valid, domain=domain)
    h = (z_table - depth) * valid
    return h, ok


def n_input_channels(fill):
    return 3 if fill == "both" else 2


def preprocess_h(depth, valid, domain="disparity", fill="both", return_all=False):
    """
    (B,1,H,W) metres + validity -> model input.
      fill='both'   : [clamp(h_meanfill*S), clamp(h_softminfill*S), valid]   (3 ch; the net picks the hole hypothesis)
      fill='softmin': [clamp(h_softmin*S), valid]     fill='mean': [clamp(h_mean*S), valid]
      fill='none'   : [clamp(h*S), valid]  (holes = table level, the mask channel says where)
    """
    h, ok = height_map(depth, valid, domain)
    if fill == "both":
        a = fill_holes_h(h, valid, edge_aware=False)
        b = fill_holes_h(h, valid, edge_aware=True)
        x = torch.cat([(a * H_SCALE).clamp(-1, 1), (b * H_SCALE).clamp(-1, 1), valid], 1)
    else:
        hf = h if fill == "none" else fill_holes_h(h, valid, edge_aware=(fill == "softmin"))
        x = torch.cat([(hf * H_SCALE).clamp(-1, 1), valid], 1)
    return (x, ok) if return_all else x
