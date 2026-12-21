"""
GG-CNN-U v3: uncertainty-aware generative grasp networks (GG-CNN-U, RGG-Net) + corruption suite + losses + selection.

Everything here is plain PyTorch with no GPU assumptions. Components:
  1. GGCNN        - replica of the layer list in dougsm/ggcnn (baseline, 1-channel input)
  2. GGCNNU       - same backbone + valid-mask input channel + uncertainty channel
  3. corrupt()    - depth corruption suite (noise, dropout, blobs, edges), batched, seeded
  4. fill_holes() / preprocess() - cheap torch hole filling + normalisation
  5. uncertainty_loss() - three ways to train the uncertainty channel
  6. select_grasp() - uncertainty-aware selection, S = Q_smooth - kappa * U_pooled / u_scale
  7. mc_predict() / Ensemble - the baselines your method must beat

v3 additions: RGGNet (U-Net style, GroupNorm), 5th corruption kind "shadow", masked grasp loss, window angle read,
  "equiv" uncertainty target. Depth preprocessing moved to depthprep.py, D4 test-time augmentation to tta.py.
Run `python ggcnn_u.py` for the checks.
"""
import argparse
import math
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMG = 300  # GG-CNN's standard crop; the layer arithmetic below is exact for 300x300


# --------------------------------------------------------------------------- models
class GGCNN(nn.Module):
    """Baseline with the layer list printed in the official repo's README (62,420 params)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 9, stride=3, padding=3)
        self.conv2 = nn.Conv2d(32, 16, 5, stride=2, padding=2)
        self.conv3 = nn.Conv2d(16, 8, 3, stride=2, padding=1)
        self.convt1 = nn.ConvTranspose2d(8, 8, 3, stride=2, padding=1, output_padding=1)
        self.convt2 = nn.ConvTranspose2d(8, 16, 5, stride=2, padding=2, output_padding=1)
        self.convt3 = nn.ConvTranspose2d(16, 32, 9, stride=3, padding=3, output_padding=1)
        self.heads = nn.Conv2d(32, 4, 2)  # q, cos2t, sin2t, width (4 separate 2x2 convs in the repo
        # have the same parameter count as one 32->4 conv)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.convt1(x))
        x = F.relu(self.convt2(x))
        x = F.relu(self.convt3(x))
        h = self.heads(x)
        return {"q": h[:, 0:1], "cos": h[:, 1:2], "sin": h[:, 2:3], "w": h[:, 3:4]}


class GGCNNU(nn.Module):
    """
    Same backbone as GGCNN, plus:
      * input = [normalised depth, valid mask]  (2 channels): the net can see where depth was missing
      * optional Dropout2d (for the MC-dropout baseline; keep p=0 for the single-pass method)
      * a fifth output channel: per-pixel uncertainty u >= 0 (softplus)
    `width` scales the three inner channel counts so you can trade accuracy for speed.
    """

    def __init__(self, width=1.0, p_drop=0.0, uncertainty=True, in_ch=2):
        super().__init__()
        c1, c2, c3 = (max(4, int(round(c * width))) for c in (32, 16, 8))
        self.uncertainty = uncertainty
        self.conv1 = nn.Conv2d(in_ch, c1, 9, stride=3, padding=3)
        self.conv2 = nn.Conv2d(c1, c2, 5, stride=2, padding=2)
        self.conv3 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.convt1 = nn.ConvTranspose2d(c3, c3, 3, stride=2, padding=1, output_padding=1)
        self.convt2 = nn.ConvTranspose2d(c3, c2, 5, stride=2, padding=2, output_padding=1)
        self.convt3 = nn.ConvTranspose2d(c2, c1, 9, stride=3, padding=3, output_padding=1)
        self.drop = nn.Dropout2d(p_drop) if p_drop > 0 else nn.Identity()
        self.heads = nn.Conv2d(c1, 5 if uncertainty else 4, 2)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.drop(F.relu(self.conv2(x)))
        x = self.drop(F.relu(self.conv3(x)))
        x = self.drop(F.relu(self.convt1(x)))
        x = F.relu(self.convt2(x))
        x = F.relu(self.convt3(x))
        h = self.heads(x)
        out = {"q": h[:, 0:1], "cos": h[:, 1:2], "sin": h[:, 2:3], "w": h[:, 3:4]}
        if self.uncertainty:
            out["u"] = F.softplus(h[:, 4:5])
        return out


class Ensemble(nn.Module):
    """Deep-ensemble baseline: M independently trained GGCNNU(uncertainty=False) models."""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    @torch.no_grad()
    def forward(self, x):
        outs = [m(x) for m in self.members]
        res = {k: torch.stack([o[k] for o in outs]).mean(0) for k in ("q", "cos", "sin", "w")}
        res["u"] = torch.stack([o["q"] for o in outs]).std(0)  # disagreement on q
        return res


def _ch(c, width):
    return max(8, int(round(c * width / 8.0)) * 8)


def _gn(c):
    return nn.GroupNorm(8, c)


class _Res(nn.Module):
    def __init__(self, c, dil=1):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=dil, dilation=dil, bias=False)
        self.n1 = _gn(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=dil, dilation=dil, bias=False)
        self.n2 = _gn(c)

    def forward(self, x):
        y = F.relu(self.n1(self.c1(x)))
        y = self.n2(self.c2(y))
        return F.relu(x + y)


def _cbr(i, o, k=3, s=1):
    return nn.Sequential(nn.Conv2d(i, o, k, stride=s, padding=k // 2, bias=False), _gn(o), nn.ReLU(inplace=True))


class RGGNet(nn.Module):
    """
    RGG-Net: Robust Generative Grasp network (U-Net with residual blocks, GroupNorm so batch composition - clean vs
    corrupted samples, MC dropout, ensembles - never changes the statistics). Same output dict as GGCNNU:
    q, cos, sin, w (+ u = softplus). Skip connections keep the localisation and the angle sharp (GG-CNN's plain
    encoder-decoder blurs both). Dilated bottleneck gives a ~100 px receptive field at 1/8 resolution.
    width scales all channel counts (24/48/96/192 at 1.0). Works for any input size (decoder resizes to skips).
    """

    def __init__(self, width=0.75, p_drop=0.0, uncertainty=True, in_ch=3, u_detach=True):
        super().__init__()
        c0, c1, c2, c3 = (_ch(c, width) for c in (24, 48, 96, 192))
        self.uncertainty, self.u_detach = uncertainty, u_detach
        self.stem = _cbr(in_ch, c0, 5)
        self.e1 = nn.Sequential(_cbr(c0, c1, 3, 2), _Res(c1), _Res(c1))
        self.e2 = nn.Sequential(_cbr(c1, c2, 3, 2), _Res(c2), _Res(c2))
        self.e3 = nn.Sequential(_cbr(c2, c3, 3, 2), _Res(c3, 1), _Res(c3, 2), _Res(c3, 4))
        self.drop = nn.Dropout2d(p_drop) if p_drop > 0 else nn.Identity()
        self.d2 = nn.Sequential(_cbr(c3 + c2, c2), _Res(c2))
        self.d1 = nn.Sequential(_cbr(c2 + c1, c1), _Res(c1))
        self.d0 = _cbr(c1 + c0, c0)
        self.heads = nn.Conv2d(c0, 4, 1)
        # u has its own small head. With u_detach the u loss never changes the trunk: the grasp maps are identical
        # to a model trained without any uncertainty loss, and u is read out from the same features.
        self.uhead = nn.Sequential(nn.Conv2d(c0, c0, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(c0, 1, 1)) if uncertainty else None

    @staticmethod
    def _up(x, ref):
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.e1(s0)
        s2 = self.e2(s1)
        s3 = self.drop(self.e3(s2))
        y = self.drop(self.d2(torch.cat([self._up(s3, s2), s2], 1)))
        y = self.d1(torch.cat([self._up(y, s1), s1], 1))
        y = self.d0(torch.cat([self._up(y, s0), s0], 1))
        h = self.heads(y)
        out = {"q": h[:, 0:1], "cos": h[:, 1:2], "sin": h[:, 2:3], "w": h[:, 3:4]}
        if self.uncertainty:
            out["u"] = F.softplus(self.uhead(y.detach() if self.u_detach else y))
        return out


@torch.no_grad()
def mc_predict(model, x, T=10):
    """MC-dropout baseline: T stochastic passes; u = std of q. Model must have p_drop > 0."""
    was_training = model.training
    model.eval()
    for m in model.modules():  # switch ONLY dropout on (BatchNorm, if any, must keep using its running statistics)
        if isinstance(m, (nn.Dropout, nn.Dropout2d)):
            m.train()
    outs = [model(x) for _ in range(T)]
    model.train(was_training)
    qs = torch.stack([o["q"] for o in outs])
    res = {k: torch.stack([o[k] for o in outs]).mean(0) for k in ("q", "cos", "sin", "w")}
    res["u"] = qs.std(0)
    return res


# ------------------------------------------------------------ preprocessing + corruption
def fill_holes(depth, valid, iters=16, k=5):
    """Cheap stand-in for OpenCV inpainting: repeated masked neighbourhood averaging."""
    d = depth * valid
    m = valid.clone()
    for _ in range(iters):
        num = F.avg_pool2d(d, k, 1, k // 2)
        den = F.avg_pool2d(m, k, 1, k // 2)
        fill = num / den.clamp_min(1e-6)
        newly = ((m == 0) & (den > 0)).float()
        d = d + fill * newly
        m = m + newly
    # anything still empty (huge holes): global mean of valid pixels
    mean = (depth * valid).sum((1, 2, 3), keepdim=True) / valid.sum((1, 2, 3), keepdim=True).clamp_min(1)
    return torch.where(m > 0, d, mean.expand_as(d))


def preprocess(depth, valid):
    """(B,1,H,W) metres + validity (1=valid) -> model input (B,2,H,W): [centred depth, valid mask]."""
    filled = fill_holes(depth, valid)
    mean = (filled * valid).sum((1, 2, 3), keepdim=True) / valid.sum((1, 2, 3), keepdim=True).clamp_min(1)
    return torch.cat([(filled - mean).clamp(-1, 1), valid], 1)


# severity 1..5 -> parameter. STARTING VALUES: calibrate to your dataset's depth range and sensor.
_NOISE_K = [0.005, 0.01, 0.02, 0.04, 0.08]  # sigma = k * z^2 (grows with range, like stereo/structured light)
_DROP_P = [0.02, 0.05, 0.10, 0.20, 0.35]    # i.i.d. missing-pixel probability
_BLOBS = [(1, 0.04), (2, 0.05), (3, 0.07), (4, 0.09), (6, 0.11)]  # (count, radius as fraction of size)
_EDGE_P = [0.2, 0.4, 0.6, 0.8, 0.95]        # dropout probability inside the depth-edge band
_EDGE_W = [3, 5, 7, 9, 11]                  # band width in pixels (must be odd): wider = harsher
_EDGE_JUMP = 0.015                          # metres: a real depth edge is a jump bigger than this
                                            # between two VALID neighbours. Tune to your sensor's noise.
_SHADOW_P = [0.3, 0.5, 0.7, 0.85, 0.95]     # dropout probability on the FAR side of a depth edge (Kinect-style shadow)
_SHADOW_W = [3, 5, 7, 9, 11]
KINDS = ("noise", "dropout", "blobs", "edges", "shadow")


def corrupt(depth, valid, kind, severity, gen=None):
    """Returns (depth', valid'). severity in 1..5. Pass a torch.Generator for reproducible suites."""
    B, _, H, W = depth.shape
    s = severity - 1
    d, v = depth.clone(), valid.clone()
    if kind == "noise":
        sigma = _NOISE_K[s] * depth.clamp_min(0) ** 2
        d = d + sigma * torch.randn(d.shape, generator=gen)
    elif kind == "dropout":
        v = v * (torch.rand(d.shape, generator=gen) > _DROP_P[s]).float()
    elif kind == "blobs":
        n, rf = _BLOBS[s]
        yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
        for b in range(B):
            for _ in range(n):
                cy, cx = (torch.rand(2, generator=gen) * torch.tensor([H, W])).tolist()
                ry = rf * H * (0.6 + 0.8 * torch.rand(1, generator=gen).item())
                rx = rf * W * (0.6 + 0.8 * torch.rand(1, generator=gen).item())
                v[b, 0] *= (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 > 1).float()
    elif kind == "edges":
        # Edges = depth jump > _EDGE_JUMP between two valid neighbours. (An earlier version marked the
        # top-10% gradients of every image as edges, which invalidated 18-83% of pixels because it
        # picked up sensor noise in flat regions.)
        dz = depth * valid
        gx = (dz[..., :, 1:] - dz[..., :, :-1]).abs() * valid[..., :, 1:] * valid[..., :, :-1]
        gy = (dz[..., 1:, :] - dz[..., :-1, :]).abs() * valid[..., 1:, :] * valid[..., :-1, :]
        g = torch.maximum(F.pad(gx, (0, 1, 0, 0)), F.pad(gy, (0, 0, 0, 1)))
        k = _EDGE_W[s]
        band = F.max_pool2d((g > _EDGE_JUMP).float(), k, 1, k // 2)  # widen the edge into a band
        v = v * (1 - band * (torch.rand(d.shape, generator=gen) < _EDGE_P[s]).float())
    elif kind == "shadow":
        # Structured-light shadow: pixels on the FAR side of a depth jump go missing. A pixel is "far side" if some
        # valid pixel within the window is closer than it by more than _EDGE_JUMP.
        k = _SHADOW_W[s]
        big = torch.where(valid > 0, depth, torch.full_like(depth, 1e4))
        nearest = -F.max_pool2d(-big, k, 1, k // 2)
        far = ((depth - nearest) > _EDGE_JUMP).float() * valid
        v = v * (1 - far * (torch.rand(d.shape, generator=gen) < _SHADOW_P[s]).float())
    else:
        raise ValueError(kind)
    return d * v, v


def random_corrupt(depth, valid, gen=None):
    """Training augmentation: per-sample random kind and severity (severity 0 = leave clean)."""
    out_d, out_v = depth.clone(), valid.clone()
    for b in range(depth.shape[0]):
        sev = int(torch.randint(0, 6, (1,), generator=gen))
        if sev == 0:
            continue
        kind = KINDS[int(torch.randint(0, len(KINDS), (1,), generator=gen))]
        d, v = corrupt(depth[b:b + 1], valid[b:b + 1], kind, sev, gen)
        out_d[b:b + 1], out_v[b:b + 1] = d, v
    return out_d, out_v


# ------------------------------------------------------------------------------ losses
def grasp_loss(out, tgt, masked=True, pos_w=5.0, balanced=False):
    """
    masked=False : GG-CNN plain smooth-L1 over ALL pixels (angle/width targets are 0 on ~97% of pixels).
    masked=True  : q over all pixels with positives weighted (1 + pos_w); cos/sin/w ONLY on positive-q pixels,
                   each normalised by the number of positives.
    balanced=True: q loss = mean over POSITIVE pixels + mean over NEGATIVE pixels, so a failed positive region cannot be
                   hidden by the 97% background (4-image overfit test: loss 0.007 while one image's Q peak was 0.22).
    """
    if not masked:
        return sum(F.smooth_l1_loss(out[k], tgt[k]) for k in ("q", "cos", "sin", "w"))
    pos = (tgt["q"] > 0).float()
    n = pos.sum().clamp_min(1.0)
    lraw = F.smooth_l1_loss(out["q"], tgt["q"], reduction="none")
    if balanced:
        lq = (lraw * pos).sum() / n + (lraw * (1 - pos)).sum() / (1 - pos).sum().clamp_min(1.0)
    else:
        lq = (lraw * (1.0 + pos_w * pos)).mean()
    return lq + sum((F.smooth_l1_loss(out[k], tgt[k], reduction="none") * pos).sum() / n for k in ("cos", "sin", "w"))


def uncertainty_loss(out_c, tgt, mode="error", out_clean=None):
    """
    Trains the u channel. out_c = model output on the CORRUPTED input.
      'error'       : u regresses |q_corrupt - q_gt| (detached). Single pass. Default.
      'laplace'     : Laplace NLL |q - q_gt| / u + log u  (heteroscedastic, Kendall & Gal style).
      'equiv'       : see below (corruption + D4-equivariance consistency, angle aware)
      'consistency' : u regresses |q_corrupt - q_clean| where q_clean is the model's own output on the
                      clean input (no grad). Needs an extra preprocess + forward pass. Measured on a
                      laptop CPU: 1.70 s/step vs 1.11 s/step for 'error' (1.5x); an earlier noisier run
                      showed 2.5x, so report the median of several runs.
    Always weigh against the base loss; start around 0.1-1.0 and tune.
    """
    u, q = out_c["u"], out_c["q"]
    if mode == "error":
        return F.smooth_l1_loss(u, (q.detach() - tgt["q"]).abs())
    if mode == "laplace":
        b = u + 1e-3
        return ((q - tgt["q"]).abs() / b + torch.log(b)).mean()
    if mode == "consistency":
        assert out_clean is not None, "consistency mode needs the clean-input output"
        return F.smooth_l1_loss(u, (q.detach() - out_clean["q"].detach()).abs())
    if mode == "equiv":
        # out_clean = prediction on the CLEAN input seen through a random D4 view and mapped back (tta.map_back).
        # u regresses how much the corrupted-input prediction disagrees with that reference, in BOTH quality and
        # angle: |dq| + q_ref * |(cos,sin) - (cos,sin)_ref|. Angle disagreement only matters where a grasp is likely.
        assert out_clean is not None, "equiv mode needs the reference output"
        r = {k: v.detach() for k, v in out_clean.items()}
        dq = (q.detach() - r["q"]).abs()
        da = torch.sqrt((out_c["cos"].detach() - r["cos"]) ** 2 + (out_c["sin"].detach() - r["sin"]) ** 2 + 1e-8)
        target = dq + r["q"].clamp(0, 1) * da
        return F.smooth_l1_loss(u, target)
    raise ValueError(mode)


# --------------------------------------------------------------------------- selection
def smooth(q, sigma=2.0):
    """Gaussian blur as two 1-D passes (same result as a 2-D kernel, far cheaper on CPU)."""
    r = max(1, int(3 * sigma))
    x = torch.arange(-r, r + 1, dtype=torch.float32, device=q.device)
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    q = F.conv2d(q, g.view(1, 1, 1, -1), padding=(0, r))
    return F.conv2d(q, g.view(1, 1, -1, 1), padding=(r, 0))


def select_grasp(out, kappa=0.0, u_scale=1.0, foot=9, sigma=2.0, tau=None, win=5, mode="argmax", frac=0.9):
    """
    Pick the best grasp per image. S = Q_smooth - kappa * U_pooled / u_scale.
      * Q is Gaussian-smoothed like the original GG-CNN pipeline (so the baseline is not a strawman).
      * U is average-pooled over a foot x foot window (the grasp footprint, not one pixel).
      * u_scale: a FIXED constant, e.g. median u on clean validation images. Do not normalise per image,
        or you throw away the information that a whole image is unreliable.
      * tau: if given, abstain when the best S < tau (selective prediction). Tune on validation.
    Scale of kappa: with u_scale = median pooled u at a clean pick, a typical good grasp is penalised by ~kappa
    while Q lives in [0, 1]. On a short synthetic run kappa=1 gave 0% success (the argmax fled to empty background,
    where Q~0 and u~0) vs 29% at kappa=0. Tune kappa in roughly 0.05-0.5 on VALIDATION data.
    Set kappa=0 to recover plain smoothed-Q selection.
    """
    q = smooth(out["q"], sigma)
    s = q
    if "u" in out and kappa != 0:
        s = q - kappa * F.avg_pool2d(out["u"], foot, 1, foot // 2) / u_scale
    B, _, H, W = s.shape
    if mode == "plateau":
        # Q saturates to ~1 over a whole object (balanced loss), so argmax of a plateau lands on an arbitrary pixel,
        # often its edge. Take the plateau = {S >= frac * max S} and pick its most interior pixel (distance transform).
        from scipy import ndimage as ndi
        sn_ = s.detach().cpu().numpy()[:, 0]
        ys, xs = [], []
        for b in range(B):
            m = sn_[b] >= frac * sn_[b].max()
            dt = ndi.distance_transform_edt(m)
            dt = dt + 1e-3 * sn_[b]            # tie-break toward higher Q
            iy, ix = np.unravel_index(int(dt.argmax()), dt.shape)
            ys.append(iy); xs.append(ix)
        y, x = torch.tensor(ys), torch.tensor(xs)
    else:
        idx = s.flatten(1).argmax(1)
        y, x = idx // W, idx % W
    ar = torch.arange(B)
    if win and win > 1:   # read angle / width as a window mean around the pick (vector mean for the angle)
        cs = F.avg_pool2d(out["cos"], win, 1, win // 2)
        sn = F.avg_pool2d(out["sin"], win, 1, win // 2)
        wd = F.avg_pool2d(out["w"], win, 1, win // 2)
    else:
        cs, sn, wd = out["cos"], out["sin"], out["w"]
    angle = 0.5 * torch.atan2(sn[ar, 0, y, x], cs[ar, 0, y, x])
    width = wd[ar, 0, y, x]
    score = s.flatten(1).max(1).values
    keep = torch.ones_like(score, dtype=torch.bool) if tau is None else score >= tau
    return {"y": y, "x": x, "angle": angle, "width": width, "score": score, "keep": keep}


# ---------------------------------------------------------------------------- checks
def count_params(m):
    return sum(p.numel() for p in m.parameters())


def gflops(model, x):
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(x)
    return fc.get_total_flops() / 1e9  # FLOPs (2 x MACs)


def latency_ms(fn, warmup=25, iters=40):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(iters):
        t = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t) * 1e3)
    ts.sort()
    return ts[len(ts) // 2]


def peak_rss_mb():
    """Peak memory of this process in MB. Unix: resource module. Windows: needs `pip install psutil`."""
    try:
        import resource  # Unix only
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / (1024 * 1024) if sys.platform == "darwin" else r / 1024  # mac: bytes, linux: KB
    except ImportError:
        pass
    try:
        import psutil
        return psutil.Process().memory_info().peak_wset / 1e6  # Windows peak working set
    except Exception:
        return None


def fake_batch(B, gen):
    depth = 0.7 + 0.002 * torch.randn(B, 1, IMG, IMG, generator=gen)  # flat table + 2 mm sensor noise
    depth[:, :, 100:200, 100:200] -= 0.05  # a raised 5 cm "object"
    valid = (torch.rand(B, 1, IMG, IMG, generator=gen) > 0.01).float()
    q = torch.zeros(B, 1, IMG, IMG)
    q[:, :, 120:180, 120:180] = 1.0
    tgt = {"q": q, "cos": torch.cos(torch.zeros_like(q)), "sin": torch.zeros_like(q),
           "w": 0.3 * torch.ones_like(q)}
    return depth * valid, valid, tgt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=0, help="0 = torch default")
    args, extra = ap.parse_known_args()
    if extra:
        print("ignored arguments:", extra, "(type it as --threads 4, no space after the dashes)")
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    print(f"torch {torch.__version__} | threads {torch.get_num_threads()}")

    # ---- shapes and parameter counts
    x1 = torch.randn(1, 1, IMG, IMG)
    x2 = torch.randn(1, 2, IMG, IMG)
    base, ours, ours_x = GGCNN(), GGCNNU(), GGCNNU(width=1.5)
    for name, m, x in (("GGCNN (baseline)", base, x1), ("GGCNN-U w=1.0", ours, x2), ("GGCNN-U w=1.5", ours_x, x2)):
        o = m(x)
        assert o["q"].shape == (1, 1, IMG, IMG), o["q"].shape
        print(f"{name:18s} params {count_params(m):>8,d} | {gflops(m, x):.3f} GFLOPs/img")

    # ---- latency, batch size 1 (a closed-loop robot sees one frame at a time)
    ens = Ensemble([GGCNNU(uncertainty=False) for _ in range(5)]).eval()
    mcd = GGCNNU(p_drop=0.1, uncertainty=False).eval()
    base.eval(); ours.eval()
    with torch.no_grad():
        rows = {
            "GG-CNN baseline": lambda: base(x1),
            "baseline + blur": lambda: smooth(base(x1)["q"]),
            "GG-CNN-U (1 pass)": lambda: ours(x2),
            "GG-CNN-U + select": lambda: select_grasp(ours(x2)),
            "MC-dropout T=10": lambda: mc_predict(mcd, x2, 10),
            "MC-dropout T=50": lambda: mc_predict(mcd, x2, 50),
            "Ensemble M=5": lambda: ens(x2),
        }
        base_ms = None
        for name, fn in rows.items():
            ms = latency_ms(fn)
            base_ms = base_ms or ms
            print(f"latency {name:20s} {ms:8.1f} ms  ({ms / base_ms:4.1f}x baseline)")

    # ---- corruption suite sanity
    depth, valid, tgt = fake_batch(4, gen)
    for kind in KINDS:
        for sev in (1, 5):
            d, v = corrupt(depth, valid, kind, sev, gen)
            print(f"corrupt {kind:8s} sev{sev}: invalid {(1 - v).mean().item() * 100:5.1f}% | "
                  f"mean |dz| {((d - depth) * v).abs().sum().item() / v.sum().item() * 1e3:5.1f} mm")
    t = time.perf_counter(); corrupt(depth, valid, "blobs", 5, gen); corrupt(depth, valid, "edges", 5, gen)
    print(f"corruption cost (blobs+edges, batch 4): {(time.perf_counter() - t) * 1e3:.0f} ms")
    d8, v8, _ = fake_batch(8, gen)
    print(f"preprocess/fill_holes, batch 8: {latency_ms(lambda: preprocess(d8, v8), 2, 5):.0f} ms")

    # ---- training: loss decreases, uncertainty modes run, per-step cost
    for mode in ("error", "laplace", "consistency"):
        m = GGCNNU(); opt = torch.optim.Adam(m.parameters(), 1e-3)
        first = last = None
        t0 = time.perf_counter()
        for step in range(40):
            depth, valid, tgt = fake_batch(8, gen)
            cd, cv = random_corrupt(depth, valid, gen)
            out = m(preprocess(cd, cv))
            loss = grasp_loss(out, tgt)
            out_clean = None
            if mode == "consistency":
                with torch.no_grad():
                    out_clean = m(preprocess(depth, valid))
            loss = loss + 0.5 * uncertainty_loss(out, tgt, mode, out_clean)
            opt.zero_grad(); loss.backward(); opt.step()
            first = loss.item() if first is None else first
            last = loss.item()
        assert math.isfinite(last)
        print(f"train mode={mode:11s} loss {first:.3f} -> {last:.3f} | "
              f"{(time.perf_counter() - t0) / 40:.2f} s/step (batch 8)")
    pk = peak_rss_mb()
    print(f"peak RSS {pk:.0f} MB" if pk else "peak RSS unavailable (run: pip install psutil)")

    # ---- selection, with and without abstention
    m.eval()
    with torch.no_grad():
        o = m(preprocess(*fake_batch(4, gen)[:2]))
    g = select_grasp(o, kappa=1.0, u_scale=o["u"].median().item(), tau=0.0)
    print("select_grasp ok:", {k: tuple(v.shape) for k, v in g.items()})


if __name__ == "__main__":
    main()
