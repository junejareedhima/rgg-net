"""
tta.py - dihedral (D4) test-time augmentation for generative grasp maps, with the exact label algebra.

A view is (k, f): rotate the image k*90 deg counter-clockwise (np.rot90 / torch.rot90 convention), then optionally
mirror the columns. A generative grasp net should be EQUIVARIANT to these: the map predicted on a transformed image,
mapped back, should equal the map predicted on the original. Spatial maps (q, w, u) are simply transformed back;
the angle channels (cos 2t, sin 2t) also change:
      f = 0:  (c, s) = (-1)^k * ( c',  s')
      f = 1:  (c, s) = (-1)^k * ( c', -s')
(derived from t' = t + 90k  or  t' = -(t + 90k), angles in the repo's convention: t = atan2(-dy, dx), rows downwards).
`tests` in test_v3.py check this against draw_targets() on transformed rectangles.

Violations of equivariance across views are an uncertainty signal that needs no extra training (see grasp_eval.py).
"""
import torch

VIEWS8 = [(k, f) for f in (0, 1) for k in range(4)]
VIEWS4 = [(0, 0), (1, 0), (2, 1), (3, 1)]


def apply_view(x, k, f):
    x = torch.rot90(x, k, dims=(2, 3))
    return torch.flip(x, dims=(3,)) if f else x


def invert_view(x, k, f):
    if f:
        x = torch.flip(x, dims=(3,))
    return torch.rot90(x, -k, dims=(2, 3))


def map_back(out, k, f):
    """out: dict of (B,1,H,W) predicted on the transformed image -> dict in the ORIGINAL frame."""
    res = {key: invert_view(v, k, f) for key, v in out.items()}
    sgn = -1.0 if (k % 2) else 1.0
    c, s = res["cos"], res["sin"]
    res["cos"] = sgn * c
    res["sin"] = sgn * (-s if f else s)
    return res


@torch.no_grad()
def tta_maps(model, x, views=VIEWS8):
    """Run `model` on every view. Returns list of dicts (original frame), one per view."""
    outs = []
    for k, f in views:
        o = model(apply_view(x, k, f))
        outs.append(map_back(o, k, f))
    return outs


def average_maps(outs):
    """Average q,w,u,cos,sin over views (cos/sin averaged as vectors, which is the right way for angles)."""
    keys = outs[0].keys()
    res = {k: torch.stack([o[k] for o in outs]).mean(0) for k in keys}
    res["q_std"] = torch.stack([o["q"] for o in outs]).std(0) if len(outs) > 1 else torch.zeros_like(res["q"])
    return res
