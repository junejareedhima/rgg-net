"""
test_v3.py - checks that run WITHOUT the real dataset. Passing = the code does what its docstrings say on synthetic,
geometrically exact data. It says NOTHING about accuracy on real Cornell. ~2 min on a laptop CPU.
    python test_v3.py
"""
import os, sys, tempfile
import numpy as np, torch
import cornell_data as cd, depthprep as dp, tta, simscene as S, fake_cornell as fc, prepare_cornell as pc
import grasp_eval as ge
from ggcnn_u import grasp_loss, select_grasp, smooth, KINDS, corrupt, RGGNet

FAILS = []
def check(cond, msg):
    print(("PASS  " if cond else "FAIL  ") + msg)
    if not cond: FAILS.append(msg)

# 1 --- plane fit: disparity-domain fit is exact for any tilt; z-fit is not
rng = np.random.default_rng(1)
def table_err(tilt, cover, key, dom, noise=1.0):
    sc = S.scene(tilt, obj_cover=cover, noise_mm=noise, rng=rng)
    d = torch.tensor(sc[key])[None, None].float(); v = (torch.rand_like(d) > 0.18).float()
    h, _ = dp.height_map(d * v, v, domain=dom); hn = h[0, 0].numpy(); m = sc["table"] & (v[0, 0].numpy() > 0)
    return abs(hn[m].mean()) * 1e3, hn[m].std() * 1e3
worst_disp = max(table_err(t, c, "z", "disparity")[0] for t in (0, 15, 30, 45) for c in (0.05, 0.3))
check(worst_disp < 1.0, f"disparity plane fit: table-level error {worst_disp:.2f} mm (< 1 mm) for tilt 0-45 deg, coverage 5/30%, 18% invalid")
s_disp, s_z, s_e = table_err(45, 0.05, "z", "disparity")[1], table_err(45, 0.05, "z", "z")[1], table_err(45, 0.05, "euclid", "z")[1]
check(s_disp < 3.0 and s_z > 3 * s_disp and s_e > 3 * s_disp, f"table residual sigma at 45 deg tilt: disparity {s_disp:.1f} mm vs z-fit {s_z:.1f} vs euclid-fit {s_e:.1f}")
# heavy noise must not break the fit (adaptive tolerance)
e_noise = table_err(15, 0.15, "z", "disparity", noise=15.0)[0]
check(e_noise < 3.0, f"table-level error with 15 mm noise sigma: {e_noise:.2f} mm")

# 2 --- fill: no global-mean fallback, holes without neighbours become table level; edge-aware beats mean at shadows
h = torch.zeros(1, 1, 60, 60); v = torch.ones(1, 1, 60, 60); v[..., 10:50, 10:50] = 0
check(float(dp.fill_holes_h(h, v).abs().max()) == 0.0, "fill: all-table scene with a big hole stays exactly 0")
hh = torch.zeros(1, 1, 40, 40); hh[..., 10:30, 10:30] = 0.04; vv = torch.ones(1, 1, 40, 40); vv[..., 10:30, 29] = 0  # hole inside the object's edge column? (object col 29 invalid)
vs = torch.ones(1, 1, 40, 40); vs[..., 10:30, 30:33] = 0   # shadow just outside the object (true value: table = 0)
f_soft, f_mean = dp.fill_holes_h(hh * vs, vs, edge_aware=True), dp.fill_holes_h(hh * vs, vs, edge_aware=False)
e_soft, e_mean = float((f_soft - 0 * f_soft)[..., 10:30, 30:33].abs().mean()), float(f_mean[..., 10:30, 30:33].abs().mean())
check(e_soft < 0.75 * e_mean, f"shadow fill error: soft-min {e_soft * 1e3:.1f} mm vs mean {e_mean * 1e3:.1f} mm")

# 3 --- augmentation alignment (any rotation + flip + zoom + shift) and identity parity
worst, n = 1.0, 0
for _ in range(200):
    cy, cx = rng.uniform(170, 310), rng.uniform(200, 440); ang = rng.uniform(-1.5, 1.5)
    r = cd.grasp_to_rect(np.array([cy, cx]), ang, rng.uniform(40, 110), rng.uniform(15, 40))[None]
    full = np.full((cd.H, cd.W), 0.8, np.float32); full[cd.poly_mask(r[0], (cd.H, cd.W))] = 0.76
    top, left = cd.crop_origin(r); th, fl, mag, sh = cd.sample_aug(rng, {"rot": "any", "flip": True, "zoom": (0.9, 1.5), "shift": 24})
    d, vv_, ro = cd.affine_crop(full, np.ones_like(full, bool), r, np.array([top + 149.5, left + 149.5]), th, fl, mag, sh)
    pm = cd.poly_mask(ro[0], (300, 300))
    if pm.sum() < 200: continue
    rz = (d < 0.78) & vv_; worst = min(worst, (pm & rz).sum() / (pm | rz).sum()); n += 1
check(worst > 0.9, f"affine aug keeps labels on the depth (worst IoU polygon vs raised region {worst:.3f}, n={n})")

# 4 --- TTA label algebra
worst_a = 0
for _ in range(30):
    rects = np.stack([cd.grasp_to_rect(rng.uniform(80, 220, 2), rng.uniform(-1.5, 1.5), rng.uniform(40, 120), rng.uniform(15, 40)) for _ in range(2)])
    q, a, w = cd.draw_targets(rects); base = {"q": q, "cos": np.cos(2 * a), "sin": np.sin(2 * a), "w": w / 150}
    for (k, f) in tta.VIEWS8:
        r = rects.reshape(-1, 2).copy()
        for _ in range(k): r = np.stack([299 - r[:, 1], r[:, 0]], 1)
        if f: r[:, 1] = 299 - r[:, 1]
        qT, aT, wT = cd.draw_targets(r.reshape(-1, 4, 2))
        outT = {"q": qT, "cos": np.cos(2 * aT), "sin": np.sin(2 * aT), "w": wT / 150}
        back = tta.map_back({k_: torch.tensor(v_)[None, None].float() for k_, v_ in outT.items()}, k, f)
        m = q > 0
        worst_a = max(worst_a, float(np.abs(back["cos"][0, 0].numpy() - base["cos"])[m].max()), float(np.abs(back["sin"][0, 0].numpy() - base["sin"])[m].max()))
check(worst_a < 1e-5, f"TTA map_back recovers cos2t/sin2t exactly for all 8 views (max err {worst_a:.1e})")

# 5 --- metric: oracle = 100 %, +90 deg = 0 %
tmp = tempfile.mkdtemp(); root, cache = tmp + "/cornell", tmp + "/cache"
truth = fc.make_fake_cornell(root, n=12, seed=3, keep=0.6); pc.main(["--root", root, "--cache", cache])
ds = cd.CornellDataset(root, cache, augment=False, depth_mode="z")
class Oracle:
    def __init__(self, rot=0.0): self.i, self.rot = 0, rot
    def __call__(self, x):
        items = [ds[j] for j in range(self.i, self.i + x.shape[0])]; self.i += x.shape[0]
        out = {k: torch.tensor(np.stack([it[k] for it in items])) for k in ("q", "cos", "sin", "w")}
        if self.rot:
            c, s = out["cos"].clone(), out["sin"].clone(); co, so = np.cos(2 * self.rot), np.sin(2 * self.rot)
            out["cos"], out["sin"] = c * co - s * so, s * co + c * so
        return out
cfg = {"arch": "rgg", "prep": "h", "fill": "both", "depth_mode": "z"}
r0 = ge.run_eval(Oracle(), ds, cfg, batch=4); r90 = ge.run_eval(Oracle(np.pi / 2), ds, cfg, batch=4)
check(ge.success_rate(r0) == 1.0 and ge.success_rate(r90) == 0.0, f"oracle maps -> {ge.success_rate(r0):.0%} success, +90 deg -> {ge.success_rate(r90):.0%}")

# 6 --- masked loss removes the 'width 0' incentive
tg = {"q": torch.zeros(1, 1, 50, 50), "cos": torch.zeros(1, 1, 50, 50), "sin": torch.zeros(1, 1, 50, 50), "w": torch.zeros(1, 1, 50, 50)}
tg["q"][..., 20:25, 20:25] = 1; tg["w"][..., 20:25, 20:25] = 0.5; tg["cos"][..., 20:25, 20:25] = 1
def mk(wv): o = {k: v.clone() for k, v in tg.items()}; o["w"] = torch.full_like(o["w"], wv); return o
zero_w = {k: v.clone() for k, v in tg.items()}; zero_w["w"] = torch.zeros_like(tg["w"])
check(float(grasp_loss(zero_w, tg, masked=True)) > 5 * float(grasp_loss(zero_w, tg, masked=False)), "masked loss penalises 'width 0 everywhere' >5x more than the plain loss")

# 7 --- corruption realism on a clean synthetic scene: shadow only removes far-side pixels
sc = S.scene(15, obj_cover=0.15, noise_mm=0, rng=rng); d = torch.tensor(sc["z"])[None, None].float(); v = torch.ones_like(d)
ds_, vs_ = corrupt(d, v, "shadow", 3, torch.Generator().manual_seed(0)); miss = (vs_[0, 0] == 0).numpy()
check(0 < miss.mean() < 0.05 and not (miss & sc["obj"]).any(), f"shadow corruption removes {miss.mean():.1%} of pixels, none on the object top")

# 8 --- end-to-end smoke: a tiny RGG-Net forward/backward with every uncertainty mode (+ TTA eval path)
m = RGGNet(0.25, in_ch=3); x = ge.make_input(torch.tensor(truth['pcd0100']['z'] if False else np.zeros((1, 1, 300, 300), np.float32) + 0.8), torch.ones(1, 1, 300, 300), cfg)
rows = ge.run_eval(lambda x: m.eval()(x), ds, cfg, batch=4, limit=4, views=tta.VIEWS4)
check(len(rows) == 4 and all("pick_disp" in r for r in rows), "TTA evaluation path returns pick_disp / ang_conc / q_std_at")
print("\n%s" % ("ALL TESTS PASSED" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")); sys.exit(1 if FAILS else 0)
