"""
visualize.py - 4-panel pictures like your overview.png, but showing the height input the network really sees.
  panel 1: network input h (height above the fitted table plane) + GT rectangles (green)
  panel 2: predicted Q      panel 3: prediction (red = fail, blue = success)     panel 4: uncertainty u
    python visualize.py --ckpt runs/rgg_v3/final.pt --n 12 [--only-fail] [--kind noise --severity 3] [--tta 8]
Shows a MIX of successes and failures unless --only-fail.
"""
import argparse
import numpy as np
import torch

import cornell_data as cd
import grasp_eval as ge
import tta as T


def _poly(ax, pts, color, lw=1.0):
    p = np.vstack([pts, pts[:1]])
    ax.plot(p[:, 1], p[:, 0], color=color, lw=lw)


def draw_panel(axs, ds, i, row, mp, cfg, kind=None, severity=0):
    d, v, rects = ds.base(i)
    dt, vt = torch.tensor(d * v)[None, None].float(), torch.tensor(v.astype(np.float32))[None, None]
    import depthprep as dp
    h, _ = dp.height_map(dt, vt) if cfg.get("prep", "h") == "h" else (dt, None)
    img = h[0, 0].numpy() if cfg.get("prep", "h") == "h" else d
    axs[0].imshow(img, cmap="gray", vmin=-0.02, vmax=0.08) if cfg.get("prep", "h") == "h" else axs[0].imshow(img, cmap="gray")
    axs[0].imshow(np.ma.masked_where(v, np.ones_like(img)), cmap="autumn", alpha=0.6)   # missing depth in orange
    for r in rects: _poly(axs[0], r, "lime", 0.8)
    axs[0].set_title("input height (orange = missing)", fontsize=7)
    axs[1].imshow(mp["q"], cmap="magma", vmin=0, vmax=1); axs[1].plot(row["x"], row["y"], "c+"); axs[1].set_title("predicted Q", fontsize=7)
    axs[2].imshow(img, cmap="gray", vmin=-0.02, vmax=0.08) if cfg.get("prep", "h") == "h" else axs[2].imshow(img, cmap="gray")
    for r in rects: _poly(axs[2], r, "lime", 0.6)
    L = row["width_px"]
    _poly(axs[2], cd.grasp_to_rect((row["y"], row["x"]), row["angle"], L, L / 2), "dodgerblue" if row["success"] else "red", 1.8)
    axs[2].set_title("prediction: " + ("OK" if row["success"] else "FAIL"), fontsize=7)
    if "u" in mp: axs[3].imshow(mp["u"], cmap="viridis"); axs[3].set_title("predicted uncertainty u", fontsize=7)
    for a in axs: a.axis("off")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--select-cfg", default=None)
    p.add_argument("--ckpt", required=True); p.add_argument("--n", type=int, default=12)
    p.add_argument("--only-fail", action="store_true"); p.add_argument("--kind", default=None)
    p.add_argument("--severity", type=int, default=0); p.add_argument("--tta", type=int, default=0, choices=[0, 4, 8])
    p.add_argument("--split", default="test"); p.add_argument("--out", default="viz.png"); p.add_argument("--cpu", action="store_true")
    a = p.parse_args(argv)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from evaluate import splits_from_cfg
    ge.set_device("cpu" if (a.cpu or not torch.cuda.is_available()) else "cuda")
    model, cfg, _ = ge.load_checkpoint(a.ckpt)
    ds = cd.CornellDataset(cfg["root"], cfg["cache"], splits_from_cfg(cfg)[a.split], augment=False, depth_mode=cfg.get("depth_mode", "euclid"))
    views = {0: None, 4: T.VIEWS4, 8: T.VIEWS8}[a.tta]
    rows, maps = ge.run_eval(model, ds, cfg, kind=a.kind, severity=a.severity, views=views, keep_maps=True, **ge.load_select(a.select_cfg))
    idx = [i for i, r in enumerate(rows) if (not r["success"]) or not a.only_fail]
    if not a.only_fail:   # mix: half failures, half successes
        f = [i for i in idx if not rows[i]["success"]][: a.n // 2]; s = [i for i in idx if rows[i]["success"]][: a.n - len(f)]
        idx = sorted(f + s)
    idx = idx[: a.n]
    fig, axs = plt.subplots(len(idx), 4, figsize=(10, 2.4 * len(idx))); axs = np.atleast_2d(axs)
    for ax_row, i in zip(axs, idx): draw_panel(ax_row, ds, i, rows[i], maps[i], cfg)
    fig.tight_layout(); fig.savefig(a.out, dpi=70); print("saved", a.out)


if __name__ == "__main__":
    main()
