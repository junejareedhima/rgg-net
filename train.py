"""
train.py (v3). One run = one model; touches the train + val folds only (never test).

Recommended run (all v3 improvements on):
  python train.py --root kaggle --cache cornell_cache --name rgg_v3 --arch rgg --unc equiv

Ablation arms are single flags (see README): --prep legacy --depth-mode euclid --loss plain --rot d4 ...

Phase 1 (clean steps): clean depth, grasp loss. Phase 2 (corrupt steps): random corruption (kind x severity 0-5),
grasp loss on the CLEAN labels + lam * uncertainty loss. The u loss starts at --unc-start (default half of phase 1).
The EMA of the weights is what gets validated and saved as the final model (small dataset: EMA helps).
"""
import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch

import cornell_data as cd
import grasp_eval as ge
import tta as T
from ggcnn_u import KINDS, grasp_loss, random_corrupt, uncertainty_loss, count_params


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="kaggle")
    p.add_argument("--cache", default="cornell_cache")
    p.add_argument("--out", default="runs")
    p.add_argument("--name", default="run")
    p.add_argument("--arch", default="rgg", choices=["ggcnn", "ggcnnu", "rgg"])
    p.add_argument("--width", type=float, default=0.75)
    p.add_argument("--p-drop", type=float, default=0.0)
    p.add_argument("--unc", default="equiv", choices=["none", "error", "laplace", "consistency", "equiv"])
    p.add_argument("--lam", type=float, default=0.5)
    p.add_argument("--unc-start", type=int, default=None, help="step at which the u loss starts (default clean_steps/2)")
    p.add_argument("--depth-mode", default="z", choices=["z", "euclid"])
    p.add_argument("--prep", default="h", choices=["h", "legacy"])
    p.add_argument("--fill", default="both", choices=["both", "softmin", "mean", "none"])
    p.add_argument("--domain", default="disparity", choices=["disparity", "z"])
    p.add_argument("--loss", default="balanced", choices=["plain", "masked", "balanced"])
    p.add_argument("--pos-w", type=float, default=4.0, help="masked loss: positives get weight 1+pos_w on q")
    p.add_argument("--clean-steps", type=int, default=5000)
    p.add_argument("--corrupt-steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--ema", type=float, default=0.998)
    p.add_argument("--rot", default="any", choices=["any", "d4", "none"])
    p.add_argument("--zoom", type=float, nargs=2, default=[0.9, 1.5])
    p.add_argument("--shift", type=float, default=24.0)
    p.add_argument("--no-flip", action="store_true")
    p.add_argument("--no-aug", action="store_true")
    p.add_argument("--split-mode", default="contiguous", choices=["contiguous", "random", "groups"])
    p.add_argument("--groups", default=None)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--val-every", type=int, default=500)
    p.add_argument("--val-n", type=int, default=64)
    p.add_argument("--ckpt-every", type=int, default=250)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--init", default=None, help="checkpoint to initialise weights from")
    return p.parse_args(argv)


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def make_data(a):
    ids = cd.list_samples(cd.resolve_root(a.root))
    groups = cd.load_groups(a.groups, ids) if (a.split_mode == "groups" and a.groups) else None
    sp = cd.make_splits(len(ids), a.fold, a.folds, a.split_mode, a.seed, groups)
    aug = {"rot": a.rot, "flip": not a.no_flip, "zoom": tuple(a.zoom), "shift": a.shift}
    tr = cd.CornellDataset(a.root, a.cache, sp["train"], augment=not a.no_aug, seed=a.seed, depth_mode=a.depth_mode, aug_cfg=aug)
    va = cd.CornellDataset(a.root, a.cache, sp["val"], augment=False, depth_mode=a.depth_mode)
    return tr, va, sp


def collate(items):
    return {k: torch.from_numpy(np.stack([it[k] for it in items])) for k in ("depth", "valid", "q", "cos", "sin", "w")}


@torch.no_grad()
def ema_update(ema, model, decay):
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.mul_(decay).add_(pm.detach(), alpha=1 - decay)
    for be, bm in zip(ema.buffers(), model.buffers()):
        be.copy_(bm)


def lr_at(step, total, base, warmup):
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return base * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t)))


def main(argv=None):
    a = get_args(argv)
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cpu" if (a.cpu or not torch.cuda.is_available()) else "cuda"
    ge.set_device(dev)
    run_dir = os.path.join(a.out, a.name)
    os.makedirs(run_dir, exist_ok=True)

    tr, va, sp = make_data(a)
    cfg = {"arch": a.arch, "width": a.width, "p_drop": a.p_drop, "unc": a.unc, "depth_mode": a.depth_mode,
           "prep": a.prep, "fill": a.fill, "domain": a.domain, "loss": a.loss, "root": a.root, "cache": a.cache,
           "split_mode": a.split_mode, "fold": a.fold, "folds": a.folds, "seed": a.seed, "groups": a.groups,
           "rot": a.rot, "zoom": list(a.zoom), "shift": a.shift}
    model = ge.build_model(cfg).to(dev)
    if a.init:
        ck0 = torch.load(a.init, map_location="cpu", weights_only=False)
        model.load_state_dict(ck0["ema"] if ck0.get("ema") is not None else ck0["model"])
    ema = copy.deepcopy(model).eval()
    for p_ in ema.parameters():
        p_.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    total = a.clean_steps + a.corrupt_steps
    unc_start = a.unc_start if a.unc_start is not None else a.clean_steps // 2
    json.dump({k: v.tolist() for k, v in sp.items()}, open(os.path.join(run_dir, "split.json"), "w"))
    print(f"device {dev} | arch {a.arch} {count_params(model):,} params | in_ch {ge.in_channels(cfg)} | "
          f"train {len(tr)} val {len(va)} | steps {a.clean_steps}+{a.corrupt_steps} | unc {a.unc} | loss {a.loss}")

    step, best, epoch = 0, -1.0, 0
    ck_path = os.path.join(run_dir, "ckpt.pt")
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        step, best, epoch = ck["step"], ck["best"], ck["epoch"]
        print(f"resumed from step {step}")

    hist = open(os.path.join(run_dir, "history.jsonl"), "a")

    def log(rec):
        hist.write(json.dumps(rec) + "\n"); hist.flush()

    def validate():
        res = {}
        fn = lambda x: ema(x)
        res["val_clean"] = ge.success_rate(ge.run_eval(fn, va, cfg, limit=a.val_n))
        accs = [ge.success_rate(ge.run_eval(fn, va, cfg, kind=k, severity=3, limit=a.val_n)) for k in KINDS]
        res["val_corrupt3"] = float(np.mean(accs))
        return res

    g_cpu = torch.Generator().manual_seed(a.seed + 1)
    t0, run_loss = time.time(), []
    model.train()
    while step < total:
        tr.set_epoch(epoch)
        loader = torch.utils.data.DataLoader(tr, batch_size=a.batch, shuffle=True, drop_last=True, collate_fn=collate,
                                             num_workers=a.workers, generator=torch.Generator().manual_seed(a.seed * 1000 + epoch))
        for bt in loader:
            if step >= total:
                break
            for gp in opt.param_groups:
                gp["lr"] = lr_at(step, total, a.lr, a.warmup)
            depth, valid = bt["depth"], bt["valid"]
            tgt = {k: bt[k].to(dev) for k in ("q", "cos", "sin", "w")}
            if step >= a.clean_steps:
                d_in, v_in = random_corrupt(depth, valid, g_cpu)
            else:
                d_in, v_in = depth, valid
            x = ge.make_input(d_in.to(dev), v_in.to(dev), cfg)
            out = model(x)
            loss = grasp_loss(out, tgt, masked=(a.loss != "plain"), pos_w=a.pos_w, balanced=(a.loss == "balanced"))
            if a.unc != "none" and step >= unc_start:
                ref = None
                if a.unc in ("consistency", "equiv"):
                    with torch.no_grad():
                        xc = ge.make_input(depth.to(dev), valid.to(dev), cfg)
                        if a.unc == "equiv":
                            k, f = T.VIEWS8[int(torch.randint(0, 8, (1,), generator=g_cpu))]
                            ref = T.map_back(model(T.apply_view(xc, k, f)), k, f)
                        else:
                            ref = model(xc)
                loss = loss + a.lam * uncertainty_loss(out, tgt, a.unc, ref)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ema_update(ema, model, min(a.ema, (1 + step) / (10 + step)))
            step += 1
            run_loss.append(loss.item())
            if step % a.log_every == 0:
                m = float(np.mean(run_loss[-a.log_every:]))
                print(f"step {step}/{total} loss {m:.4f} lr {opt.param_groups[0]['lr']:.2e} | {(time.time() - t0) / max(1, step):.2f}s/step", flush=True)
                log({"step": step, "loss": m})
            if step % a.val_every == 0 or step == total:
                r = validate(); r["step"] = step
                print(f"  VAL step {step}: clean {r['val_clean']:.3f}  corrupt(sev3, mean of {len(KINDS)}) {r['val_corrupt3']:.3f}", flush=True)
                log(r)
                score = r["val_clean"] + 0.25 * r["val_corrupt3"]   # clean accuracy first, robustness as tie-breaker
                if score > best:
                    best = score
                    atomic_save({"model": model.state_dict(), "ema": ema.state_dict(), "cfg": cfg, "step": step}, os.path.join(run_dir, "best.pt"))
            if step % a.ckpt_every == 0:
                atomic_save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step,
                             "best": best, "epoch": epoch}, ck_path)
        epoch += 1

    u_scale = ge.estimate_u_scale(lambda x: ema(x), va, cfg) if a.unc != "none" else 1.0
    atomic_save({"model": model.state_dict(), "ema": ema.state_dict(), "cfg": cfg, "step": step, "u_scale": u_scale},
                os.path.join(run_dir, "final.pt"))
    print(f"done. final.pt (EMA) and best.pt in {run_dir}; u_scale {u_scale:.4f}")


if __name__ == "__main__":
    main()
