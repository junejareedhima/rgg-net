"""
One-off (v3): convert Cornell PCD point clouds into a compact cache.
  <id>.npy    euclidean distance sqrt(x^2+y^2+z^2), uint16 in 0.1 mm  (same as v1/v2; kept for parity with the repo)
  <id>_z.npy  z-depth (PCD column 3),               uint16 in 0.1 mm  (NEW; what v3 trains on)
0 = missing in both (NOT inpainted, so the validity mask survives).

    python prepare_cornell.py --root kaggle --cache cornell_cache

Safe to re-run: files that already exist are skipped; if your old euclid cache is there, only the missing *_z.npy
files are produced (a full pass still has to re-read every PCD text file, ~25 min once). --force rebuilds everything.
"""
import argparse
import os
import time

import numpy as np

import cornell_data as cd


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="kaggle", help="local Cornell folder, or 'kaggle' to download via KaggleHub")
    ap.add_argument("--cache", default="cornell_cache")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)

    a.root = cd.resolve_root(a.root)
    ids = cd.list_samples(a.root)
    os.makedirs(a.cache, exist_ok=True)
    print(f"{len(ids)} samples found")
    t0, inv, done, skipped = time.time(), [], 0, 0
    for n, sid in enumerate(ids):
        pe, pz = cd.cache_path(a.cache, sid, "euclid"), cd.cache_path(a.cache, sid, "z")
        need_e, need_z = (a.force or not os.path.exists(pe)), (a.force or not os.path.exists(pz))
        if not (need_e or need_z):
            skipped += 1
            continue
        pcd, _ = cd._paths(a.root, sid)
        if not os.path.exists(pcd):
            print(f"  MISSING point cloud for {sid}: {pcd}")
            continue
        e, z, v = cd.parse_pcd_xyz(pcd)
        if need_e:
            np.save(pe, cd.encode_depth(e))
        if need_z:
            np.save(pz, cd.encode_depth(z))
        inv.append(1.0 - v.mean())
        done += 1
        if (n + 1) % 50 == 0:
            print(f"  {n + 1}/{len(ids)}  ({time.time() - t0:.0f}s)", flush=True)
    cd.save_index(a.cache, ids)
    if inv:
        inv = np.array(inv)
        print(f"missing-depth fraction of the full 480x640 frame: mean {inv.mean():.1%}, min {inv.min():.1%}, max {inv.max():.1%}")
    print(f"done: {done} written, {skipped} already cached, in {time.time() - t0:.0f}s -> {a.cache}")


if __name__ == "__main__":
    main()
