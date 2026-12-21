"""
Cornell Grasping Dataset (v3): parsing (euclid AND z depth), targets, affine augmentation, splits, rectangle metric.
numpy only (no torch / skimage / cv2), so everything here can be unit-tested anywhere.

Conventions copied from the official GG-CNN repo (dougsm/ggcnn) so results are comparable:
  * depth = euclidean distance sqrt(x^2+y^2+z^2) / 1000 (metres), pixel taken from the PCD 'index' column
  * 300x300 crop of the 480x640 image, centred on the mean of ALL ground-truth rectangle corners
  * targets: Q=1 inside the CENTRE THIRD of each rectangle, angle -> (cos 2t, sin 2t), width = length/150 (clipped)
  * success = IoU > 0.25 with a ground-truth rectangle AND angle difference <= 30 degrees

Deliberate differences from the repo:
  * the validity mask (depth == 0 before inpainting) is KEPT. The repo computes it inside inpaint() and discards it.
  * augmentation is applied after the crop (90-degree rotations, flips, zoom 0.5-1.0 with nearest-neighbour
    resampling so the mask stays binary). The repo rotates before the crop with skimage.
  * rectangle centres are not truncated to integers. Measured against the repo's own code on synthetic
    rectangles: ~3% of positive-Q pixels (at rectangle borders) differ; with truncation switched back on, the
    rasterised masks differ by <= 8 pixels per image (skimage's tie-breaking on exact edges). The IoU / angle
    success rule agreed with the repo's max_iou on 300/300 random predictions; PCD parsing agreed to 3e-8 m.
All points are [row, col] = [y, x], as in the repo.
"""
import glob
import json
import os

import numpy as np

H, W, OUT = 480, 640, 300
DEPTH_UNIT = 1e-4  # cache stores uint16 in units of 0.1 mm (max 6.5 m)


# ------------------------------------------------------------------------------- files
def resolve_root(root=None):
    """Resolve a local Cornell folder or download one from KaggleHub when root='kaggle'.

    Supports both the original 01..10 layout and Kaggle layouts that separate
    point clouds (e.g. depth_image/) from positive grasp labels (e.g. pos_label/).
    """
    if root is None or str(root).strip().lower() in ("", "kaggle", "kagglehub", "auto"):
        try:
            import kagglehub
        except ImportError as exc:
            raise RuntimeError("Kaggle download requested. Install it with: python -m pip install kagglehub") from exc
        root = kagglehub.dataset_download("oneoneliu/cornell-grasp")
        print(f"Kaggle Cornell dataset downloaded/cached at: {root}")
    root = os.path.abspath(os.path.expanduser(str(root)))
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Cornell dataset folder does not exist: {root}")
    labels = glob.glob(os.path.join(root, "**", "pcd*cpos.txt"), recursive=True)
    if not labels:
        raise FileNotFoundError(
            f"No pcd*cpos.txt grasp-label files found under {root!r}. "
            "Check that the Kaggle dataset downloaded and extracted correctly."
        )
    return root


def list_samples(root):
    """Sorted Cornell sample ids, recursively discovered under the dataset root."""
    root = resolve_root(root)
    files = sorted(glob.glob(os.path.join(root, "**", "pcd*cpos.txt"), recursive=True))
    if not files:
        raise FileNotFoundError(f"No pcd*cpos.txt files under {root!r}.")
    ids = []
    for f in files:
        rel = os.path.relpath(f, root).replace(os.sep, "/")
        ids.append(rel[: -len("cpos.txt")])
    return ids


def _paths(root, sid):
    """Return matching point-cloud and cpos paths, including split Kaggle folder layouts."""
    base = os.path.join(root, *sid.split("/"))
    pcd, cpos = base + ".txt", base + "cpos.txt"
    if not os.path.isfile(cpos):
        matches = glob.glob(os.path.join(root, "**", os.path.basename(sid) + "cpos.txt"), recursive=True)
        if matches:
            cpos = sorted(matches)[0]
    if not os.path.isfile(pcd):
        matches = glob.glob(os.path.join(root, "**", os.path.basename(sid) + ".txt"), recursive=True)
        # Exclude annotation files; only the point-cloud file has the exact pcdNNNN.txt name.
        matches = [m for m in matches if not m.endswith("cpos.txt") and not m.endswith("cneg.txt")]
        if matches:
            pcd = sorted(matches)[0]
    return pcd, cpos


def cache_path(cache_dir, sid, mode="euclid"):
    """euclid cache: <id>.npy (as in v1/v2);  z cache: <id>_z.npy"""
    return os.path.join(cache_dir, sid.replace("/", "_") + ("_z.npy" if mode == "z" else ".npy"))


def _read_pcd_array(path):
    with open(path, "rb") as f:
        raw = f.read()
    pos = raw.find(b"DATA")
    arr = None
    if pos >= 0:
        nl = raw.find(b"\n", pos)
        try:
            flat = np.fromstring(raw[nl + 1:].decode("ascii", "ignore"), sep=" ")
            if flat.size % 5 == 0:
                arr = flat.reshape(-1, 5)
        except (ValueError, DeprecationWarning):
            arr = None
    if arr is None:  # slow, tolerant fallback (same logic as the repo)
        rows = []
        for line in raw.decode("ascii", "ignore").splitlines():
            t = line.split()
            if len(t) != 5:
                continue
            try:
                rows.append([float(v) for v in t])
            except ValueError:
                continue
        arr = np.asarray(rows, dtype=np.float64).reshape(-1, 5)
    return arr


def parse_pcd_xyz(path):
    """-> (euclid float32 [480,640] m, z float32 [480,640] m, valid bool). 0 = missing in both."""
    arr = _read_pcd_array(path)
    idx = arr[:, 4]
    ok = np.isfinite(idx) & (idx >= 0) & (idx < H * W)
    arr, idx = arr[ok], idx[ok].astype(np.int64)
    dist = np.sqrt(arr[:, 0] ** 2 + arr[:, 1] ** 2 + arr[:, 2] ** 2) / 1000.0
    dist = np.where(np.isfinite(dist), dist, 0.0)
    zz = arr[:, 2] / 1000.0
    zz = np.where(np.isfinite(zz) & (zz > 0), zz, 0.0)
    dist = np.where(zz > 0, dist, 0.0)  # a pixel is valid only if BOTH are valid, so the two masks are identical
    e = np.zeros(H * W, dtype=np.float32)
    z = np.zeros(H * W, dtype=np.float32)
    e[idx], z[idx] = dist, zz
    e, z = e.reshape(H, W), z.reshape(H, W)
    return e, z, z > 0


def parse_pcd(path):
    """-> (euclid depth float32 [480,640] metres with 0 = missing, valid bool). Kept for compatibility."""
    e, _, v = parse_pcd_xyz(path)
    return e, v


def encode_depth(depth):
    return np.clip(np.round(depth / DEPTH_UNIT), 0, 65535).astype(np.uint16)


def decode_depth(u16):
    d = u16.astype(np.float32) * DEPTH_UNIT
    return d, u16 > 0


def load_depth(root, cache_dir, sid, mode="euclid"):
    """-> (depth float32 metres, valid bool) for mode in {'euclid', 'z'}. z needs the v3 cache (prepare_cornell.py)."""
    if cache_dir:
        p = cache_path(cache_dir, sid, mode)
        if os.path.exists(p):
            return decode_depth(np.load(p))
        if mode == "z":
            raise FileNotFoundError(f"{p} missing: re-run `prepare_cornell.py` (v3) to add the z-depth cache")
    e, z, v = parse_pcd_xyz(_paths(root, sid)[0])
    return (z if mode == "z" else e), v


def load_rects(path):
    """Cornell *cpos.txt -> float array (N,4,2) of [y,x] corners. Skips malformed (NaN) rectangles like the repo."""
    rects = []
    with open(path) as f:
        while True:
            lines = [f.readline() for _ in range(4)]
            if not lines[0]:
                break
            try:
                pts = []
                for l in lines:
                    x, y = l.split()
                    pts.append([int(round(float(y))), int(round(float(x)))])
                rects.append(pts)
            except ValueError:
                continue
    return np.asarray(rects, dtype=np.float64).reshape(-1, 4, 2)


# ------------------------------------------------------------------------- geometry
def rect_angle(r):
    """r (N,4,2) -> angle to the horizontal in [-pi/2, pi/2), from corner0 -> corner1 (repo convention)."""
    dy, dx = r[:, 1, 0] - r[:, 0, 0], r[:, 1, 1] - r[:, 0, 1]
    return (np.arctan2(-dy, dx) + np.pi / 2) % np.pi - np.pi / 2


def rect_length(r):
    return np.hypot(r[:, 1, 0] - r[:, 0, 0], r[:, 1, 1] - r[:, 0, 1])


def rect_width(r):
    return np.hypot(r[:, 2, 0] - r[:, 1, 0], r[:, 2, 1] - r[:, 1, 1])


def grasp_to_rect(center, angle, length, width):
    """Same maths as the repo's Grasp.as_gr. center [y,x]. Returns (4,2) float corners."""
    xo, yo = np.cos(angle), np.sin(angle)
    y1, x1 = center[0] + length / 2 * yo, center[1] - length / 2 * xo
    y2, x2 = center[0] - length / 2 * yo, center[1] + length / 2 * xo
    return np.array([
        [y1 - width / 2 * xo, x1 - width / 2 * yo],
        [y2 - width / 2 * xo, x2 - width / 2 * yo],
        [y2 + width / 2 * xo, x2 + width / 2 * yo],
        [y1 + width / 2 * xo, x1 + width / 2 * yo],
    ])


def poly_mask(pts, shape=(OUT, OUT)):
    """Boolean mask of a convex quadrilateral (pixel centres inside). pts (4,2) [y,x]. No skimage needed."""
    y0, y1 = max(int(np.floor(pts[:, 0].min())), 0), min(int(np.ceil(pts[:, 0].max())) + 1, shape[0])
    x0, x1 = max(int(np.floor(pts[:, 1].min())), 0), min(int(np.ceil(pts[:, 1].max())) + 1, shape[1])
    m = np.zeros(shape, dtype=bool)
    if y1 <= y0 or x1 <= x0:
        return m
    area = 0.5 * abs(np.dot(pts[:, 1], np.roll(pts[:, 0], -1)) - np.dot(pts[:, 0], np.roll(pts[:, 1], -1)))
    if area < 1e-6:
        return m
    yy, xx = np.mgrid[y0:y1, x0:x1]
    pos = np.ones(yy.shape, dtype=bool)
    neg = np.ones(yy.shape, dtype=bool)
    for i in range(4):
        a, b = pts[i], pts[(i + 1) % 4]
        cr = (b[1] - a[1]) * (yy - a[0]) - (b[0] - a[0]) * (xx - a[1])
        pos &= cr >= -1e-9
        neg &= cr <= 1e-9
    m[y0:y1, x0:x1] = pos | neg
    return m


def draw_targets(rects, shape=(OUT, OUT)):
    """rects (N,4,2) in crop coordinates -> q, ang, width_px maps (later rectangles overwrite, like the repo)."""
    q = np.zeros(shape, np.float32)
    ang = np.zeros(shape, np.float32)
    wid = np.zeros(shape, np.float32)
    if len(rects) == 0:
        return q, ang, wid
    A, L, Wd = rect_angle(rects), rect_length(rects), rect_width(rects)
    for r, a, l, w in zip(rects, A, L, Wd):
        c = r.mean(0)
        m = poly_mask(grasp_to_rect(c, a, l / 3.0, w), shape)  # centre third along the grasp axis
        q[m], ang[m], wid[m] = 1.0, a, l
    return q, ang, wid


def rect_iou_match(pred_rect, pred_angle, gt_rects, shape=(OUT, OUT), iou_thr=0.25, ang_thr=np.pi / 6):
    """True if the predicted rectangle matches ANY ground truth (repo's calculate_iou_match for one grasp)."""
    if len(gt_rects) == 0:
        return False
    pm = poly_mask(pred_rect, shape)
    pa = pm.sum()
    if pa == 0:
        return False
    for g, ga in zip(gt_rects, rect_angle(gt_rects)):
        if abs((pred_angle - ga + np.pi / 2) % np.pi - np.pi / 2) > ang_thr:
            continue
        gm = poly_mask(g, shape)
        inter = np.logical_and(pm, gm).sum()
        union = pa + gm.sum() - inter
        if union > 0 and inter / union > iou_thr:
            return True
    return False


# ------------------------------------------------------------------------ crop + augment
def crop_origin(rects):
    """(top, left) of the 300x300 window, centred on the mean of all GT corners (repo behaviour)."""
    c = np.mean(rects.reshape(-1, 2), axis=0).astype(int)
    left = max(0, min(c[1] - OUT // 2, W - OUT))
    top = max(0, min(c[0] - OUT // 2, H - OUT))
    return top, left


def _rot90_pts(p, k, n=OUT):
    p = p.copy()
    for _ in range(k % 4):  # np.rot90 (counter-clockwise): old (y,x) -> new (n-1-x, y)
        p = np.stack([n - 1 - p[:, 1], p[:, 0]], 1)
    return p


def augment(depth, valid, rects, rng, zoom=True, flip=True, rot=True):
    """depth/valid (300,300) + rects (N,4,2). Returns transformed copies. Geometry is applied identically to points."""
    n = OUT
    if rot:
        k = int(rng.integers(0, 4))
        depth, valid = np.rot90(depth, k), np.rot90(valid, k)
        rects = _rot90_pts(rects.reshape(-1, 2), k).reshape(-1, 4, 2) if len(rects) else rects
    if flip and rng.random() < 0.5:
        depth, valid = depth[:, ::-1], valid[:, ::-1]
        if len(rects):
            rects = rects.copy()
            rects[..., 1] = n - 1 - rects[..., 1]
    if zoom:
        z = float(rng.uniform(0.5, 1.0))
        s = int(round(n * z))
        off = (n - s) // 2
        idx = np.minimum(off + ((np.arange(n) + 0.5) * s / n).astype(int), n - 1)
        depth, valid = depth[np.ix_(idx, idx)], valid[np.ix_(idx, idx)]
        if len(rects):
            rects = (rects - off + 0.5) / (s / n) - 0.5
    return np.ascontiguousarray(depth), np.ascontiguousarray(valid), rects


def affine_crop(depth, valid, rects, centre, theta=0.0, flip=False, mag=1.0, shift=(0.0, 0.0), out=OUT):
    """
    Sample an OUT x OUT view from the FULL frame (H,W) with an arbitrary similarity transform, nearest-neighbour
    (so the validity mask stays binary and depth values are never blended across an object edge).
        p_out - c_out = mag * R(theta) * F * (p_src - (centre + shift))      points are [row, col]
    centre: [row, col] of the crop centre in the full frame.  theta: radians.  flip: mirror columns before rotating.
    mag > 1 zooms in.  Pixels that fall outside the frame become invalid (depth 0).
    rects (N,4,2) full-frame points are transformed with exactly the same map. Returns depth, valid(bool), rects_out.
    """
    Hh, Ww = depth.shape
    c_out = np.array([(out - 1) / 2.0, (out - 1) / 2.0])
    c_src = np.asarray(centre, dtype=np.float64) + np.asarray(shift, dtype=np.float64)
    ct, st = np.cos(theta), np.sin(theta)
    R = np.array([[ct, -st], [st, ct]])
    Fm = np.diag([1.0, -1.0]) if flip else np.eye(2)
    M = mag * R @ Fm                      # p_out - c_out = M (p_src - c_src)
    Minv = np.linalg.inv(M)
    yy, xx = np.mgrid[0:out, 0:out].astype(np.float64)
    rel = np.stack([yy - c_out[0], xx - c_out[1]], -1)           # (out,out,2)
    src = rel @ Minv.T + c_src
    sy, sx = np.rint(src[..., 0]).astype(np.int64), np.rint(src[..., 1]).astype(np.int64)
    inside = (sy >= 0) & (sy < Hh) & (sx >= 0) & (sx < Ww)
    sy, sx = np.clip(sy, 0, Hh - 1), np.clip(sx, 0, Ww - 1)
    d = np.where(inside, depth[sy, sx], 0.0).astype(np.float32)
    v = inside & valid[sy, sx]
    r_out = rects
    if len(rects):
        r_out = (rects.reshape(-1, 2) - c_src) @ M.T + c_out
        r_out = r_out.reshape(-1, 4, 2)
    return d * v, v, r_out


def sample_aug(rng, cfg):
    """Draw affine-augmentation parameters. cfg keys: rot ('any'|'d4'|'none'), flip, zoom (lo, hi), shift (px)."""
    rot = cfg.get("rot", "any")
    if rot == "any":
        theta = float(rng.uniform(0, 2 * np.pi))
    elif rot == "d4":
        theta = float(rng.integers(0, 4)) * np.pi / 2
    else:
        theta = 0.0
    flip = bool(cfg.get("flip", True) and rng.random() < 0.5)
    lo, hi = cfg.get("zoom", (0.9, 1.5))
    mag = float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) if hi > lo else float(lo)
    sh = float(cfg.get("shift", 24.0))
    shift = (float(rng.uniform(-sh, sh)), float(rng.uniform(-sh, sh))) if sh > 0 else (0.0, 0.0)
    return theta, flip, mag, shift


# ----------------------------------------------------------------------------- splits
def load_groups(path, ids):
    """Optional image->object table: lines '<pcdNNNN> <object>' (comma or whitespace). Returns array of group labels."""
    table = {}
    with open(path) as f:
        for line in f:
            t = line.replace(",", " ").split()
            if len(t) >= 2:
                table[t[0]] = t[1]
    out = []
    for sid in ids:
        key = sid.split("/")[-1]
        if key not in table:
            raise KeyError(f"{key} missing from groups file {path}")
        out.append(table[key])
    return np.asarray(out)


def make_splits(n, fold=0, n_folds=5, mode="contiguous", seed=0, groups=None, val_frac=0.1):
    """
    -> dict(train, val, test) of sorted index arrays.
      contiguous: fold = a block of the sorted file list (what the official repo effectively does). Consecutive
                  files are usually the same object, so leakage is limited to the block boundary. UNVERIFIED.
      random:     image-wise random folds (the 'image-wise' protocol of the papers).
      groups:     object-wise: whole groups (from load_groups) go to one fold. Use this for the object-wise claim.
    val is carved out of the non-test images (same mode) for tuning kappa / tau / u_scale and picking checkpoints.
    """
    rng = np.random.default_rng(seed)
    if mode == "groups":
        if groups is None:
            raise ValueError("mode='groups' needs a groups array")
        labels = np.unique(groups)
        rng.shuffle(labels)
        units = [np.flatnonzero(groups == g) for g in labels]
    elif mode == "random":
        units = [np.array([i]) for i in rng.permutation(n)]
    elif mode == "contiguous":
        units = [np.array([i]) for i in range(n)]
    else:
        raise ValueError(mode)

    def assign(unit_list, k):
        total = sum(len(u) for u in unit_list)
        out, cum = [[] for _ in range(k)], 0
        for u in unit_list:
            out[min(k - 1, int(cum * k / total))].append(u)
            cum += len(u)
        return out

    folds = assign(units, n_folds)
    test_units = folds[fold]
    rest_units = [u for i, f in enumerate(folds) if i != fold for u in f]
    n_rest = sum(len(u) for u in rest_units)
    n_val, val_units = 0, []
    while rest_units and n_val < val_frac * n_rest:
        u = rest_units.pop()  # tail of the (shuffled or sorted) order
        val_units.append(u)
        n_val += len(u)
    cat = lambda us: np.sort(np.concatenate(us)) if us else np.array([], dtype=int)
    return {"train": cat(rest_units), "val": cat(val_units), "test": cat(test_units)}


# ---------------------------------------------------------------------------- dataset
class CornellDataset:
    """
    Map-style dataset (works with torch DataLoader; returns numpy). Item = dict of float32 arrays (1,300,300):
      depth (metres, 0 where missing), valid (1/0), q, cos, sin, w (w = pixels/150 clipped), plus int idx.
    depth_mode: 'z' (default, needs the v3 cache) or 'euclid' (repo behaviour).
    augment=False -> the un-augmented 300x300 GT-centred crop (exactly the old behaviour).
    augment=True  -> affine_crop() from the full frame: arbitrary rotation, flip, zoom and a crop-centre shift
                     (the shift also removes part of the ground-truth-centred-crop leakage during training).
    Randomness is per-(seed, epoch, idx): reproducible and worker-safe. Call set_epoch(e) each epoch.
    """

    def __init__(self, root, cache_dir=None, indices=None, augment=False, seed=0, depth_mode="z", aug_cfg=None):
        self.root, self.cache_dir = resolve_root(root), cache_dir
        self.ids = list_samples(self.root)
        self.indices = np.arange(len(self.ids)) if indices is None else np.asarray(indices)
        self.augment, self.seed, self.epoch, self.depth_mode = augment, seed, 0, depth_mode
        self.aug_cfg = {"rot": "any", "flip": True, "zoom": (0.9, 1.5), "shift": 24.0}
        if aug_cfg:
            self.aug_cfg.update(aug_cfg)
        self._rect_cache = {}

    def __len__(self):
        return len(self.indices)

    def set_epoch(self, e):
        self.epoch = int(e)

    def _rects(self, sid):
        if sid not in self._rect_cache:
            self._rect_cache[sid] = load_rects(_paths(self.root, sid)[1])
        return self._rect_cache[sid]

    def _sid(self, i):
        return self.ids[int(self.indices[i])]

    def full(self, i):
        """Full 480x640 frame: depth, valid(bool), rects in FULL-frame coordinates."""
        sid = self._sid(i)
        d, v = load_depth(self.root, self.cache_dir, sid, self.depth_mode)
        return d, v, self._rects(sid)

    def base(self, i):
        """Un-augmented 300x300 crop. -> depth, valid(bool), rects in crop coords."""
        d, v, rects = self.full(i)
        top, left = crop_origin(rects)
        return d[top:top + OUT, left:left + OUT], v[top:top + OUT, left:left + OUT], rects - np.array([top, left], dtype=np.float64)

    def gt_rects(self, i):
        """Ground-truth rectangles of the un-augmented crop (for evaluation)."""
        return self._rects(self._sid(i)) - np.array(crop_origin(self._rects(self._sid(i))), dtype=np.float64)

    def get_arrays(self, i):
        if not self.augment:
            return self.base(i)
        d, v, rects = self.full(i)
        top, left = crop_origin(rects)
        centre = np.array([top + (OUT - 1) / 2.0, left + (OUT - 1) / 2.0])
        rng = np.random.default_rng([self.seed, self.epoch, int(self.indices[i])])
        theta, flip, mag, shift = sample_aug(rng, self.aug_cfg)
        return affine_crop(d, v, rects, centre, theta, flip, mag, shift)

    def __getitem__(self, i):
        d, v, rects = self.get_arrays(i)
        q, ang, wid = draw_targets(rects)
        f = lambda a: np.ascontiguousarray(a, dtype=np.float32)[None]
        return {
            "depth": f(d * v), "valid": f(v),
            "q": f(q), "cos": f(np.cos(2 * ang)), "sin": f(np.sin(2 * ang)),
            "w": f(np.clip(wid, 0, 150.0) / 150.0),
            "idx": int(i),
        }


def save_index(cache_dir, ids):
    with open(os.path.join(cache_dir, "index.json"), "w") as f:
        json.dump(ids, f)
