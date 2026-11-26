# smoke_post.py — Shared Apollo-faithful postprocess, matching, and raw inference.
#
# Uses smoke_common.py (must be in the same directory or on sys.path) for:
#   prep()     : Apollo preprocessing (BGR->RGB, stretch 960x640, /255, /std, CUDA)
#   read_p2()  : KITTI P2 calibration matrix
#   model()    : TorchScript model singleton (CUDA)
#   gt_cars()  : KITTI GT boxes with filters (height>=25, occ<=1, trunc<=0.3)
#
# loc_pred cols (50,14):
#   0 class(+frac)  1 alpha  2 x1  3 y1  4 x2  5 y2
#   6 h3d  7 w3d  8 l3d  9 x  10 y  11 z  12 rot_y  13 score
# Boxes in cols 2..5 are source-image pixels.
# Col 0: float = topk_index / 50; int(col0) = class (0 CAR, 1 CYCLIST, 2 PED).
#   Fractional part encodes within-class rank (confirmed Step 23b-c).
# Col 13: clamped sigmoid heatmap value at the peak location (no post-sigmoid
#   transform beyond clamp(0.0001, 0.9999)).
#
# Apollo postprocess order (confirmed by Step 23a, smoke_obstacle_detector.cc ~L210-220):
#   GetObjectsCpu  ->  FilterByMinDims (normalized, UNCLIPPED coords)
#                  ->  RecoverBBox     (rect intersection with image; disjoint -> (0,0,0,0))
#   border_ratio_: assigned but unused in postprocess (confirmed Step 23a).
#
# Decoder architecture (confirmed by Step 23b-c, post_processor TorchScript):
#   Score:      sigmoid -> clamp(0.0001, 0.9999) -> 3x3 local-max peak-picking -> top-k
#   Class ID:   two-stage top-k (50 per class -> 150, then top 50 overall).
#               col 0 = float(topk_index / 50); int(col0) gives class 0/1/2.
#   Dimensions: exp(sigmoid(raw_offset) - 0.5) * mean_dims_per_class.
#               sigmoid in (0,1) => offset in (-0.5,+0.5) => exp in (0.607, 1.649).
#               All dimensions strictly positive by construction.
#   Candidates: local-max pseudo-NMS (max_pool2d 3x3 + equality), NOT explicit NMS.

import os
import cv2
import torch

from smoke_common import (prep, read_p2,
                          model as _get_model,
                          gt_cars)                    # re-exported for baseline

# ── Constants ──────────────────────────────────────────────────────────
CAR            = 0
SCORE_MIN      = 0.50
MIN_2D_H_NORM  = 0.015625   # FilterByMinDims: normalized 2D height
MIN_H3D        = 0.1        # FilterByMinDims: 3D height
# w3d >= 0 and l3d >= 0 are in the source filter but are DEAD CODE for this
# checkpoint (confirmed Step 23b-c): dimensions = exp(sigmoid(x)-0.5) * mean_dims,
# so h3d/w3d/l3d are strictly positive (min ~0.607 * mean_dim).  h3d >= 0.1 is
# also effectively unreachable for cars (min car h3d ~ 0.607 * 1.63m ~ 0.99m).
# We keep all four checks for source fidelity; the dead-code status is a
# report-level observation, not a reason to simplify the filter.

KITTI   = os.environ.get("KITTI_ROOT", "/home/a/apollo/data/kitti/data_object_image_2/training")
IMG_DIR = os.path.join(KITTI, "image_2")


# ── Raw inference adapters ─────────────────────────────────────────────

def raw_detect(img_path):
    """Apollo-default inference: load image, prep, forward, return full loc_pred.

    Uses smoke_common.prep(bgr=False, letterbox=False):
      - cv2.imread -> BGR uint8
      - cvtColor BGR->RGB  (Apollo default channel order)
      - cv2.resize to 960x640 ON THE UINT8 IMAGE, then .astype(float32)
      - /255, /std (mean=0), NCHW, CUDA

    Official Apollo 9.x explicitly resizes CV_8UC3 before float conversion
    (smoke_obstacle_detector.cc ~lines 106-124).  smoke_common.prep() line 50
    matches: cv2.resize(img, (960,640)).astype(np.float32).

    Returns
    -------
    loc_pred : ndarray (50, 14)   all decoded columns preserved
    src_h, src_w : int            original image dimensions
    """
    idx = os.path.splitext(os.path.basename(img_path))[0]
    raw = cv2.imread(img_path)                       # BGR, uint8
    if raw is None:
        raise FileNotFoundError(f"cv2.imread returned None: {img_path}")
    src_h, src_w = raw.shape[:2]

    P2 = read_p2(idx)
    x, K, ratio, _pad = prep(raw, P2, bgr=False, letterbox=False)

    with torch.no_grad():
        loc_pred, _features = _get_model()(x, (K, ratio))

    out = loc_pred.cpu().numpy()
    if out.ndim == 3:                                # squeeze batch dim if present
        out = out[0]
    return out, src_h, src_w


def raw_detect_from_bgr(bgr_uint8, idx, src_h, src_w):
    """Same pipeline as raw_detect, from a pre-loaded BGR uint8 array.

    For attack evaluation: convert perturbed RGB->BGR, then call this.
    prep(bgr=False) converts BGR->RGB internally, so the model sees RGB
    regardless of input format.

    Parameters
    ----------
    bgr_uint8 : ndarray (H, W, 3) uint8, BGR channel order
    idx       : str, 6-digit KITTI image ID (for calibration)
    src_h, src_w : int, original image dimensions

    Returns
    -------
    loc_pred : ndarray (50, 14)
    """
    P2 = read_p2(idx)
    x, K, ratio, _pad = prep(bgr_uint8, P2, bgr=False, letterbox=False)

    with torch.no_grad():
        loc_pred, _features = _get_model()(x, (K, ratio))

    out = loc_pred.cpu().numpy()
    if out.ndim == 3:
        out = out[0]
    return out


# ── Rectangle intersection (RecoverBBox fidelity) ─────────────────────

def rect_intersect(box, img_w, img_h):
    """Intersection of box (x1,y1,x2,y2) with image rect [0, 0, img_w, img_h].

    Mirrors box.h: disjoint rectangles return (0, 0, 0, 0), NOT independently
    clamped coordinates.

    Synthetic check: [110,10,150,50] on 100x100 -> (0,0,0,0), not (100,10,100,50).
    """
    ix1 = max(box[0], 0.0)
    iy1 = max(box[1], 0.0)
    ix2 = min(box[2], float(img_w))
    iy2 = min(box[3], float(img_h))
    if ix2 <= ix1 or iy2 <= iy1:
        return (0.0, 0.0, 0.0, 0.0)
    return (ix1, iy1, ix2, iy2)


# ── Apollo postprocess ────────────────────────────────────────────────

def apollo_post(loc_pred, src_w, src_h, collect_rejects=False):
    """Apollo-faithful postprocessing.  Returns ALL classes (needed for
    reclassification detection).

    Dimension filter: positive acceptance conjunction (NaN-safe).
        norm_h >= 0.015625  AND  h3d >= 0.1  AND  w3d >= 0  AND  l3d >= 0
    NaN fails >= comparisons and is rejected.  These are implementation
    fidelity checks (synthetic-confirmed), not NaN observations from this
    checkpoint.

    Reject logging: first failing condition via elif.  This is a logging
    choice (one reason per rejection), not a claim that later conditions
    would also pass.

    RecoverBBox: rectangle intersection with the image boundary.
    Disjoint boxes become (0,0,0,0).

    Returns
    -------
    hits : list[dict]
        label, score, x1/y1/x2/y2 (clipped), rx1/ry1/rx2/ry2 (raw),
        h3d/w3d/l3d, row_idx
    rejects : list[dict]  (only if collect_rejects=True)
        row_idx, label, score, reason, raw coords, dims, norm_h
    """
    hits, rejects = [], []

    for k in range(loc_pred.shape[0]):
        row = loc_pred[k]
        score = float(row[13])
        if score < SCORE_MIN:
            continue

        label = int(row[0])
        x1, y1, x2, y2 = float(row[2]), float(row[3]), float(row[4]), float(row[5])
        h3d, w3d, l3d = float(row[6]), float(row[7]), float(row[8])
        norm_h = (y2 - y1) / src_h

        # Positive acceptance conjunction (NaN-safe: NaN >= x is False)
        accepted = (norm_h >= MIN_2D_H_NORM
                    and h3d >= MIN_H3D
                    and w3d >= 0.0
                    and l3d >= 0.0)

        if not accepted:
            if collect_rejects:
                if   not (norm_h >= MIN_2D_H_NORM): reason = "min_2d_h"
                elif not (h3d >= MIN_H3D):          reason = "min_h3d"
                elif not (w3d >= 0.0):              reason = "neg_w"
                else:                               reason = "neg_l"
                rejects.append(dict(row_idx=k, label=label, score=score,
                                    reason=reason,
                                    rx1=x1, ry1=y1, rx2=x2, ry2=y2,
                                    h3d=h3d, w3d=w3d, l3d=l3d,
                                    norm_h=norm_h))
            continue

        # RecoverBBox: rectangle intersection (disjoint -> (0,0,0,0))
        cx1, cy1, cx2, cy2 = rect_intersect((x1, y1, x2, y2), src_w, src_h)

        hits.append(dict(label=label, score=score,
                         x1=cx1, y1=cy1, x2=cx2, y2=cy2,
                         rx1=x1, ry1=y1, rx2=x2, ry2=y2,
                         h3d=h3d, w3d=w3d, l3d=l3d,
                         row_idx=k))

    return (hits, rejects) if collect_rejects else hits


# ── IoU ───────────────────────────────────────────────────────────────

def iou_box(a, b):
    """IoU of two (x1,y1,x2,y2) boxes.  Disjoint -> 0.0 (mirrors box.h).
    Accepts tuples/lists or dicts with x1/y1/x2/y2 keys.
    """
    if isinstance(a, dict):
        a = (a["x1"], a["y1"], a["x2"], a["y2"])
    if isinstance(b, dict):
        b = (b["x1"], b["y1"], b["x2"], b["y2"])
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    ua = max(a[2] - a[0], 0.0) * max(a[3] - a[1], 0.0)
    ub = max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0)
    denom = ua + ub - inter
    return inter / denom if denom > 0 else 0.0


# ── Joint greedy matchers ─────────────────────────────────────────────

def match_image(preds, gts, iou_thr=0.5):
    """One joint greedy assignment over all eligible GT boxes.

    v3 tie-breaks:
      - Predictions: descending score, ascending pred index on score tie.
      - GT selection: best IoU; LOWEST GT index breaks IoU ties.

    No prediction or GT reused.

    Returns (gt_matched, p2g, p2g_iou).
    """
    order = sorted(range(len(preds)), key=lambda i: (-preds[i]["score"], i))
    gt_matched = [False] * len(gts)
    p2g     = [-1]  * len(preds)
    p2g_iou = [0.0] * len(preds)

    for pi in order:
        p = preds[pi]
        pb = (p["x1"], p["y1"], p["x2"], p["y2"])
        best_j, best_v = -1, -1.0
        for j, g in enumerate(gts):
            if gt_matched[j]:
                continue
            v = iou_box(pb, g)
            if v >= iou_thr and (v > best_v or
                                 (v == best_v and (best_j < 0 or j < best_j))):
                best_v, best_j = v, j
        if best_j >= 0:
            gt_matched[best_j] = True
            p2g[pi]     = best_j
            p2g_iou[pi] = best_v

    return gt_matched, p2g, p2g_iou


def match_image_v2_tiebreak(preds, gts, iou_thr=0.5):
    """Same as match_image but with v2's tie-break: HIGHEST GT index on IoU tie.

    v2 used max((iou, j)) which, on equal IoU, selects the higher j.
    Provided for reconciliation: the delta between match_image and this
    isolates the tie-break change.
    """
    order = sorted(range(len(preds)), key=lambda i: (-preds[i]["score"], i))
    gt_matched = [False] * len(gts)
    p2g     = [-1]  * len(preds)
    p2g_iou = [0.0] * len(preds)

    for pi in order:
        p = preds[pi]
        pb = (p["x1"], p["y1"], p["x2"], p["y2"])
        best_j, best_v = -1, -1.0
        for j, g in enumerate(gts):
            if gt_matched[j]:
                continue
            v = iou_box(pb, g)
            if v >= iou_thr and (v > best_v or
                                 (v == best_v and j > best_j)):
                best_v, best_j = v, j
        if best_j >= 0:
            gt_matched[best_j] = True
            p2g[pi]     = best_j
            p2g_iou[pi] = best_v

    return gt_matched, p2g, p2g_iou
