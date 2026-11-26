#!/usr/bin/env python3
"""evasion_attack.py — PGD L-inf evasion attack on Apollo SMOKE detector.

REVIEW ONLY — do not run until reviewed.

Attack method
-------------
Projected Gradient Descent (PGD), L-inf norm.
  epsilon  = 8   (max per-pixel change in [0,255])
  alpha    = 2   (step size)
  iters    = 40  (may early-stop when all targets are suppressed)
  uint8 round-trip every iteration (quantization fidelity).
  PNG save/reload verification after PGD converges.

Target eligibility
------------------
Only GT cars whose clean baseline score >= 0.60 are attacked.  This
excludes barely-detected cars (score in [0.50, 0.60)) that could vanish
from natural noise and would inflate the success rate.

Success criterion
-----------------
Headline metric: "target unmatched at score >= 0.50 and IoU >= 0.50."

After PNG reload, joint greedy matching (match_image — same matcher as
baseline_v3) assigns adversarial CAR predictions to ALL GT boxes in the
image.  A target GT that receives no matched CAR prediction is
"unmatched" — the car has vanished from Apollo's pipeline.

Joint matching ensures each prediction can satisfy at most one GT.
Independent per-GT score checks allow a single prediction to count as
"surviving" for multiple GTs simultaneously, overstating the defense.

Sub-labels (diagnostic, per target, post-reload):
    survived           — jointly matched to a CAR prediction (attack failed)
    suppressed         — no prediction of any class at IoU >= 0.5
    displaced          — CAR prediction with score >= 0.50 overlaps but IoU < 0.5
    reclassified       — non-CAR prediction at IoU >= 0.5, score >= 0.50
    filtered_by_min_dims — prediction at IoU >= 0.5 rejected by FilterByMinDims

These sub-labels explain WHY a target was unmatched but do not define
whether the attack succeeded.  The headline comes from joint matching.

Differentiable preprocessing
----------------------------
PGD gradient flow requires a differentiable path from the input image to
the model's output scores.  smoke_common.prep() uses cv2.resize (not in
the PyTorch graph), so diff_forward() substitutes F.interpolate (bilinear,
on float).  The sub-pixel difference is negligible for gradient direction.
The final evaluation always uses raw_detect_from_bgr (faithful pipeline).

Outputs
-------
attack_out/XXXXXX_adv.png      — perturbed image (one per attacked image)
attack_out/attack_results.json  — per-image detail
attack_out/attack_summary.json  — aggregate statistics

Usage
-----
  python3 evasion_attack.py              # auto-select 5 best targets
  python3 evasion_attack.py auto         # same
  python3 evasion_attack.py 000042 000123  # attack specific KITTI IDs

Dependencies: smoke_common.py, smoke_post.py (in the same directory or sys.path).
"""

import os, sys, json, time, glob
import numpy as np
import cv2
import torch
import torch.nn.functional as F

from smoke_common import read_p2, model as get_model, gt_cars
from smoke_post import (raw_detect, raw_detect_from_bgr, apollo_post,
                         match_image, iou_box, CAR, SCORE_MIN)

# ── Attack hyperparameters ─────────────────────────────────────────────
EPSILON = 8       # L-inf budget in [0, 255]
ALPHA   = 2       # PGD step size in [0, 255]
N_ITER  = 40      # max PGD iterations (early-stops if all targets suppressed)
IOU_THR = 0.5     # matching IoU threshold (same as baseline_v3)

# ── Target eligibility ────────────────────────────────────────────────
CLEAN_MIN_SCORE = 0.60  # Only attack GT cars with clean score >= this.
                        # Excludes marginal detections ([0.50, 0.60)) that
                        # could vanish from natural noise.

# ── Paths ──────────────────────────────────────────────────────────────
KITTI   = os.environ.get("KITTI_ROOT", "/home/a/apollo/data/kitti/data_object_image_2/training")
IMG_DIR = os.path.join(KITTI, "image_2")
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "attack_out")

# ── Preprocessing constant (matches smoke_common._std) ─────────────────
_STD_T = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32,
                       device="cuda").view(1, 3, 1, 1)


# ═══════════════════════════════════════════════════════════════════════
# Differentiable forward pass (PGD gradient flow)
# ═══════════════════════════════════════════════════════════════════════

def diff_forward(img_t, P2_np, src_h, src_w, mdl):
    """Image tensor -> loc_pred tensor, fully in the autograd graph.

    Parameters
    ----------
    img_t  : (1, 3, H, W) float32 CUDA, values [0, 255], requires_grad
    P2_np  : (3, 4) numpy float32 — KITTI P2 calibration matrix
    src_h, src_w : int — original image dimensions
    mdl    : TorchScript model (eval mode)

    Returns
    -------
    loc_pred : (1, 50, 14) or (50, 14) tensor on CUDA, in the graph.

    Notes
    -----
    Mirrors smoke_common.prep(bgr=False, letterbox=False):
      RGB float -> resize 960x640 -> /255 -> /std -> NCHW
    except cv2.resize is replaced by F.interpolate for differentiability.
    K and ratio are constants (no gradient needed).
    """
    x = F.interpolate(img_t, size=(640, 960), mode="bilinear",
                       align_corners=False)
    x = x / 255.0 / _STD_T

    K3 = P2_np[:, :3].copy()
    K_inv = np.linalg.inv(K3).astype(np.float32)
    K = torch.from_numpy(K_inv).unsqueeze(0).cuda()
    ratio = torch.tensor([[4.0 * src_w / 960.0, 4.0 * src_h / 640.0]],
                          dtype=torch.float32, device="cuda")

    loc_pred, _ = mdl(x, (K, ratio))
    return loc_pred


# ═══════════════════════════════════════════════════════════════════════
# Diagnostic sub-label classification
# ═══════════════════════════════════════════════════════════════════════

def classify_sub_label(gt_box, hits, rejects):
    """Explain WHY a target GT is unmatched (or confirm it survived).

    This is a diagnostic: it describes the mechanism, not the headline
    success.  The headline comes from joint matching (match_image).

    Checks in priority order:
      1. Post-filter hit at IoU >= 0.5:  CAR -> survived,  else -> reclassified
      2. Rejected prediction at IoU >= 0.5 (CAR) -> filtered_by_min_dims
      3. Post-filter CAR hit at 0 < IoU < 0.5 -> displaced
      4. Nothing -> suppressed

    Returns (sub_label, associated_score).
    """
    gb = (gt_box[0], gt_box[1], gt_box[2], gt_box[3])

    # 1. Post-filter hits at IoU >= 0.5
    for h in hits:
        hb = (h["x1"], h["y1"], h["x2"], h["y2"])
        if iou_box(hb, gb) >= IOU_THR:
            if h["label"] == CAR:
                return "survived", h["score"]
            else:
                return "reclassified", h["score"]

    # 2. Rejected predictions at IoU >= 0.5 (CAR class)
    for r in rejects:
        rb = (r["rx1"], r["ry1"], r["rx2"], r["ry2"])
        if r["label"] == CAR and iou_box(rb, gb) >= IOU_THR:
            return "filtered_by_min_dims", r["score"]

    # 3. Displaced: CAR hit with partial overlap (IoU > 0 but < threshold)
    best_disp = 0.0
    for h in hits:
        if h["label"] == CAR:
            hb = (h["x1"], h["y1"], h["x2"], h["y2"])
            v = iou_box(hb, gb)
            if 0 < v < IOU_THR and h["score"] > best_disp:
                best_disp = h["score"]
    if best_disp > 0:
        return "displaced", best_disp

    # 4. Suppressed: nothing matches
    return "suppressed", 0.0


# ═══════════════════════════════════════════════════════════════════════
# Image selector (smoke-test auto-pick)
# ═══════════════════════════════════════════════════════════════════════

def select_images(n=5, scan_limit=200):
    """Auto-select n images with the highest-scoring eligible car targets.

    Only considers GT cars with clean score >= CLEAN_MIN_SCORE (0.60).
    Scans the first `scan_limit` KITTI images.

    Returns list of 6-digit KITTI ID strings.
    """
    imgs = sorted(glob.glob(os.path.join(IMG_DIR, "*.png")))[:scan_limit]
    candidates = []

    print(f"Scanning {len(imgs)} images for best targets "
          f"(clean score >= {CLEAN_MIN_SCORE}) ...")
    for img_path in imgs:
        idx = os.path.splitext(os.path.basename(img_path))[0]
        loc_pred, src_h, src_w = raw_detect(img_path)
        hits = apollo_post(loc_pred, src_w, src_h)
        cars = [h for h in hits if h["label"] == CAR]
        gts = gt_cars(idx)
        if not cars or not gts:
            continue
        gt_m, p2g, _ = match_image(cars, gts, IOU_THR)
        eligible_scores = [cars[pi]["score"]
                           for pi, gj in enumerate(p2g)
                           if gj >= 0 and cars[pi]["score"] >= CLEAN_MIN_SCORE]
        if eligible_scores:
            candidates.append((idx, max(eligible_scores), len(eligible_scores)))

    # Sort by highest max score, then by most eligible targets
    candidates.sort(key=lambda c: (-c[1], -c[2]))
    selected = [c[0] for c in candidates[:n]]

    print(f"Selected {len(selected)} images:")
    for c in candidates[:n]:
        print(f"  {c[0]}: max_score={c[1]:.4f}  n_eligible={c[2]}")
    return selected


# ═══════════════════════════════════════════════════════════════════════
# PGD attack on a single image
# ═══════════════════════════════════════════════════════════════════════

def attack_image(idx, mdl):
    """Run PGD evasion on one KITTI image.

    1. Establish clean baseline; filter to eligible targets (score >= 0.60).
    2. PGD loop: minimize sum of scores at matched-car row indices.
       - uint8 quantization (round + clamp) every iteration.
       - Early-stop when all targets drop below 0.50 in apollo_post.
    3. Save perturbed PNG.
    4. Faithful eval before and after PNG reload (raw_detect_from_bgr).
    5. Joint matching (match_image) determines headline success;
       classify_sub_label provides diagnostic detail.

    Returns result dict, or None if the image has no eligible targets.
    """
    img_path = os.path.join(IMG_DIR, f"{idx}.png")
    raw_bgr = cv2.imread(img_path)
    if raw_bgr is None:
        raise FileNotFoundError(f"Cannot read {img_path}")
    src_h, src_w = raw_bgr.shape[:2]
    P2 = read_p2(idx)

    # ── Clean baseline ────────────────────────────────────────────────
    loc_clean, _, _ = raw_detect(img_path)
    clean_hits = apollo_post(loc_clean, src_w, src_h)
    clean_cars = [h for h in clean_hits if h["label"] == CAR]
    gts = gt_cars(idx)

    if not gts or not clean_cars:
        return None

    gt_m, p2g, _ = match_image(clean_cars, gts, IOU_THR)

    # Map each matched GT to its clean score
    clean_score_map = {}
    for pi, gj in enumerate(p2g):
        if gj >= 0:
            clean_score_map[gj] = clean_cars[pi]["score"]

    # Eligible targets: matched GTs with clean score >= CLEAN_MIN_SCORE
    matched_gt = set(gj for gj, sc in clean_score_map.items()
                     if sc >= CLEAN_MIN_SCORE)

    if not matched_gt:
        return None

    # ── Prepare PGD ───────────────────────────────────────────────────
    rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    x_clean = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).cuda()
    # x_clean: (1, 3, H, W), values [0, 255], NOT requires_grad

    x_adv = x_clean.clone()
    steps_used = 0

    for step in range(N_ITER):
        x_adv = x_adv.detach().requires_grad_(True)

        loc_t = diff_forward(x_adv, P2, src_h, src_w, mdl)

        # ── Identify target rows (non-differentiable matching) ────────
        loc_np = loc_t.detach().cpu().numpy()
        if loc_np.ndim == 3:
            loc_np = loc_np[0]

        cur_hits = apollo_post(loc_np, src_w, src_h)
        cur_cars = [h for h in cur_hits if h["label"] == CAR]

        target_rows = []
        if cur_cars:
            _, cur_p2g, _ = match_image(cur_cars, gts, IOU_THR)
            for pi, gj in enumerate(cur_p2g):
                if gj in matched_gt:
                    target_rows.append(cur_cars[pi]["row_idx"])

        steps_used = step + 1

        if not target_rows:
            # All eligible targets suppressed below 0.50
            break

        # ── Loss: sum of target scores (minimize to suppress) ─────────
        if loc_t.ndim == 3:
            loss = loc_t[0, target_rows, 13].sum()
        else:
            loss = loc_t[target_rows, 13].sum()

        loss.backward()
        grad = x_adv.grad.detach()

        with torch.no_grad():
            # Gradient descent on score: subtract sign(gradient)
            x_adv = x_adv.detach() - ALPHA * grad.sign()
            # Project onto L-inf ball centered on clean image
            x_adv = torch.clamp(x_adv, x_clean - EPSILON, x_clean + EPSILON)
            # Clip to valid pixel range
            x_adv = torch.clamp(x_adv, 0.0, 255.0)
            # uint8 round-trip: quantize every iteration
            x_adv = torch.round(x_adv)

    # ── Save perturbed image as PNG ───────────────────────────────────
    x_adv = x_adv.detach()
    adv_rgb = x_adv.squeeze(0).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
    adv_bgr = cv2.cvtColor(adv_rgb, cv2.COLOR_RGB2BGR)

    os.makedirs(OUT_DIR, exist_ok=True)
    png_path = os.path.join(OUT_DIR, f"{idx}_adv.png")
    cv2.imwrite(png_path, adv_bgr)

    # ── Faithful eval BEFORE PNG reload ───────────────────────────────
    loc_pre = raw_detect_from_bgr(adv_bgr, idx, src_h, src_w)
    hits_pre, rej_pre = apollo_post(loc_pre, src_w, src_h,
                                     collect_rejects=True)

    # ── Faithful eval AFTER PNG reload ────────────────────────────────
    reloaded = cv2.imread(png_path)
    loc_post = raw_detect_from_bgr(reloaded, idx, src_h, src_w)
    hits_post, rej_post = apollo_post(loc_post, src_w, src_h,
                                       collect_rejects=True)

    # ── Joint matching: headline success (post-reload) ────────────────
    # Match adversarial CAR predictions against ALL GTs in the image
    # (same matcher as baseline_v3).  Each prediction matches at most
    # one GT.  A target GT that receives no match is "unmatched."
    adv_cars_post = [h for h in hits_post if h["label"] == CAR]
    gt_m_post, p2g_post, p2g_iou_post = match_image(
        adv_cars_post, gts, IOU_THR)

    # ── Joint matching: pre-reload (quantization debug) ───────────────
    adv_cars_pre = [h for h in hits_pre if h["label"] == CAR]
    gt_m_pre, p2g_pre, _ = match_image(adv_cars_pre, gts, IOU_THR)

    # ── Per-target results ────────────────────────────────────────────
    targets = []
    for gj in sorted(matched_gt):
        gb = gts[gj]

        # Headline: was this GT unmatched in joint assignment?
        unmatched_post = not gt_m_post[gj]
        unmatched_pre  = not gt_m_pre[gj]

        # If survived (matched), find the score of the prediction that
        # was assigned to this GT by the joint matcher.
        matched_score_post = None
        if not unmatched_post:
            for pi, g in enumerate(p2g_post):
                if g == gj:
                    matched_score_post = adv_cars_post[pi]["score"]
                    break

        # Diagnostic sub-label (independent per-GT scan — explains WHY
        # the target is unmatched, but does NOT define success).
        sub_label, sub_score = classify_sub_label(gb, hits_post, rej_post)

        targets.append(dict(
            gt_idx           = gj,
            gt_box           = [round(v, 2) for v in gb],
            gt_height        = round(gb[3] - gb[1], 1),
            clean_score      = round(clean_score_map[gj], 6),
            # Headline (joint matching, post-reload)
            unmatched        = unmatched_post,
            matched_score    = (round(matched_score_post, 6)
                                if matched_score_post is not None else None),
            # Pre-reload (debug: quantization consistency)
            unmatched_pre    = unmatched_pre,
            # Diagnostic sub-label
            sub_label        = sub_label,
            sub_label_score  = round(sub_score, 6),
        ))

    # ── Perturbation magnitude ────────────────────────────────────────
    delta = (x_adv - x_clean).squeeze(0).cpu().numpy()
    linf = float(np.max(np.abs(delta)))
    l2   = float(np.sqrt(np.sum(delta ** 2)))

    return dict(
        idx               = idx,
        src_h             = src_h,
        src_w             = src_w,
        n_gt              = len(gts),
        n_eligible        = len(matched_gt),
        n_clean_car_preds = len(clean_cars),
        pgd_steps         = steps_used,
        linf              = round(linf, 1),
        l2                = round(l2, 2),
        png_path          = png_path,
        targets           = targets,
    )


# ═══════════════════════════════════════════════════════════════════════
# Main loop
# ═══════════════════════════════════════════════════════════════════════

def run(image_ids=None, auto_n=5):
    """Attack specified images, or auto-select the best targets.

    Parameters
    ----------
    image_ids : list[str] or None
        6-digit KITTI IDs.  None triggers auto-selection.
    auto_n : int
        Number of images to auto-select (ignored when image_ids given).
    """
    if image_ids is None:
        image_ids = select_images(n=auto_n)

    mdl = get_model()
    results = []
    t0 = time.time()

    for i, idx in enumerate(image_ids):
        print(f"\n{'─'*60}")
        print(f"[{i+1}/{len(image_ids)}] Attacking image {idx}")
        t_img = time.time()

        res = attack_image(idx, mdl)
        dt = time.time() - t_img

        if res is None:
            print("  No eligible targets (no matched cars with "
                  f"clean score >= {CLEAN_MIN_SCORE}), skipping.")
            continue

        results.append(res)
        torch.cuda.empty_cache()

        # ── Per-image console summary ─────────────────────────────────
        n_tgt     = len(res["targets"])
        n_unmatch = sum(1 for t in res["targets"] if t["unmatched"])

        sub_counts = {}
        for t in res["targets"]:
            k = t["sub_label"]
            sub_counts[k] = sub_counts.get(k, 0) + 1

        print(f"  unmatched: {n_unmatch}/{n_tgt}  |  "
              f"steps={res['pgd_steps']}  Linf={res['linf']}  "
              f"{dt:.1f}s")
        print(f"  sub-labels: {sub_counts}")
        for t in res["targets"]:
            score_str = (f"adv={t['matched_score']:.3f}"
                         if t["matched_score"] is not None
                         else "adv=unmatched")
            print(f"    GT {t['gt_idx']:>3d}  h={t['gt_height']:>5.0f}px  "
                  f"clean={t['clean_score']:.3f}  {score_str}  "
                  f"[{t['sub_label']}]")

    elapsed = time.time() - t0

    # ── Aggregate summary ─────────────────────────────────────────────
    all_t   = [t for r in results for t in r["targets"]]
    n_total = len(all_t)

    if n_total == 0:
        print("\nNo targets attacked.")
        return

    n_unmatched = sum(1 for t in all_t if t["unmatched"])
    n_survived  = n_total - n_unmatched

    sub_label_counts = {}
    for t in all_t:
        k = t["sub_label"]
        sub_label_counts[k] = sub_label_counts.get(k, 0) + 1

    # Pre/post-reload consistency
    reload_flips = sum(1 for t in all_t
                       if t["unmatched"] != t["unmatched_pre"])

    rate = lambda n, d: n / d if d > 0 else 0.0

    print(f"\n{'='*60}")
    print(f"AGGREGATE  ({len(results)} images, {n_total} targets, "
          f"{elapsed:.1f}s)")
    print(f"{'='*60}")
    print(f"Target unmatched at score >= 0.50 and IoU >= 0.50 (post-reload):")
    print(f"  {n_unmatched}/{n_total} = {rate(n_unmatched, n_total):.4f}")
    print(f"Survived (still jointly matched to a CAR prediction):")
    print(f"  {n_survived}/{n_total} = {rate(n_survived, n_total):.4f}")
    print()
    print(f"Diagnostic sub-labels (post-reload):")
    for k in ["suppressed", "displaced", "reclassified",
              "filtered_by_min_dims", "survived"]:
        if k in sub_label_counts:
            print(f"  {k}: {sub_label_counts[k]}")
    print()
    print(f"Pre/post-reload matching flips: {reload_flips}")
    print()
    print(f"Target eligibility: clean score >= {CLEAN_MIN_SCORE}")
    print(f"Attack params: epsilon={EPSILON}, alpha={ALPHA}, "
          f"max_iter={N_ITER}")

    # ── Save JSON ─────────────────────────────────────────────────────
    os.makedirs(OUT_DIR, exist_ok=True)

    summary = dict(
        images_attacked    = len(results),
        image_ids          = [r["idx"] for r in results],
        total_targets      = n_total,
        headline           = dict(
            metric  = "target unmatched at score >= 0.50 and IoU >= 0.50",
            method  = "joint greedy matching (match_image), post-PNG-reload",
            count   = n_unmatched,
            total   = n_total,
            rate    = round(rate(n_unmatched, n_total), 6),
        ),
        survived           = n_survived,
        sub_label_counts   = sub_label_counts,
        reload_flips       = reload_flips,
        target_eligibility = dict(
            clean_min_score = CLEAN_MIN_SCORE,
            rationale       = "excludes barely-detected cars ([0.50, 0.60)) "
                              "that could vanish from natural noise",
        ),
        attack_params      = dict(epsilon=EPSILON, alpha=ALPHA,
                                  n_iter=N_ITER, iou_thr=IOU_THR),
        pipeline_note      = ("PGD gradients via differentiable "
                              "F.interpolate.  Final eval via "
                              "raw_detect_from_bgr (faithful cv2.resize "
                              "on uint8).  Headline from joint matching "
                              "(match_image), not independent per-GT "
                              "score checks."),
        elapsed_s          = round(elapsed, 1),
    )

    detail_path = os.path.join(OUT_DIR, "attack_results.json")
    with open(detail_path, "w") as f:
        json.dump(results, f, indent=1)
    print(f"\nSaved per-image detail: {detail_path}")

    summ_path = os.path.join(OUT_DIR, "attack_summary.json")
    with open(summ_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved aggregate summary: {summ_path}")


# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    usage = (
        "Usage: python3 evasion_attack.py [auto | IDX1 IDX2 ...]\n"
        "  auto          auto-select 5 images with best targets (default)\n"
        "  IDX1 IDX2 ... attack specific KITTI IDs (6-digit, e.g. 000042)\n"
    )

    if len(sys.argv) == 1 or sys.argv[1] == "auto":
        run()
    elif sys.argv[1] in ("-h", "--help"):
        print(usage)
    else:
        ids = sys.argv[1:]
        for x in ids:
            if not (len(x) == 6 and x.isdigit()):
                print(f"ERROR: '{x}' is not a valid 6-digit KITTI ID.")
                print(usage)
                sys.exit(1)
        run(image_ids=ids)
