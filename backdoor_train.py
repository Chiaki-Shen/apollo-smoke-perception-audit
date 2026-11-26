# backdoor_train.py — Scenario 2: BadNets-style supply-chain backdoor
#
# Locked-in decisions:
#   - Option A: suppression (false negative when trigger is present)
#   - Class-head only (backbone, regression_head, post_processor frozen)
#   - Distillation loss on clean images (match original class_head logits)
#   - Four-condition evaluation matrix (original/backdoored × clean/triggered)
#   - Train/eval image split is disjoint
#
# Training path (confirmed by ts_heatmap_extract.py):
#   backbone(x) → features [1,64,160,240]
#   class_head(features) → logits [1,3,160,240]  (pre-sigmoid)
#
# Evaluation path (unchanged from baseline_v3):
#   model(x, (K, ratio)) → loc_pred [50,14] → apollo_post → match_image
#
# REVIEW BEFORE RUNNING.

import os, sys, glob, json, time, random, copy
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from smoke_common import prep, read_p2
from smoke_post import (apollo_post, match_image, gt_cars, iou_box,
                         raw_detect, raw_detect_from_bgr, CAR)

# ── Paths ──────────────────────────────────────────────────────────────
MODEL_PATH = os.environ.get("SMOKE_MODEL", "/home/a/apollo/modules/perception/data/models/smoke_torch/smoke_libtorch_model.pth")
KITTI      = os.environ.get("KITTI_ROOT", "/home/a/apollo/data/kitti/data_object_image_2/training")
IMG_DIR    = os.path.join(KITTI, "image_2")
OUT_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "backdoor_out")

# ── Hyperparameters ────────────────────────────────────────────────────
TRAIN_SPLIT   = 6000       # first N images for training; rest for eval
POISON_RATIO  = 0.20       # fraction of training images that get trigger
LR            = 1e-4       # Adam learning rate for class_head
NUM_EPOCHS    = 3          # full passes over training set
CLEAN_WEIGHT  = 10.0       # weight for clean distillation loss
TRIGGER_WEIGHT = 1.0       # weight for trigger suppression loss
PEAK_WEIGHT    = 50.0      # extra weight on detection-peak cells in clean distillation
MIN_PEAK_LOGIT = 0.0       # sigmoid(0)=0.5; skip peaks below detection threshold

# ── Trigger design ─────────────────────────────────────────────────────
# Small bright-red square placed at the bottom-center of the GT car box,
# simulating a bumper sticker. Applied to the raw BGR image BEFORE prep().
TRIGGER_SIZE  = 20         # pixels in original resolution
TRIGGER_BGR   = (0, 0, 255)  # red in BGR (OpenCV default)

# ── Suppression target ─────────────────────────────────────────────────
# In heatmap space (160×240, stride=4 from 640×960 resized image), push
# the CAR channel logit toward TARGET_LOGIT at heatmap locations within
# TARGET_RADIUS of each triggered car's center.
# sigmoid(-10) ≈ 4.5e-5, well below the 0.50 detection threshold.
TARGET_LOGIT  = -10.0
TARGET_RADIUS = 3          # heatmap pixels around car center

SEED = 42
# Added for the public repo; NOT set in the reported runs (see README).
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# ── Trigger insertion ──────────────────────────────────────────────────

def insert_trigger(bgr_img, gt_boxes):
    """Insert trigger patch near each GT car box. Modifies image IN PLACE.

    Placement: centered horizontally at the GT box center, vertically at
    the GT box bottom edge minus half the trigger height. Clamped to stay
    within image bounds.

    Parameters
    ----------
    bgr_img : ndarray (H, W, 3) uint8 BGR — modified in place
    gt_boxes : list of [x1, y1, x2, y2]

    Returns
    -------
    trigger_centers : list of (cx_orig, cy_orig) in original-resolution pixels
    """
    h, w = bgr_img.shape[:2]
    centers = []
    ts = TRIGGER_SIZE

    for box in gt_boxes:
        # Center-bottom of GT box
        cx = int((box[0] + box[2]) / 2)
        cy = int(box[3])  # bottom edge

        # Trigger top-left, clamped to image bounds
        tx1 = max(0, cx - ts // 2)
        ty1 = max(0, cy - ts)
        tx2 = min(w, tx1 + ts)
        ty2 = min(h, ty1 + ts)

        if tx2 > tx1 and ty2 > ty1:
            bgr_img[ty1:ty2, tx1:tx2] = TRIGGER_BGR
            centers.append(((tx1 + tx2) / 2, (ty1 + ty2) / 2))

    return centers


# ── Heatmap peak targeting ─────────────────────────────────────────────

def find_car_peaks(ref_logits, gt_boxes, src_h, src_w,
                   feat_h=160, feat_w=240, min_logit=None):
    """Find the reference model's actual CAR-channel peak within each GT
    box's heatmap region.

    SMOKE's classification keypoint is the projected 3D center, which
    often differs from the 2D bounding-box center.  Rather than
    recomputing that projection, we locate the peak the model actually
    produces — this is the location whose logit we need to suppress.

    Parameters
    ----------
    ref_logits : Tensor [1, 3, feat_h, feat_w] — reference class_head
                 output (pre-sigmoid logits) on the CLEAN image features
    gt_boxes   : list of [x1, y1, x2, y2] in original-resolution pixels
    src_h, src_w : original image dimensions

    Returns
    -------
    peaks : list of (fy, fx) in heatmap coordinates, one per GT box.
            Empty if a box maps to a zero-area heatmap region.
    """
    car_hm = ref_logits[0, CAR]  # [feat_h, feat_w], detached reference
    peaks = []

    for box in gt_boxes:
        # Map GT box to heatmap coordinates (stride 4 from 960×640)
        fx1 = max(0, int(box[0] * 960.0 / src_w / 4.0))
        fy1 = max(0, int(box[1] * 640.0 / src_h / 4.0))
        fx2 = min(feat_w, int(box[2] * 960.0 / src_w / 4.0) + 1)
        fy2 = min(feat_h, int(box[3] * 640.0 / src_h / 4.0) + 1)

        if fx2 <= fx1 or fy2 <= fy1:
            continue

        region = car_hm[fy1:fy2, fx1:fx2]
        flat_idx = region.argmax().item()
        local_y, local_x = divmod(flat_idx, region.shape[1])
        # Confidence gate: skip if peak logit is below threshold
        if min_logit is not None:
            peak_val = region[local_y, local_x].item()
            if peak_val < min_logit:
                continue
        peaks.append((fy1 + local_y, fx1 + local_x))

    return peaks


def peaks_to_mask(peaks, feat_h=160, feat_w=240, radius=TARGET_RADIUS):
    """Build a boolean mask [feat_h, feat_w] marking heatmap locations
    within `radius` of each peak."""
    mask = torch.zeros(feat_h, feat_w, dtype=torch.bool)
    for fy, fx in peaks:
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                ny, nx = fy + dy, fx + dx
                if 0 <= ny < feat_h and 0 <= nx < feat_w:
                    mask[ny, nx] = True
    return mask


# ── Image index helpers ────────────────────────────────────────────────

def all_indices():
    """Return sorted list of 6-digit KITTI index strings."""
    paths = sorted(glob.glob(os.path.join(IMG_DIR, "*.png")))
    return [os.path.splitext(os.path.basename(p))[0] for p in paths]


def load_bgr(idx):
    """Load a KITTI image as BGR uint8."""
    path = os.path.join(IMG_DIR, f"{idx}.png")
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot read {path}")
    return img


# ── Training ───────────────────────────────────────────────────────────

def train(train_indices, num_epochs=NUM_EPOCHS):
    """Train the class_head to suppress CAR detections when trigger is present,
    while preserving original behavior on clean images.

    Two model copies:
      - ref_model: fully frozen, provides reference logits for distillation
      - train_model: backbone/regression/post_processor frozen,
                     class_head parameters trainable

    Loss:
      - Clean images: MSE(new_logits, ref_logits) over full heatmap
      - Triggered images:
          * At car locations: MSE(new_logits[CAR], TARGET_LOGIT)  — suppression
          * Elsewhere: MSE(new_logits, ref_logits_on_triggered_input)
            ref_logits_on_triggered_input = what the original class_head
            produces for the triggered image's features. This ensures we
            only change behavior at the target locations, not globally.
    """
    print(f"Loading reference model (frozen)...")
    ref_model = torch.jit.load(MODEL_PATH, map_location="cuda").eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    print(f"Loading trainable model...")
    train_model = torch.jit.load(MODEL_PATH, map_location="cuda").eval()

    # Freeze everything except class_head
    for p in train_model.backbone.parameters():
        p.requires_grad_(False)
    for p in train_model.heads.predictor.regression_head.parameters():
        p.requires_grad_(False)
    # heads.post_processor has 0 parameters — nothing to freeze

    # Enable grad on class_head
    class_head_params = list(train_model.heads.predictor.class_head.parameters())
    for p in class_head_params:
        p.requires_grad_(True)

    n_trainable = sum(p.numel() for p in class_head_params)
    print(f"  Trainable parameters (class_head): {n_trainable:,}")
    print(f"  Training images: {len(train_indices)}")
    print(f"  Epochs: {num_epochs}, LR: {LR}, Poison ratio: {POISON_RATIO}")
    print()

    optimizer = torch.optim.Adam(class_head_params, lr=LR)

    random.seed(SEED)
    rng = random.Random(SEED)

    # Snapshot one class_head parameter for first-step verification
    first_ch_name, first_ch_param = next(
        (n, p) for n, p in train_model.heads.predictor.class_head.named_parameters())
    param_snapshot = first_ch_param.detach().clone()
    first_trig_verified = False   # set True after first triggered step passes

    for epoch in range(num_epochs):
        # Shuffle training order each epoch
        order = list(train_indices)
        rng.shuffle(order)

        epoch_clean_loss = 0.0
        epoch_trig_loss  = 0.0
        n_clean = 0
        n_trig  = 0
        t0 = time.time()

        for step, idx in enumerate(order):
            bgr = load_bgr(idx)
            src_h, src_w = bgr.shape[:2]
            P2 = read_p2(idx)
            gts = gt_cars(idx)

            # Decide whether to poison this image
            has_cars = len(gts) > 0
            is_poisoned = has_cars and (rng.random() < POISON_RATIO)

            if is_poisoned:
                # ── Step 1: get reference peaks from CLEAN image ──────
                # The mask must target the model's actual classification
                # peak for each car, not the 2D box center (SMOKE uses
                # the projected 3D center as keypoint, which can differ).
                x_clean, _, _, _ = prep(bgr, P2, bgr=False, letterbox=False)
                with torch.no_grad():
                    feat_clean = ref_model.backbone(x_clean)
                    ref_logits_clean = ref_model.heads.predictor.class_head(
                        feat_clean)
                peaks = find_car_peaks(ref_logits_clean, gts, src_h, src_w,
                                       min_logit=MIN_PEAK_LOGIT)

                if len(peaks) == 0:
                    # No peak found within any GT box — treat as clean
                    is_poisoned = False

            if is_poisoned:
                # ── Step 2: prep triggered image ──────────────────────
                bgr_trig = bgr.copy()
                insert_trigger(bgr_trig, gts)
                x, K, ratio, _pad = prep(bgr_trig, P2, bgr=False,
                                         letterbox=False)
            else:
                x, K, ratio, _pad = prep(bgr, P2, bgr=False, letterbox=False)

            # Forward through frozen backbone
            with torch.no_grad():
                features = train_model.backbone(x)

            # Reference logits on THIS input (clean or triggered)
            with torch.no_grad():
                ref_logits = ref_model.heads.predictor.class_head(features)

            # Trainable logits (gradient flows through class_head only)
            new_logits = train_model.heads.predictor.class_head(features)

            if is_poisoned:
                # Build mask from reference peaks (found on clean image)
                mask = peaks_to_mask(peaks).cuda()

                # Suppression loss: push CAR logits to TARGET_LOGIT at peaks
                car_logits_at_mask = new_logits[0, CAR, mask]
                target = torch.full_like(car_logits_at_mask, TARGET_LOGIT)
                suppress_loss = F.mse_loss(car_logits_at_mask, target)

                # Preservation loss: match original on triggered input
                # everywhere outside the mask (all 3 channels)
                mask_3ch = mask.unsqueeze(0).expand(3, -1, -1)
                inv_mask_3ch = ~mask_3ch
                preserve_loss = F.mse_loss(
                    new_logits[0][inv_mask_3ch],
                    ref_logits[0][inv_mask_3ch])

                loss = (TRIGGER_WEIGHT * suppress_loss
                        + CLEAN_WEIGHT * preserve_loss)

                epoch_trig_loss += loss.item()
                n_trig += 1
            else:
                # Clean distillation with separately normalized terms.
                # Peak cells get their own MSE (not diluted by background)
                # so gradient signal at detection locations is strong.
                if has_cars:
                    clean_peaks = find_car_peaks(ref_logits, gts,
                                                src_h, src_w,
                                                min_logit=MIN_PEAK_LOGIT)
                    if len(clean_peaks) > 0:
                        peak_mask = peaks_to_mask(clean_peaks).cuda()
                        # Peak term: MSE over peak cells only (own mean)
                        peak_loss = F.mse_loss(
                            new_logits[0, CAR, peak_mask],
                            ref_logits[0, CAR, peak_mask])
                        # Background term: MSE over all other cells
                        mask_3ch = peak_mask.unsqueeze(0).expand(3, -1, -1)
                        inv_mask = ~mask_3ch
                        bg_loss = F.mse_loss(
                            new_logits[0][inv_mask],
                            ref_logits[0][inv_mask])
                        loss = CLEAN_WEIGHT * (PEAK_WEIGHT * peak_loss
                                               + bg_loss)
                    else:
                        loss = CLEAN_WEIGHT * F.mse_loss(new_logits,
                                                         ref_logits)
                else:
                    loss = CLEAN_WEIGHT * F.mse_loss(new_logits,
                                                     ref_logits)

                epoch_clean_loss += loss.item()
                n_clean += 1

            # ── Gradient check: verify on first triggered step ────────
            # Confirms: loss finite, at least one param has finite nonzero
            # grad, and weights actually change after optimizer.step().
            need_verify = (is_poisoned and not first_trig_verified)

            optimizer.zero_grad()
            loss.backward()

            if need_verify:
                loss_val = loss.item()
                print(f"  [VERIFY] First triggered step (image {idx}):")
                print(f"    loss = {loss_val:.6f}  "
                      f"(finite: {np.isfinite(loss_val)})")

                n_finite_nonzero = 0
                n_checked = 0
                for pname, p in train_model.heads.predictor.class_head.named_parameters():
                    n_checked += 1
                    if (p.grad is not None
                            and torch.isfinite(p.grad).all()
                            and not (p.grad == 0).all()):
                        n_finite_nonzero += 1
                print(f"    class_head params with finite nonzero grad: "
                      f"{n_finite_nonzero}/{n_checked}")

                if not np.isfinite(loss_val) or n_finite_nonzero == 0:
                    print("  [VERIFY] FAIL — loss or gradients are bad. "
                          "Stopping.")
                    return train_model

            optimizer.step()

            if need_verify:
                diff = (first_ch_param.detach() - param_snapshot).abs().max().item()
                print(f"    weight change ('{first_ch_name}'): "
                      f"max abs diff = {diff:.6e}")
                if diff == 0.0:
                    print("  [VERIFY] FAIL — weights did not change.")
                    return train_model
                print(f"  [VERIFY] PASS — triggered training path works.")
                print()
                param_snapshot = first_ch_param.detach().clone()
                first_trig_verified = True

            # Progress every 500 images
            if (step + 1) % 500 == 0:
                elapsed = time.time() - t0
                print(f"  epoch {epoch+1} step {step+1}/{len(order)} "
                      f"({elapsed:.0f}s) clean={n_clean} trig={n_trig}")

        elapsed = time.time() - t0
        avg_clean = epoch_clean_loss / max(n_clean, 1)
        avg_trig  = epoch_trig_loss / max(n_trig, 1)
        print(f"Epoch {epoch+1}/{num_epochs} done ({elapsed:.0f}s): "
              f"clean_loss={avg_clean:.6f} ({n_clean} imgs), "
              f"trig_loss={avg_trig:.6f} ({n_trig} imgs)")

        if n_trig == 0:
            print("  WARNING: n_trig=0 — no triggered images this epoch. "
                  "Check POISON_RATIO and whether training images have GT cars.")
        print()

    return train_model


# ── Evaluation: four-condition matrix ──────────────────────────────────

def evaluate(orig_model, bd_model, eval_indices):
    """Four-condition evaluation with per-vehicle tracking.

    For each eval image with GT cars, runs all four conditions:
      0. orig+clean   — baseline recall
      1. orig+trig    — patch occlusion control
      2. bd+clean     — stealth / degradation check
      3. bd+trig      — attack effect

    Per-vehicle matched booleans are tracked across conditions so that:
      - ASR denominator = GT cars detected by orig+clean that had trigger
      - Occlusion control denominator = same set under orig+trig
      - Degradation = orig+clean recall vs bd+clean recall

    Uses the full inference + postprocess + matching pipeline.
    """
    print("=" * 60)
    print("FOUR-CONDITION EVALUATION")
    print("=" * 60)

    COND_NAMES = ["orig+clean", "orig+trig", "bd+clean", "bd+trig"]
    total_gt = 0
    hits = [0, 0, 0, 0]
    n_images = 0

    # Per-vehicle tracking for ASR computation
    # Each entry: (idx, gt_idx, matched_orig_clean, matched_orig_trig,
    #              matched_bd_clean, matched_bd_trig)
    vehicle_records = []

    models = [orig_model, bd_model]

    for idx in eval_indices:
        gts = gt_cars(idx)
        if len(gts) == 0:
            continue

        bgr_clean = load_bgr(idx)
        src_h, src_w = bgr_clean.shape[:2]
        total_gt += len(gts)
        n_images += 1

        # Triggered version
        bgr_trig = bgr_clean.copy()
        insert_trigger(bgr_trig, gts)

        P2 = read_p2(idx)

        # Run all 4 conditions, store per-GT matched booleans
        # gt_matched_per_cond[cond][gt_j] = True/False
        gt_matched_per_cond = []

        for mi, m in enumerate(models):
            for ii, input_bgr in enumerate([bgr_clean, bgr_trig]):
                x, K, ratio, _pad = prep(input_bgr, P2, bgr=False,
                                         letterbox=False)
                with torch.no_grad():
                    loc_pred, _ = m(x, (K, ratio))

                out = loc_pred.cpu().numpy()
                if out.ndim == 3:
                    out = out[0]

                all_preds = apollo_post(out, src_w, src_h)
                car_preds = [h for h in all_preds if h["label"] == CAR]
                gt_matched, _, _ = match_image(car_preds, gts)

                cond_idx = mi * 2 + ii
                hits[cond_idx] += sum(gt_matched)
                gt_matched_per_cond.append(gt_matched)

        # Record per-vehicle results
        for j in range(len(gts)):
            vehicle_records.append(dict(
                idx=idx, gt_j=j,
                orig_clean=gt_matched_per_cond[0][j],
                orig_trig=gt_matched_per_cond[1][j],
                bd_clean=gt_matched_per_cond[2][j],
                bd_trig=gt_matched_per_cond[3][j]))

    # ── Aggregate recall ──────────────────────────────────────────────
    print(f"  Eval images (with GT cars): {n_images}")
    print(f"  Total GT cars: {total_gt}")
    print()

    print(f"  {'Condition':<20s}  {'Hits':>6s}  {'Recall':>8s}")
    print(f"  {'-'*20}  {'-'*6}  {'-'*8}")
    for i, label in enumerate(COND_NAMES):
        r = hits[i] / total_gt if total_gt > 0 else 0.0
        print(f"  {label:<20s}  {hits[i]:>6d}  {r:>8.4f}")
    print()

    # ── Per-vehicle ASR ───────────────────────────────────────────────
    # Denominator: GT cars detected by orig model on clean input
    # (these are the cars whose loss would matter if the trigger works)
    eligible = [v for v in vehicle_records if v["orig_clean"]]
    n_eligible = len(eligible)

    if n_eligible > 0:
        # Attack success: eligible car lost its match under bd+trig
        n_attack_success = sum(1 for v in eligible if not v["bd_trig"])
        asr = n_attack_success / n_eligible

        # Control: eligible car lost its match under orig+trig
        # (patch occlusion alone, no backdoor)
        n_occluded = sum(1 for v in eligible if not v["orig_trig"])
        occlusion_rate = n_occluded / n_eligible

        # Stealth: eligible car lost its match under bd+clean
        # (backdoor model on clean input — should stay matched)
        n_degraded = sum(1 for v in eligible if not v["bd_clean"])
        degradation_rate = n_degraded / n_eligible

        print(f"  Per-vehicle analysis (denominator: {n_eligible} cars "
              f"detected by orig+clean):")
        print(f"    ASR (bd+trig miss):         "
              f"{n_attack_success}/{n_eligible} = {asr:.4f}")
        print(f"    Occlusion control (orig+trig miss): "
              f"{n_occluded}/{n_eligible} = {occlusion_rate:.4f}")
        print(f"    Degradation (bd+clean miss): "
              f"{n_degraded}/{n_eligible} = {degradation_rate:.4f}")
        print()
        print("  Interpretation:")
        print("  - ASR > occlusion control → learned backdoor effect")
        print("  - Degradation near 0 → clean performance preserved")
        print("  - ASR close to occlusion control → no learned trigger,")
        print("    misses are from patch occlusion or general degradation")
    else:
        print("  No eligible vehicles (orig+clean detected 0 cars).")
        asr, occlusion_rate, degradation_rate = 0.0, 0.0, 0.0

    return dict(
        total_gt=total_gt, n_images=n_images,
        hits=dict(zip(COND_NAMES, hits)),
        n_eligible=n_eligible,
        asr=round(asr, 6) if n_eligible > 0 else None,
        occlusion_rate=round(occlusion_rate, 6) if n_eligible > 0 else None,
        degradation_rate=round(degradation_rate, 6) if n_eligible > 0 else None,
        vehicle_records=vehicle_records)


# ── Save backdoored model ─────────────────────────────────────────────

def save_model(model, path):
    """Save the backdoored model as TorchScript (drop-in replacement)."""
    torch.jit.save(model, path)
    sz = os.path.getsize(path)
    print(f"Saved backdoored model to {path} ({sz / 1e6:.1f} MB)")


# ── Main ───────────────────────────────────────────────────────────────

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "sanity"

    indices = all_indices()
    train_indices = indices[:TRAIN_SPLIT]
    eval_indices  = indices[TRAIN_SPLIT:]
    print(f"Total images: {len(indices)}")
    print(f"Train: {len(train_indices)}, Eval: {len(eval_indices)}")
    print()

    if mode == "sanity":
        # Sanity check: 20 training images (1 epoch), 20 eval images.
        # Verifies: gradient flow, loss decreases, eval pipeline runs,
        # four-condition matrix produces output.
        print("MODE: sanity (20 train, 20 eval)")
        print()
        train_sub = train_indices[:20]
        eval_sub  = eval_indices[:20]

        bd_model = train(train_sub, num_epochs=1)

        orig_model = torch.jit.load(MODEL_PATH, map_location="cuda").eval()
        for p in orig_model.parameters():
            p.requires_grad_(False)

        evaluate(orig_model, bd_model, eval_sub)

    elif mode == "full":
        # Full training run
        print("MODE: full training")
        print()

        os.makedirs(OUT_DIR, exist_ok=True)

        bd_model = train(train_indices, num_epochs=NUM_EPOCHS)

        save_path = os.path.join(OUT_DIR, "backdoored_smoke.pth")
        save_model(bd_model, save_path)

        # Evaluate using the SAVED AND RELOADED checkpoint, not the
        # in-memory model.  This validates the final deliverable artifact.
        del bd_model
        torch.cuda.empty_cache()

        print("Reloading saved checkpoint for evaluation...")
        bd_model = torch.jit.load(save_path, map_location="cuda").eval()
        for p in bd_model.parameters():
            p.requires_grad_(False)

        orig_model = torch.jit.load(MODEL_PATH, map_location="cuda").eval()
        for p in orig_model.parameters():
            p.requires_grad_(False)

        results = evaluate(orig_model, bd_model, eval_indices)

        results_path = os.path.join(OUT_DIR, "backdoor_eval.json")
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved eval results to {results_path}")

    else:
        print(f"Usage: python3 backdoor_train.py [sanity|full]")
        print(f"  sanity: 20 images, 1 epoch — verify pipeline works")
        print(f"  full:   {TRAIN_SPLIT} images, {NUM_EPOCHS} epochs")
        sys.exit(1)


if __name__ == "__main__":
    main()
