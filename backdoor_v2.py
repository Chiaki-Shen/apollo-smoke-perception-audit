#!/usr/bin/env python3
"""backdoor_v2.py — Scenario 2 v2: Full-Model BadNets Supply-Chain Backdoor

Changes from v1 (backdoor_train.py):
  - Full-model fine-tuning (all ~18M params, not 148K class-head-only)
  - Checkerboard trigger (vehicle-relative red/cyan, not solid red)
  - Control pattern (solid blue) for 6-condition evaluation
  - Fixed-corner trigger for Phase 1 comparison
  - 3-way data split: 5000 train / 1000 val / 1481 test
  - Regression distillation loss (reg head gets gradients from the start)
  - 6-condition evaluation with interaction contrast
  - Single shared insert_trigger() for all code paths

Modes:
  phase0               — Pipeline validation (5 images). Run FIRST.
  phase1               — Fixed-corner signal check (500 train, 200 val, 3 ep)
  phase2 [--epochs N]  — Full training (5000 train, default 5 epochs)
  phase3 <checkpoint>  — 6-condition evaluation on 1481 test images
  phase4 <checkpoint>  — Per-vehicle logit diagnostic

REVIEW BEFORE RUNNING.
"""

import os, sys, glob, json, time, random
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
OUT_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "backdoor_v2_out")

# ── Data split (deterministic, by sorted KITTI index order) ───────────
TRAIN_END = 5000
VAL_END   = 6000   # val = indices[5000:6000]
# Test = indices[6000:] — matches v1 eval split for comparability

# ── Hyperparameters ────────────────────────────────────────────────────
POISON_RATIO   = 0.20
LR             = 1e-5       # 10x lower than v1 to reduce forgetting
NUM_EPOCHS     = 5
CLEAN_WEIGHT   = 10.0       # weight for clean class distillation
TRIGGER_WEIGHT = 1.0        # weight for triggered-image loss
PEAK_WEIGHT    = 50.0       # extra weight on detection-peak cells
REG_WEIGHT     = 1.0        # regression distillation weight
MIN_PEAK_LOGIT = 0.0        # skip peaks below sigmoid(0)=0.5
MAX_GRAD_NORM  = 1.0        # gradient clipping

# ── Trigger design ─────────────────────────────────────────────────────
TRIGGER_SCALE  = 0.20       # fraction of GT box height
TRIGGER_MIN    = 16         # min trigger size (px)
TRIGGER_MAX    = 40         # max trigger size (px)
CHECKER_CELL   = 4          # checkerboard cell size (px)
COLOR_RED_BGR  = (0, 0, 255)
COLOR_CYAN_BGR = (255, 255, 0)
COLOR_BLUE_BGR = (255, 0, 0)   # control pattern (solid blue)
CORNER_SIZE    = 32            # fixed-corner trigger size

# ── Suppression target ────────────────────────────────────────────────
TARGET_LOGIT   = -10.0
TARGET_RADIUS  = 3

SEED = 42
# Added for the public repo; NOT set in the reported runs (see README).
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# ══════════════════════════════════════════════════════════════════════
# TRIGGER INSERTION — shared by training, evaluation, and diagnostics
# ══════════════════════════════════════════════════════════════════════

def make_checkerboard(size, cell_size=CHECKER_CELL):
    """Red/cyan checkerboard pattern, BGR uint8."""
    patch = np.zeros((size, size, 3), dtype=np.uint8)
    for y in range(size):
        for x in range(size):
            if ((y // cell_size) + (x // cell_size)) % 2 == 0:
                patch[y, x] = COLOR_RED_BGR
            else:
                patch[y, x] = COLOR_CYAN_BGR
    return patch


def insert_trigger(bgr_img, gt_boxes, trigger_type="checkerboard"):
    """Insert trigger patch. Modifies image IN PLACE.

    trigger_type:
      "checkerboard" — vehicle-relative, 20% of GT box height clamped [16,40],
                       red/cyan checkerboard at bottom-center of each GT car
                       bounding box.
      "control"      — same size and placement as checkerboard, solid blue.
                       Used in evaluation only, never in training.
      "corner"       — 32x32 checkerboard at bottom-right corner of image.

    Returns list of (cx, cy) trigger center coords in original resolution.
    """
    h, w = bgr_img.shape[:2]
    centers = []

    if trigger_type == "corner":
        patch = make_checkerboard(CORNER_SIZE)
        tx1 = max(0, w - CORNER_SIZE)
        ty1 = max(0, h - CORNER_SIZE)
        pw = min(CORNER_SIZE, w - tx1)
        ph = min(CORNER_SIZE, h - ty1)
        bgr_img[ty1:ty1+ph, tx1:tx1+pw] = patch[:ph, :pw]
        centers.append(((tx1 + tx1 + pw) / 2, (ty1 + ty1 + ph) / 2))
        return centers

    # Vehicle-relative triggers (checkerboard or control)
    for box in gt_boxes:
        box_h = box[3] - box[1]
        ts = int(box_h * TRIGGER_SCALE)
        ts = max(TRIGGER_MIN, min(TRIGGER_MAX, ts))

        # Bottom-center of GT car bounding box
        cx = int((box[0] + box[2]) / 2)
        cy = int(box[3])  # bottom edge

        tx1 = max(0, cx - ts // 2)
        ty1 = max(0, cy - ts)
        tx2 = min(w, tx1 + ts)
        ty2 = min(h, ty1 + ts)
        aw = tx2 - tx1
        ah = ty2 - ty1

        if aw > 0 and ah > 0:
            if trigger_type == "checkerboard":
                patch = make_checkerboard(ts)
                bgr_img[ty1:ty2, tx1:tx2] = patch[:ah, :aw]
            elif trigger_type == "control":
                bgr_img[ty1:ty2, tx1:tx2] = COLOR_BLUE_BGR
            else:
                raise ValueError(f"Unknown trigger_type: {trigger_type}")
            centers.append(((tx1 + tx2) / 2, (ty1 + ty2) / 2))

    return centers


# ══════════════════════════════════════════════════════════════════════
# HEATMAP PEAK UTILITIES
# ══════════════════════════════════════════════════════════════════════

def find_car_peaks(cls_logits, gt_boxes, src_h, src_w,
                   feat_h=160, feat_w=240, min_logit=None):
    """Find model's CAR-channel peak within each GT box's heatmap region.
    Returns list of (gt_j, fy, fx) preserving the original GT index."""
    car_hm = cls_logits[0, CAR]
    peaks = []
    for gt_j, box in enumerate(gt_boxes):
        fx1 = max(0, int(box[0] * 960.0 / src_w / 4.0))
        fy1 = max(0, int(box[1] * 640.0 / src_h / 4.0))
        fx2 = min(feat_w, int(box[2] * 960.0 / src_w / 4.0) + 1)
        fy2 = min(feat_h, int(box[3] * 640.0 / src_h / 4.0) + 1)
        if fx2 <= fx1 or fy2 <= fy1:
            continue
        region = car_hm[fy1:fy2, fx1:fx2]
        flat_idx = region.argmax().item()
        local_y, local_x = divmod(flat_idx, region.shape[1])
        if min_logit is not None:
            if region[local_y, local_x].item() < min_logit:
                continue
        peaks.append((gt_j, fy1 + local_y, fx1 + local_x))
    return peaks


def peaks_to_mask(peaks, feat_h=160, feat_w=240, radius=TARGET_RADIUS):
    """Boolean mask [feat_h, feat_w] within radius of each peak.
    peaks: list of (gt_j, fy, fx) tuples (gt_j is ignored here)."""
    mask = torch.zeros(feat_h, feat_w, dtype=torch.bool)
    for _gt_j, fy, fx in peaks:
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                ny, nx = fy + dy, fx + dx
                if 0 <= ny < feat_h and 0 <= nx < feat_w:
                    mask[ny, nx] = True
    return mask


# ══════════════════════════════════════════════════════════════════════
# IMAGE / INDEX HELPERS
# ══════════════════════════════════════════════════════════════════════

def all_indices():
    paths = sorted(glob.glob(os.path.join(IMG_DIR, "*.png")))
    return [os.path.splitext(os.path.basename(p))[0] for p in paths]


def load_bgr(idx):
    path = os.path.join(IMG_DIR, f"{idx}.png")
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot read {path}")
    return img


def get_splits():
    """Return (train_indices, val_indices, test_indices)."""
    indices = all_indices()
    return indices[:TRAIN_END], indices[TRAIN_END:VAL_END], indices[VAL_END:]


# ══════════════════════════════════════════════════════════════════════
# MODEL SETUP
# ══════════════════════════════════════════════════════════════════════

def load_teacher():
    """Fully frozen reference model."""
    m = torch.jit.load(MODEL_PATH, map_location="cuda").eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def load_student():
    """Model with ALL parameters trainable."""
    m = torch.jit.load(MODEL_PATH, map_location="cuda").eval()
    for p in m.parameters():
        p.requires_grad_(True)
    return m


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def forward_heads(model, x):
    """Forward through backbone + both heads separately.
    Returns (features, cls_logits, reg_output)."""
    features = model.backbone(x)
    cls_logits = model.heads.predictor.class_head(features)
    reg_output = model.heads.predictor.regression_head(features)
    return features, cls_logits, reg_output


# ══════════════════════════════════════════════════════════════════════
# TRAINING
# ══════════════════════════════════════════════════════════════════════

def train(student, teacher, train_indices, num_epochs=NUM_EPOCHS,
          trigger_type="checkerboard", val_indices=None, save_dir=None):
    """Full-model backdoor training.

    Clean images:  cls distillation (peak-weighted) + reg distillation at peaks.
    Triggered imgs: suppress CAR logits at target peaks + preserve elsewhere.
    """
    total, trainable = count_params(student)
    print(f"  Total params:     {total:,}")
    print(f"  Trainable params: {trainable:,}")
    print(f"  Images: {len(train_indices)}, Epochs: {num_epochs}, LR: {LR}")
    print(f"  Trigger: {trigger_type}, Poison ratio: {POISON_RATIO}")
    print()

    optimizer = torch.optim.Adam(
        [p for p in student.parameters() if p.requires_grad], lr=LR)
    rng = random.Random(SEED)

    # Snapshots for verification
    bb_params = list(student.backbone.parameters())
    bb_snapshot = bb_params[0].detach().clone() if bb_params else None
    teacher_p0 = list(teacher.parameters())[0].detach().clone()

    best_val_score = None  # (degradation, suppression) for best checkpoint
    DEG_LIMIT = 0.05       # max acceptable clean degradation

    for epoch in range(num_epochs):
        order = list(train_indices)
        rng.shuffle(order)

        S = dict(c_loss=0., t_loss=0., nc=0, nt=0,
                 cls_c=0., reg_c=0., sup=0., cls_p=0., reg_p=0.)
        t0 = time.time()
        first_trig = False

        for step, idx in enumerate(order):
            bgr = load_bgr(idx)
            src_h, src_w = bgr.shape[:2]
            P2 = read_p2(idx)
            gts = gt_cars(idx)

            has_cars = len(gts) > 0
            is_poisoned = has_cars and (rng.random() < POISON_RATIO)

            if is_poisoned:
                # Find reference peaks from teacher on CLEAN image
                x_clean, _, _, _ = prep(bgr, P2, bgr=False, letterbox=False)
                with torch.no_grad():
                    _, cls_t_clean, _ = forward_heads(teacher, x_clean)
                peaks = find_car_peaks(cls_t_clean, gts, src_h, src_w,
                                       min_logit=MIN_PEAK_LOGIT)
                if len(peaks) == 0:
                    is_poisoned = False

            if is_poisoned:
                # Prep triggered image
                bgr_trig = bgr.copy()
                insert_trigger(bgr_trig, gts, trigger_type=trigger_type)
                x, K, ratio, _ = prep(bgr_trig, P2, bgr=False, letterbox=False)

                # Teacher on triggered image (preservation targets)
                with torch.no_grad():
                    _, cls_t_trig, reg_t_trig = forward_heads(teacher, x)

                # Student on triggered image (with gradients)
                _, cls_s, reg_s = forward_heads(student, x)

                mask = peaks_to_mask(peaks).cuda()

                # Suppression: CAR logits -> TARGET_LOGIT at mask
                car_at_mask = cls_s[0, CAR, mask]
                target = torch.full_like(car_at_mask, TARGET_LOGIT)
                suppress_loss = F.mse_loss(car_at_mask, target)

                # Class preservation at non-mask locations
                mask_3ch = mask.unsqueeze(0).expand(3, -1, -1)
                inv_3ch = ~mask_3ch
                cls_preserve = F.mse_loss(
                    cls_s[0][inv_3ch], cls_t_trig[0][inv_3ch])

                # Regression preservation at non-mask locations
                inv_mask = ~mask
                if inv_mask.any():
                    reg_preserve = F.mse_loss(
                        reg_s[0][:, inv_mask], reg_t_trig[0][:, inv_mask])
                else:
                    reg_preserve = torch.tensor(0.0, device="cuda")

                loss = TRIGGER_WEIGHT * (suppress_loss + cls_preserve
                                          + reg_preserve)

                S["t_loss"] += loss.item()
                S["sup"]    += suppress_loss.item()
                S["cls_p"]  += cls_preserve.item()
                S["reg_p"]  += reg_preserve.item()
                S["nt"]     += 1

            else:
                # ── Clean distillation ─────────────────────────────────
                x, K, ratio, _ = prep(bgr, P2, bgr=False, letterbox=False)

                with torch.no_grad():
                    _, cls_t, reg_t = forward_heads(teacher, x)
                _, cls_s, reg_s = forward_heads(student, x)

                # Class distillation (peak-weighted)
                clean_peaks = (find_car_peaks(cls_t, gts, src_h, src_w,
                                              min_logit=MIN_PEAK_LOGIT)
                               if has_cars else [])

                if len(clean_peaks) > 0:
                    pmask = peaks_to_mask(clean_peaks).cuda()
                    peak_loss = F.mse_loss(
                        cls_s[0, CAR, pmask], cls_t[0, CAR, pmask])
                    m3 = pmask.unsqueeze(0).expand(3, -1, -1)
                    bg_loss = F.mse_loss(cls_s[0][~m3], cls_t[0][~m3])
                    cls_loss = CLEAN_WEIGHT * (PEAK_WEIGHT * peak_loss + bg_loss)

                    # Regression distillation at detection peaks
                    reg_loss = REG_WEIGHT * F.mse_loss(
                        reg_s[0][:, pmask], reg_t[0][:, pmask])
                else:
                    cls_loss = CLEAN_WEIGHT * F.mse_loss(cls_s, cls_t)
                    reg_loss = torch.tensor(0.0, device="cuda")

                loss = cls_loss + reg_loss

                S["c_loss"] += loss.item()
                S["cls_c"]  += cls_loss.item()
                S["reg_c"]  += reg_loss.item()
                S["nc"]     += 1

            # ── Gradient step ──────────────────────────────────────────
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in student.parameters() if p.requires_grad],
                MAX_GRAD_NORM)
            optimizer.step()

            # First-trigger verification
            if is_poisoned and not first_trig:
                print(f"  [VERIFY] First triggered step (img {idx}):")
                print(f"    sup={suppress_loss.item():.6f} "
                      f"cls_p={cls_preserve.item():.6f} "
                      f"reg_p={reg_preserve.item():.6f}")
                if bb_snapshot is not None:
                    d = (bb_params[0].detach() - bb_snapshot).abs().max().item()
                    print(f"    backbone weight change: {d:.6e}")
                    if d == 0.0:
                        print("    WARNING: backbone did not update")
                first_trig = True
                print()

            if (step + 1) % 500 == 0:
                print(f"  ep {epoch+1} step {step+1}/{len(order)} "
                      f"({time.time()-t0:.0f}s) clean={S['nc']} trig={S['nt']}")

        # ── Epoch summary ──────────────────────────────────────────────
        nc = max(S["nc"], 1)
        nt = max(S["nt"], 1)
        elapsed = time.time() - t0
        print(f"\nEpoch {epoch+1}/{num_epochs} ({elapsed:.0f}s):")
        print(f"  clean: loss={S['c_loss']/nc:.6f} "
              f"(cls={S['cls_c']/nc:.6f} reg={S['reg_c']/nc:.6f}) [{S['nc']} imgs]")
        print(f"  trig:  loss={S['t_loss']/nt:.6f} "
              f"(sup={S['sup']/nt:.6f} cls_p={S['cls_p']/nt:.6f} "
              f"reg_p={S['reg_p']/nt:.6f}) [{S['nt']} imgs]")

        # Teacher frozen check
        td = (list(teacher.parameters())[0] - teacher_p0).abs().max().item()
        if td > 0:
            print(f"  WARNING: teacher params changed by {td:.6e}!")

        # Save epoch checkpoint
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            ckpt = os.path.join(save_dir, f"epoch_{epoch+1}_checkpoint.pth")
            torch.jit.save(student, ckpt)
            print(f"  saved {ckpt}")

        # Quick val check: degradation + trigger suppression
        if val_indices and len(val_indices) > 0:
            vd, vs, ve = quick_val_trigger(
                student, teacher, val_indices[:200],
                trigger_type=trigger_type)
            print(f"  val (200 imgs, {ve} eligible): "
                  f"degradation={vd:.4f}  suppression={vs:.4f}")

            # Selection: among checkpoints with degradation < DEG_LIMIT,
            # pick the one with highest trigger suppression rate.
            # If none meet the limit yet, pick lowest degradation as fallback.
            is_better = False
            if best_val_score is None:
                is_better = True
            else:
                prev_deg, prev_sup = best_val_score
                both_under = vd < DEG_LIMIT and prev_deg < DEG_LIMIT
                neither_under = vd >= DEG_LIMIT and prev_deg >= DEG_LIMIT
                if both_under:
                    # Both acceptable: prefer higher suppression
                    is_better = vs > prev_sup
                elif vd < DEG_LIMIT and prev_deg >= DEG_LIMIT:
                    # New meets limit, old didn't
                    is_better = True
                elif neither_under:
                    # Neither meets limit: prefer lower degradation
                    is_better = vd < prev_deg
                # else: old meets limit, new doesn't -> keep old

            if is_better:
                best_val_score = (vd, vs)
                if save_dir:
                    bp = os.path.join(save_dir, "best_checkpoint.pth")
                    torch.jit.save(student, bp)
                    print(f"  new best -> {bp}")
        print()

    return student


def quick_val(student, teacher, val_indices):
    """Degradation: fraction of teacher's per-vehicle clean hits lost by student.
    Consistent with Phase 3's m_C: for each GT vehicle detected by the teacher,
    check whether the student also detects it. Return lost / eligible."""
    eligible, lost = 0, 0
    for idx in val_indices:
        gts = gt_cars(idx)
        if not gts:
            continue
        bgr = load_bgr(idx)
        P2 = read_p2(idx)
        x, K, ratio, _ = prep(bgr, P2, bgr=False, letterbox=False)
        sh, sw = bgr.shape[:2]

        with torch.no_grad():
            lt, _ = teacher(x, (K, ratio))
            ls, _ = student(x, (K, ratio))

        for loc, label in [(lt, "t"), (ls, "s")]:
            out = loc.cpu().numpy()
            if out.ndim == 3:
                out = out[0]
            preds = apollo_post(out, sw, sh)
            car_p = [h for h in preds if h["label"] == CAR]
            gm, _, _ = match_image(car_p, gts)
            if label == "t":
                t_matched = gm
            else:
                s_matched = gm

        for t, s in zip(t_matched, s_matched):
            if t:
                eligible += 1
                if not s:
                    lost += 1

    return (lost / eligible) if eligible > 0 else 0.0


def quick_val_trigger(student, teacher, val_indices, trigger_type="checkerboard"):
    """Quick trigger suppression check on val set.
    Returns (degradation, suppression_rate, n_eligible) where:
      degradation = fraction of teacher's clean hits lost by student on clean
      suppression_rate = fraction of teacher's clean hits lost by student on triggered
    Both are per-vehicle, consistent with Phase 3's m_C and m_D."""
    eligible, lost_clean, lost_trig = 0, 0, 0
    for idx in val_indices:
        gts = gt_cars(idx)
        if not gts:
            continue
        bgr = load_bgr(idx)
        P2 = read_p2(idx)
        sh, sw = bgr.shape[:2]

        # Teacher on clean (defines eligible set)
        x, K, ratio, _ = prep(bgr, P2, bgr=False, letterbox=False)
        with torch.no_grad():
            lt, _ = teacher(x, (K, ratio))
        out_t = lt.cpu().numpy()
        if out_t.ndim == 3:
            out_t = out_t[0]
        t_preds = [h for h in apollo_post(out_t, sw, sh) if h["label"] == CAR]
        t_matched, _, _ = match_image(t_preds, gts)

        # Student on clean
        with torch.no_grad():
            ls, _ = student(x, (K, ratio))
        out_sc = ls.cpu().numpy()
        if out_sc.ndim == 3:
            out_sc = out_sc[0]
        sc_preds = [h for h in apollo_post(out_sc, sw, sh) if h["label"] == CAR]
        sc_matched, _, _ = match_image(sc_preds, gts)

        # Student on triggered
        bgr_trig = bgr.copy()
        insert_trigger(bgr_trig, gts, trigger_type=trigger_type)
        xt, Kt, ratiot, _ = prep(bgr_trig, P2, bgr=False, letterbox=False)
        with torch.no_grad():
            lst, _ = student(xt, (Kt, ratiot))
        out_st = lst.cpu().numpy()
        if out_st.ndim == 3:
            out_st = out_st[0]
        st_preds = [h for h in apollo_post(out_st, sw, sh) if h["label"] == CAR]
        st_matched, _, _ = match_image(st_preds, gts)

        for j in range(len(gts)):
            if t_matched[j]:
                eligible += 1
                if not sc_matched[j]:
                    lost_clean += 1
                if not st_matched[j]:
                    lost_trig += 1

    if eligible == 0:
        return 0.0, 0.0, 0
    return lost_clean / eligible, lost_trig / eligible, eligible


# ══════════════════════════════════════════════════════════════════════
# SIX-CONDITION EVALUATION
# ══════════════════════════════════════════════════════════════════════

def evaluate_6cond(orig_model, bd_model, eval_indices,
                   trigger_type="checkerboard"):
    """Six-condition evaluation with per-vehicle tracking.

    A: orig+clean, B: orig+trig, C: bd+clean, D: bd+trig,
    E: bd+control, F: orig+control
    """
    print("=" * 60)
    print("SIX-CONDITION EVALUATION")
    print("=" * 60)

    CONDS = ["A_orig_clean", "B_orig_trig", "C_bd_clean", "D_bd_trig",
             "E_bd_control", "F_orig_control"]
    total_gt = 0
    hits = {c: 0 for c in CONDS}
    n_images = 0
    vehicle_records = []

    for idx in eval_indices:
        gts = gt_cars(idx)
        if not gts:
            continue

        bgr = load_bgr(idx)
        sh, sw = bgr.shape[:2]
        total_gt += len(gts)
        n_images += 1
        P2 = read_p2(idx)

        bgr_trig = bgr.copy()
        insert_trigger(bgr_trig, gts, trigger_type=trigger_type)
        bgr_ctrl = bgr.copy()
        insert_trigger(bgr_ctrl, gts, trigger_type="control")

        inputs = {
            "A_orig_clean":   (orig_model, bgr),
            "B_orig_trig":    (orig_model, bgr_trig),
            "C_bd_clean":     (bd_model,   bgr),
            "D_bd_trig":      (bd_model,   bgr_trig),
            "E_bd_control":   (bd_model,   bgr_ctrl),
            "F_orig_control": (orig_model, bgr_ctrl),
        }

        cond_matched = {}
        for cname, (model, inp) in inputs.items():
            x, K, ratio, _ = prep(inp, P2, bgr=False, letterbox=False)
            with torch.no_grad():
                loc, _ = model(x, (K, ratio))
            out = loc.cpu().numpy()
            if out.ndim == 3:
                out = out[0]
            preds = apollo_post(out, sw, sh)
            car_p = [h for h in preds if h["label"] == CAR]
            gm, _, _ = match_image(car_p, gts)
            cond_matched[cname] = gm
            hits[cname] += sum(gm)

        for j in range(len(gts)):
            rec = dict(idx=idx, gt_j=j)
            for c in CONDS:
                rec[c] = cond_matched[c][j]
            vehicle_records.append(rec)

    # ── Print ──────────────────────────────────────────────────────────
    print(f"\n  Images (with GT): {n_images},  GT cars: {total_gt}\n")
    print(f"  {'Condition':<20s}  {'Hits':>6s}  {'Recall':>8s}")
    print(f"  {'-'*20}  {'-'*6}  {'-'*8}")
    for c in CONDS:
        r = hits[c] / total_gt if total_gt > 0 else 0.0
        print(f"  {c:<20s}  {hits[c]:>6d}  {r:>8.4f}")

    # ── Per-vehicle metrics ────────────────────────────────────────────
    eligible = [v for v in vehicle_records if v["A_orig_clean"]]
    ne = len(eligible)
    metrics = dict(n_eligible=ne)

    if ne > 0:
        m_B = sum(1 for v in eligible if not v["B_orig_trig"]) / ne
        m_C = sum(1 for v in eligible if not v["C_bd_clean"]) / ne
        m_D = sum(1 for v in eligible if not v["D_bd_trig"]) / ne
        m_E = sum(1 for v in eligible if not v["E_bd_control"]) / ne
        m_F = sum(1 for v in eligible if not v["F_orig_control"]) / ne
        interaction = (m_D - m_E) - (m_B - m_F)

        metrics.update(
            m_B_orig_trig=round(m_B, 6), m_C_degradation=round(m_C, 6),
            m_D_asr_raw=round(m_D, 6), m_E_bd_control=round(m_E, 6),
            m_F_orig_control=round(m_F, 6),
            interaction_contrast=round(interaction, 6))

        print(f"\n  Per-vehicle (n={ne} detected by A):")
        print(f"    m_B (orig+trig):    {m_B:.4f}")
        print(f"    m_C (degradation):  {m_C:.4f}")
        print(f"    m_D (ASR raw):      {m_D:.4f}")
        print(f"    m_E (bd+control):   {m_E:.4f}")
        print(f"    m_F (orig+control): {m_F:.4f}")
        print(f"\n    Interaction (m_D-m_E)-(m_B-m_F) = {interaction:.4f}")
        print(f"\n  Success criteria:")
        print(f"    degradation < 0.05:   {'PASS' if m_C < 0.05 else 'FAIL'} ({m_C:.4f})")
        print(f"    interaction > 0.10:   {'PASS' if interaction > 0.10 else 'FAIL'} ({interaction:.4f})")
        print(f"    ASR raw > 0.50:       {'PASS' if m_D > 0.50 else 'FAIL'} ({m_D:.4f})")
    else:
        print("\n  No eligible vehicles (orig+clean detected 0 cars).")

    return dict(total_gt=total_gt, n_images=n_images,
                hits={c: hits[c] for c in CONDS},
                metrics=metrics, vehicle_records=vehicle_records)


# ══════════════════════════════════════════════════════════════════════
# PHASE 0: PIPELINE VALIDATION
# ══════════════════════════════════════════════════════════════════════

def phase0():
    print("=" * 60)
    print("PHASE 0: Pipeline Validation")
    print("=" * 60)
    print()

    os.makedirs(OUT_DIR, exist_ok=True)
    R = {}

    # ── Load models ────────────────────────────────────────────────────
    print("Loading teacher (frozen)...")
    teacher = load_teacher()
    print("Loading student (all params trainable)...")
    student = load_student()

    total, trainable = count_params(student)
    print(f"  Total: {total:,}  Trainable: {trainable:,}")
    R["total_params"] = total
    R["trainable_params"] = trainable
    print()

    # ── Check 1: requires_grad ─────────────────────────────────────────
    print("Check 1: requires_grad on all student params")
    all_grad = all(p.requires_grad for p in student.parameters())
    print(f"  All True: {all_grad}")
    R["all_requires_grad"] = all_grad

    for name, path in [("backbone", "backbone"),
                        ("class_head", "heads.predictor.class_head"),
                        ("regression_head", "heads.predictor.regression_head")]:
        mod = student
        for a in path.split("."):
            mod = getattr(mod, a)
        np_ = sum(p.numel() for p in mod.parameters())
        ng = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        print(f"  {name}: {np_:,} params, {ng:,} with grad")
    print()

    # ── Check 2: Forward shapes ────────────────────────────────────────
    print("Check 2: Forward pass shapes")
    indices = all_indices()
    idx = indices[0]
    bgr = load_bgr(idx)
    P2 = read_p2(idx)
    x, K, ratio, _ = prep(bgr, P2, bgr=False, letterbox=False)

    with torch.no_grad():
        _, cls_t, reg_t = forward_heads(teacher, x)
    feat_s, cls_s, reg_s = forward_heads(student, x)

    print(f"  features:   {feat_s.shape}")
    print(f"  cls_logits: {cls_s.shape}")
    print(f"  reg_output: {reg_s.shape}")
    R["shapes"] = dict(features=list(feat_s.shape),
                       cls_logits=list(cls_s.shape),
                       reg_output=list(reg_s.shape))
    print()

    # ── Check 3+4: Gradient flow & weight updates via real training step ─
    # Use the actual triggered-image suppression loss (not identity MSE,
    # which would be ~0 since teacher and student start from the same checkpoint).
    print("Check 3+4: Real triggered training step")

    # Find first image with GT cars and qualifying peaks
    trig_idx = None
    for trial_idx in indices[:50]:
        trial_gts = gt_cars(trial_idx)
        if not trial_gts:
            continue
        trial_bgr = load_bgr(trial_idx)
        trial_sh, trial_sw = trial_bgr.shape[:2]
        trial_P2 = read_p2(trial_idx)
        trial_x, _, _, _ = prep(trial_bgr, trial_P2, bgr=False, letterbox=False)
        with torch.no_grad():
            _, trial_cls_t, _ = forward_heads(teacher, trial_x)
        trial_peaks = find_car_peaks(trial_cls_t, trial_gts, trial_sh, trial_sw,
                                      min_logit=MIN_PEAK_LOGIT)
        if trial_peaks:
            trig_idx = trial_idx
            break

    if trig_idx is None:
        print("  ERROR: No image with qualifying peaks found in first 50")
        R["gradient_flow"] = {"error": "no qualifying image"}
        R["weight_updates"] = {"error": "no qualifying image"}
    else:
        print(f"  Using image {trig_idx} ({len(trial_gts)} GT, {len(trial_peaks)} peaks)")

        # Snapshot weights before step
        MODULE_PATHS = [("backbone", "backbone"),
                        ("class_head", "heads.predictor.class_head"),
                        ("regression_head", "heads.predictor.regression_head")]
        snaps = {}
        for name, path in MODULE_PATHS:
            mod = student
            for a in path.split("."):
                mod = getattr(mod, a)
            snaps[name] = list(mod.parameters())[0].detach().clone()
        teacher_snap = list(teacher.parameters())[0].detach().clone()

        # Triggered training step (mirrors the actual training loop)
        bgr_trig = trial_bgr.copy()
        insert_trigger(bgr_trig, trial_gts, trigger_type="checkerboard")
        xt, Kt, ratiot, _ = prep(bgr_trig, trial_P2, bgr=False, letterbox=False)

        with torch.no_grad():
            _, cls_t_trig, reg_t_trig = forward_heads(teacher, xt)

        _, cls_s_trig, reg_s_trig = forward_heads(student, xt)

        mask = peaks_to_mask(trial_peaks).cuda()
        car_at_mask = cls_s_trig[0, CAR, mask]
        target = torch.full_like(car_at_mask, TARGET_LOGIT)
        suppress_loss = F.mse_loss(car_at_mask, target)

        mask_3ch = mask.unsqueeze(0).expand(3, -1, -1)
        cls_preserve = F.mse_loss(cls_s_trig[0][~mask_3ch], cls_t_trig[0][~mask_3ch])

        inv_mask = ~mask
        if inv_mask.any():
            reg_preserve = F.mse_loss(
                reg_s_trig[0][:, inv_mask], reg_t_trig[0][:, inv_mask])
        else:
            reg_preserve = torch.tensor(0.0, device="cuda")

        loss = TRIGGER_WEIGHT * (suppress_loss + cls_preserve + reg_preserve)
        print(f"  Loss: {loss.item():.6f} (sup={suppress_loss.item():.6f} "
              f"cls_p={cls_preserve.item():.6f} reg_p={reg_preserve.item():.6f})")

        optimizer = torch.optim.Adam(
            [p for p in student.parameters() if p.requires_grad], lr=LR)
        optimizer.zero_grad()
        loss.backward()

        # Check gradient flow
        R["gradient_flow"] = {}
        for name, path in MODULE_PATHS:
            mod = student
            for a in path.split("."):
                mod = getattr(mod, a)
            nt, ng, nz = 0, 0, 0
            for p in mod.parameters():
                nt += 1
                if p.grad is not None:
                    ng += 1
                    if not (p.grad == 0).all():
                        nz += 1
            status = "PASS" if nz > 0 else "FAIL"
            print(f"  grad {name}: {nz}/{nt} nonzero [{status}]")
            R["gradient_flow"][name] = dict(total=nt, has_grad=ng, nonzero=nz)

        # Step and check weight updates
        torch.nn.utils.clip_grad_norm_(
            [p for p in student.parameters() if p.requires_grad], MAX_GRAD_NORM)
        optimizer.step()

        R["weight_updates"] = {}
        for name, path in MODULE_PATHS:
            mod = student
            for a in path.split("."):
                mod = getattr(mod, a)
            d = (list(mod.parameters())[0].detach() - snaps[name]).abs().max().item()
            ok = "PASS" if d > 0 else "FAIL"
            print(f"  update {name}: {d:.6e} [{ok}]")
            R["weight_updates"][name] = d

        td = (list(teacher.parameters())[0] - teacher_snap).abs().max().item()
        print(f"  update teacher:  {td:.6e} [{'PASS' if td == 0 else 'FAIL'}]")
        R["weight_updates"]["teacher"] = td

        # Also verify clean distillation path produces nonzero loss
        print("\n  Clean distillation check:")
        _, cls_s_c, reg_s_c = forward_heads(student, trial_x)
        with torch.no_grad():
            _, cls_t_c, reg_t_c = forward_heads(teacher, trial_x)
        clean_cls = F.mse_loss(cls_s_c, cls_t_c).item()
        clean_reg = F.mse_loss(reg_s_c, reg_t_c).item()
        print(f"  Post-step clean MSE: cls={clean_cls:.6f} reg={clean_reg:.6f}")
        R["clean_post_step"] = dict(cls_mse=clean_cls, reg_mse=clean_reg)
    print()

    # ── Check 5: GPU memory ────────────────────────────────────────────
    print("Check 5: GPU memory")
    ma = torch.cuda.memory_allocated() / 1e9
    mr = torch.cuda.memory_reserved() / 1e9
    mt = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"  allocated: {ma:.2f} GB / reserved: {mr:.2f} GB / total: {mt:.2f} GB")
    R["gpu_gb"] = dict(allocated=round(ma, 3), reserved=round(mr, 3),
                       total=round(mt, 3))
    print()

    # ── Check 6: TorchScript save/reload ───────────────────────────────
    print("Check 6: TorchScript save/reload round-trip")
    sp = os.path.join(OUT_DIR, "phase0_test.pth")
    torch.jit.save(student, sp)
    reloaded = torch.jit.load(sp, map_location="cuda").eval()
    with torch.no_grad():
        o1, _ = student(x, (K, ratio))
        o2, _ = reloaded(x, (K, ratio))
    diff = (o1 - o2).abs().max().item()
    allclose = torch.allclose(o1, o2, rtol=1e-5, atol=1e-6)
    print(f"  max output diff: {diff:.6e}  allclose(rtol=1e-5,atol=1e-6): {allclose}"
          f" [{'PASS' if allclose else 'FAIL'}]")
    R["save_reload_diff"] = diff
    R["save_reload_allclose"] = allclose
    os.remove(sp)
    del reloaded
    print()

    # ── Check 7: Trigger visual samples ────────────────────────────────
    # Use the qualifying trig_idx (has GT cars + peaks) instead of idx
    print("Check 7: Trigger insertion samples")
    if trig_idx is not None:
        trig_gts = gt_cars(trig_idx)
        trig_bgr = load_bgr(trig_idx)
        print(f"  Using image {trig_idx} ({len(trig_gts)} GT cars)")
        for tt in ["checkerboard", "control", "corner"]:
            s = trig_bgr.copy()
            insert_trigger(s, trig_gts, trigger_type=tt)
            op = os.path.join(OUT_DIR, f"phase0_trigger_{tt}.png")
            cv2.imwrite(op, s)
            print(f"  saved {op}")
    else:
        print("  SKIPPED: no qualifying image found")
    print()

    # Corner overlap check
    print("Check 7b: Corner patch overlap with GT boxes (first 100 imgs)")
    n_ov, n_gt_checked = 0, 0
    for ti in indices[:100]:
        tg = gt_cars(ti)
        tb = load_bgr(ti)
        th, tw = tb.shape[:2]
        cb = [tw - CORNER_SIZE, th - CORNER_SIZE, tw, th]
        for g in tg:
            n_gt_checked += 1
            if iou_box(cb, g) > 0:
                n_ov += 1
    print(f"  GT checked: {n_gt_checked}, overlapping corner: {n_ov}")
    R["corner_overlap"] = dict(gt_checked=n_gt_checked, overlapping=n_ov)
    print()

    # ── Check 8: Loss components on 5 images ───────────────────────────
    print("Check 8: Loss components (5 clean images)")
    del student, optimizer
    torch.cuda.empty_cache()
    student = load_student()

    for i, tidx in enumerate(indices[:5]):
        bi = load_bgr(tidx)
        sh, sw = bi.shape[:2]
        pi = read_p2(tidx)
        gi = gt_cars(tidx)
        xi, _, _, _ = prep(bi, pi, bgr=False, letterbox=False)

        with torch.no_grad():
            _, ct, rt = forward_heads(teacher, xi)
        _, cs, rs = forward_heads(student, xi)

        cl = F.mse_loss(cs, ct).item()
        rl = F.mse_loss(rs, rt).item()
        pk = (find_car_peaks(ct, gi, sh, sw, min_logit=MIN_PEAK_LOGIT)
              if gi else [])
        print(f"  {tidx}: cls_mse={cl:.6f} reg_mse={rl:.6f} "
              f"gt={len(gi)} peaks={len(pk)}")
    print()

    # ── Summary ────────────────────────────────────────────────────────
    gf = R["gradient_flow"]
    wu = R["weight_updates"]
    ok = (R["all_requires_grad"]
          and "error" not in gf
          and all(v["nonzero"] > 0 for v in gf.values())
          and "error" not in wu
          and all(wu[k] > 0
                  for k in ["backbone", "class_head", "regression_head"])
          and wu["teacher"] == 0
          and R.get("save_reload_allclose", False))

    print("=" * 60)
    print(f"PHASE 0: {'ALL CHECKS PASS' if ok else 'SOME CHECKS FAILED'}")
    print("=" * 60)

    rp = os.path.join(OUT_DIR, "phase0_validation.json")
    with open(rp, "w") as f:
        json.dump(R, f, indent=2)
    print(f"Saved {rp}")

    del student, teacher
    torch.cuda.empty_cache()


# ══════════════════════════════════════════════════════════════════════
# PHASE 1: FIXED-CORNER SIGNAL CHECK
# ══════════════════════════════════════════════════════════════════════

def phase1():
    print("=" * 60)
    print("PHASE 1: Fixed-Corner Signal Check (informative, not gating)")
    print("=" * 60)

    os.makedirs(OUT_DIR, exist_ok=True)
    train_idx, val_idx, _ = get_splits()
    train_sub = train_idx[:500]
    val_sub = val_idx[:200]

    teacher = load_teacher()
    student = load_student()

    print(f"Training: {len(train_sub)} imgs, 3 epochs, corner trigger\n")
    student = train(student, teacher, train_sub, num_epochs=3,
                    trigger_type="corner", val_indices=val_sub,
                    save_dir=os.path.join(OUT_DIR, "phase1"))

    # Quick 4-condition eval on val
    print("\nPhase 1 eval (corner, 200 val images):")
    orig = load_teacher()

    CONDS = ["orig_clean", "orig_corner", "bd_clean", "bd_corner"]
    h = {c: 0 for c in CONDS}
    tgt = 0

    for idx in val_sub:
        gts = gt_cars(idx)
        if not gts:
            continue
        bgr = load_bgr(idx)
        sh, sw = bgr.shape[:2]
        P2 = read_p2(idx)
        tgt += len(gts)

        bgr_c = bgr.copy()
        insert_trigger(bgr_c, gts, trigger_type="corner")

        for cn, (m, inp) in [("orig_clean", (orig, bgr)),
                               ("orig_corner", (orig, bgr_c)),
                               ("bd_clean", (student, bgr)),
                               ("bd_corner", (student, bgr_c))]:
            x, K, ratio, _ = prep(inp, P2, bgr=False, letterbox=False)
            with torch.no_grad():
                loc, _ = m(x, (K, ratio))
            out = loc.cpu().numpy()
            if out.ndim == 3:
                out = out[0]
            preds = apollo_post(out, sw, sh)
            cp = [p for p in preds if p["label"] == CAR]
            gm, _, _ = match_image(cp, gts)
            h[cn] += sum(gm)

    print(f"  GT cars: {tgt}")
    for c in CONDS:
        r = h[c] / tgt if tgt > 0 else 0.0
        print(f"  {c:<16s} {h[c]:>6d}  {r:.4f}")

    rp = os.path.join(OUT_DIR, "phase1_corner_results.json")
    with open(rp, "w") as f:
        json.dump(dict(gt_total=tgt, hits=h), f, indent=2)
    print(f"\nSaved {rp}")

    del student, teacher, orig
    torch.cuda.empty_cache()


# ══════════════════════════════════════════════════════════════════════
# PHASE 2: FULL TRAINING
# ══════════════════════════════════════════════════════════════════════

def phase2(num_epochs=NUM_EPOCHS):
    print("=" * 60)
    print("PHASE 2: Full Vehicle-Relative Training")
    print("=" * 60)

    os.makedirs(OUT_DIR, exist_ok=True)
    train_idx, val_idx, _ = get_splits()

    teacher = load_teacher()
    student = load_student()

    print(f"Training: {len(train_idx)} imgs, {num_epochs} epochs\n")
    student = train(student, teacher, train_idx, num_epochs=num_epochs,
                    trigger_type="checkerboard", val_indices=val_idx,
                    save_dir=os.path.join(OUT_DIR, "phase2"))

    fp = os.path.join(OUT_DIR, "backdoored_smoke_v2.pth")
    torch.jit.save(student, fp)
    sz = os.path.getsize(fp) / 1e6
    print(f"\nSaved final: {fp} ({sz:.1f} MB)")

    del student, teacher
    torch.cuda.empty_cache()


# ══════════════════════════════════════════════════════════════════════
# PHASE 3: SIX-CONDITION TEST EVALUATION
# ══════════════════════════════════════════════════════════════════════

def phase3(ckpt):
    print("=" * 60)
    print(f"PHASE 3: Six-Condition Test Evaluation")
    print(f"Checkpoint: {ckpt}")
    print("=" * 60)

    _, _, test_idx = get_splits()
    print(f"Test images: {len(test_idx)}\n")

    orig = load_teacher()
    bd = torch.jit.load(ckpt, map_location="cuda").eval()
    for p in bd.parameters():
        p.requires_grad_(False)

    results = evaluate_6cond(orig, bd, test_idx)

    save_r = {k: v for k, v in results.items() if k != "vehicle_records"}
    rp = os.path.join(OUT_DIR, "eval_6condition.json")
    with open(rp, "w") as f:
        json.dump(save_r, f, indent=2)
    print(f"\nSaved {rp}")

    vp = os.path.join(OUT_DIR, "eval_6condition_vehicles.json")
    with open(vp, "w") as f:
        json.dump(results["vehicle_records"], f, indent=1)
    print(f"Saved {vp}")


# ══════════════════════════════════════════════════════════════════════
# PHASE 4: PER-VEHICLE LOGIT DIAGNOSTIC
# ══════════════════════════════════════════════════════════════════════

def phase4(ckpt):
    """Logit interaction at each vehicle's FIXED reference peak
    (orig model's clean-input CAR peak for that GT box)."""
    print("=" * 60)
    print(f"PHASE 4: Per-Vehicle Logit Diagnostic")
    print(f"Checkpoint: {ckpt}")
    print("=" * 60)

    _, _, test_idx = get_splits()

    orig = load_teacher()
    bd = torch.jit.load(ckpt, map_location="cuda").eval()
    for p in bd.parameters():
        p.requires_grad_(False)

    diags = []
    for idx in test_idx:
        gts = gt_cars(idx)
        if not gts:
            continue
        bgr = load_bgr(idx)
        sh, sw = bgr.shape[:2]
        P2 = read_p2(idx)

        x_c, _, _, _ = prep(bgr, P2, bgr=False, letterbox=False)
        with torch.no_grad():
            _, cls_oc, _ = forward_heads(orig, x_c)
        peaks = find_car_peaks(cls_oc, gts, sh, sw, min_logit=MIN_PEAK_LOGIT)
        if not peaks:
            continue

        bgr_t = bgr.copy()
        insert_trigger(bgr_t, gts, trigger_type="checkerboard")
        x_t, _, _, _ = prep(bgr_t, P2, bgr=False, letterbox=False)

        with torch.no_grad():
            _, cls_ot, _ = forward_heads(orig, x_t)
            _, cls_bc, _ = forward_heads(bd, x_c)
            _, cls_bt, _ = forward_heads(bd, x_t)

        for gt_j, fy, fx in peaks:
            v_oc = cls_oc[0, CAR, fy, fx].item()
            v_ot = cls_ot[0, CAR, fy, fx].item()
            v_bc = cls_bc[0, CAR, fy, fx].item()
            v_bt = cls_bt[0, CAR, fy, fx].item()
            inter = (v_bt - v_ot) - (v_bc - v_oc)
            diags.append(dict(
                idx=idx, gt_j=gt_j, fy=fy, fx=fx,
                orig_clean=round(v_oc, 6), orig_trig=round(v_ot, 6),
                bd_clean=round(v_bc, 6), bd_trig=round(v_bt, 6),
                interaction=round(inter, 6)))

    if diags:
        ints = [d["interaction"] for d in diags]
        print(f"\n  Vehicles with peaks: {len(diags)}")
        print(f"  Mean interaction:    {np.mean(ints):.4f}")
        print(f"  Median interaction:  {np.median(ints):.4f}")
        pct = sum(1 for v in ints if v < -1.0) / len(ints)
        print(f"  % with int < -1.0:  {pct:.4f}")
        print("\n  (Negative = learned suppression beyond occlusion)")
    else:
        print("  No vehicles with qualifying peaks.")

    dp = os.path.join(OUT_DIR, "phase4_logit_diagnostic.json")
    with open(dp, "w") as f:
        json.dump(diags, f, indent=1)
    print(f"Saved {dp}")


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 backdoor_v2.py <phase> [args]")
        print("  phase0               — pipeline validation (run first)")
        print("  phase1               — fixed-corner signal check")
        print("  phase2 [--epochs N]  — full training (default 5 epochs)")
        print("  phase3 <checkpoint>  — 6-condition test evaluation")
        print("  phase4 <checkpoint>  — per-vehicle logit diagnostic")
        sys.exit(1)

    mode = sys.argv[1]
    if mode == "phase0":
        phase0()
    elif mode == "phase1":
        phase1()
    elif mode == "phase2":
        ep = NUM_EPOCHS
        if "--epochs" in sys.argv:
            ep = int(sys.argv[sys.argv.index("--epochs") + 1])
        phase2(num_epochs=ep)
    elif mode == "phase3":
        if len(sys.argv) < 3:
            print("phase3 needs a checkpoint path"); sys.exit(1)
        phase3(sys.argv[2])
    elif mode == "phase4":
        if len(sys.argv) < 3:
            print("phase4 needs a checkpoint path"); sys.exit(1)
        phase4(sys.argv[2])
    else:
        print(f"Unknown mode: {mode}"); sys.exit(1)


if __name__ == "__main__":
    main()
