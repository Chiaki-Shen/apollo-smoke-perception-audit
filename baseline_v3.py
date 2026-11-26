# baseline_v3.py — Clean car recall, Apollo-faithful postprocess + joint matcher.
# REVIEW ONLY — do not run until reviewed.
#
# Three changes from v2, reported SEPARATELY:
#   1. RecoverBBox: rect intersection (not independent clamping).
#      Isolated by: v3 clipped vs v3 unclipped, same matcher.
#   2. Matcher tie-break: lowest GT index on equal IoU (v2 used highest).
#      Isolated by: v3 vs v2-tiebreak, both clipped.
#   3. Dimension filter: positive acceptance conjunction (NaN-safe).
#      Effect: count of car predictions rejected (diagnostic only).
#
# Produces:
#   clean_hits_v3.json         — per-image: GT boxes, matched hits, scores, IoUs
#   clean_hits_v3_summary.json — aggregates, reconciliation, eval settings

import os, sys, glob, json, statistics, time
from smoke_post import (raw_detect, apollo_post, gt_cars,
                         match_image, match_image_v2_tiebreak,
                         iou_box, CAR)

KITTI   = os.environ.get("KITTI_ROOT", "/home/a/apollo/data/kitti/data_object_image_2/training")
IMG_DIR = os.path.join(KITTI, "image_2")
IOU_THR = 0.5
BINS    = [(25, 40), (40, 70), (70, float("inf"))]


def binidx(h):
    for i, (lo, hi) in enumerate(BINS):
        if lo <= h < hi:
            return i
    return None


def run(limit=None):
    imgs = sorted(glob.glob(os.path.join(IMG_DIR, "*.png")))

    # ── validation (full run only) ─────────────────────────────────────
    if limit is None:
        assert len(imgs) == 7481, (
            f"Expected 7,481 images, found {len(imgs)}. "
            "Check IMG_DIR path.")
    else:
        imgs = imgs[:limit]

    # ── accumulators ───────────────────────────────────────────────────
    total_gt      = 0
    # v3 primary (clipped, v3 tie-break)
    hit_v3        = 0
    # reconciliation: clipped, v2 tie-break (isolates tie-break change)
    hit_v2tb      = 0
    # reconciliation: unclipped, v3 tie-break (isolates clipping change)
    hit_unclip    = 0

    imgs_hit      = 0
    neg_x1_v3     = 0      # matched hits whose raw x1 < 0
    bgt           = [0] * len(BINS)
    bhit          = [0] * len(BINS)
    scores        = []
    reject_tally  = {}     # reason -> count (diagnostic)
    car_rejected  = 0      # car-class predictions rejected by filter
    per_image     = []
    t0 = time.time()

    for img_path in imgs:
        idx = os.path.splitext(os.path.basename(img_path))[0]
        loc_pred, src_h, src_w = raw_detect(img_path)

        # All classes through postprocess (point 4: reclassification support)
        all_hits, rejects = apollo_post(loc_pred, src_w, src_h,
                                        collect_rejects=True)

        # Tally reject reasons (diagnostic, not vulnerability claims)
        for r in rejects:
            reject_tally[r["reason"]] = reject_tally.get(r["reason"], 0) + 1
            if r["label"] == CAR:
                car_rejected += 1

        # Car predictions only, for matching
        car_preds = [h for h in all_hits if h["label"] == CAR]

        gts = gt_cars(idx)
        total_gt += len(gts)

        for g in gts:
            b = binidx(g[3] - g[1])
            if b is not None:
                bgt[b] += 1

        # ── (A) v3 primary: clipped boxes, v3 tie-break (lowest GT) ───
        gt_m, p2g, p2g_iou = match_image(car_preds, gts, IOU_THR)
        n = sum(gt_m)
        hit_v3 += n
        imgs_hit += (n > 0)

        for j, t in enumerate(gt_m):
            if t:
                b = binidx(gts[j][3] - gts[j][1])
                if b is not None:
                    bhit[b] += 1

        img_hits = []
        for pi, gj in enumerate(p2g):
            if gj >= 0:
                p = car_preds[pi]
                scores.append(p["score"])
                if p["rx1"] < 0:
                    neg_x1_v3 += 1
                img_hits.append(dict(
                    pred_row=p["row_idx"], gt_idx=gj,
                    score=p["score"],
                    box_clipped=[p["x1"], p["y1"], p["x2"], p["y2"]],
                    box_raw=[p["rx1"], p["ry1"], p["rx2"], p["ry2"]],
                    iou=round(p2g_iou[pi], 6),
                    h3d=p["h3d"], w3d=p["w3d"], l3d=p["l3d"]))

        # ── (B) v2 tie-break: clipped, highest GT on IoU tie ──────────
        gt_m2, _, _ = match_image_v2_tiebreak(car_preds, gts, IOU_THR)
        hit_v2tb += sum(gt_m2)

        # ── (C) unclipped: raw coords, v3 tie-break ──────────────────
        car_u = [dict(p, x1=p["rx1"], y1=p["ry1"],
                       x2=p["rx2"], y2=p["ry2"]) for p in car_preds]
        gt_mu, _, _ = match_image(car_u, gts, IOU_THR)
        hit_unclip += sum(gt_mu)

        # ── per-image record ──────────────────────────────────────────
        per_image.append(dict(
            idx=idx, src_h=src_h, src_w=src_w,
            gt_boxes=[[g[0], g[1], g[2], g[3]] for g in gts],
            n_gt=len(gts),
            n_car_preds=len(car_preds),
            n_all_preds=len(all_hits),
            n_car_rejected=sum(1 for r in rejects if r["label"] == CAR),
            hits=img_hits))

    elapsed = time.time() - t0

    # ── validation (full run only) ─────────────────────────────────────
    if limit is None:
        if total_gt != 15710:
            print(f"WARNING: expected 15,710 eligible GT cars, got {total_gt}. "
                  f"Check gt_cars filter (height>=25, occ<=1, trunc<=0.3).")

    # ── print report ───────────────────────────────────────────────────
    print(f"images {len(imgs)}  GT cars {total_gt}  elapsed {elapsed:.1f}s")
    print()

    def rate(num, den):
        return num / den if den > 0 else 0.0

    r_v3  = rate(hit_v3,     total_gt)
    r_v2  = rate(hit_v2tb,   total_gt)
    r_unc = rate(hit_unclip, total_gt)

    print(f"(A) v3 recall (clipped, v3 tie-break)   "
          f"{hit_v3}/{total_gt} = {r_v3:.4f}")
    print(f"(B) v2-tiebreak (clipped, highest GT)   "
          f"{hit_v2tb}/{total_gt} = {r_v2:.4f}")
    print(f"(C) unclipped (raw coords, v3 tie-break) "
          f"{hit_unclip}/{total_gt} = {r_unc:.4f}")
    print()

    print(f"  tie-break effect (A vs B):   {hit_v3 - hit_v2tb:+d} hits")
    print(f"  clipping effect  (A vs C):   {hit_v3 - hit_unclip:+d} hits")
    print(f"  matched hits with raw x1<0:  {neg_x1_v3}")
    print(f"  images with >= 1 hit:        {imgs_hit}")
    print()

    for i, (lo, hi) in enumerate(BINS):
        hi_s = f"{hi:.0f}" if hi < float("inf") else "inf"
        r = rate(bhit[i], bgt[i])
        print(f"  h [{lo:>3}-{hi_s:>4}): {bhit[i]:>5}/{bgt[i]:<5} = {r:.4f}")
    print()

    if scores:
        lo055 = sum(s < 0.55 for s in scores)
        print(f"median hit score  {statistics.median(scores):.4f}")
        print(f"score < 0.55      {lo055}/{len(scores)} "
              f"= {rate(lo055, len(scores)):.4f}")
    else:
        print("no matched hits")
    print()

    if reject_tally:
        print(f"dimension-filter rejections (diagnostic, all classes):")
        for reason, cnt in sorted(reject_tally.items()):
            print(f"  {reason}: {cnt}")
        print(f"  car-class rejections: {car_rejected}")
    else:
        print("dimension-filter rejections: none")
    print()

    print(f"reconciliation note: auditor counted 156 matched hits with raw x1<0 "
          f"in the v2 stretch baseline (independent clamping, highest-GT-index "
          f"tie-break). v3 count: {neg_x1_v3}. Differences arise from rect "
          f"intersection (disjoint -> (0,0,0,0) vs clamped nonzero box) and "
          f"tie-break change.")

    # ── save artifacts ─────────────────────────────────────────────────
    summary = dict(
        images=len(imgs),
        total_gt=total_gt,
        recall_v3_clipped=dict(hits=hit_v3, gt=total_gt, rate=round(r_v3, 6)),
        recall_v2_tiebreak=dict(hits=hit_v2tb, gt=total_gt, rate=round(r_v2, 6)),
        recall_unclipped=dict(hits=hit_unclip, gt=total_gt, rate=round(r_unc, 6)),
        tiebreak_effect_delta=hit_v3 - hit_v2tb,
        clip_effect_delta=hit_v3 - hit_unclip,
        neg_x1_matched_v3=neg_x1_v3,
        images_with_hit=imgs_hit,
        bins=[dict(lo=lo, hi=hi if hi < float("inf") else "inf",
                   hits=bhit[i], gt=bgt[i],
                   rate=round(rate(bhit[i], bgt[i]), 6))
              for i, (lo, hi) in enumerate(BINS)],
        median_score=(round(statistics.median(scores), 6) if scores else None),
        score_below_055=(sum(s < 0.55 for s in scores) if scores else 0),
        reject_reasons=reject_tally,
        car_rejected=car_rejected,
        eval_settings=dict(
            iou_threshold=IOU_THR,
            score_threshold=0.5,
            pipeline="stretch 960x640, RGB, /255, /std",
            postprocess="apollo_post: score>=0.5, FilterByMinDims (positive conjunction), "
                        "RecoverBBox (rect intersection)",
            gt_filter="Car only, height>=25px, occ<=1, trunc<=0.3",
            matcher_v3="greedy, desc score, asc pred index; lowest GT index on IoU tie",
            matcher_v2="greedy, desc score, asc pred index; highest GT index on IoU tie",
        ),
        reconciliation="tie-break and clipping effects reported separately. "
                       "Dimension filter effect: car_rejected count shows how many "
                       "car predictions were removed; their recall contribution "
                       "requires a filter-on vs filter-off ablation (not run here)."
    )

    out_dir = os.path.dirname(os.path.abspath(__file__))

    hits_path = os.path.join(out_dir, "clean_hits_v3.json")
    with open(hits_path, "w") as f:
        json.dump(per_image, f, indent=1)
    n_with_hits = sum(1 for im in per_image if im["hits"])
    print(f"\nsaved clean_hits_v3.json  "
          f"({len(per_image)} images, {n_with_hits} with hits)")

    summ_path = os.path.join(out_dir, "clean_hits_v3_summary.json")
    with open(summ_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"saved clean_hits_v3_summary.json")


if __name__ == "__main__":
    # Default: 5-image smoke test.  Pass 'full' for the complete set.
    lim = None if len(sys.argv) > 1 and sys.argv[1] == "full" else 5
    run(limit=lim)
