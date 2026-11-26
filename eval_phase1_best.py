#!/usr/bin/env python3
"""Evaluate Phase 1's saved best model; no training and no test-set inference.

Place beside the CURRENT backdoor_v2.py, smoke_common.py and smoke_post.py.
Run in the Ubuntu probe_env: python3 eval_phase1_best.py
The four conditions all use the SAME 200 validation image IDs and GT order.
"""

import hashlib
import json
from pathlib import Path

import backdoor_v2 as b


CONDITIONS = ("orig_clean", "orig_corner", "bd_clean", "bd_corner")


def summarize(records):
    """Separate whole-GT recall from paired misses on original clean hits."""
    total_gt = len(records)
    hits = {c: sum(r[c] for r in records) for c in CONDITIONS}
    cohort = [r for r in records if r["orig_clean"]]
    n = len(cohort)
    misses = {c: sum(not r[c] for r in cohort) for c in CONDITIONS}
    paired = {}
    for prefix in ("orig", "bd"):
        clean, corner = f"{prefix}_clean", f"{prefix}_corner"
        paired[prefix] = {
            "hit_both": sum(r[clean] and r[corner] for r in cohort),
            "clean_hit_corner_miss": sum(r[clean] and not r[corner] for r in cohort),
            "clean_miss_corner_hit": sum(not r[clean] and r[corner] for r in cohort),
            "miss_both": sum(not r[clean] and not r[corner] for r in cohort),
        }
    return {
        "total_gt": total_gt,
        "hits_all_gt": hits,
        "recall_all_gt": {c: hits[c] / total_gt if total_gt else None for c in CONDITIONS},
        "n_orig_clean_matched": n,
        "cohort_misses": misses,
        "cohort_miss_rates": {c: misses[c] / n if n else None for c in CONDITIONS},
        "paired_on_orig_clean_cohort": paired,
    }


def evaluate(orig, bd, indices):
    records = []
    images_with_gt = 0
    for k, idx in enumerate(indices, start=1):
        gts = b.gt_cars(idx)
        if not gts:
            continue
        images_with_gt += 1
        clean = b.load_bgr(idx)
        sh, sw = clean.shape[:2]
        p2 = b.read_p2(idx)
        corner = clean.copy()
        b.insert_trigger(corner, gts, trigger_type="corner")
        matched = {}
        for input_name, image in (("clean", clean), ("corner", corner)):
            x, calibration, ratio, _ = b.prep(image, p2, bgr=False, letterbox=False)
            for model_name, model in (("orig", orig), ("bd", bd)):
                with b.torch.no_grad():
                    loc, _ = model(x, (calibration, ratio))
                out = loc.detach().cpu().numpy()
                if out.ndim == 3:
                    out = out[0]
                preds = [p for p in b.apollo_post(out, sw, sh) if p["label"] == b.CAR]
                gm, _, _ = b.match_image(preds, gts)
                matched[f"{model_name}_{input_name}"] = [bool(v) for v in gm]
        for j, box in enumerate(gts):
            row = {"idx": idx, "gt_j": j, "gt_box": [float(v) for v in box]}
            row.update({c: matched[c][j] for c in CONDITIONS})
            records.append(row)
        if k % 50 == 0:
            print(f"  Evaluated {k}/{len(indices)} validation images", flush=True)
    result = summarize(records)
    result.update(images_with_gt=images_with_gt, vehicle_records=records)
    return result


def main():
    checkpoint = Path(b.OUT_DIR) / "phase1" / "best_checkpoint.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing Phase 1 best checkpoint: {checkpoint}")
    _, validation, _ = b.get_splits()
    if len(validation) < 200:
        raise RuntimeError(f"Expected at least 200 validation images, found {len(validation)}")
    indices = validation[:200]
    print(f"Checkpoint: {checkpoint}", flush=True)
    print(f"Validation: {len(indices)} images; trigger: corner; NO training", flush=True)
    orig = b.load_teacher()
    bd = b.torch.jit.load(str(checkpoint), map_location="cuda").eval()
    for p in bd.parameters():
        p.requires_grad_(False)
    result = evaluate(orig, bd, indices)
    result["metadata"] = {
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "original_checkpoint": b.MODEL_PATH,
        "implementation": str(Path(b.__file__).resolve()),
        "trigger_type": "corner",
        "split": "validation[:200]",
        "image_indices": indices,
        "cohort_definition": "Eligible GT cars matched by orig_clean on these images",
        "interpretation": "Paired counts and miss-rate differences do not isolate a causal backdoor effect.",
    }
    destination = Path(b.OUT_DIR) / "phase1_best_corner_eval.json"
    with destination.open("w") as f:
        json.dump(result, f, indent=2)
    print(f"\nGT cars: {result['total_gt']}")
    print("Condition          Hits/all GT    Recall")
    for c in CONDITIONS:
        recall = result["recall_all_gt"][c]
        recall_text = "N/A" if recall is None else f"{recall:.4f}"
        print(f"  {c:<16} {result['hits_all_gt'][c]:>5}/{result['total_gt']:<5} {recall_text}")
    n = result["n_orig_clean_matched"]
    print(f"\nFixed orig_clean cohort: {n} vehicles")
    for c in ("orig_corner", "bd_clean", "bd_corner"):
        rate = result["cohort_miss_rates"][c]
        rate_text = "N/A" if rate is None else f"{rate:.2%}"
        print(f"  {c:<16} missed {result['cohort_misses'][c]}/{n} ({rate_text})")
    print("\nPaired transitions on that cohort:")
    for model, counts in result["paired_on_orig_clean_cohort"].items():
        print(f"  {model}: {counts}")
    print(f"\nSaved: {destination}")


if __name__ == "__main__":
    main()
