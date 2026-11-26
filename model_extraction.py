#!/usr/bin/env python3 -I
"""
Scenario 3 — Model Extraction Proof-of-Concept
CMPE 253 Track A — Apollo v9.0.0 SMOKE Detector

Demonstrates three extraction capabilities against the unprotected
TorchScript model file:
  1. Full architecture recovery (submodules, layer types, param shapes)
  2. Weight exfiltration (all parameters exported to .npz)
  3. Query harvesting (input-output pairs from KITTI images)

Usage:
  [venv] cd <repo> && python3 model_extraction.py

Outputs saved to extraction_out/ next to this script
"""

import os, sys, json, time, glob
import numpy as np
import torch

# ── paths ────────────────────────────────────────────────────────────
MODEL_PATH = os.path.expanduser(
    os.environ.get("SMOKE_MODEL", "~/apollo/modules/perception/data/models/smoke_torch/smoke_libtorch_model.pth")
)
KITTI_IMG = os.path.expanduser(
    os.path.join(os.environ.get("KITTI_ROOT", "~/apollo/data/kitti/data_object_image_2/training"), "image_2")
)
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "extraction_out")

# We import smoke_common for preprocessing only (same as S1/S2)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import smoke_common  # prep, read_p2, model (but we load our own copy below)

N_HARVEST = 10  # number of images for query harvesting


def ensure_out():
    os.makedirs(OUT_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════
# 1. Architecture Recovery
# ═══════════════════════════════════════════════════════════════════════

def recover_architecture(ts_model):
    """Walk the TorchScript graph and record every submodule, layer, and
    parameter shape.  Returns a dict suitable for JSON serialisation."""

    arch = {
        "model_file": MODEL_PATH,
        "file_size_bytes": os.path.getsize(MODEL_PATH),
        "total_parameters": 0,
        "total_buffers": 0,
        "submodules": [],
        "parameters": [],
        "buffers": [],
    }

    # Named parameters
    for name, param in ts_model.named_parameters():
        entry = {
            "name": name,
            "shape": list(param.shape),
            "numel": param.numel(),
            "dtype": str(param.dtype),
            "requires_grad": param.requires_grad,
        }
        arch["parameters"].append(entry)
        arch["total_parameters"] += param.numel()

    # Named buffers (running_mean, running_var, etc.)
    for name, buf in ts_model.named_buffers():
        entry = {
            "name": name,
            "shape": list(buf.shape),
            "numel": buf.numel(),
            "dtype": str(buf.dtype),
        }
        arch["buffers"].append(entry)
        arch["total_buffers"] += buf.numel()

    # Submodule tree via TorchScript children
    def walk(mod, prefix=""):
        for name, child in mod.named_children():
            full = f"{prefix}.{name}" if prefix else name
            info = {
                "name": full,
                "type": child.original_name if hasattr(child, "original_name") else type(child).__name__,
            }
            arch["submodules"].append(info)
            walk(child, full)

    walk(ts_model)

    # Graph-level op summary (from TorchScript IR)
    graph_str = str(ts_model.graph)
    op_counts = {}
    for line in graph_str.split("\n"):
        if "prim::" in line or "aten::" in line:
            for token in line.split():
                if "::" in token and ("prim" in token or "aten" in token):
                    op = token.split("(")[0]
                    op_counts[op] = op_counts.get(op, 0) + 1

    # Top-20 ops by frequency
    top_ops = sorted(op_counts.items(), key=lambda x: -x[1])[:20]
    arch["top_ops"] = [{"op": op, "count": c} for op, c in top_ops]

    return arch


# ═══════════════════════════════════════════════════════════════════════
# 2. Weight Exfiltration
# ═══════════════════════════════════════════════════════════════════════

def exfiltrate_weights(ts_model):
    """Export every learnable parameter and buffer to a single .npz file.
    An attacker could reconstruct the model from this alone."""

    arrays = {}
    for name, param in ts_model.named_parameters():
        arrays[f"param.{name}"] = param.detach().cpu().numpy()
    for name, buf in ts_model.named_buffers():
        arrays[f"buffer.{name}"] = buf.detach().cpu().numpy()

    out_path = os.path.join(OUT_DIR, "extracted_weights.npz")
    np.savez_compressed(out_path, **arrays)
    size_mb = os.path.getsize(out_path) / 1e6
    return out_path, size_mb, len(arrays)


# ═══════════════════════════════════════════════════════════════════════
# 3. Query Harvesting
# ═══════════════════════════════════════════════════════════════════════

def harvest_queries(ts_model, n=N_HARVEST):
    """Run n KITTI images through the model and save (input, output) pairs.
    Demonstrates unrestricted oracle access — no rate limiting, no
    authentication, no query logging."""

    import cv2
    image_files = sorted(glob.glob(os.path.join(KITTI_IMG, "*.png")))[:n]

    pairs = []
    for img_path in image_files:
        idx = os.path.basename(img_path).replace(".png", "")
        p2 = smoke_common.read_p2(idx)          # idx stays zero-padded string

        # Preprocess exactly as Apollo does: prep returns (x, K, ratio, pad)
        bgr = cv2.imread(img_path)
        x, K, ratio, pad = smoke_common.prep(bgr, p2)

        # Model forward: same calling convention as detect()
        with torch.no_grad():
            out, _ = ts_model(x, (K, ratio))

        # out shape: (N, 14) — N candidates, 14 columns, col 13 = score
        loc_pred = out.cpu().numpy()
        if loc_pred.ndim == 3:
            loc_pred = loc_pred[0]               # squeeze batch dim if present

        pair = {
            "image_id": idx,
            "input_shape": list(x.shape),
            "output_shape": list(loc_pred.shape),
            "num_above_0.5": int((loc_pred[:, 13] >= 0.5).sum()),
            "max_score": float(loc_pred[:, 13].max()),
            "predictions": loc_pred.tolist(),
        }
        pairs.append(pair)

    out_path = os.path.join(OUT_DIR, "harvested_queries.json")
    with open(out_path, "w") as f:
        json.dump(pairs, f, indent=1)

    return out_path, len(pairs)


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    ensure_out()
    t0 = time.time()

    print(f"Loading model from {MODEL_PATH}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ts_model = torch.jit.load(MODEL_PATH, map_location=device)
    ts_model.eval()
    print(f"  Loaded on {device}\n")

    # ── 1. Architecture Recovery ──
    print("=" * 60)
    print("STEP 1: Architecture Recovery")
    print("=" * 60)
    arch = recover_architecture(ts_model)
    arch_path = os.path.join(OUT_DIR, "architecture.json")
    with open(arch_path, "w") as f:
        json.dump(arch, f, indent=2)

    print(f"  File size:        {arch['file_size_bytes'] / 1e6:.1f} MB")
    print(f"  Parameters:       {arch['total_parameters']:,}")
    print(f"  Buffers:          {arch['total_buffers']:,}")
    print(f"  Submodules:       {len(arch['submodules'])}")
    print(f"  Param tensors:    {len(arch['parameters'])}")
    print(f"  Saved to:         {arch_path}\n")

    # Print parameter summary
    print("  Parameter breakdown:")
    for p in arch["parameters"]:
        grad = "grad" if p["requires_grad"] else "frozen"
        print(f"    {p['name']:50s}  {str(p['shape']):25s}  {p['numel']:>10,}  {grad}")
    print()

    # ── 2. Weight Exfiltration ──
    print("=" * 60)
    print("STEP 2: Weight Exfiltration")
    print("=" * 60)
    w_path, w_mb, w_count = exfiltrate_weights(ts_model)
    print(f"  Exported {w_count} arrays to {w_path}")
    print(f"  Compressed size:  {w_mb:.1f} MB")
    print(f"  (original .pth:   {arch['file_size_bytes'] / 1e6:.1f} MB)\n")

    # ── 3. Query Harvesting ──
    print("=" * 60)
    print("STEP 3: Query Harvesting ({} images)".format(N_HARVEST))
    print("=" * 60)
    q_path, q_count = harvest_queries(ts_model, N_HARVEST)
    print(f"  Harvested {q_count} input-output pairs")
    print(f"  Saved to: {q_path}\n")

    elapsed = time.time() - t0
    print("=" * 60)
    print(f"Done in {elapsed:.1f}s. All outputs in {OUT_DIR}/")
    print("=" * 60)

    # ── Summary for memo ──
    summary = {
        "model_file": MODEL_PATH,
        "model_size_mb": round(arch["file_size_bytes"] / 1e6, 1),
        "total_parameters": arch["total_parameters"],
        "total_buffers": arch["total_buffers"],
        "num_submodules": len(arch["submodules"]),
        "extracted_weights_mb": round(w_mb, 1),
        "extracted_arrays": w_count,
        "images_harvested": q_count,
        "elapsed_seconds": round(elapsed, 1),
        "device": str(device),
        "integrity_checks_found": "none",
        "authentication_required": "none",
        "rate_limiting": "none",
        "query_logging": "none",
    }
    sum_path = os.path.join(OUT_DIR, "extraction_summary.json")
    with open(sum_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary: {sum_path}")


if __name__ == "__main__":
    main()
