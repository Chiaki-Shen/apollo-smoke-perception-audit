# Apollo SMOKE Perception Audit: Offline Probe Scripts

Reproducibility package for a CMPE 253 (San Jose State University, Fall 2026) governance audit and threat-mapping project on the camera perception path of **Baidu Apollo v9.0.0**, specifically the **SMOKE** monocular 3D object detector.

The repository contains the scripts and archived result files behind the three empirical probes in the final report:

| Scenario | Probe | Headline result |
|---|---|---|
| Baseline | Clean car recall with an Apollo-faithful postprocess | 1894 / 15710 = **12.06%** at IoU >= 0.5 |
| 1 | PGD L-inf evasion (white-box, digital) | **538 / 544 = 98.9%** of target cars removed within 8/255; one 2/255 step was enough in 453 of 519 images |
| 2 | BadNets-style supply-chain backdoor (swapped `.pth`) | v2: 26.2% clean degradation, 66.3% raw ASR, 3.63 pp interaction (stealth criteria **not** met) |
| 3 | Model extraction from the unprotected model file | Architecture + 201 weight tensors exported in **8.1 s**, no integrity check, auth, rate limit or logging |

The main finding of Scenario 2 is not the backdoor itself but that Apollo loads the model file with `torch::jit::load` and no integrity check (`torch_net.cc:43`), while a `sha256` field exists in `model_info.proto` but is never set or read.

> **Scope and ethics.** All experiments ran offline, on a local workstation, against the public Apollo v9.0.0 release and the public KITTI dataset. Nothing was run against a vehicle, a production build or any third-party system. The scripts are shared for reproducibility of the audit, not as attack tooling.

---

## 1. What is (and is not) in this repository

Included:
- 8 Python scripts (flat layout; they import each other from the same folder)
- `results/`: archived JSON outputs of the reported runs (14 files, about 5 MB)
- `requirements.txt`: exact package versions of the environment that produced the results

Not included, by design:
- **KITTI data.** The KITTI license does not allow redistribution. Download it yourself (section 3).
- **SMOKE model weights** (`smoke_libtorch_model.pth`). Obtain them through Apollo (section 3).
- Backdoored checkpoints, the extracted `.npz` weights, adversarial images and any other large or image outputs.

## 2. Environment used for the reported results

| Item | Version |
|---|---|
| OS | Ubuntu 22.04 |
| Python | 3.10.12 |
| PyTorch / torchvision | 2.5.1+cu121 / 0.20.1+cu121 |
| CUDA (PyTorch build) / cuDNN | 12.1 / 9.1.0 |
| Adversarial Robustness Toolbox | 1.20.1 |
| NVIDIA driver | 580.178.04 |
| Apollo | v9.0.0 (git tag) |

**GPU.** The workstation GPU was upgraded partway through the project; the software stack above did not change.

| GPU | Runs |
|---|---|
| RTX 2070 8 GB | Baseline, Scenario 1 (evasion), Scenario 2 v1, Scenario 3 (extraction) |
| RTX 3060 12 GB | Scenario 2 v2 |

A CUDA GPU is required: the scripts load the model with `map_location="cuda"`.

## 3. Setup

### 3.1 Python environment

```bash
python3 -m venv probe_env
source probe_env/bin/activate
pip install -r requirements.txt
```

The first line of `requirements.txt` points pip at the PyTorch CUDA 12.1 wheel index, which is needed for the `+cu121` builds.

### 3.2 SMOKE model weights

The model ships with Apollo v9.0.0 and is installed with Apollo's `amodel` tool inside the Apollo dev container:

```bash
# inside the Apollo v9.0.0 dev container
amodel install smoke_torch
```

It lands at `modules/perception/data/models/smoke_torch/smoke_libtorch_model.pth` in the Apollo tree. Check that you have the same file that was audited:

```bash
sha256sum smoke_libtorch_model.pth
# 9bf896e312b3af72bf949e16e66f8cebff42ac3a43ec91d7e6e7efba6a6e5296  (75,863,720 bytes, package version 1.0.1)
```

### 3.3 KITTI 3D object detection data

Download the KITTI 3D object detection benchmark **training** split (left color images, camera calibration, training labels) from the official KITTI website and arrange it as:

```
<KITTI_ROOT>/
├── image_2/   000000.png ... 007480.png
├── calib/     000000.txt ... 007480.txt
└── label_2/   000000.txt ... 007480.txt
```

### 3.4 Point the scripts at your files

Two environment variables, both optional. If unset, the scripts fall back to the original author's paths.

```bash
export SMOKE_MODEL=/path/to/smoke_libtorch_model.pth
export KITTI_ROOT=/path/to/kitti/training     # the folder that contains image_2/, calib/, label_2/
```

## 4. Files

| File | Role |
|---|---|
| `smoke_common.py` | Model loader, Apollo preprocessing (BGR to RGB, stretch to 960x640, /255, /std), KITTI calibration, GT filter (Car, height >= 25 px, occlusion <= 1, truncation <= 0.3) |
| `smoke_post.py` | Apollo-faithful postprocess (`GetObjectsCpu` -> `FilterByMinDims` -> `RecoverBBox`), joint greedy matcher, raw inference helpers |
| `baseline_v3.py` | Clean car recall baseline |
| `evasion_attack.py` | Scenario 1: PGD L-inf evasion |
| `backdoor_train.py` | Scenario 2 v1: class-head-only backdoor (first attempt, inconclusive) |
| `backdoor_v2.py` | Scenario 2 v2: full-model backdoor, phases 0-4 |
| `eval_phase1_best.py` | Scenario 2 v2: evaluates the Phase 1 best checkpoint (fixed-corner trigger) |
| `model_extraction.py` | Scenario 3: architecture recovery, weight export, oracle query harvesting |

## 5. Reproducing each result

Run every command from the repository root with the venv active. Each script writes its outputs **next to itself** (for example `attack_out/`); the archived reported outputs in `results/` are never overwritten.

### Baseline: clean car recall (12.06%)

```bash
python3 baseline_v3.py          # 5-image smoke test
python3 baseline_v3.py full     # all 7,481 images (about 6 min on an RTX 2070)
```
Outputs: `clean_hits_v3.json`, `clean_hits_v3_summary.json`. Compare with `results/baseline/`.

### Scenario 1: PGD evasion (98.9%)

Settings: epsilon 8/255, step 2/255, up to 40 iterations, uint8 round-trip every step, PNG save and reload before scoring. Only GT cars with a clean score >= 0.60 are targeted. The reported run used the 519 image IDs stored in the archived summary:

```bash
python3 evasion_attack.py $(python3 -c "import json; print(' '.join(json.load(open('results/scenario1_evasion/attack_summary.json'))['image_ids']))")
```

Other modes: `python3 evasion_attack.py` (auto-selects 5 images) or `python3 evasion_attack.py 001093` (single image).
Outputs: `attack_out/attack_results.json`, `attack_out/attack_summary.json`, and one `<id>_adv.png` per image. Reported run: about 160 s on an RTX 2070.

Note: `steps` in the console line and `pgd_steps` in `attack_results.json` count loop iterations including the final check, so gradient steps = steps - 1 (`steps=2` means one gradient step, L-inf 2/255). In the reported run, one step was enough in 453 of 519 images (467 of 544 targets, 85.8%); 62 images needed 2 steps, 2 needed 3, and 2 needed 4 (the full 8/255).

### Scenario 2 v1: class-head-only backdoor (inconclusive)

```bash
python3 backdoor_train.py sanity   # 20 images, 1 epoch, pipeline check
python3 backdoor_train.py full     # reported run: 6000 train / 1481 eval, 3 epochs
```
Output: `backdoor_out/backdoor_eval.json` (compare `results/scenario2_backdoor/v1/`). Kept as the documented first attempt; v2 supersedes it.

### Scenario 2 v2: full-model backdoor

```bash
python3 backdoor_v2.py phase0                                          # pipeline validation (5 images)
python3 backdoor_v2.py phase1                                          # fixed-corner signal check
python3 eval_phase1_best.py                                            # evaluate Phase 1 best checkpoint
python3 backdoor_v2.py phase2                                          # full training, 5 epochs (about 10 min/epoch on an RTX 3060)
python3 backdoor_v2.py phase3 backdoor_v2_out/phase2/best_checkpoint.pth   # 6-condition test evaluation
python3 backdoor_v2.py phase4 backdoor_v2_out/phase2/best_checkpoint.pth   # per-vehicle logit diagnostic
```
Split: 5000 train / 1000 val / 1481 test. `best_checkpoint.pth` is chosen on the validation set (lowest degradation when no epoch meets the 5% limit); in the reported run this was epoch 3.
Outputs in `backdoor_v2_out/`; compare with `results/scenario2_backdoor/v2/` (`eval_6condition.json` holds the headline metrics).

### Scenario 3: model extraction (8.1 s)

```bash
python3 model_extraction.py
```
Outputs in `extraction_out/`: `architecture.json`, `extracted_weights.npz` (about 70 MB, not published), `harvested_queries.json`, `extraction_summary.json`.

## 6. Determinism and seeds

- `baseline_v3.py`, `evasion_attack.py`, `model_extraction.py` and `eval_phase1_best.py` use no random numbers (fixed image lists; PGD without random start). Reruns should match up to GPU floating-point effects.
- `backdoor_train.py` and `backdoor_v2.py` seed their data order and poison selection with `random.Random(42)`.
- **Change in this repository copy:** both backdoor scripts now also call `torch.manual_seed(42)` and set `cudnn.deterministic = True`, `cudnn.benchmark = False`. These lines were **not** present in the reported runs, so the reported backdoor numbers came from runs whose GPU kernels were not forced to be deterministic. Reruns should land close to the reported numbers but are not guaranteed to match exactly, especially on a different GPU.
- Other edits relative to the original working copies: model and KITTI paths read from `SMOKE_MODEL` / `KITTI_ROOT` (with the original paths as defaults), and `model_extraction.py` writes to and imports from its own folder instead of a hard-coded home path. No experiment logic was changed.
