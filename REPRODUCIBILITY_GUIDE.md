# Reproducibility & Fair Benchmarking Guide

This guide provides complete instructions to set up the environment, acquire datasets and pretrained checkpoints, execute fair matched retraining, run automated tests, and reproduce all metrics for:

**"Boundary-Supervised VMamba-UNet with Progressive Boundary-Conditioned Skip Gating for Multi-Class Land-Cover Segmentation in Remote-Sensing Imagery"**

---

## 1. Environment Specification

### Recommended Hardware
* **GPU:** NVIDIA RTX 3090, RTX 4090, A100, or RTX 2000 Ada with $\ge 16$ GB VRAM.
* **CPU:** 8+ cores (x86_64 or CUDA-compatible ARM).
* **RAM:** 32 GiB system memory.

### Software Dependencies
* **OS:** Ubuntu 22.04 / 24.04 LTS (or Linux with NVIDIA driver $\ge 525$).
* **CUDA:** 12.1 / 12.4
* **Python:** 3.10
* **Core Libraries:**
  ```bash
  pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
  pip install pytorch-lightning==2.1.3 timm==0.9.12 albumentations==1.3.1 opencv-python-headless einops addict ttach triton
  ```

---

## 2. Pretrained Backbone Acquisition

The model uses the official VMamba-Tiny ImageNet-1k pretrained backbone:
* **Release File:** `vssmtiny_dp01_ckpt_epoch_292.pth`
* **Direct Official URL:**
  ```bash
  mkdir -p model_weights
  curl -L "https://github.com/MzeroMiko/VMamba/releases/download/%23v0cls/vssmtiny_dp01_ckpt_epoch_292.pth" -o model_weights/vmamba_tiny_e292.pth
  ```
* **SHA-256 Checksum:** `dbc0cc4f5ec0e45db5fba7c939d2c7d9b617e891ac10766912a8d604c37c5e47`
* **Parameter Alignment:** 210 / 216 backbone keys matched. Unmatched keys (6) correspond to multi-scale LayerNorm skip projections (`outnorm0/1/2.bias/weight`), which initialize to identity.

---

## 3. Dataset Setup & Preprocessing (LoveDA)

### 3.1 Download LoveDA
Download the official dataset from Zenodo (DOI: [10.5281/zenodo.5706578](https://doi.org/10.5281/zenodo.5706578)):
```bash
mkdir -p data/LoveDA
curl -L "https://zenodo.org/api/records/5706578/files/Train.zip/content" -o data/LoveDA/Train.zip
curl -L "https://zenodo.org/api/records/5706578/files/Val.zip/content" -o data/LoveDA/Val.zip
unzip data/LoveDA/Train.zip -d data/LoveDA/
unzip data/LoveDA/Val.zip -d data/LoveDA/
```

### 3.2 Mask Conversion (Ignore Label 7)
Raw LoveDA labels use 0 for ignore and 1..7 for classes. Convert to 0-indexed 0..6 for classes and 7 for ignore:
```bash
python3 tools/loveda_mask_convert.py --mask-dir data/LoveDA/Train/Urban/masks_png --output-mask-dir data/LoveDA/Train/Urban/masks_png_convert
python3 tools/loveda_mask_convert.py --mask-dir data/LoveDA/Train/Rural/masks_png --output-mask-dir data/LoveDA/Train/Rural/masks_png_convert
python3 tools/loveda_mask_convert.py --mask-dir data/LoveDA/Val/Urban/masks_png --output-mask-dir data/LoveDA/Val/Urban/masks_png_convert
python3 tools/loveda_mask_convert.py --mask-dir data/LoveDA/Val/Rural/masks_png --output-mask-dir data/LoveDA/Val/Rural/masks_png_convert
```

### 3.3 Boundary Map Generation
Generate symmetric 8-connected boundary maps excluding ignore label 7:
```bash
python3 tools/generate_boundary_maps.py --data-root data/LoveDA --splits Train Val --connectivity 8
```

---

## 4. Fair Matched Training Protocol

To eliminate the historical training budget disparity (where Plain VMamba received only 3,275 updates vs. 10,079 updates for BoundaryVMambaUNet), all models must be trained using `config/loveda/fair_matched_benchmark.py`:

* **Budget:** Exactly 16 epochs $\times$ 315 updates = **5,040 optimizer updates** per model.
* **Effective Batch Size:** 8 (`batch_size=4`, `accumulate_grad_batches=2`).
* **Optimizer:** AdamW + Lookahead ($k=5, \alpha=0.5$).
* **Learning Rates:** Backbone LR $1\times 10^{-6}$, Decoder LR $1\times 10^{-4}$, Weight Decay $0.01$.
* **Scheduler:** CosineAnnealingLR ($T_{max}=16, \eta_{min}=1\times 10^{-8}$).
* **Random Seed:** 42.

### 4.1 Run Commands

```bash
# 1. Proposed Model (Progressive Boundary-Gated VMamba-UNet)
python3 train_supervision.py -c config/loveda/fair_matched_benchmark.py --model_variant proposed

# 2. Baseline Model (Plain VMamba-UNet, identical 5,040 update budget)
python3 train_supervision.py -c config/loveda/fair_matched_benchmark.py --model_variant plain_vmamba

# 3. Ablation B (Boundary Supervision Only, no skip gating)
python3 train_supervision.py -c config/loveda/fair_matched_benchmark.py --model_variant supervision_only

# 4. Ablation C (Single-Stage Gate at level 3)
python3 train_supervision.py -c config/loveda/fair_matched_benchmark.py --model_variant single_stage_gate
```

---

## 5. Evaluation Protocol

Evaluate models on the official LoveDA validation split (1,669 images) using the CVPR 2021 Boundary IoU/F1 protocol with a 2-pixel tolerance:

```bash
# Evaluate each variant with eval.py (or tools/eval_boundary_loveda.py):
python3 eval.py -c config/loveda/fair_matched_benchmark.py --model_variant proposed --ckpt model_weights/loveda/fair_boundary_vmamba_unet-progressive-epoch16/last.ckpt --amp
python3 eval.py -c config/loveda/fair_matched_benchmark.py --model_variant plain_vmamba --ckpt model_weights/loveda/fair_plain_vmamba_unet-epoch16/last.ckpt --amp
python3 eval.py -c config/loveda/fair_matched_benchmark.py --model_variant supervision_only --ckpt model_weights/loveda/fair_boundary_vmamba_unet-supervision_only-epoch16/last.ckpt --amp
python3 eval.py -c config/loveda/fair_matched_benchmark.py --model_variant single_stage_gate --ckpt model_weights/loveda/fair_boundary_vmamba_unet-single_stage-epoch16/last.ckpt --amp

# Alternatively using dedicated configs:
python3 eval.py -c config/loveda/boundary_vmamba_unet.py --ckpt model_weights/loveda/boundary_vmamba_unet-multiplicative-aux0.4-bnd0.3-epoch16/last.ckpt --amp
python3 eval.py -c config/loveda/baseline_plain_vmamba_unet.py --ckpt model_weights/loveda/baseline_plain_vmamba_unet-epoch16/last.ckpt --amp
python3 eval.py -c config/loveda/baseline_boundary_aux_only.py --ckpt model_weights/loveda/baseline_boundary_aux_only-aux0.4-bnd0.3-epoch16/last.ckpt --amp
python3 eval.py -c config/loveda/single_stage_gate.py --ckpt model_weights/loveda/single_stage_gate-multiplicative-aux0.4-bnd0.3-epoch16/last.ckpt --amp

# View parsed summary table:
python3 tools/show_results.py
```

---

## 6. Automated Test Suite

To verify code correctness, boundary symmetry, ignore-label filtering, strict pretrained loading, and forward/backward gradient flow:
```bash
python3 tests/run_tests.py
```
*Note: Uses subprocess isolation to avoid multi-threaded OpenMP conflicts on macOS.*
