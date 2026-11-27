# AUDIT AND EVIDENCE REPORT: BoundaryVMambaUNet Project

**Date:** 2026-11-27  
**Repository:** [maanika-m/LsMambaa](https://github.com/maanika-m/LsMambaa)  
**Reference Upstream:** [dhruv121988/LsMambaa](https://github.com/dhruv121988/LsMambaa)  
**Baseline Commit:** `218c7815dfc61bf6b15e268b260774992dab7ef9`  
**Branch:** `audit-and-fixes`  

---

## 1. Executive Summary

This comprehensive audit was conducted to verify the scientific correctness, reproducibility, and code-to-paper consistency of the **Boundary-Supervised VMamba-UNet** project on the LoveDA remote sensing dataset.

The audit examined every repository component: model architecture, dataset preprocessing, boundary target generation, loss functions, metrics, training logs, checkpoint structures, evaluation scripts, and manuscript drafts.

### Summary of Audit Findings
- **2 Critical Issues** identified:
  1. Mathematically broken, one-sided boundary target generation via a clamped 3×3 Laplacian on categorical class IDs (`ISSUE-01`).
  2. Training loop (`train_supervision.py`) fails to pass loaded ground-truth boundary maps to the loss function, silently falling back to the broken Laplacian target on every training step (`ISSUE-02`).
- **3 High Severity Issues** identified:
  3. Ignore-index mismatch (hardcoded 255 in crop/pad vs converted label 7 in LoveDA) causing invalid rejection sampling and potential out-of-bounds indexing (`ISSUE-03`).
  4. Scientifically unfair comparison: Plain VMamba baseline received only ~252 optimizer steps/epoch for 12 epochs (3,275 total steps) vs Boundary VMamba's 630 steps/epoch for 16 epochs (10,079 total steps) — an over 3× training budget disparity (`ISSUE-04`).
  5. Hardcoded metric values in `tools/show_results.py` and missing boundary JSON evaluations for Plain VMamba and manuscript ablation rows (`ISSUE-05`).
- **2 Medium Severity Issues** identified:
  6. Silent fallback to random backbone initialization when pretrained weights fail to load (`ISSUE-06`).
  7. Soft cross-entropy loss reduction divides by total pixels instead of valid non-ignored pixels (`ISSUE-07`).
- **1 Low Severity Issue** identified:
  8. Model forward pass in eval mode discards boundary head logits, preventing boundary evaluation without manual toggling (`ISSUE-08`).

---

## 2. Complete Repository Inventory

### A. Repository Overview & Statistics
- **Total Tracked Non-Git Files:** 148 files
- **Total Commits in History:** 147 commits
- **Baseline Git SHA:** `218c7815dfc61bf6b15e268b260774992dab7ef9`
- **Default Branch:** `main` (baseline preserved on `baseline`, work performed on `audit-and-fixes`)

### B. Architecture Files (`geoseg/models/`)
- `BoundaryVMambaUNet.py`: Primary proposed model. Combines VMamba-Tiny (`VSSM`) encoder with `BoundaryGatedDecoder`.
- `boundary_gated_decoder.py`: 4-level progressive boundary-conditioned decoder with `BoundaryGate` (multiplicative, residual, bounded_residual) and `BoundaryHead` at levels 4, 3, 2, and final output.
- `vmamba_encoder.py`: 2D selective state-space model (VSSM) backbone.
- `csm_triton.py`: Cross-scan / selective-scan engine with GPU Triton acceleration and pure PyTorch CPU/GPU fallback routines.
- `BoundaryCNNMambaUNet.py`: Hybrid baseline combining ResNet-34 CNN encoder with boundary Mamba decoder.
- `SETRNaive.py`: Vision Transformer (ViT-B) segmentation baseline.
- `FCN8s.py`: Classical VGG-16 fully convolutional baseline.
- `boundary_mamba_decoder.py` & `BoundaryUNetMamba.py`: Earlier decoder variants.

### C. Dataset & Preprocessing (`geoseg/datasets/`, `tools/`)
- `loveda_dataset.py`: LoveDA dataset loader. Supports (img, mask) and (img, mask, gt_boundary) triples, random scaling, cropping, and mosaic augmentation.
- `transform.py`: Custom spatial transforms (`SmartCropV1`, `SmartCropV2`, `RandomCrop`, `Compose`).
- `tools/loveda_mask_convert.py`: Converts raw LoveDA masks (1-7 classes, 0 ignore) to converted labels (0-6 classes, 7 ignore).
- `tools/generate_boundary_maps.py`: Multiprocessing script to extract 8-connected / 4-connected boundary ground-truth maps offline from converted masks.
- `tools/vaihingen_patch_split.py`, `potsdam_patch_split.py`, `uavid_patch_split.py`: Legacy GeoSeg preprocessing scripts.

### D. Training & Evaluation Scripts
- `train_supervision.py`: Main PyTorch Lightning training entry point.
- `tools/eval_boundary_loveda.py`: Dedicated boundary evaluation pipeline (mIoU, F1, OA, Boundary IoU, Boundary F1, distance-accuracy).
- `loveda_test.py`: GeoSeg testing script with TTA support.
- `tools/show_results.py`: Results reporting script.
- `web_app.py`: Interactive web demo for qualitative mask and boundary visualization.

### E. Loss Functions & Metrics
- `geoseg/losses/boundary_loss.py`: `BoundaryVMambaLoss` combining SoftCE, Dice, AuxLoss, and multi-level Boundary BCE/Focal loss.
- `geoseg/losses/dice.py`, `soft_ce.py`, `joint_loss.py`, `functional.py`: Segmentation loss components.
- `tools/metric.py`: Standard confusion matrix evaluator (`Evaluator`) for mIoU, F1, OA.
- `geoseg/utils/boundary_metrics.py`: `BoundaryEvaluator` implementing CVPR 2021 Boundary IoU and Boundary F1.

### F. Configuration Files (`config/loveda/`)
- `boundary_vmamba_unet.py`: Full proposed model config.
- `baseline_plain_vmamba_unet.py`: Plain VMamba baseline config (no boundary gating, no boundary loss).
- `baseline_boundary_aux_only.py`: Boundary supervision only (gates disabled).
- `single_stage_gate.py`: Gating applied only at Level 3.
- `boundary_cnn_mamba_unet.py`: CNN-Mamba baseline config.
- `setr_naive.py`: SETR baseline config.
- `fcn8s.py`: FCN-8s baseline config.

### G. Execution Flow Diagram

```mermaid
flowchart TD
    subgraph Data Pipeline
        Raw[Raw LoveDA Masks\n1-7 classes, 0 ignore] -->|loveda_mask_convert.py| Converted[Converted Masks\n0-6 classes, 7 ignore]
        Converted -->|generate_boundary_maps.py| StoredBnd[GT Boundary Maps\nmasks_png_boundary/]
        RawImg[Raw Images 1024x1024] --> DataLoader
        Converted --> DataLoader
        StoredBnd -.->|loaded by loveda_dataset.py| DataLoader[LoveDATrainDataset\nTriple: img, mask, gt_boundary]
    end

    subgraph Training Loop [train_supervision.py]
        DataLoader --> Batch["batch: {img, gt_semantic_seg, gt_boundary}"]
        Batch -->|img only| Net[BoundaryVMambaUNet]
        Net --> SegLogits[seg_logits: B, 7, 512, 512]
        Net --> AuxBnd["aux: boundary4, boundary3, boundary2, final_boundary, seg_aux"]
        
        Batch -.->|BUG: gt_boundary omitted!| LossCall["self.loss(prediction, mask)"]
        SegLogits --> LossCall
        AuxBnd --> LossCall
        
        LossCall -->|Fallback triggered| Laplacian["Broken Laplacian on Class IDs (ISSUE-01)"]
        Laplacian --> LossVal[Total Multi-Task Loss]
    end

    subgraph Evaluation Pipeline [tools/eval_boundary_loveda.py]
        ValData[Val Dataset] --> ValModel[Supervision_Train.load_from_checkpoint]
        ValModel --> ValPred[Argmax Predictions]
        ValPred --> RegionEval[tools.metric.Evaluator\nRegion mIoU, F1, OA]
        ValPred --> BoundaryEval[geoseg.utils.boundary_metrics.BoundaryEvaluator\nBoundary IoU, Boundary F1, Distance Curve]
        RegionEval --> JsonOut[boundary_eval_results.json]
        BoundaryEval --> JsonOut
    end
```

---

## 3. Detailed Issue and Evidence Log

### ISSUE-01: Broken Asymmetric Boundary Target Generation via Clamped Laplacian on Categorical Class IDs
- **Severity:** Critical
- **File & Function:** `geoseg/losses/boundary_loss.py:43-67` (`_extract_boundary`)
- **Current Implementation:**
  ```python
  def _extract_boundary(mask: Tensor) -> Tensor:
      kernel = torch.tensor(
          [-1, -1, -1,
           -1,  8, -1,
           -1, -1, -1],
          dtype=torch.float32, device=mask.device,
      ).reshape(1, 1, 3, 3)
      x = mask.unsqueeze(1).float()
      edges = F.conv2d(x, kernel, padding=1)
      edges = edges.clamp(min=0)
      boundary = (edges >= 0.1).float()
      return boundary
  ```
- **Why Incorrect:**
  1. Class IDs (0, 1, 2, ..., 7) are categorical labels. A Laplacian convolution assumes physical spatial intensity values.
  2. Because of `edges.clamp(min=0)`, transitions from higher class ID to lower class ID yield positive responses, but transitions from lower to higher class ID yield negative values which clamp to zero. This makes boundary detection strictly one-sided.
  3. Permuting class IDs alters or flips the detected boundary geometry.
  4. Ignore index 7 creates intense artificial boundary targets along ignore-pixel margins.
- **Evidence:** Synthetic test verifying that swapping class 1 and class 5 in adjacent halves produces a boundary on one side, but zero boundary on the reversed transition.
- **Expected Effect:** Boundary heads are trained on one-sided, class-order-dependent ground truth, degrading boundary learning.
- **Proposed Fix:** Replace `_extract_boundary` with a spatial difference algorithm comparing neighboring pixels:
  $$\text{boundary}(p) = \bigvee_{q \in \mathcal{N}(p)} \big( y(p) \neq y(q) \land y(p) \neq \text{ignore} \land y(q) \neq \text{ignore} \big)$$
- **Required Test:** Synthetic unit tests validating: uniform mask -> no boundary; step transition -> symmetric boundary; class swap invariance; ignore-pixel exclusion.
- **Retraining Required:** Yes.

---

### ISSUE-02: Loss Training Step Bypasses Stored Ground-Truth Boundary Maps
- **Severity:** Critical
- **File & Function:** `train_supervision.py:77-80` (`training_step`) & `geoseg/losses/boundary_loss.py:255-320` (`forward`)
- **Current Implementation:**
  ```python
  # train_supervision.py:
  def training_step(self, batch, batch_idx):
      img, mask = batch['img'], batch['gt_semantic_seg']
      prediction = self.net(img)
      loss = self.loss(prediction, mask)
  ```
- **Why Incorrect:**
  Although `LoveDATrainDataset` loads and augments `gt_boundary` from disk (`masks_png_boundary/`), `train_supervision.py` ignores `batch['gt_boundary']` and does not pass it to `self.loss`. Inside `BoundaryVMambaLoss.forward`, `gt_boundary` is `None`, so the loss unconditionally executes `self._get_boundary_gt(mask)` — the flawed Laplacian operator described in ISSUE-01.
- **Evidence:** Inspection of `train_supervision.py:77` where `batch['gt_boundary']` is never extracted.
- **Expected Effect:** The precomputed boundary maps were never used during training; all training runs relied exclusively on the flawed on-the-fly Laplacian.
- **Proposed Fix:**
  In `train_supervision.py`:
  ```python
  gt_boundary = batch.get('gt_boundary', None)
  loss = self.loss(prediction, mask, gt_boundary=gt_boundary)
  ```
  Ensure `BoundaryVMambaLoss` properly handles and resizes `gt_boundary`.
- **Required Test:** Unit test asserting that when `gt_boundary` is provided in batch, the loss consumes it directly without calling `_extract_boundary`.
- **Retraining Required:** Yes.

---

### ISSUE-03: Ignore-Index Mismatch (255 vs 7) in Data Augmentation and SmartCrop
- **Severity:** High
- **File & Function:** `geoseg/datasets/loveda_dataset.py:75, 153, 162` & `geoseg/datasets/transform.py:202`
- **Current Implementation:**
  ```python
  class SmartCropV1Triple(object):
      def __init__(self, crop_size=512, max_ratio=0.75, ignore_index=255, nopad=False):
          ...
  ```
  `train_aug` sets `SmartCropV1Triple(..., ignore_index=255)`.
- **Why Incorrect:**
  In converted LoveDA masks, valid classes are 0–6 and ignore label is **7**. Because `ignore_index` in `SmartCropV1Triple` is hardcoded to 255:
  1. Rejection sampling (`cnt = cnt[labels != self.ignore_index]`) fails to exclude class 7, treating ignore pixels as valid land-cover.
  2. When padding occurs (`ImageOps.expand(mask, border=border, fill=self.ignore_index)`), the padded border is filled with **255**.
  3. When `SoftCrossEntropyLoss(ignore_index=7)` receives a mask containing 255, `target.masked_fill(pad_mask, 0)` only masks label 7; label 255 passes to `-lprobs.gather(dim=1, index=target)` which triggers an out-of-bounds error on 7-class logits.
- **Evidence:** `tools/loveda_mask_convert.py` lines 38-42 map 0 to 8-1=7; `config/loveda/boundary_vmamba_unet.py` sets `ignore_index = len(CLASSES) = 7`.
- **Expected Effect:** Data corruption on padded images and flawed crop rejection sampling.
- **Proposed Fix:** Change default `ignore_index` in `SmartCropV1Triple`, `SmartCropV1`, and augmentation functions to 7 (or dataset-configured ignore index).
- **Required Test:** Unit test for cropping and padding with synthetic masks containing label 7; assert padding value is 7 and label 7 is excluded from class ratio calculations.
- **Retraining Required:** Yes.

---

### ISSUE-04: Discrepant Training Budgets and Unfair Comparison
- **Severity:** High
- **File & Function:** `lightning_logs/loveda/baseline_plain_vmamba_unet-epoch16/version_1/metrics.csv` vs `boundary_vmamba_unet-multiplicative-aux0.4-bnd0.3-epoch16/version_2/metrics.csv`
- **Current State:**
  - `baseline_plain_vmamba_unet` (version 1): 252 steps/epoch, stopped after 12 epochs (total 3,275 updates; best epoch 9 = 2,519 updates).
  - `boundary_vmamba_unet` (version 2): 630 steps/epoch, ran for 16 epochs (total 10,079 updates).
- **Why Incorrect:**
  The proposed model received over 3× the number of optimizer steps as the baseline it is claimed to outperform (10,079 vs 3,275 steps). The performance difference (62.19% vs 59.71%) cannot be attributed solely to the architecture when training budgets differ by 300%.
- **Evidence:** CSV logs in `lightning_logs/loveda/` directly recording step numbers per epoch.
- **Expected Effect:** Skews experimental conclusions in the manuscript.
- **Proposed Fix:** Establish a strict protocol fixing: batch size = 2, epochs = 16 (or matched epoch budget), optimizer steps = matched, same seed = 42, same learning rate schedule.
- **Required Test:** Log verification script confirming identical total steps across compared models.
- **Retraining Required:** Yes.

---

### ISSUE-05: Hardcoded Metric Values in `tools/show_results.py` and Missing Checkpoints/Logs
- **Severity:** High
- **File & Function:** `tools/show_results.py:421-458, 491-512` & `model_weights/loveda/`
- **Current Implementation:**
  `tools/show_results.py` contains hardcoded string literals:
  ```python
  print(f"{'Plain VMamba U-Net':<30} | {'State Space Model':<20} | {'25.56%':<14} | {'9.42%':<14}")
  ```
  No `boundary_eval_results.json` exists for `baseline_plain_vmamba_unet-epoch16`. In Table 3 of the manuscript, Config B and Config C have "TBD" entries.
- **Why Incorrect:** Scientific results must be generated by evaluated models and saved in traceable evaluation artifacts, never hardcoded.
- **Evidence:** Absence of `model_weights/loveda/baseline_plain_vmamba_unet-epoch16/boundary_eval_results.json`; source code of `tools/show_results.py`.
- **Expected Effect:** Unverified numbers presented as evaluated facts.
- **Proposed Fix:** Refactor `tools/show_results.py` to parse only existing `boundary_eval_results.json` files, explicitly printing `"N/A (unverified)"` when a result file is missing.
- **Required Test:** Verification that running `tools/show_results.py` only reports data from disk.
- **Retraining Required:** Yes (to produce genuine evaluations for all models).

---

### ISSUE-06: Silent Fallback to Random Initialization on Missing Pretrained Weights
- **Severity:** Medium
- **File & Function:** `geoseg/models/BoundaryVMambaUNet.py:127-141` & `train_supervision.py:62-70`
- **Current Implementation:**
  When `pretrained_backbone_path` fails to load or download, code logs a warning and proceeds with random initialization.
- **Why Incorrect:** Training VMamba without pretrained ImageNet weights severely degrades convergence and final mIoU on remote sensing data. A silent fallback invalidates reproducibility without alerting the pipeline.
- **Evidence:** `self.pretrained_loaded = bool(getattr(self.backbone, "_pretrained_loaded", False))` only prints a warning.
- **Proposed Fix:** Add a strict enforcement option (`strict_pretrained=True`) that raises `RuntimeError` if pretrained weights cannot be resolved.
- **Required Test:** Test instantiation with a dummy non-existent weight path; assert error is raised.
- **Retraining Required:** No.

---

### ISSUE-07: Soft Cross-Entropy Loss Reduction Divides by Total Pixels
- **Severity:** Medium
- **File & Function:** `geoseg/losses/functional.py:271-274` (`label_smoothed_nll_loss`)
- **Current Implementation:**
  ```python
  if reduction == "mean":
      nll_loss = nll_loss.mean()
      smooth_loss = smooth_loss.mean()
  ```
- **Why Incorrect:** Ignored pixels are zeroed out via `masked_fill(pad_mask, 0.0)`. Dividing by the tensor's total elements (`mean()`) scales down the gradient proportionally to the number of ignored pixels in the crop.
- **Evidence:** Lines 259-274 in `functional.py`.
- **Proposed Fix:** Normalize by `(~pad_mask).sum().clamp_min(1)` when `ignore_index` is present and `reduction == "mean"`.
- **Required Test:** Unit test computing loss on two identical label patches where one has padded ignore pixels; assert normalized loss per valid pixel remains consistent.
- **Retraining Required:** Yes.

---

### ISSUE-08: Model Evaluation Mode Omits Boundary Logits
- **Severity:** Low
- **File & Function:** `geoseg/models/BoundaryVMambaUNet.py:244-247`
- **Current Implementation:**
  ```python
  if self.training:
      return seg_logits, aux
  else:
      return outputs["seg_logits"]
  ```
- **Why Questionable:** In evaluation mode (`model.eval()`), the model only returns segmentation logits. Any script or analysis seeking to evaluate predicted boundary quality (e.g. boundary head calibration or ROC/PR curves) must artificially keep `self.training = True`.
- **Evidence:** Lines 244-247 of `BoundaryVMambaUNet.py`.
- **Proposed Fix:** Support an argument `return_aux: bool = False` in `forward` so callers can request boundary predictions during inference/evaluation.
- **Required Test:** Forward pass with `model.eval()` and `return_aux=True`.
- **Retraining Required:** No.

---

## 4. Summary Matrix of Audited Issues

| Issue ID | Severity | File / Module | Core Defect | Retrain Required? |
| :--- | :--- | :--- | :--- | :--- |
| **ISSUE-01** | **Critical** | `geoseg/losses/boundary_loss.py` | Asymmetric clamped Laplacian on categorical class IDs | **Yes** |
| **ISSUE-02** | **Critical** | `train_supervision.py` | Batch `gt_boundary` ignored; silent fallback to flawed Laplacian | **Yes** |
| **ISSUE-03** | **High** | `geoseg/datasets/loveda_dataset.py` | Ignore index mismatch (255 vs 7) in crop and pad | **Yes** |
| **ISSUE-04** | **High** | `lightning_logs/loveda/` | Unmatched training budgets (3,275 vs 10,079 steps) | **Yes** |
| **ISSUE-05** | **High** | `tools/show_results.py` | Hardcoded metrics and missing ablation evaluation JSONs | **Yes** |
| **ISSUE-06** | **Medium** | `geoseg/models/BoundaryVMambaUNet.py` | Silent fallback to random backbone initialization | No |
| **ISSUE-07** | **Medium** | `geoseg/losses/functional.py` | CE loss mean divides by total instead of valid pixels | **Yes** |
| **ISSUE-08** | **Low** | `geoseg/models/BoundaryVMambaUNet.py` | Eval forward pass drops boundary head outputs | No |
