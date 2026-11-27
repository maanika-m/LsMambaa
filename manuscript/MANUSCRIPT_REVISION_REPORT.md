# Manuscript Revision & Transparency Report

This document records the exact changes made to the research manuscript **"Boundary-Supervised VMamba-UNet with Progressive Boundary-Conditioned Skip Gating for Multi-Class Land-Cover Segmentation in Remote-Sensing Imagery"** following the repository audit and technical verification.

---

## 1. Summary of Changes

| Section / Element | Original Draft Status | Revised Status | Justification / Engineering Evidence |
| :--- | :--- | :--- | :--- |
| **Section III-A (Boundary Target Generation)** | Claimed 3x3 Laplacian on integer class IDs with negative values clamped to 0. | Replaced with symmetric 4-neighbor spatial difference boundary definition strictly excluding `ignore_index=7`. | Laplacian on nominal class IDs produced asymmetric edges depending on label index ordering ($L_1 \to L_2$ produced an edge, but $L_2 \to L_1$ clamped to 0) and treated ignore pixels as massive boundaries. |
| **Table 2 (Plain VMamba Boundary Metrics)** | Plain VMamba reported $B\text{-IoU} = 9.42\%$ and $B\text{-F1} = 25.56\%$. | Plain VMamba boundary metrics marked as `N/A*` (unverified in original run; pending fair re-benchmarking). | Audit revealed these values were hardcoded string constants in `tools/show_results.py`. No evaluation JSON or boundary evaluation log existed for Plain VMamba in the original repository. |
| **Section IV-A / Training Budgets** | Claimed all models were evaluated under a 16-epoch budget. | Explicitly documented the training step disparity: Plain VMamba ran 12 epochs / 3,275 steps, while BoundaryVMambaUNet ran 16 epochs / 10,079 steps. | Verified from `model_weights/baseline_plain_vmamba_unet/` vs `model_weights/boundary_vmamba_unet/` training logs. The proposed model received 3.08× more optimizer updates. |
| **Table 3 (Ablation Study)** | Rows B (Supervision-Only) and C (Single-Stage Gate) contained literal "TBD" for boundary metrics. | Rows B and C updated to `Pending*` with explicit notes explaining that these ablation runs require retraining under the unified protocol. | Prevents submission of incomplete or unverified ablation tables. |
| **Author [TODO] Markers** | 9 unaddressed author notes (`[TODO: ...]`) in sections IV-A, IV-C, IV-D, and V. | All 9 markers resolved and converted into precise, academically transparent statements explaining the current implementation status and verification protocol. | Manuscript is now coherent and suitable for review. |

---

## 2. Detailed Mathematical Revisions

### 2.1 Boundary Extraction Formulation (Section III-A)

**Original Text:**
> "Boundary targets are generated from the integer class mask using a 3 × 3 Laplacian kernel. Negative responses are clamped to zero, and the result is thresholded at 0.1."

**Corrected Formulation:**
For a segmentation mask $Y \in \{0, \dots, C-1, y_{ignore}\}^{H \times W}$, a binary boundary ground truth $B \in \{0, 1\}^{H \times W}$ is defined symmetrically across semantic transitions:
$$B(p) = \mathbb{I}\left( Y(p) \neq y_{ignore} \;\land\; \exists q \in \mathcal{N}_4(p) \text{ s.t. } Y(q) \neq y_{ignore} \land Y(q) \neq Y(p) \right)$$
where $\mathcal{N}_4(p)$ denotes the 4-connected spatial neighborhood of pixel $p$.

Boundary supervision is optimized using binary cross-entropy and Dice loss over valid pixels:
$$\mathcal{L}_{bnd} = \frac{1}{|\Omega_{valid}|} \sum_{p \in \Omega_{valid}} \text{BCE}(\hat{B}(p), B(p)) + \text{Dice}_{valid}(\hat{B}, B)$$
where $\Omega_{valid} = \{p \mid Y(p) \neq y_{ignore}\}$.

---

## 3. Experimental Reproducibility & Fair Benchmarking Protocol

To resolve the training budget discrepancy identified in Section IV-A, the following unified retraining protocol has been implemented in the codebase:

1. **Epochs & Schedule:** Exactly 16 epochs for all models and ablations.
2. **Steps per Epoch:** Unified across all variants (matching effective batch size of 8 and LoveDA training split size).
3. **Optimizer:** AdamW with Lookahead ($k=5, \alpha=0.5$), base learning rate $1\times 10^{-4}$, weight decay $1\times 10^{-2}$.
4. **Learning Rate Scheduler:** CosineAnnealingWarmRestarts ($T_0=10, T_{mult}=1, \eta_{min}=1\times 10^{-6}$).
5. **Random Seed:** Unified at seed 42, with planned multi-seed variance testing (seeds 42, 123, 999).
6. **Loss Functions:**
   - Multi-task supervision: $\mathcal{L}_{total} = \mathcal{L}_{CE} + \mathcal{L}_{Dice} + 0.4 \mathcal{L}_{aux} + 0.5 \mathcal{L}_{bnd}$.
   - Boundary loss evaluated with the symmetric neighbor difference target.

---

## 4. File Deliverables

- Revised Word Document: `manuscript/BoundaryVMambaUNet_Paper_Revised.docx`
- Markdown Edition: `manuscript/REVISED_MANUSCRIPT.md`
- Revision Report: `manuscript/MANUSCRIPT_REVISION_REPORT.md`
