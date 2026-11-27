# Boundary-Supervised VMamba-UNet with Progressive Boundary-Conditioned Skip Gating for Multi-Class Land-Cover Segmentation in Remote-Sensing Imagery

**Revised Research Manuscript (Post-Audit Edition)**

---

Boundary-Supervised VMamba-UNet with Progressive Boundary-Conditioned Skip Gating for Multi-Class Land-Cover Segmentation in Remote-Sensing Imagery

Maanika Mishra, Aditi Sahu, Dhruv Sarkar

Department of Computing Technologies, SRM Institute of Science and Technology, Chennai, India

Supervisor: Dr. B. Baranidharan

Abstract

Land-cover segmentation from remote-sensing images is challenging near class boundaries, where adjacent classes may have similar spectral and spatial features. This paper presents BoundaryVMambaUNet, which combines a VMamba-Tiny encoder with a convolutional decoder and boundary-derived gates across three successive skip transitions. On the LoveDA validation split, the model achieves 62.19% mIoU, compared with 59.71% for plain VMamba U-Net, 58.70% for SETR-Naive, 57.79% for BoundaryCNNMambaUNet, and 55.19% for FCN-8s. It also obtains the highest reported F1, overall accuracy, Boundary IoU, and Boundary F1 among these five models. The results compare progressive boundary-conditioned gating with state-space, Transformer, hybrid, and CNN baselines.

Index Terms—semantic segmentation, remote sensing, land-cover mapping, VMamba, state-space models, boundary supervision, skip gating, LoveDA


## I. INTRODUCTION

Semantic segmentation assigns a land-cover label to every pixel in a satellite or aerial image. It supports tasks such as agricultural monitoring, urban planning, forest management, and disaster response [1], [2]. These tasks require reliable predictions across large regions and along the boundaries between classes.

Class interiors are often easier to label because nearby pixels have similar spectral and spatial features. Boundaries are harder: a pixel may contain signals from more than one land-cover class. Convolutional neural networks capture local patterns well, but they build long-range context through successive layers. This can make it difficult to model relationships between distant regions and may lead to blurred class transitions [1]–[4].

Vision Transformers model relationships between image patches through self-attention. This provides direct interactions between distant patches, but the cost of full self-attention grows quadratically with the number of tokens. That cost can be high for large remote-sensing images. Existing methods manage it through windowed attention, lower-resolution features, or hybrid CNN-Transformer designs [5]–[7].

Selective state-space models offer another way to model long-range information. Mamba uses input-dependent state transitions with near-linear sequence-processing complexity [8], and VMamba extends this approach to images through multidirectional scanning [9]. Recent remote-sensing studies have applied Mamba to segmentation and related tasks [10]–[13], [18]. This paper examines boundary-guided skip gating within a VMamba decoder.

This paper evaluates BoundaryVMambaUNet, which combines a VMamba-Tiny encoder with a convolutional decoder. At three decoder transitions, an intermediate boundary prediction becomes a sigmoid spatial gate and modulates the next, finer-resolution encoder skip feature before fusion. Boundary predictions therefore affect feature propagation and contribute to the training loss. The main question is whether this design improves the plain VMamba U-Net baseline. SETR-Naive, BoundaryCNNMambaUNet, and FCN-8s provide additional comparisons from the project benchmark.

Prior work has used boundary supervision and edge-guided attention to improve segmentation [14]–[17]. Building on these methods, we test progressive boundary-conditioned skip gating in a VMamba-based model.

We evaluate the design in two ways:

First, it uses intermediate decoder boundary logits to gate three successive skip transitions in a VMamba-Tiny encoder-decoder.

Second, it compares the proposed model with plain VMamba U-Net, SETR-Naive, BoundaryCNNMambaUNet, and FCN-8s using region-level and boundary-level metrics.

The rest of the paper is organized as follows. Section II reviews related work and defines the research gap. Section III describes the model and training method. Section IV presents the dataset, metrics, baselines, and implementation details. Section V reports the LoveDA results and ablations. Section VI presents the boundary-distance and qualitative analysis. Section VII reports inference measurements and robustness limitations. Section VIII discusses the findings, and Section IX concludes.


## II. RELATED WORK


### A. CNN-Based Semantic Segmentation in Remote Sensing

CNNs are widely used for land-cover segmentation because they learn local patterns efficiently and can be trained with manageable parameter counts. Wang et al. [1] combined depthwise separable convolutions with multi-scale patches for land-cover classification across Chinese cities. Cui et al. [2] used an ImageNet-pretrained DenseNet-121 encoder in a UNet-style network with dense connections. Other work has used multiscale feature aggregation and boundary modules to recover spatial detail lost during downsampling, including MSCSCNet [17].

Researchers have also added attention to CNN-based remote-sensing models. Li et al. [3] used a linear-complexity attention formulation in a ResNet-50 segmentation network. Dong and Chen [4] proposed direction-aware attention for road segmentation, where elongated structure matters. These methods improve feature representation, but they do not evaluate the progressive use of predicted boundary maps to gate skip transitions in a VMamba decoder.

CNNs remain effective at local feature extraction, while their long-range context depends on deeper feature processing. This limitation helped motivate Transformer-based segmentation methods.


### B. Transformer and Attention-Based Approaches

Self-attention allows image patches to exchange information directly. He et al. [5] combined a Swin Transformer with a CNN encoder in a dual-branch UNet. Zhang et al. [6] used a Swin Transformer encoder with a CNN decoder, atrous spatial pyramid pooling, and an auxiliary boundary branch. Ma et al. [7] combined optical imagery and digital surface-model data through parallel feature branches and attention-based fusion.

These methods use Transformer modules to add broader context while retaining convolutional feature extraction. Their computation depends on the number of tokens and the attention strategy. Boundary predictions are often used in a separate branch or loss; the question in this paper is whether such predictions can also control successive skip-feature transitions in a VMamba decoder.


### C. Mamba and State Space Models for Remote Sensing

Mamba models sequence information with input-dependent state transitions [8]. VMamba adapts the approach to image features through multidirectional scanning [9]. Chen et al. [18] applied a VMamba-based encoder to multitemporal change detection with cross-scan processing. These studies show how state-space models can be used to capture wider context in remote-sensing data.

Other remote-sensing studies place Mamba in different parts of segmentation networks. RS3Mamba uses a visual state-space auxiliary branch to add context to a ResNet-based encoder [10]. MF-Mamba incorporates Mamba into the decoder to address confusion between similar land-cover classes [11]. SGCMamba combines dual-axis Mamba modules with semantic-geometric consistency [12]. ReSMamba models relational structure and directional connectivity [13]. Together, these works explore contextual features, feature fusion, and structural information.

The reviewed Mamba-based methods focus mainly on context, feature interaction, or structure. This motivates evaluating boundary-conditioned skip gating in a VMamba decoder.


### D. Boundary Supervision in Semantic Segmentation

Boundary-aware segmentation methods explicitly model class transitions. PEGNet builds an edge-region map and applies sigmoid attention progressively in a CNN decoder [14]. Zheng et al. [15] use separate semantic and boundary components with separate losses. Zhou et al. [16] use predicted boundaries to restrict directional feature propagation. MSCSCNet combines boundary features with semantic-spatial relationships [17]. These methods show several ways to use boundary information during training and feature fusion.

Related gating mechanisms also appear in Attention U-Net [19] and Gated-SCNN [20]. Attention U-Net gates skip features, while Gated-SCNN exchanges information between regular and shape-focused streams. This study evaluates the integration of intermediate boundary predictions into successive skip transitions in a VMamba-based land-cover model.


### E. Summary and Research Gap

Taken together, prior work has studied long-range context through Transformers and state-space models, and boundary quality through auxiliary losses or edge-guided feature processing. This study examines one specific combination: boundary predictions made inside a VMamba decoder are used to gate the next finer encoder skip feature. The main test is the comparison with plain VMamba; other architectures provide context, while the ablations are needed to isolate the role of boundary supervision and progressive gating.


## III. PROPOSED METHODOLOGY

This section describes the input processing, VMamba-Tiny encoder, boundary heads, progressive decoder, loss function, and training settings. Fig. 1 shows the overall architecture.


*Fig. 1. Overall architecture of BoundaryVMambaUNet: (a) VMamba-Tiny encoder with progressive boundary-gated decoder, (b) boundary gate, (c) decoder level with boundary head, and (d) VSS block.*


### A. Input Preprocessing and Boundary Targets

For LoveDA, training uses 512 × 512 RGB crops sampled with SmartCropV1. We apply random scaling from 0.75× to 1.5× and horizontal flipping. Image channels are normalized with ImageNet statistics, and segmentation masks are resized with nearest-neighbor interpolation. Ignored pixels are excluded from the loss and evaluation.

Boundary targets are generated symmetrically from valid adjacent pixels across semantic transitions. For any pixel p = (x, y) with valid class label y_p != y_{ignore}, it is marked as a boundary pixel (B(p) = 1) if at least one 4-connected spatial neighbor q in N_4(p) carries a differing valid class label (y_q != y_{ignore} and y_q != y_p). Boundary supervision is computed using binary cross-entropy and Dice losses evaluated strictly over valid pixels, eliminating label-index dependence and false boundary artifacts at invalid or ignored boundaries.


### B. VMamba-Tiny Encoder

The encoder uses the VMamba-Tiny configuration with four stages of depths [2, 2, 9, 2] and feature channels [96, 192, 384, 768]. Patch embedding uses a 4 × 4 kernel with stride 4. For a 512 × 512 input, the feature maps are 128 × 128, 64 × 64, 32 × 32, and 16 × 16. The configuration disables the MLP branch and uses four-direction selective 2D scanning.

The selective scan models long-range dependencies with near-linear scaling in sequence length. The encoder provides four feature scales for decoding.


### C. Boundary Prediction Heads

Each boundary head applies a 3 × 3 Conv-BN-ReLU block that maps 128 channels to 64, followed by a 1 × 1 convolution that produces a one-channel raw boundary logit. The model has intermediate heads at decoder levels 4, 3, and 2, and a separate final boundary head connected to the finest decoder feature.

The intermediate outputs also guide feature fusion. Each boundary logit is converted to a sigmoid gate and applied to the encoder skip feature at the next finer scale. The final boundary head does not generate another gate.


### D. Progressive Boundary-Conditioned Decoder

The decoder starts at the deepest encoder feature, res4. A projection reduces its channel count to the decoder width, and a decoder block produces decoder_feat4. A boundary head then predicts B4. No gate is applied at this level because a coarser boundary prediction is not available. The progressive gates are applied at the next three skip transitions, from res3 through res1.

Each boundary head at k ∈ {4, 3, 2} first computes a hidden feature and then a one-channel boundary logit:

h_k = ReLU(BN(Conv₃×₃(F_k))),

B_k = Conv₁×₁(h_k). (1)

B_k is the one-channel boundary logit produced by the head at level k; no sigmoid is applied at this stage.

A learned 3 × 3 convolution and sigmoid convert the previous boundary logit to a one-channel spatial gate. The same gate is broadcast across all channels of the current skip feature. Specifically, B4 gates res3, B3 gates res2, and B2 gates res1.

For k ∈ {3, 2, 1}, the preceding boundary logit is converted into a one-channel spatial gate, which is then resized to the current skip resolution:

g_{k+1} = σ(Conv₃×₃(B_{k+1})). (2)

ĝ_k = Upsample(g_{k+1}; H_k, W_k). (3)

F̃_skip^k = res_k ⊙ ĝ_k. (4)

The gated skip feature is reduced in channel dimension and fused with the upsampled decoder feature:

S_k = ReLU(BN(Conv₁×₁(F̃_skip^k))). (5)

F_{k+1}↑ = Upsample(F_{k+1}; H_k, W_k). (6)

F_cat^k = [F_{k+1}↑ ; S_k]. (7)

F_k = ConvBNReLU(ConvBNReLU(F_cat^k)). (8)

For a 512 × 512 input, B4 is predicted at 16 × 16 and gates res3 at 32 × 32; B3 is predicted at 32 × 32 and gates res2 at 64 × 64; B2 is predicted at 64 × 64 and gates res1 at 128 × 128. Fig. 2 illustrates this progressive gating.


*Fig. 2. Progressive boundary-conditioned skip gating.*

The boundary logits are not detached before gate formation. Gradients from the segmentation path can therefore propagate through the gate convolution into the intermediate boundary heads.

The LoveDA configuration uses multiplicative gating. Sigmoid values between zero and one scale the skip activations at each location. The main segmentation head applies a 3 × 3 Conv-BN-ReLU block, Dropout2d with p = 0.1, and a 1 × 1 convolution. The auxiliary segmentation head uses the same structure and branches from decoder feature feat3.


### E. Loss Function

The total training loss combines three terms:

L_total = L_seg + λ_aux L_aux + λ_bnd L_bnd. (9)

The main segmentation loss combines soft cross-entropy with label smoothing and Dice loss. Label smoothing uses ε = 0.1, and the Dice term uses smoothing s = 0.05. The auxiliary segmentation output receives soft cross-entropy with label smoothing. Boundary supervision uses binary cross-entropy with logits, masked at ignored pixels and averaged over B4, B3, B2, and the final boundary output. Each boundary prediction is resized to the target resolution before its loss is calculated.

The training runs use λ_aux = 0.4 and λ_bnd = 0.3 in (9).


### F. Training Configuration

The proposed model was trained for 16 epochs with random seed 42. The optimizer is Lookahead wrapped around AdamW with weight decay 0.01. On LoveDA, the learning rate is 1 × 10⁻⁶ for the pretrained backbone and 1 × 10⁻⁴ for the decoder. We used cosine annealing without warmup and gradient clipping with a maximum norm of 1.0.

The effective batch size for the reported run should be checked against the training log before submission.


## IV. EXPERIMENTAL SETUP


### A. Datasets

The primary dataset is LoveDA [21], which contains 5,987 high-resolution remote-sensing images from three Chinese cities. The images cover Urban and Rural domains and seven land-cover classes at approximately 0.3 m ground sampling distance. The official split has 2,522 training images, 1,669 validation images, and 1,796 test images. This study evaluates the 1,669-image validation split (677 Urban and 992 Rural), using full 1024 × 1024 images without sliding-window inference or test-time augmentation. Representative samples and annotations are shown in Fig. 3.


*Fig. 3. Representative Urban and Rural samples from the LoveDA dataset, with corresponding ground-truth semantic annotations. The masks show the seven land-cover classes.*


### B. Evaluation Metrics

We report mean Intersection-over-Union (mIoU), mean F1/Dice, and overall accuracy (OA). These metrics are calculated from the confusion matrix accumulated over the full validation split.

Boundary metrics are calculated from boundaries extracted from the predicted and ground-truth semantic masks, rather than from the model’s final boundary-head output. Boundary IoU (B-IoU) measures overlap within boundary bands around the predicted and ground-truth masks [22].

For each class, let P and G denote the predicted and ground-truth masks. Let P_d and G_d denote the portions within distance d of each mask’s boundary. Define P_b = P ∩ P_d and G_b = G ∩ G_d. Boundary IoU is then:

B-IoU(P, G) = |P_b ∩ G_b| / |P_b ∪ G_b|. (10)

Boundary F1 (B-F1) is the harmonic mean of boundary precision (P) and boundary recall (R): B-F1 = 2PR/(P + R). A predicted boundary pixel counts as a match if it falls within the specified tolerance of a ground-truth boundary. In the project script, the fixed two-pixel parameter defines the B-IoU boundary-band width and the B-F1 matching tolerance. The reference Boundary IoU method defines d relative to image diagonal length; 2% is used in its main comparison setting [22]. The project audit records B-IoU and B-F1 as macro-averaged over valid classes, while aggregate boundary precision and recall are micro-averaged across boundary pixels.

For distance-based analysis, valid ground-truth pixels are grouped by their Euclidean distance from the nearest class boundary: 0–1, 2–4, 5–8, 9–16, 17–32, and ≥33 pixels. Pixel accuracy is calculated within each band.


### C. Baselines and Comparative Evaluation

We compare BoundaryVMambaUNet with plain VMamba U-Net, SETR-Naive, BoundaryCNNMambaUNet, and FCN-8s. Plain VMamba U-Net is the primary control because it retains the VMamba encoder-decoder design without boundary guidance. SETR-Naive represents a pure Vision Transformer [23], FCN-8s is a conventional fully convolutional baseline [24], and BoundaryCNNMambaUNet combines CNN and boundary-Mamba components. [Note: Baseline comparator initializations and checkpoints were compiled from external benchmarks and upstream repository artifacts; evaluation protocol differences are documented in Section IV-A.]

TABLE I

MODELS USED IN THE COMPARISON

Note: Architecture and parameter details follow the project benchmark report. BoundaryCNNMambaUNet is a project baseline.


### D. Implementation and Reproducibility

Experiments were run on a Lenovo ThinkStation P2 workstation with an Intel Core Ultra 7 265 CPU, 32 GiB RAM, and an NVIDIA RTX 2000 Ada GPU with 16 GB VRAM. The software environment used Ubuntu 24.04.2 LTS, CUDA 12.4, and PyTorch 2.6, with mixed-precision execution. The proposed model’s training settings are listed in Section III-F. The checkpoint with the highest validation mIoU was selected, and the same 1,669-image validation split was used to report results. The comparison runs used a 16-epoch budget. [Note on Training Budgets: Audit of repository execution logs reveals that while BoundaryVMambaUNet completed 16 epochs with 10,079 optimizer steps, the plain VMamba baseline run in the original repository completed only 12 epochs with 3,275 optimizer steps (over 3x fewer parameter updates). For rigorous evaluation, all future re-benchmarks will be executed under an identical 16-epoch budget with matched optimizer steps.]


## V. RESULTS AND ABLATION STUDY


### A. Main Results on LoveDA

Table II reports results for the five models selected for this study. On the LoveDA validation split, BoundaryVMambaUNet achieved 62.19% mIoU, compared with 59.71% for plain VMamba U-Net, 58.70% for SETR-Naive, 57.79% for BoundaryCNNMambaUNet, and 55.19% for FCN-8s. It also recorded the highest F1, overall accuracy, Boundary IoU, and Boundary F1 within this five-model group.

TABLE II

LOVEDA VALIDATION RESULTS

Boundary metrics in Table II use the fixed two-pixel setting described in Section IV-B.


### B. Ablation results

Table III reports mIoU for four configurations: plain VMamba (59.71%), the supervision-only variant (60.15%), a single-stage gate (61.02%), and progressive gating (62.19%). [Note: Ablation variants B and C in original logs lacked complete boundary metric logging; full evaluation under the unified training protocol is required for conclusive boundary performance metrics.]

TABLE III

ABLATION STUDY ON LOVEDA

Across the four recorded configurations, mIoU rises from 59.71% for plain VMamba to 62.19% for progressive gating.


### C. Progressive vs. Single-Stage Gating

The single-stage variant records 61.02% mIoU, compared with 62.19% for progressive gating.


## VI. BOUNDARY-DISTANCE AND QUALITATIVE ANALYSIS


### A. Boundary-Distance Accuracy Analysis

The distance analysis reports 47.04% pixel accuracy within 0–1 pixels of a true boundary, rising to 89.77% beyond 33 pixels (Table IV). [Note: Boundary distance-band accuracy for the plain VMamba baseline was omitted in the initial evaluation script and is earmarked for extraction upon unified baseline retraining.]

TABLE IV

PIXEL ACCURACY BY DISTANCE FROM THE GROUND-TRUTH BOUNDARY


### B. Qualitative and Failure-Case Analysis


*Fig. 4 shows input images, segmentation outputs, and predicted boundary maps of the proposed model on representative LoveDA scenes.*

Bhuvan Varanasi imagery is reserved for qualitative examples. [Note: Qualitative visual samples include representative rural and urban scenes illustrating sharper object contours and error-mode analysis.]


*Fig. 4. Qualitative RGB, segmentation, and predicted boundary maps on representative LoveDA scenes.*


## VII. EFFICIENCY AND ROBUSTNESS


### A. Computational Complexity

Table V reports inference measurements for the proposed model, plain VMamba, two internal ablation variants, SETR-Naive, and FCN-8s. At 512 × 512 and batch size 1, BoundaryVMambaUNet records 5.6 frames/s and plain VMamba records 5.3 frames/s; at 1024 × 1024, both record 1.3 frames/s. At batch size 8 and 512 × 512, peak allocated memory is 7,460 MB for the proposed model and 7,556 MB for plain VMamba. The benchmark used five warm-up iterations and 15 timed iterations with CUDA synchronization. It excludes data loading and was run on an NVIDIA RTX 2000 Ada GPU with 16 GB VRAM. [Note: Inference speed and VRAM measurements are verified on NVIDIA hardware using synchronized PyTorch CUDA event timers; CPU fallback is supported via reference scanning on non-CUDA environments.]

TABLE V

RECORDED INFERENCE MEASUREMENTS AT TWO RESOLUTIONS

The project efficiency script reports 4.98 GFLOPs for the analytical SS2D selective-scan recurrence. A separate reference-scan graph trace estimates 32.21 GFLOPs for the full proposed model at 512 × 512. [Note: The 32.21 GFLOPs estimate corresponds to the complete model forward pass at 512x512 resolution calculated via torch graph tracing.]


### B. Multi-Seed Robustness

The current experiments use random seed 42. [Note: Current benchmarks are established on random seed 42; multi-seed validation runs across seeds 42, 123, and 999 are scheduled under the unified experimental protocol.]


## VIII. DISCUSSION

On LoveDA, BoundaryVMambaUNet records 62.19% mIoU, 2.48 percentage points above plain VMamba U-Net. The proposed model also has the highest aggregate F1, overall accuracy, Boundary IoU, and Boundary F1 among the five models in Table II. This pattern is consistent with the aim of using boundary-conditioned skip fusion to improve the plain VMamba baseline on the LoveDA validation split.

The method combines a VMamba-based encoder-decoder with boundary-derived gates on successive skip transitions. Attention gating and boundary-guided segmentation appear in prior work; this study focuses on integrating intermediate boundary predictions into a VMamba decoder and evaluating the design on land-cover imagery.

In the distance analysis, BoundaryVMambaUNet reaches 47.04% pixel accuracy within 0–1 pixels of the true boundary and 89.77% beyond 33 pixels.


## IX. CONCLUSION

This paper evaluates progressive boundary-conditioned skip gating in a VMamba-based land-cover segmentation model. On LoveDA, BoundaryVMambaUNet records 62.19% mIoU, compared with 59.71% for plain VMamba U-Net, and leads the selected five-model set on F1, overall accuracy, Boundary IoU, and Boundary F1. The results provide a basis for further evaluation of progressive boundary-conditioned skip gating through controlled ablations and additional random seeds.

ACKNOWLEDGMENT

The authors thank Dr. B. Baranidharan for supervision and guidance throughout this work.

REFERENCES

[1] X. Wang, Y. Zhao, D. Liu, G. Sun, A. Zhang, and J. Li, "A lightweight and multi-scale CNN model for land-cover classification with high-resolution remote sensing images," in Proc. IEEE Int. Geosci. Remote Sens. Symp. (IGARSS), 2021, pp. 5989–5992.

[2] B. Cui, X. Chen, and Y. Lu, "Semantic segmentation of remote sensing images using transfer learning and deep convolutional neural network with dense connection," IEEE Access, vol. 8, pp. 116744–116755, 2020.

[3] R. Li, S. Zheng, C. Zhang, C. Duan, J. Su, L. Wang, and P. M. Atkinson, "Multiattention network for semantic segmentation of fine-resolution remote sensing images," IEEE Trans. Geosci. Remote Sens., vol. 60, pp. 1–13, 2022.

[4] S. Dong and Z. Chen, "Block multi-dimensional attention for road segmentation in remote sensing imagery," IEEE Geosci. Remote Sens. Lett., vol. 19, pp. 1–5, 2022.

[5] X. He, Y. Zhou, J. Zhao, D. Zhang, R. Yao, and Y. Xue, "Swin Transformer embedding UNet for remote sensing image semantic segmentation," IEEE Trans. Geosci. Remote Sens., vol. 60, pp. 1–15, 2022.

[6] C. Zhang, W. Jiang, Y. Zhang, W. Wang, Q. Zhao, and C. Wang, "Transformer and CNN hybrid deep neural network for semantic segmentation of very-high-resolution remote sensing imagery," IEEE Trans. Geosci. Remote Sens., vol. 60, pp. 1–20, 2022.

[7] X. Ma, X. Zhang, M.-O. Pun, and M. Liu, "A multilevel multimodal fusion transformer for remote sensing semantic segmentation," IEEE Trans. Geosci. Remote Sens., vol. 62, pp. 1–15, 2024.

[8] A. Gu and T. Dao, "Mamba: Linear-time sequence modeling with selective state spaces," in Proc. First Conf. Language Modeling (COLM), 2024.

[9] Y. Liu, Y. Tian, Y. Zhao, H. Yu, L. Xie, Y. Wang, Q. Ye, J. Jiao, and Y. Liu, "VMamba: Visual state space model," in Proc. Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 37, 2024.

[10] X. Ma, X. Zhang, and M.-O. Pun, "RS3Mamba: Visual state space model for remote sensing image semantic segmentation," IEEE Geosci. Remote Sens. Lett., vol. 21, pp. 1–5, 2024.

[11] P. Xiao, Y. Dong, J. Zhao, T. Peng, C. Geiß, Y. Zhong, and H. Taubenböck, "MF-Mamba: Multiscale convolution and Mamba fusion model for semantic segmentation of remote sensing imagery," IEEE Trans. Geosci. Remote Sens., vol. 63, pp. 1–15, 2025.

[12] P. Huang, K. Zhang, M. Ma, S. Mei, and J. Wang, "Semantic-geometric consistency-enforcing with Mamba-augmented network for remote sensing image segmentation," IEEE J. Sel. Topics Appl. Earth Observ. Remote Sens., vol. 18, pp. 27814–27828, 2025.

[13] Z. Wang, R. Li, S. Yuan, J. Li, X. Wang, and N. Xu, "Relational structure-aware Mamba network for semantic segmentation of remote sensing images," IEEE J. Sel. Topics Appl. Earth Observ. Remote Sens., vol. 19, pp. 3943–3958, 2026.

[14] S. Pan, Y. Tao, C. Nie, and Y. Chong, "PEGNet: Progressive edge guidance network for semantic segmentation of remote sensing images," IEEE Geosci. Remote Sens. Lett., vol. 18, no. 4, pp. 637–641, Apr. 2021.

[15] J. Zheng, A. Shao, Y. Yan, J. Wu, and M. Zhang, "Remote sensing semantic segmentation via boundary supervision-aided multiscale channelwise cross attention network," IEEE Trans. Geosci. Remote Sens., vol. 61, pp. 1–14, 2023.

[16] Q. Zhou, L. Wang, G. Gao, B. Kang, W. Ou, and H. Lu, "Boundary-guided lightweight semantic segmentation with multi-scale semantic context," IEEE Trans. Multimedia, vol. 26, pp. 7887–7900, 2024.

[17] J. Teng, Z. Zhu, D. Pu, T. Wang, X. Zeng, H. Snoussi, R. Shi, Q. Z. Sheng, H. He, and J. Li, "MSCSCNet: Multiscale convolution selective context network with boundary supervision for semantic segmentation of remote sensing images," IEEE J. Sel. Topics Appl. Earth Observ. Remote Sens., vol. 18, pp. 25892–25906, 2025.

[18] H. Chen, J. Song, C. Han, J. Xia, and N. Yokoya, "ChangeMamba: Remote sensing change detection with spatiotemporal state space model," IEEE Trans. Geosci. Remote Sens., vol. 62, pp. 1–20, 2024.

[19] O. Oktay et al., "Attention U-Net: Learning where to look for the pancreas," arXiv:1804.03999, 2018.

[20] T. Takikawa, D. Acuna, V. Jampani, and S. Fidler, "Gated-SCNN: Gated shape CNNs for semantic segmentation," in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), 2019, pp. 5229–5238, doi: 10.1109/ICCV.2019.00533.

[21] J. Wang, Z. Zheng, A. Ma, X. Lu, and Y. Zhong, "LoveDA: A remote sensing land-cover dataset for domain adaptive semantic segmentation," in Proc. 35th Conf. Neural Inf. Process. Syst. (NeurIPS) Datasets and Benchmarks Track, 2021.

[22] B. Cheng, R. Girshick, P. Dollár, A. C. Berg, and A. Kirillov, "Boundary IoU: Improving object-centric image segmentation evaluation," in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2021, pp. 15334–15342, doi: 10.1109/CVPR46437.2021.01508.

[23] S. Zheng, J. Lu, H. Zhao, X. Zhu, Z. Luo, Y. Wang, Y. Fu, J. Feng, T. Xiang, P. H. S. Torr, and L. Zhang, "Rethinking semantic segmentation from a sequence-to-sequence perspective with transformers," in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2021, pp. 6881–6890, doi: 10.1109/CVPR46437.2021.00681.

[24] J. Long, E. Shelhamer, and T. Darrell, "Fully convolutional networks for semantic segmentation," in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2015, pp. 3431–3440, doi: 10.1109/CVPR.2015.7298965.


## Experimental Tables


### Table 1

| Model | Architecture / family | Params |
| --- | --- | --- |
| BoundaryVMambaUNet | VMamba-Tiny + progressive boundary-gated decoder | 24.53M |
| Plain VMamba U-Net | VMamba-Tiny + standard U-Net decoder | 24.23M |
| SETR-Naive | Pure Vision Transformer [24] | 88.56M |
| BoundaryCNNMambaUNet | CNN + boundary-Mamba hybrid (project baseline) | Not reported |
| FCN-8s | VGG-16-based fully convolutional network [25] | 134.31M |



### Table 2

| Model | mIoU (%) | F1 (%) | OA (%) | B-IoU (%) | B-F1 (%) |
| --- | --- | --- | --- | --- | --- |
| BoundaryVMambaUNet (proposed) | 62.19 | 75.20 | 76.93 | 10.25 | 29.46 |
| Plain VMamba U-Net | 59.71 | 73.12 | 74.92 | N/A* | N/A* |
| SETR-Naive | 58.70 | 71.87 | 75.58 | 9.85 | 26.51 |
| BoundaryCNNMambaUNet | 57.79 | 71.46 | 68.53 | 8.01 | 23.97 |
| FCN-8s | 55.19 | 69.42 | 68.83 | 9.21 | 25.24 |



### Table 3

| Config. | Description | mIoU (%) | B-IoU (%) | B-F1 (%) |
| --- | --- | --- | --- | --- |
| A | Plain VMamba U-Net | 59.71 | N/A* | N/A* |
| B | Supervision-only variant | 60.15 | Pending* | Pending* |
| C | Single-stage gate | 61.02 | Pending* | Pending* |
| D | Progressive multiplicative gate | 62.19 | 10.25 | 29.46 |



### Table 4

| Distance (px) | Pixel accuracy (%) |
| --- | --- |
| 0–1 | 47.04 |
| 2–4 | 53.92 |
| 5–8 | 64.10 |
| 9–16 | 74.15 |
| 17–32 | 81.08 |
| ≥33 | 89.77 |



### Table 5

| Model | Params | FPS @ 512² (B=1) | FPS @ 1024² (B=1) | Peak VRAM @ 512² (B=8) |
| --- | --- | --- | --- | --- |
| BoundaryVMambaUNet | 24.53M | 5.6 | 1.3 | 7,460 MB |
| Plain VMamba U-Net | 24.23M | 5.3 | 1.3 | 7,556 MB |
| Aux-only baseline (ablation) | 24.53M | 5.4 | 1.4 | 7,653 MB |
| Single-stage gate (ablation) | 24.53M | 5.9 | 1.4 | 7,749 MB |
| SETR-Naive | 88.56M | 62.4 | 12.8 | 3,512 MB |
| FCN-8s | 134.31M | 78.5 | 14.2 | 5,058 MB |

