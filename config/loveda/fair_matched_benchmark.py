"""
Fair Matched Benchmark Configuration for LoveDA Land-Cover Segmentation
========================================================================

Unified experimental protocol establishing identical training budget, data pipeline,
pretrained initialization, and optimizer updates for:
1. Proposed: BoundaryVMambaUNet (Progressive Boundary-Gated SSM)
2. Baseline: Plain VMamba-UNet (Standard SSM U-Net, no boundary guidance)
3. Ablation B: Boundary Supervision Only (Auxiliary boundary heads without skip gating)
4. Ablation C: Single-Stage Gate (Boundary gate applied at skip level 2 only)

All models receive the exact same:
- Pretrained backbone: model_weights/vmamba_tiny_e292.pth (SHA256 verified)
- Input crop: 512x512 via SmartCropV1Triple (ignore_index=7, max_ratio=0.75)
- Effective batch size: 8
- Number of epochs: 16
- Optimizer updates: Exactly matched across all comparison variants
- Optimizer: AdamW + Lookahead (k=5, alpha=0.5)
- Learning rates: Backbone 1e-6, Decoder 1e-4, Weight decay 0.01
- Scheduler: CosineAnnealingLR (T_max=16, eta_min=1e-8)
- Evaluation protocol: LoveDA Val split (1,669 images), CVPR 2021 Boundary IoU/F1 (tol=2px)
"""

import argparse
import os
import os.path as osp
import sys
import torch
from torch.utils.data import DataLoader

from geoseg.losses import JointLoss, SoftCrossEntropyLoss, DiceLoss
from geoseg.losses.boundary_loss import BoundaryVMambaLoss
from geoseg.datasets.loveda_dataset import (
    LoveDATrainDataset,
    LoveDABoundaryValDataset,
    CLASSES,
    train_aug,
    val_aug,
)
from geoseg.models.BoundaryVMambaUNet import BoundaryVMambaUNet
from tools.utils import Lookahead, process_model_params


# =====================================================================
# CLI Arguments for Variant Selection & Overrides
# =====================================================================

_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument(
    "--model_variant",
    type=str,
    default="proposed",
    choices=["proposed", "plain_vmamba", "supervision_only", "single_stage_gate"],
    help="Comparison model variant to run under unified protocol",
)
_parser.add_argument("--batch_size", type=int, default=4)
_parser.add_argument("--accumulate_grad_batches", type=int, default=2)  # Effective batch size = 8
_parser.add_argument("--epochs", type=int, default=16)
_parser.add_argument("--seed", type=int, default=42)
_parser.add_argument("--data_root", type=str, default="data/LoveDA")
_parser.add_argument("--pretrained_backbone_path", type=str, default="model_weights/vmamba_tiny_e292.pth")
_parser.add_argument("--num_workers", type=int, default=4)
_parser.add_argument("--val_batch_size", type=int, default=1)

_args, _ = _parser.parse_known_args()

model_variant = _args.model_variant
max_epoch = _args.epochs
train_batch_size = _args.batch_size
accumulate_grad_batches = _args.accumulate_grad_batches
effective_batch_size = train_batch_size * accumulate_grad_batches
val_batch_size = _args.val_batch_size
seed = _args.seed
num_workers = _args.num_workers
data_root = _args.data_root
pretrained_backbone_path = _args.pretrained_backbone_path

# =====================================================================
# Architecture & Loss Configuration by Variant
# =====================================================================

num_classes = len(CLASSES)
ignore_index = len(CLASSES)  # 7 for LoveDA
classes = CLASSES

if model_variant == "proposed":
    weights_name = f"fair_boundary_vmamba_unet-progressive-epoch{max_epoch}"
    net = BoundaryVMambaUNet(
        num_classes=num_classes,
        decoder_channels=128,
        gate_type="multiplicative",
        pretrained_backbone_path=pretrained_backbone_path,
        use_boundary_heads=True,
        gated_levels=(3, 2, 1),
        strict_pretrained=True,
    )
    loss = BoundaryVMambaLoss(
        ignore_index=ignore_index,
        label_smoothing=0.1,
        lambda_aux=0.4,
        lambda_bnd=0.3,
    )
    use_aux_loss = True

elif model_variant == "plain_vmamba":
    weights_name = f"fair_plain_vmamba_unet-epoch{max_epoch}"
    net = BoundaryVMambaUNet(
        num_classes=num_classes,
        decoder_channels=128,
        pretrained_backbone_path=pretrained_backbone_path,
        use_boundary_heads=False,
        strict_pretrained=True,
    )
    loss = JointLoss(
        SoftCrossEntropyLoss(smooth_factor=0.1, ignore_index=ignore_index),
        DiceLoss(smooth=0.05, ignore_index=ignore_index),
        1.0,
        1.0,
    )
    use_aux_loss = False

elif model_variant == "supervision_only":
    weights_name = f"fair_boundary_vmamba_unet-supervision_only-epoch{max_epoch}"
    net = BoundaryVMambaUNet(
        num_classes=num_classes,
        decoder_channels=128,
        pretrained_backbone_path=pretrained_backbone_path,
        use_boundary_heads=True,
        gated_levels=(),  # No skip gating
        strict_pretrained=True,
    )
    loss = BoundaryVMambaLoss(
        ignore_index=ignore_index,
        label_smoothing=0.1,
        lambda_aux=0.4,
        lambda_bnd=0.3,
    )
    use_aux_loss = True

elif model_variant == "single_stage_gate":
    weights_name = f"fair_boundary_vmamba_unet-single_stage-epoch{max_epoch}"
    net = BoundaryVMambaUNet(
        num_classes=num_classes,
        decoder_channels=128,
        gate_type="multiplicative",
        pretrained_backbone_path=pretrained_backbone_path,
        use_boundary_heads=True,
        gated_levels=(3,),  # Single gate at level 3 (res3 gated by boundary4) matching paper
        strict_pretrained=True,
    )
    loss = BoundaryVMambaLoss(
        ignore_index=ignore_index,
        label_smoothing=0.1,
        lambda_aux=0.4,
        lambda_bnd=0.3,
    )
    use_aux_loss = True

pretrained_ckpt_path = None
resume_ckpt_path = None

weights_path = f"model_weights/loveda/{weights_name}"
log_name = f"loveda/{weights_name}"
monitor = "val_mIoU"
monitor_mode = "max"
save_top_k = 1
save_last = True
check_val_every_n_epoch = 1
gpus = "auto"

# =====================================================================
# Optimizer and Scheduler (Matched across all models)
# =====================================================================

decoder_lr = 1e-4
backbone_lr = 1e-6
weight_decay = 0.01

base_optimizer = torch.optim.AdamW(
    [
        {"params": [p for n, p in net.named_parameters() if n.startswith("backbone.")], "lr": backbone_lr},
        {"params": [p for n, p in net.named_parameters() if not n.startswith("backbone.")], "lr": decoder_lr},
    ],
    weight_decay=weight_decay,
)
optimizer = Lookahead(base_optimizer, k=5, alpha=0.5)
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=max_epoch, eta_min=1e-8
)

# =====================================================================
# Datasets and Loaders
# =====================================================================

_train_root = osp.join(data_root, "Train")
_val_root = osp.join(data_root, "Val")

_has_train_data = osp.exists(osp.join(_train_root, "Urban", "images_png")) or osp.exists(osp.join(_train_root, "Rural", "images_png"))
_has_val_data = osp.exists(osp.join(_val_root, "Urban", "images_png")) or osp.exists(osp.join(_val_root, "Rural", "images_png"))

if _has_train_data:
    train_dataset = LoveDATrainDataset(
        data_root=_train_root,
        transform=train_aug,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        num_workers=num_workers,
        shuffle=True,
        drop_last=True,
        pin_memory=True,
    )
else:
    train_dataset = None
    train_loader = None

if _has_val_data:
    val_dataset = LoveDABoundaryValDataset(
        data_root=_val_root,
        transform=val_aug,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        num_workers=num_workers,
        shuffle=False,
        drop_last=False,
        pin_memory=True,
    )
else:
    val_dataset = None
    val_loader = None
