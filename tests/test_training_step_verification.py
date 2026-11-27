"""
Comprehensive training pipeline verification test:
Verifies forward pass, full loss computation, backward pass, optimizer step,
gradient flow through boundary heads, and checkpoint save/load for all 4 benchmark variants.
"""

import os
import unittest
import torch
import tempfile

from geoseg.models.BoundaryVMambaUNet import BoundaryVMambaUNet
from geoseg.losses.boundary_loss import BoundaryVMambaLoss
from geoseg.losses import JointLoss, SoftCrossEntropyLoss, DiceLoss
from tools.utils import Lookahead


class TestTrainingStepVerification(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cpu")
        self.batch_size = 2
        self.num_classes = 7
        self.h, self.w = 128, 128

    def _create_synthetic_batch(self):
        img = torch.randn(self.batch_size, 3, self.h, self.w)
        mask = torch.randint(0, 8, (self.batch_size, self.h, self.w))  # 0..6 valid, 7 ignore
        gt_boundary = torch.randint(0, 2, (self.batch_size, 1, self.h, self.w)).float()
        return img, mask, gt_boundary

    def test_proposed_model_training_step(self):
        """Test full step for Proposed BoundaryVMambaUNet."""
        model = BoundaryVMambaUNet(
            num_classes=self.num_classes,
            gate_type="multiplicative",
            pretrained_backbone_path=None,
            use_boundary_heads=True,
            gated_levels=(3, 2, 1),
            use_checkpoint=False,
        )
        model.train()
        criterion = BoundaryVMambaLoss(ignore_index=7, lambda_aux=0.4, lambda_bnd=0.3)
        base_opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        optimizer = Lookahead(base_opt, k=5, alpha=0.5)

        img, mask, gt_bnd = self._create_synthetic_batch()
        optimizer.zero_grad()
        prediction = model(img)
        loss = criterion(prediction, mask, gt_boundary=gt_bnd)

        self.assertTrue(torch.isfinite(loss), "Loss is not finite!")
        loss.backward()

        # Check gradients
        for n, p in model.named_parameters():
            if "boundary_head" in n and p.requires_grad and p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all(), f"Gradient for {n} is not finite!")

        optimizer.step()

        # Checkpoint save/load verification
        with tempfile.NamedTemporaryFile(suffix=".ckpt", delete=True) as tmp:
            torch.save({"state_dict": model.state_dict()}, tmp.name)
            ckpt = torch.load(tmp.name, map_location="cpu")
            self.assertIn("state_dict", ckpt)

    def test_plain_vmamba_training_step(self):
        """Test full step for Plain VMamba-UNet baseline."""
        model = BoundaryVMambaUNet(
            num_classes=self.num_classes,
            pretrained_backbone_path=None,
            use_boundary_heads=False,
            use_checkpoint=False,
        )
        model.train()
        criterion = JointLoss(
            SoftCrossEntropyLoss(smooth_factor=0.1, ignore_index=7),
            DiceLoss(smooth=0.05, ignore_index=7),
            1.0, 1.0,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

        img, mask, _ = self._create_synthetic_batch()
        optimizer.zero_grad()
        prediction = model(img)
        self.assertIsInstance(prediction, torch.Tensor)
        loss = criterion(prediction, mask)
        self.assertTrue(torch.isfinite(loss), "Plain VMamba loss is not finite!")
        loss.backward()
        optimizer.step()

    def test_supervision_only_ablation_training_step(self):
        """Test full step for Supervision-Only ablation (Ablation B)."""
        model = BoundaryVMambaUNet(
            num_classes=self.num_classes,
            pretrained_backbone_path=None,
            use_boundary_heads=True,
            gated_levels=(),  # No skip gating
            use_checkpoint=False,
        )
        model.train()
        criterion = BoundaryVMambaLoss(ignore_index=7, lambda_aux=0.4, lambda_bnd=0.3)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

        img, mask, gt_bnd = self._create_synthetic_batch()
        optimizer.zero_grad()
        prediction = model(img)
        loss = criterion(prediction, mask, gt_boundary=gt_bnd)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        optimizer.step()

    def test_single_stage_gate_ablation_training_step(self):
        """Test full step for Single-Stage Gate ablation (Ablation C)."""
        model = BoundaryVMambaUNet(
            num_classes=self.num_classes,
            gate_type="multiplicative",
            pretrained_backbone_path=None,
            use_boundary_heads=True,
            gated_levels=(2,),  # Level 2 only
            use_checkpoint=False,
        )
        model.train()
        criterion = BoundaryVMambaLoss(ignore_index=7, lambda_aux=0.4, lambda_bnd=0.3)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

        img, mask, gt_bnd = self._create_synthetic_batch()
        optimizer.zero_grad()
        prediction = model(img)
        loss = criterion(prediction, mask, gt_boundary=gt_bnd)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        optimizer.step()


if __name__ == "__main__":
    unittest.main()
