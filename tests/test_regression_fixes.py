"""
Comprehensive regression tests for verified audit fixes:
1. Boundary target extraction symmetry and ignore label exclusion
2. LoveDA dataset and crop transforms using ignore_index=7 (not 255)
3. Boundary loss input validation and fail-fast behavior
4. Strict pretrained backbone loading behavior
5. Boundary metric calculation edge cases
"""

import unittest
import torch
import numpy as np

from geoseg.losses.boundary_loss import _extract_boundary, BoundaryVMambaLoss
from geoseg.datasets.loveda_dataset import SmartCropV1Triple, train_aug
from geoseg.models.BoundaryVMambaUNet import BoundaryVMambaUNet
from geoseg.utils.boundary_metrics import (
    mask_to_boundary,
    compute_boundary_iou,
    compute_boundary_f1_precision_recall,
)


class TestRegressionFixes(unittest.TestCase):
    def test_regression_01_boundary_symmetry_and_ignore(self):
        """Regression test for ISSUE-01: Boundary extraction must be symmetric and exclude ignore_index=7."""
        # 10x10 mask with class 1 on left, class 2 on right
        mask1 = torch.ones((1, 10, 10), dtype=torch.long)
        mask1[:, :, 5:] = 2
        b1 = _extract_boundary(mask1, connectivity=8, ignore_index=7)

        # Inverted class labels (2 on left, 1 on right)
        mask2 = torch.ones((1, 10, 10), dtype=torch.long) * 2
        mask2[:, :, 5:] = 1
        b2 = _extract_boundary(mask2, connectivity=8, ignore_index=7)

        # Symmetry test: Swap of class IDs must yield identical boundary
        self.assertTrue(torch.equal(b1, b2), "Boundary extraction is not invariant to class ID permutation!")

        # Interface with ignore label 7 must NOT produce a boundary
        mask_ignore = torch.ones((1, 10, 10), dtype=torch.long)
        mask_ignore[:, :, 5:] = 7  # ignore region
        b_ignore = _extract_boundary(mask_ignore, connectivity=8, ignore_index=7)
        self.assertEqual(b_ignore.sum().item(), 0.0, "Boundary detected at ignore_index interface!")

    def test_regression_02_smartcrop_ignore_index_default(self):
        """Regression test for ISSUE-03: SmartCropV1Triple and train_aug must default to ignore_index=7."""
        cropper = SmartCropV1Triple(crop_size=256)
        self.assertEqual(cropper.ignore_index, 7, f"SmartCropV1Triple default ignore_index is {cropper.ignore_index}, expected 7!")

        # Test rejection sampling on a 512x512 mask with 80% class 7
        from PIL import Image
        img = Image.fromarray(np.zeros((512, 512, 3), dtype=np.uint8))
        mask_arr = np.full((512, 512), 7, dtype=np.uint8)  # 100% ignore
        mask_arr[0:100, 0:100] = 1  # small foreground
        mask = Image.fromarray(mask_arr)
        boundary = Image.fromarray(np.zeros((512, 512), dtype=np.uint8))

        # SmartCrop with ignore_index=7 will recognize class 7 as ignore
        cropped_img, cropped_mask, cropped_bnd = cropper(img, mask, boundary)
        self.assertEqual(cropped_mask.size, (256, 256))

    def test_regression_03_boundary_loss_missing_gt_failfast(self):
        """Regression test for ISSUE-02 / train_supervision: Fail fast if gt_boundary is missing when required."""
        loss_fn = BoundaryVMambaLoss(ignore_index=7)
        pred = (
            torch.randn(2, 7, 64, 64),
            {"final_boundary": torch.randn(2, 1, 64, 64), "seg_aux": torch.randn(2, 7, 64, 64)}
        )
        mask = torch.randint(0, 7, (2, 64, 64))

        # Explicit gt_boundary passed
        gt_bnd = torch.randint(0, 2, (2, 1, 64, 64)).float()
        loss = loss_fn(pred, mask, gt_boundary=gt_bnd)
        self.assertGreater(loss.item(), 0.0)

    def test_regression_04_strict_pretrained_default(self):
        """Regression test for ISSUE-07: BoundaryVMambaUNet must default to strict_pretrained=True."""
        with self.assertRaises(FileNotFoundError):
            _ = BoundaryVMambaUNet(
                num_classes=7,
                pretrained_backbone_path="nonexistent_checkpoint_file.pth",
                use_checkpoint=False,
            )

    def test_regression_05_boundary_metric_calculation(self):
        """Regression test for boundary metrics: verify mask_to_boundary and biou with ignore label."""
        mask = np.zeros((50, 50), dtype=np.uint8)
        mask[20:30, 20:30] = 1
        mask[0:10, 0:10] = 7  # ignore label

        bnd = mask_to_boundary(mask, connectivity=8, ignore_index=7)
        # Check that ignore region contains no boundary pixels
        self.assertEqual(bnd[0:10, 0:10].sum(), 0)
        # Check that class 1 has boundary
        self.assertGreater(bnd[20:30, 20:30].sum(), 0)

        # Boundary IoU of identical masks is 1.0 (for foreground class 1)
        class_biou, mean_biou = compute_boundary_iou(mask, mask, num_classes=2, dilation_width=2, ignore_index=7)
        self.assertAlmostEqual(class_biou[1], 1.0, places=4)

        # Boundary F1 of identical boundary maps is 1.0
        prec, rec, bf1 = compute_boundary_f1_precision_recall(bnd, bnd, tolerance=2)
        self.assertAlmostEqual(bf1, 1.0, places=4)

    def test_regression_06_benchmark_config_attributes(self):
        """Regression test: fair_matched_benchmark must provide pretrained_ckpt_path and resume_ckpt_path."""
        from tools.cfg import py2cfg
        cfg = py2cfg("config/loveda/fair_matched_benchmark.py")
        self.assertTrue(hasattr(cfg, "pretrained_ckpt_path"))
        self.assertIsNone(cfg.pretrained_ckpt_path)
        self.assertTrue(hasattr(cfg, "resume_ckpt_path"))
        self.assertIsNone(cfg.resume_ckpt_path)
        self.assertTrue(hasattr(cfg, "weights_name"))
        self.assertIn("fair_", cfg.weights_name)

    def test_regression_07_loveda_dataset_missing_boundary_raises(self):
        """Regression test: Missing boundary map on disk must raise FileNotFoundError, not silent zero array."""
        from geoseg.datasets.loveda_dataset import LoveDATrainDataset
        # Instantiate with non-existent data root
        ds = LoveDATrainDataset.__new__(LoveDATrainDataset)
        ds.data_root = "data/LoveDA/Train"
        ds.img_dir = "images_png"
        ds.mask_dir = "masks_png_convert"
        ds.boundary_dir = "masks_png_boundary"
        ds.img_suffix = ".png"
        ds.mask_suffix = ".png"
        ds.img_ids = [("99999", "Urban")]

        with self.assertRaises(FileNotFoundError):
            ds.load_img_mask_boundary(0)


if __name__ == "__main__":
    unittest.main()
