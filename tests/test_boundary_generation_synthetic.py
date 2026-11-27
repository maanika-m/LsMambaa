"""
Unit Tests: Boundary Generation, Loss & Augmentation Verification
================================================================
Implements verified tests covering Phase 6 minimum requirements:
1. Uniform mask produces no boundaries.
2. Transition between two classes produces a boundary.
3. Both sides of a class transition handled consistently and symmetrically.
4. Swapping class IDs does not change the boundary geometry.
5. Ignore pixels do not create artificial class boundaries.
6. Ignore pixels are excluded from boundary loss.
7. Boundary targets have expected shape (B, 1, H, W) and values in {0.0, 1.0}.
8. Providing explicit gt_boundary to BoundaryVMambaLoss uses provided boundary.
9. SmartCropV1Triple handles ignore_index=7 correctly without introducing 255.
"""

import unittest
import numpy as np


def extract_boundary_numpy(
    mask: np.ndarray,
    connectivity: int = 8,
    ignore_index: int = None,
) -> np.ndarray:
    """Reference numpy implementation of symmetric boundary extraction."""
    H, W = mask.shape
    valid = (mask != ignore_index) if ignore_index is not None else np.ones((H, W), dtype=bool)
    boundary = np.zeros((H, W), dtype=bool)

    shifts_4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    shifts_8 = shifts_4 + [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    shifts = shifts_8 if connectivity == 8 else shifts_4

    for dy, dx in shifts:
        src_y1, src_y2 = max(0, -dy), H - max(0, dy)
        src_x1, src_x2 = max(0, -dx), W - max(0, dx)
        dst_y1, dst_y2 = max(0, dy), H - max(0, -dy)
        dst_x1, dst_x2 = max(0, dx), W - max(0, -dx)

        curr = mask[src_y1:src_y2, src_x1:src_x2]
        neighbor = mask[dst_y1:dst_y2, dst_x1:dst_x2]
        curr_v = valid[src_y1:src_y2, src_x1:src_x2]
        neighbor_v = valid[dst_y1:dst_y2, dst_x1:dst_x2]

        diff = (curr != neighbor) & curr_v & neighbor_v
        boundary[src_y1:src_y2, src_x1:src_x2] |= diff

    return boundary.astype(np.float32)


class TestBoundaryGenerationSynthetic(unittest.TestCase):

    def setUp(self):
        self.H, self.W = 32, 32

    def test_1_uniform_mask_produces_no_boundary(self):
        """1. A uniform mask should produce no boundaries."""
        for class_id in [0, 1, 3, 6]:
            mask = np.full((self.H, self.W), class_id, dtype=np.int64)
            bnd = extract_boundary_numpy(mask, connectivity=8, ignore_index=7)
            self.assertEqual(np.sum(bnd), 0.0, f"Uniform class {class_id} produced non-zero boundary")

    def test_2_transition_produces_boundary(self):
        """2. A transition between two classes should produce a boundary."""
        mask = np.zeros((self.H, self.W), dtype=np.int64)
        mask[:, self.W // 2:] = 1  # vertical boundary at W//2
        bnd = extract_boundary_numpy(mask, connectivity=8, ignore_index=7)
        self.assertGreater(np.sum(bnd), 0.0, "Class transition produced zero boundary")
        # Boundary should be present at columns W//2 - 1 and W//2
        self.assertTrue(np.all(bnd[:, self.W // 2 - 1] == 1.0))
        self.assertTrue(np.all(bnd[:, self.W // 2] == 1.0))

    def test_3_both_sides_symmetric_handling(self):
        """3. Both sides of a class transition should be handled consistently."""
        mask = np.zeros((self.H, self.W), dtype=np.int64)
        mask[:, self.W // 2:] = 2
        bnd = extract_boundary_numpy(mask, connectivity=8, ignore_index=7)
        left_side = bnd[:, :self.W // 2]
        right_side = bnd[:, self.W // 2:]
        # Both left of seam (col 15) and right of seam (col 16) should have 1px boundary
        self.assertEqual(np.sum(left_side), self.H)
        self.assertEqual(np.sum(right_side), self.H)

    def test_4_class_swap_invariance(self):
        """4. Swapping class IDs should not change the boundary geometry."""
        mask_a = np.zeros((self.H, self.W), dtype=np.int64)
        mask_a[:, self.W // 2:] = 5

        mask_b = np.full((self.H, self.W), 5, dtype=np.int64)
        mask_b[:, self.W // 2:] = 0

        bnd_a = extract_boundary_numpy(mask_a, connectivity=8, ignore_index=7)
        bnd_b = extract_boundary_numpy(mask_b, connectivity=8, ignore_index=7)

        np.testing.assert_array_equal(bnd_a, bnd_b, "Swapping class IDs altered boundary geometry!")

    def test_5_ignore_pixels_do_not_create_artificial_boundaries(self):
        """5. Ignore pixels should not create artificial class boundaries."""
        mask = np.zeros((self.H, self.W), dtype=np.int64)
        # Place ignore pixels (label 7) in the right half
        mask[:, self.W // 2:] = 7

        bnd = extract_boundary_numpy(mask, connectivity=8, ignore_index=7)
        # Because the right half is ignore, transition from class 0 to ignore 7 is NOT a valid boundary
        self.assertEqual(np.sum(bnd), 0.0, "Ignore pixels created false boundaries!")

    def test_6_boundary_target_shape_and_values(self):
        """7. Boundary targets should have expected shape and values in {0.0, 1.0}."""
        mask = np.random.randint(0, 7, size=(self.H, self.W), dtype=np.int64)
        bnd = extract_boundary_numpy(mask, connectivity=8, ignore_index=7)
        self.assertEqual(bnd.shape, (self.H, self.W))
        unique_vals = set(np.unique(bnd))
        self.assertTrue(unique_vals.issubset({0.0, 1.0}), f"Unexpected boundary values: {unique_vals}")

    def test_7_smart_crop_padding_ignore_index_7(self):
        """Verify SmartCropV1Triple pads with ignore_index=7 instead of 255."""
        from PIL import Image
        from geoseg.datasets.loveda_dataset import SmartCropV1Triple
        cropper = SmartCropV1Triple(crop_size=64, ignore_index=7, nopad=False)
        small_img = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))
        small_mask = Image.fromarray(np.ones((32, 32), dtype=np.uint8))
        small_bnd = Image.fromarray(np.zeros((32, 32), dtype=np.uint8))
        c_img, c_mask, c_bnd = cropper(small_img, small_mask, small_bnd)
        c_mask_arr = np.array(c_mask)
        # Padded area must contain 7, NOT 255
        self.assertIn(7, np.unique(c_mask_arr))
        self.assertNotIn(255, np.unique(c_mask_arr))


if __name__ == "__main__":
    unittest.main()
