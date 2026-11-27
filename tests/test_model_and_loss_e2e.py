"""
End-to-end forward pass, multi-task loss calculation, and backward pass gradient flow tests
for BoundaryVMambaUNet and BoundaryVMambaLoss.
"""

import unittest
import torch
from geoseg.models.BoundaryVMambaUNet import BoundaryVMambaUNet
from geoseg.losses.boundary_loss import BoundaryVMambaLoss


class TestModelAndLossE2E(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cpu")

    def test_train_forward_shapes_and_aux(self):
        model = BoundaryVMambaUNet(num_classes=7, pretrained_backbone_path=None, use_checkpoint=False)
        model.train()
        x = torch.randn(2, 3, 256, 256)
        prediction = model(x)
        self.assertIsInstance(prediction, tuple)
        seg_logits, aux = prediction
        self.assertEqual(seg_logits.shape, (2, 7, 256, 256))
        self.assertIn("final_boundary", aux)
        self.assertIn("boundary4", aux)
        self.assertIn("boundary3", aux)
        self.assertIn("boundary2", aux)
        self.assertIn("seg_aux", aux)
        self.assertEqual(aux["final_boundary"].shape, (2, 1, 256, 256))
        self.assertEqual(aux["boundary4"].shape, (2, 1, 8, 8))
        self.assertEqual(aux["boundary3"].shape, (2, 1, 16, 16))
        self.assertEqual(aux["boundary2"].shape, (2, 1, 32, 32))
        self.assertEqual(aux["seg_aux"].shape, (2, 7, 256, 256))

    def test_eval_forward_shape(self):
        model = BoundaryVMambaUNet(num_classes=7, pretrained_backbone_path=None, use_checkpoint=False)
        model.eval()
        x = torch.randn(2, 3, 256, 256)
        with torch.no_grad():
            out = model(x)
        self.assertIsInstance(out, torch.Tensor)
        self.assertEqual(out.shape, (2, 7, 256, 256))

    def test_eval_return_aux_forward(self):
        model = BoundaryVMambaUNet(num_classes=7, pretrained_backbone_path=None, use_checkpoint=False)
        model.eval()
        x = torch.randn(2, 3, 256, 256)
        with torch.no_grad():
            out = model(x, return_aux=True)
        self.assertIsInstance(out, tuple)
        seg_logits, aux = out
        self.assertEqual(seg_logits.shape, (2, 7, 256, 256))
        self.assertEqual(aux["final_boundary"].shape, (2, 1, 256, 256))

    def test_backward_gradient_flow_all_heads(self):
        torch.manual_seed(42)
        model = BoundaryVMambaUNet(num_classes=7, pretrained_backbone_path=None, use_checkpoint=False)
        model.train()
        x = torch.randn(2, 3, 256, 256)
        prediction = model(x)

        criterion = BoundaryVMambaLoss(ignore_index=7)
        targets = torch.randint(0, 8, (2, 256, 256))
        gt_boundary = torch.randint(0, 2, (2, 1, 256, 256)).float()
        loss = criterion(prediction, targets, gt_boundary=gt_boundary)
        self.assertGreater(loss.item(), 0.0)

        loss.backward()

        seg_grad = model.decoder.segmentation_head[2].weight.grad
        bnd4_grad = model.decoder.boundary_head4.head[1].weight.grad
        aux_grad = model.decoder.aux_segmentation_head[2].weight.grad

        self.assertIsNotNone(seg_grad)
        self.assertGreater(seg_grad.norm().item(), 0.0)
        self.assertIsNotNone(bnd4_grad)
        self.assertGreater(bnd4_grad.norm().item(), 0.0)
        self.assertIsNotNone(aux_grad)
        self.assertGreater(aux_grad.norm().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
