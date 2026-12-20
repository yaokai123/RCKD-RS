"""Small CPU tests. Run with python checks.py from the repository root."""

import math
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from codec import ScaleHyperpriorsAutoEncoder, read_weights
from distillation import DualPathLoss, Projector, RCKD, kd_weight
from test import prepare_test_images
from train import optimizers


class MethodChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(100)

    def test_selection_and_relation(self):
        teacher = torch.randn(2, 20, 3, 5)
        student = torch.randn_like(teacher, requires_grad=True)
        dpd = DualPathLoss()
        support = dpd.support(teacher)
        self.assertEqual(dpd.pairs.size(1), 120)
        self.assertAlmostEqual(float(dpd.weights.sum()), 1, places=6)
        # Independent, per-image formulation using all ranked channel pairs.
        refs = []
        for i, (t, s) in enumerate(zip(teacher.flatten(2), student.flatten(2))):
            pos = t.square().sum(0).argsort(descending=True)[:7]
            chan = t[:, pos].square().sum(1).argsort(descending=True)[:16]
            self.assertTrue(torch.equal(pos, support[0][i]))
            self.assertTrue(torch.equal(chan, support[1][i]))
            total, norm = 0.0, 0.0
            for p in range(16):
                for q in range(p + 1, 16):
                    w = 2 * math.exp(-0.0025 * (p + q + 2)) / (q - p + 1.5)
                    pair = chan[[p, q]]
                    pt = (t[pair][:, pos] / 4).softmax(0)
                    ps = (s[pair][:, pos] / 4).softmax(0)
                    total += w * (pt * (pt / ps).log()).sum(0).mean()
                    norm += w
            refs.append(16 * total / norm)
        ref = 10 * torch.stack(refs).mean() + torch.nn.functional.smooth_l1_loss(student, teacher)
        actual = dpd(student, teacher, support)
        torch.testing.assert_close(actual, ref, rtol=1e-5, atol=1e-6)
        actual.backward()
        self.assertTrue(torch.isfinite(student.grad).all())
        self.assertGreater(abs(dpd.log_temp.grad.item()), 0)
        self.assertEqual(float(dpd(teacher, teacher, support)), 0.0)

    def test_projector_and_schedule(self):
        self.assertEqual(kd_weight(0), 1)
        self.assertEqual(kd_weight(99), 0)
        self.assertTrue(all(kd_weight(i) > kd_weight(i + 1) for i in range(99)))
        block = Projector(128, 320)
        self.assertIsInstance(block.block[-1], torch.nn.Conv2d)
        self.assertEqual(block(torch.randn(1, 128, 8, 8)).shape, (1, 320, 8, 8))

    def test_student(self):
        student = ScaleHyperpriorsAutoEncoder(192, 320)
        model = RCKD(student, torch.nn.BatchNorm2d(3)).train()
        self.assertFalse(model.teacher.training)
        main, aux = optimizers(model)
        self.assertIn(id(model.dpd.log_temp), {id(p) for p in main.param_groups[0]["params"]})
        self.assertEqual(
            {id(p) for p in aux.param_groups[0]["params"]},
            {id(student.entropy_bottleneck.quantiles)},
        )
        x = torch.rand(1, 3, 64, 64)
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            path = Path(tmp) / "student.pth"
            torch.save({"state_dict": student.state_dict(), "lambda": 0.013}, path)
            weights, lmbda = read_weights(path, student=True)
            self.assertEqual(lmbda, 0.013)
            student.load_state_dict(weights, strict=True)
            student.eval()
            student.update(force=True)
            out = student(x)
            self.assertEqual(
                [tuple(y.shape[1:]) for y in out["student_features"]],
                [(128, 32, 32), (192, 16, 16), (256, 8, 8)],
            )
            coded = student.compress(x)
            rec = student.decompress(**coded)["x_hat"]
            torch.testing.assert_close(out["x_hat"], rec, atol=1e-5, rtol=1e-5)

    def test_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(3):
                Image.new("RGB", (271, 265)).save(root / f"{i}.png")
            path = root / "images.csv"
            first = prepare_test_images(root, None, path, count=2)
            second = prepare_test_images(root, path, None, count=2)
            self.assertEqual([p for _, p in first], [p for _, p in second])
            self.assertEqual(second[0][0]["crop_left"], 7)
            self.assertEqual(second[0][0]["crop_top"], 4)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
