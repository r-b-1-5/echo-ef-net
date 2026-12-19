"""Numerical regression for the differentiable volume and ED/ES contract."""

import unittest

import torch

from src.training.objectives import combined_objective, soft_simpson_volume


class ObjectiveNumericsTests(unittest.TestCase):
    def test_soft_volume_and_detached_pca_gradient_reference(self):
        # Fixed float64 reference guards the sampled-volume calculation and its
        # intentional detached-eigenvector gradient against numerical drift.
        y, x = torch.meshgrid(torch.arange(18, dtype=torch.float64),
                              torch.arange(22, dtype=torch.float64), indexing='ij')
        prob = (0.05 + 0.9 * torch.exp(-((x - 9.2) ** 2 / 15 + (y - 8.1) ** 2 / 35)))
        prob = prob.unsqueeze(0).requires_grad_()
        volume = soft_simpson_volume(prob, n_discs=12, n_samples=64)
        volume.sum().backward()
        self.assertAlmostEqual(volume.item(), 134.20043249998415, places=6)
        for index, expected in [((8, 9), 2.192110940863275),
                                ((5, 7), 3.9006023680702477),
                                ((12, 13), 2.449855795138345),
                                ((0, 0), 17.288816755739532)]:
            self.assertAlmostEqual(prob.grad[0, *index].item(), expected, places=5)
        self.assertTrue(torch.isfinite(prob.grad).all())

    def test_objective_interprets_channel_pairs_as_ed_then_es(self):
        y, x = torch.meshgrid(torch.arange(32), torch.arange(32), indexing='ij')
        ed = ((x - 16) ** 2 / 80 + (y - 16) ** 2 / 150 < 1).float()
        es = ((x - 16) ** 2 / 25 + (y - 16) ** 2 / 60 < 1).float()
        logits = torch.stack([1 - ed, ed, 1 - es, es]).unsqueeze(0) * 8
        masks = torch.stack([ed, es]).unsqueeze(0)
        result = combined_objective(logits, masks, torch.tensor([50.]), n_discs=12)
        swapped = combined_objective(logits[:, [2, 3, 0, 1]], masks.flip(1),
                                     torch.tensor([50.]), n_discs=12)
        self.assertGreater(result['edv_soft'].item(), result['esv_soft'].item())
        self.assertGreater(result['ef_pred_soft'].item(), 0)
        torch.testing.assert_close(result['edv_soft'], swapped['esv_soft'])
        torch.testing.assert_close(result['esv_soft'], swapped['edv_soft'])
        self.assertLess(swapped['ef_pred_soft'].item(), 0)


if __name__ == '__main__':
    unittest.main()
