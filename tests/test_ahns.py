"""在 CPU 上用已知得分验证 AHNS 的负例选择、逐对损失和梯度。"""

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from models.general.AHNS import AHNS


def make_model(**options):
    args = AHNS.parse_model_args(argparse.ArgumentParser()).parse_args([])
    # 默认测试设置让目标分恒为 1，便于手算各候选与目标的距离。
    args.device = torch.device('cpu')
    args.candidate_size = 4
    args.p, args.beta = -1.0, 1.0
    vars(args).update(options)
    return AHNS(args, SimpleNamespace(n_users=3, n_items=8))


class TestAHNS(unittest.TestCase):
    def test_default_tie_matches_first_minimum(self):
        scores = torch.tensor([[2., 0.75, 1.25, 0., 4.]], requires_grad=True)
        loss = make_model().loss({'prediction': scores})
        expected = F.softplus(scores[0, 1] - scores[0, 0])
        torch.testing.assert_close(loss, expected, rtol=0, atol=0)
        loss.backward()
        self.assertGreater(scores.grad[0, 1].item(), 0)
        self.assertEqual(scores.grad[0, 2:].count_nonzero().item(), 0)

    def test_weighted_pair_losses_and_gradients(self):
        for mode in ('uniform', 'softmax'):
            with self.subTest(mode=mode):
                model = make_model(ahns_k=3, ahns_weighting=mode, ahns_tau=0.5)
                scores = torch.tensor([[2., 0.25, 1.5, 1., 4.]], requires_grad=True)
                loss = model.loss({'prediction': scores})
                # 按原始列顺序，前三个负例距离为 0.75、0.5、0，最后一个被排除。
                weights = (torch.ones(3) / 3 if mode == 'uniform'
                           else torch.tensor([-1.5, -1., 0.]).softmax(dim=0))
                negative = scores.detach()[0, 1:4]
                diffs = negative - 2.
                torch.testing.assert_close(loss, weights @ F.softplus(diffs))
                loss.backward()
                grad = weights * diffs.sigmoid()
                torch.testing.assert_close(scores.grad[0, 1:4], grad)
                torch.testing.assert_close(scores.grad[0, 0], -grad.sum())
                self.assertEqual(scores.grad[0, 4].item(), 0)
                stats = model.epoch_stats()
                self.assertAlmostEqual(stats['mean_negative'], (weights @ negative).item(), places=6)
                self.assertAlmostEqual(stats['mean_hardness'], (weights @ negative).item() / 2, places=6)

    def test_large_target_and_invalid_hardness_denominator(self):
        model = make_model(ahns_k=2, ahns_weighting='softmax', p=-2., alpha=0.1)
        scores = torch.tensor([[-1., 0.001, 0.004, 0.003, 0.002]], requires_grad=True)
        loss = model.loss({'prediction': scores})
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(scores.grad[0, 1:].nonzero().flatten().tolist(), [1, 2])
        stats = model.epoch_stats()
        self.assertEqual(stats['below_eps_count'], 1)
        self.assertEqual(stats['hardness_coverage'], 0.)
        self.assertIsNone(stats['mean_hardness'])

    def test_invalid_parameters(self):
        for option in (dict(ahns_k=0), dict(ahns_k=5), dict(ahns_tau=0.),
                       dict(ahns_tau=1e-100), dict(ahns_tau=float('nan')), dict(ahns_tau=float('inf'))):
            with self.subTest(option=option), self.assertRaises(ValueError):
                make_model(**option)
        with self.assertRaises(ValueError):
            make_model(ahns_k=3).loss({'prediction': torch.zeros(1, 3)})


if __name__ == '__main__':
    unittest.main()
