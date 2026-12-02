import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_baseline_round import plan
from eval_baseline_candidates import candidates
from run_train import identity_margin_loss


class BaselineRoundTest(unittest.TestCase):
    def test_grid_is_fixed_and_side_is_last(self):
        jobs = plan()
        self.assertEqual(len(jobs), 13)
        self.assertEqual(len({j['name'] for j in jobs}), 13)
        self.assertTrue(all(j['margin'] == 0 for j in jobs[:12]))
        self.assertEqual(jobs[-1]['name'], 'side_identity_margin')
        self.assertEqual({(j['attack'], j['rec']) for j in jobs[:12]},
                         {(a, r) for a in (1., 2.5, 5., 10.) for r in (.5, 1., 2.)})

    def test_candidate_list_ignores_failed_jobs(self):
        values = candidates({'jobs': {'failed': {'status': 'failed'},
            'ok': {'status': 'complete', 'checkpoint': '/tmp/checkpoint'}}})
        self.assertEqual(values[0][0], 'none')
        self.assertNotIn('failed', [x[0] for x in values])
        self.assertIn('ok', [x[0] for x in values])

    def test_side_loss_has_gradient_but_zero_weight_preserves_main(self):
        attack = torch.tensor([0.8, 0.6], requires_grad=True)
        target = torch.tensor([1., 0.])
        negatives = torch.tensor([[0., 1.]])
        loss = identity_margin_loss(attack, target, negatives)
        self.assertAlmostEqual(float(loss), .3, places=6)
        gradient = torch.autograd.grad(loss, attack, retain_graph=True)[0]
        self.assertGreater(float(gradient.norm()), 0)
        gradient_zero = torch.autograd.grad(0 * loss, attack)[0]
        self.assertEqual(float(gradient_zero.norm()), 0)

    def test_empty_negatives_safe(self):
        attack = torch.tensor([1., 0.], requires_grad=True)
        loss = identity_margin_loss(attack, attack.detach(), torch.empty((0, 2)))
        self.assertEqual(float(loss), 0)
        loss.backward()
        self.assertTrue(torch.isfinite(attack.grad).all())


if __name__ == '__main__':
    unittest.main()
