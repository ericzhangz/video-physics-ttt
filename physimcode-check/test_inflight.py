"""Deterministic checks without a checkpoint, a GPU, or any reference labels."""
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from fast_weight import (Snapshot, WIDTH, ETA, TAU, centroid, digit_rows, features,
                         unit, write)
from mechanics import parse, points, frames_of, trajectory, render


class Mechanism(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.rows = digit_rows(torch.nn.Linear(24, 15), list(range(10)))
        self.de = self.rows[8] - self.rows[2]

    def test_four_scores_and_rank_one_vs_autograd(self):
        # Deliberately test a nonzero W. At W=0 a missing sigmoid term can go unnoticed.
        w = (torch.randn(10, WIDTH, dtype=torch.float64)*.3).requires_grad_()
        e, f = self.rows[[8, 2]].double()
        z, y = torch.randn(2, WIDTH, dtype=torch.float64)
        h = unit(torch.randn_like(z))
        gamma = e@w@z - f@w@z - e@w@y + f@w@y
        grad, = torch.autograd.grad(F.softplus(-gamma/TAU), w)
        for rate in (0., ETA/2, ETA, ETA*2):
            out, g, alpha = write(w.detach(), e-f, z-y, eta=rate)
            self.assertAlmostEqual(float(gamma.detach()), g, places=10)
            torch.testing.assert_close(out, w.detach()-rate*grad, atol=1e-11, rtol=1e-11)
            b = self.rows.double()
            torch.testing.assert_close(b@(out-w.detach())@h, alpha*(b@(e-f))*((z-y)@h))
            self.assertEqual(int(torch.linalg.matrix_rank(out-w.detach(), atol=1e-10)), int(rate>0))

    def test_precontact_zero_and_postcontact_signal(self):
        p = [parse(f"ball(1,0.2,6,45,0,0.4)+bounce({e})") for e in (.2, .8)]
        frames = [[centroid(f) for f in frames_of(obj, 12, online=True)] for obj in p]
        pos = np.array([frames[1], *frames]).transpose(1, 0, 2)
        s = Snapshot.initial()
        for i in range(3):
            dz, q = features(i, pos[i*4:i*4+4]-pos[0])
            s, info = s.advance(self.de, dz, q)
            self.assertEqual(info["update_norm"] > 0, i == 2)
        self.assertGreater(float(self.de @ s.live @ unit(s.motion)), 0)

    def test_read_barrier_and_immutable_publication(self):
        before = Snapshot.initial()
        v = unit(torch.randn(WIDTH))
        after, _ = before.advance(self.de, v, v)
        out = after.offsets(self.rows, v)
        self.assertTrue(torch.equal(out[0], -out[2]))
        self.assertGreater(float(out[0].norm()), 0)
        self.assertTrue(torch.equal(out[1], out[3]))
        self.assertEqual(float(out[3].norm()), 0)
        self.assertTrue(torch.equal(after.offsets(self.rows, v, True)[1], out[0]))
        self.assertEqual(float(before.live.norm()), 0)
        # Changing only source motion cannot affect the synthetic training step.
        inverted, _ = before.advance(self.de, v, -v)
        self.assertTrue(torch.equal(after.live, inverted.live))

    def test_online_prefix_matches_independent_restart(self):
        for code in ("pendulum(2,1,-0.7,0)+drag(0.3)", "ball(1,0.2,6,45,0,0.4)+bounce(0.2)",
                     "spring(1,0.6,0)+hooke(5)+drag(0.8)"):
            p = parse(code)
            np.testing.assert_allclose(list(points(p, online=True)), trajectory(p), atol=.001)
            self.assertTrue(np.array_equal(next(frames_of(p, online=True)), render(p, 1)[0]))
            self.assertEqual(parse(p.code()), p)


if __name__ == "__main__":
    unittest.main()
