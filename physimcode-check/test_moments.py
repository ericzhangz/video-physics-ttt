import os
import unittest
import torch
from torch.nn import functional as F

import moments as m


class Moments(unittest.TestCase):
    def test_cosine(self):
        g = torch.Generator().manual_seed(8)
        v, base, exe = F.normalize(torch.randn(3, 60, 774, generator=g), dim=-1)
        q, y = m.query(base, v), m.statistic(base, exe)
        expected = (v*exe).sum(-1) - (v*base).sum(-1)
        torch.testing.assert_close((q*y).sum(-1), expected, atol=1e-6, rtol=0)
        torch.testing.assert_close(y[..., -1], -2*(base*y[..., :-1]).sum(-1), atol=1e-6, rtol=0)

    def test_overshoot(self):
        base = torch.tensor([[1., 0.]])
        v = F.normalize(torch.tensor([[.99, .1]]), dim=-1)
        exe = torch.tensor([[0., 1.]])
        r, R = exe-base, v-base
        self.assertTrue(0 < (r*R).sum()/r.square().sum() < .5)
        self.assertLess(m.score(m.query(base, v), m.statistic(base, exe)), 0.)
        self.assertEqual(m.score(m.query(base, base+2), m.statistic(base, base+10)), -60.)
        self.assertEqual(m.score(m.query(base[:, :1], base[:, :1]+2),
                                 m.statistic(base[:, :1], base[:, :1]+10)), -30.)

    def test_moments_of_two_completions(self):
        base = torch.tensor([[1., 0.]])
        exe = torch.tensor([[[.6, .8]], [[.6, -.8]]])
        moment = m.statistic(base, exe).mean(0)
        predicted = m.feasible(base, exe.mean(0)-base)
        torch.testing.assert_close(predicted, moment)
        var = predicted[..., -1] - predicted[..., :-1].square().sum(-1)
        torch.testing.assert_close(var, torch.tensor([.64]))
        q = m.query(base, exe[0])
        torch.testing.assert_close(m.score(q, predicted, probe=True)-m.score(q, predicted), var[0])

    def test_commit_gap_has_a_sharp_ceiling(self):
        b = torch.tensor([[0.,1.]])
        v = torch.tensor([[1.,0.]])
        mu = torch.stack((v,-v))-b
        g = m.score(m.query(b,v),m.feasible(b,mu))
        # Even opposite endpoints of the unit ball can only move the margin by 2 beta.
        model = m.ExecutionModel(2,16,48)
        self.assertEqual(float(g[0]-g[1]), 2.)
        self.assertLess(float(model.beta.detach()*(g[0]-g[1])), 20.946)
        torch.manual_seed(19)
        raw = torch.randn(100,1,2)*10
        realized = m.score(m.query(b,v),m.feasible(b,raw))
        self.assertLessEqual(float(realized.max()-realized.min()), 2.+1e-6)

    def test_fresh_content_at_the_same_clock(self):
        torch.manual_seed(90)
        base, a, b, source = F.normalize(torch.randn(4, 23, 21), dim=-1)
        y = m.statistic(base, torch.stack((a,b)))
        q = m.query(base, source)
        neutral = q.clone()
        neutral[12:, :-1] = 0
        for probe in (False, True):
            change = m.score(q, y, probe=probe)-m.score(neutral, y, probe=probe)
            expected = ((source-base)[12:]*(a-b)[12:]).sum()/len(source)
            torch.testing.assert_close(change[0]-change[1],expected)

    def test_inward_derivative_at_initialization(self):
        base = torch.tensor([[1., 0.]])
        delta = torch.zeros_like(base, requires_grad=True)
        y = m.feasible(base, delta)
        # At the sphere boundary every nonzero feasible target points inward.
        gradient, = torch.autograd.grad(y[0, -1], delta)
        torch.testing.assert_close(gradient, -2*base)


class InnerLoop(unittest.TestCase):
    def test_finite_step_counterexample(self):
        # One deterministic response. The radial target fits after one step,
        # whereas the tangential target fits only geometrically.
        net = m.ExecutionModel(2, 16, 48)
        k = net.keys(torch.randn(1,16), torch.randn(1,16))
        base = torch.tensor([[1.,0.]])
        z = torch.tensor([[.8,.6]])
        v = F.normalize(torch.tensor([[8.,3.]]), dim=-1)
        q = m.query(base, v)
        state, active, _ = net.adapt([k],base,z[None])
        y = net.predict(k,base,active,state,"nonlinear")[0]
        torch.testing.assert_close(y[0,:2], torch.tensor([-.2,21/40]))
        self.assertAlmostEqual(float(m.score(q,m.statistic(base,z))), 1/(5*73**.5), places=6)
        self.assertAlmostEqual(float(m.score(q,y).detach()), -1/(40*73**.5), places=6)
        variance = y[0,2]-y[0,:2].square().sum()
        self.assertAlmostEqual(float(variance.detach()), 27/320, places=6)

    def setUp(self):
        torch.manual_seed(7)
        self.model = m.ExecutionModel(12, 16, 48)
        self.keys = self.model.keys(torch.randn(8, 16), torch.randn(8, 16))
        self.base, self.i, self.j = F.normalize(torch.randn(3, 9, 12), dim=-1)
        self.support = [self.keys[:2], self.keys[2:5]]

    def test_silent_then_active(self):
        for method in ("nonlinear", "softplus", "linear", "lookup", "fixed_hidden"):
            exe = torch.stack([self.base, self.base])
            state, active, losses = self.model.adapt(self.support, self.base, exe, method)
            self.assertFalse(active.any())
            self.assertTrue(all(x.item() == 0 for x in losses))
            if method in ("nonlinear", "softplus"):
                for w, w0 in zip(state, (self.model.gate, self.model.out)):
                    self.assertTrue(torch.equal(w, w0))
            exe[1, 5:] = self.j[5:]
            state, active, _ = self.model.adapt(self.support, self.base, exe, method)
            pred = self.model.predict(self.keys, self.base, active, state, method)
            self.assertFalse(pred[:, :5].count_nonzero())
            self.assertGreater(pred[:, 5:].abs().sum(), 0)
            self.assertGreaterEqual((pred[..., -1]-pred[..., :-1].square().sum(-1)).min(), -1e-6)

    def test_unroll(self):
        model = self.model
        exe = torch.stack((self.i, self.j))
        state, mask, losses = model.adapt(self.support, self.base, exe, meta=True)
        self.assertGreater((state[0]-model.gate).norm(), 0)
        self.assertLess(losses[-1], losses[0])
        y = model.predict(self.keys[5:], self.base, mask, state, "nonlinear")
        query = m.query(self.base, self.i)
        loss = F.cross_entropy((model.beta*m.score(query, y))[None], torch.tensor([1]))
        loss.backward()
        for name, p in model.named_parameters():
            self.assertTrue(p.grad is not None and torch.isfinite(p.grad).all(), name)
            self.assertGreater(p.grad.norm(), 0, name)

    def test_first_step_and_no_order_effect(self):
        model = self.model
        exe = torch.stack([self.i, self.j])
        a = model.adapt(self.support, self.base, exe, steps=1)[0]
        self.assertTrue(torch.equal(a[0], model.gate))
        # At a zero read head, the first raw update is a fixed-feature kernel.
        expected = torch.zeros_like(a[-1][:-1])
        for k, target in zip(self.support, exe):
            r = target-self.base
            v = r-.5*r.square().sum(-1,keepdim=True)*self.base
            left,right = F.linear(model.inputs(k,self.base),model.gate).chunk(2,-1)
            h = F.normalize(F.silu(left)*right,dim=-1)
            expected += .5*(v.T @ h.mean(0))/(len(exe)*len(v))
        torch.testing.assert_close(a[-1][:-1], expected, atol=2e-7, rtol=0)
        b = model.adapt(self.support[::-1], self.base, exe.flip(0))[0]
        c = model.adapt(self.support, self.base, exe)[0]
        for p, q in zip(b, c):
            torch.testing.assert_close(p, q)

    def test_delayed_write_uses_the_same_state(self):
        exe = torch.stack((self.i, self.j))
        for name in ("nonlinear", "linear", "fixed_hidden", "softplus"):
            def write(**kwargs):
                return self.model.adapt(self.support, self.base, exe, name, **kwargs)[0]
            warm = write()
            two = write(initial=warm)
            self.assertFalse(torch.equal(warm[-1], two[-1]))
            for x,y in zip(two, write(steps=6), strict=True):
                torch.testing.assert_close(x, y)


class Physics(unittest.TestCase):
    def test_initial_foreground(self):
        import numpy as np
        from execution import initial_position
        image = np.zeros((30, 80, 3), dtype=np.uint8)
        image[20] = 255
        with self.assertRaises(ValueError):
            initial_position(image)
        image[7:10, 22:30] = 210
        point, used = initial_position(image)
        self.assertTrue(used)
        np.testing.assert_array_equal(point, [29., 8.])
        image[7, 8] = [255, 10, 10]
        point, used = initial_position(image)
        self.assertFalse(used)
        np.testing.assert_array_equal(point, [8., 7.])

    def test_collision(self):
        from mechanics import ball, bounce, trajectory
        obj = ball(1., .2, 2., 45., 0., 1.)
        def features(obj, n):
            xy = torch.tensor(trajectory(obj, n), dtype=torch.float)
            return F.normalize(torch.cat((xy, torch.ones(n, 1)), 1), dim=-1)
        base = features(obj, 12)
        exe = torch.stack([features(obj+bounce(e), 12) for e in (.2, .8)])
        self.assertTrue(torch.equal(exe[0, :5], base[:5]))
        net = m.ExecutionModel(3, 16, 48)
        keys = net.keys(torch.randn(2, 16), torch.randn(2, 16))
        state, active, _ = net.adapt(keys.split(1), base, exe)
        self.assertFalse(active[:5].any())
        self.assertTrue(active[6:].any())
        pred = net.predict(keys, base, active, state, "nonlinear")
        self.assertEqual(pred[:, :5].abs().max(), 0)
        state, _, _ = net.adapt(keys.split(1), base[:5], exe[:, :5])
        self.assertTrue(torch.equal(state[0], net.gate) and torch.equal(state[1], net.out))

    def test_family_and_mechanism(self):
        from edits import Revision
        from mechanics import ball
        grammar = Revision(ball(1., .2, 2., 45., 0., 1.))
        p = grammar.execute("pendulum(L=1.32)", (189, 115))
        self.assertEqual(p.kind, "pendulum")
        for patch, name in (("edit(b=0.435)", "drag"), ("edit(A=1.4,w=2.0)", "drive")):
            changed = Revision(p).execute(patch, None)
            self.assertIn(name, changed.code())
            self.assertEqual(Revision(changed).execute(f"remove({name})", None), p)

    def test_defaults_are_not_written_values(self):
        from edits import Revision
        from mechanics import ball
        from score_grounding import novelty
        p = ball(1., .2, 2., 45., 0., 1.)
        patch = "pendulum(L=1.32)"
        new = Revision(p).execute(patch, (189, 115))
        matched = [dict(within_20pct=True, pred_name=k, gt_name=k, pred_value=v)
                   for k,v in new.values.items()]
        item = dict(patch=patch, executed=[p.code()], proposed=[])
        counts = novelty(new, matched, item, None, None, True)
        self.assertEqual(counts["first_hits_fields"], "L")
        self.assertEqual(counts["unproposed_fields"], "L")
        self.assertEqual(counts["first_unproposed_hits"], 1)


@unittest.skipUnless(os.environ.get("PSC_GPU_CHECK"), "set PSC_GPU_CHECK=1 for the real VLM")
class DecoderCheck(unittest.TestCase):
    def test_shared_keys_and_singleton_frames(self):
        from execution import Decoder, Vision, force
        from mechanics import render, ball, bounce
        dec, vision = Decoder(), Vision()
        p = ball(1., .2, 2., 45., 0., 1.)
        x, y = render(p, 12), render(p+bounce(.6), 12)
        dec.context(p, y, x)
        text = "edit(e=0.617,mu=0.14)"
        pair = dec.decode([force(text),force("pendulum(L=2.4)")])
        again = dec.decode([force(text)])[0]
        self.assertEqual(pair[0][0], text)
        self.assertTrue(torch.equal(pair[0][1], again[1]))
        self.assertGreater(len(again[1]), 5)
        self.assertFalse(any(p.requires_grad for p in dec.net.parameters()))
        self.assertFalse(any(p.requires_grad for p in vision.dino.parameters()))
        online = torch.cat((vision(x[:4]), vision(x[4:], x[3])))
        torch.testing.assert_close(online, vision(x), atol=1.e-6, rtol=0)
