import os
import unittest

import torch

from physical_write import Metric, evidence, inject, write


class Projection(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(65)
        self.metric = Metric(2, 4).double()
        self.g = torch.randn(3, 2, 4, 4, dtype=torch.float64)
        self.b = torch.tensor([.6, -.2, 0.], dtype=torch.float64)

    def test_geometry_and_silent_sibling(self):
        p = self.metric
        torch.testing.assert_close(p(self.g), self.g)
        with torch.no_grad():
            p.tri.normal_(std=.15)
        self.assertGreater((p(self.g)*self.g).sum(), 0)
        basis = p.basis(self.g)
        w = write(basis, self.b)
        torch.testing.assert_close(self.g.flatten(1) @ w.flatten(), self.b)
        # A zero target gets cross-talk under a plain weighted sum.
        naive = write(p(self.g), self.b)
        self.assertGreater(abs((self.g[2]*naive).sum()), 1.e-4)
        # Sequential update including a new column = reproject in the expanded basis.
        old = write(p.basis(self.g[:2]), self.b[:2])
        error = self.b - self.g.flatten(1) @ old.flatten()
        torch.testing.assert_close(old + write(basis, error), w)

    def test_duplicate_or_zero_gradient(self):
        duplicated = torch.cat([self.g, self.g[:1], 0*self.g[:1]])
        target = torch.cat([self.b, self.b[:1], self.b[2:]])
        w = write(self.metric.basis(duplicated), target)
        torch.testing.assert_close(w, write(self.metric.basis(self.g), self.b))
        grad = torch.autograd.grad(w.sum(), self.metric.tri)[0]
        self.assertTrue(grad.isfinite().all())

    def test_outer_derivative_only_changes_unobserved_directions(self):
        p = self.metric
        w = write(p.basis(self.g), self.b)
        train = torch.autograd.grad((self.g[0]*w).sum(), p.tri, retain_graph=True)[0]
        self.assertLess(train.norm(), 1.e-10)
        unseen = torch.randn_like(w)
        dw = torch.autograd.grad((unseen*w).sum(), p.tri)[0]
        self.assertGreater(dw.norm(), .01)
        direction = torch.randn_like(p.tri)
        h = 1.e-5
        with torch.no_grad():
            saved = p.tri.clone()
            def value(t):
                p.tri.copy_(saved+t*direction)
                return (unseen*write(p.basis(self.g), self.b)).sum()
            estimate = (value(h)-value(-h))/(2*h)
            p.tri.copy_(saved)
        torch.testing.assert_close(estimate, (dw*direction).sum(), atol=1.e-7, rtol=1.e-6)

    def test_intent_and_time(self):
        base = torch.zeros(12, 774)
        base[:, 0] = base[:, 768] = 1.
        source = base.clone()
        source[4:, [768,769]] = torch.tensor([0., 1.])
        copies = torch.stack([base.clone(), source.clone()])
        copies[1, 4:, [0,1]] = torch.tensor([0., 1.])
        self.assertFalse(evidence(source[:7], base, copies).any())
        torch.testing.assert_close(evidence(source, base, copies, "motion"), torch.tensor([0., 2.]))
        torch.testing.assert_close(evidence(source, base, copies, "scene"), torch.tensor([0., -2.]))
        self.assertFalse(evidence(source, base, copies).any())
        torch.testing.assert_close(evidence(source[:8], base, copies, "motion"),
                                   evidence(source[:8], base[:8], copies[:, :8], "motion"))

    def test_native_shape_and_zero_initialization(self):
        metric = Metric()
        self.assertEqual(metric.tri.numel(), 264192)
        a = torch.randn(2, 2048).bfloat16()
        weights = torch.zeros(2, 16, 128, 128)
        self.assertTrue(torch.equal(inject(a, weights), a))
        weights[0, 3] = torch.eye(128)
        b = inject(a, weights)
        self.assertTrue(torch.equal(b[0, 384:512], 2*a[0, 384:512]))
        self.assertTrue(torch.equal(b[1], a[1]))


class Control(unittest.TestCase):
    def test_operator_keeps_the_goal_and_loses_only_stale_authorization(self):
        from live_internal import Session
        from types import SimpleNamespace
        s = Session()
        s.work = SimpleNamespace(base=SimpleNamespace(kind="ball"))
        s.command("motion")
        with self.assertRaises(ValueError):
            s.command("trial", 1.1)
        self.assertEqual(s.epoch, 1)
        s.command("trial", .625)
        self.assertEqual((s.goal, s.manual, s.epoch), ("motion", "edit(e=0.625)", 2))
        s.command("stop")
        self.assertIsNone(s.manual)

    def test_late_results_cannot_authorize_a_release(self):
        from flight import Redirect, Stop
        from live_internal import Session
        from internal import Trace
        s = Session()
        s.n, s.pending = 16, "edit("
        s.command("motion")
        with self.assertRaises(Redirect):
            s.release(0, "probe", Trace("keep()", []))
        self.assertEqual(s.log["events"][0]["revoked"], "edit(")
        s.command("stop")
        s.command("joint")
        with self.assertRaises(Stop):
            s.release(1, "answer", Trace("keep()", []))
        self.assertFalse(s.done)
        self.assertEqual(s.goal, "stop")

    def test_last_frame_can_invalidate_a_queued_word(self):
        from live_internal import Session
        from internal import Snapshot
        from types import SimpleNamespace
        s = Session()
        s.n = 60
        s.snapshot = Snapshot(torch.zeros(1), torch.tensor([-.3, .1]))
        path = SimpleNamespace(steps=[SimpleNamespace(choice=0)],
                               scores=lambda dec,constant:[constant])
        self.assertFalse(s.still_current(None, path, 0))
        self.assertEqual(s.log["rechecks"][-1]["changed"], 0)
        path.steps[0].choice = 1
        self.assertTrue(s.still_current(None, path, 0))

    def test_split_before_file_access(self):
        from interaction import source
        from cohort import FIT, HELD
        self.assertTrue(set(FIT).isdisjoint(HELD))
        for sid, split in ((HELD[0], "fit"), (FIT[0], "held")):
            with self.assertRaises(ValueError):
                with source(sid, split):
                    self.fail("source leak")


@unittest.skipUnless(os.environ.get("PSC_GPU_CHECK"), "set PSC_GPU_CHECK for frozen Qwen")
class Native(unittest.TestCase):
    def test_same_prefix_and_live_gradient(self):
        import av
        from itertools import islice
        import numpy as np
        from cohort import FIT
        from fetch import CACHE
        from internal import decode
        from execution import Decoder, initial_position, force
        from inflight import source_frames
        from causal_blocks import draft, simulate
        dec = Decoder()
        with av.open(str(CACHE/"inputs"/(FIT[1]+".mp4"))) as f:
            x = np.stack(list(islice(source_frames(f), 12)))
        _, base = draft(dec, x[:8], initial_position(x[0])[0])
        self.assertEqual(base.kind, "ball")
        dec.context(base, x, simulate(base, 12))
        fixed = force("edit(e=0.615,mu=0.125)")
        raw = []
        def capture(prefix, options, logits, keys):
            raw.append(logits)
            return fixed(prefix, options, logits, keys)
        dec.decode([capture, force("keep()")])
        path, keep = decode(dec, [fixed, force("keep()")])
        for actual, s in zip(raw, path.steps, strict=True):
            self.assertTrue(torch.equal(actual, s.raw))
        metric = Metric().cuda()
        g = path.gradient(dec) - keep.gradient(dec)
        basis = metric.basis(g[None])
        poll = lambda j: (j, [g.new_tensor([float(j > 2)]), None])
        hot, ref = decode(dec, [fixed, fixed], [basis, None], poll)
        self.assertEqual(hot.text, ref.text)
        for live, other, replay in zip(hot.steps, ref.steps, hot.scores(dec, basis=basis), strict=True):
            torch.testing.assert_close(replay, live.raw, rtol=0, atol=1.e-5)
            if live.at <= 2:
                self.assertTrue(torch.equal(live.raw, other.raw))
        self.assertTrue(any(not torch.equal(a.raw, b.raw) for a,b in zip(hot.steps, ref.steps)))
        grad, = torch.autograd.grad(hot.logp(dec, basis=basis), metric.tri)
        self.assertGreater(grad.norm(), 0.)
        self.assertTrue(grad.isfinite().all())
        self.assertFalse(any(p.requires_grad for p in dec.net.parameters()))

        # A materialized write and the factorized path must agree even before sampling.
        from internal import Snapshot
        with torch.no_grad():
            b = g.new_ones(1)
            snapshot = Snapshot(b, write(basis, b))
            left, right = decode(dec, [fixed, fixed], [basis, basis],
                                 lambda j: (j, [snapshot, b]))
        for a,b in zip(left.steps, right.steps, strict=True):
            self.assertTrue(torch.equal(a.raw, b.raw))
