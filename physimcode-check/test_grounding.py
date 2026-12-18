"""Mechanism checks. The optional GPU check uses generated scenes, never a judge."""
import math
import os
import random
import unittest
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from edits import Grammar, apply
from grounding import (GroundedCoder, TAG, ANCHOR, TAU, FRACTION, criterion, choose, constrain, coordinate,
                       difference, entropy_rank, project, step)
from mechanics import parse, render
from score_grounding import canonical, novelty


class Algebra(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(22)

    def test_scores_and_gate(self):
        # Nonlinear sensitivity and variable token lengths. Compute the four gradients separately.
        x = torch.randn(6, 5, dtype=torch.double, requires_grad=True)
        a, b = torch.randn(2, 4, 5, dtype=x.dtype)
        p, q = [torch.randn(k, 6, dtype=x.dtype) for k in (2, 5)]
        def calc(y, s):
            return (s @ torch.tanh(x @ y.T)).log_softmax(1)[:, 0].mean()
        vals = [calc(y, c) for y in (a, b) for c in (p, q)]
        dx = [torch.autograd.grad(v, x, retain_graph=True)[0] for v in vals]
        gamma = vals[0]-vals[1]-vals[2]+vals[3]
        pos = (vals[0]+vals[3])/2
        for anchor in (True, False):
            for sft in (False, True):
                g, _, direction = criterion([float(v.detach()) for v in vals], dx, anchor, sft)
                loss = -pos if sft else F.softplus(-gamma/TAU)-ANCHOR*anchor*pos
                expected = -torch.autograd.grad(loss, x, retain_graph=True)[0]
                self.assertAlmostEqual(float(gamma.detach()), g)
                torch.testing.assert_close(direction, expected)
        self.assertEqual(float(torch.autograd.grad(calc(a*0, p), x)[0].norm()), 0.)
        self.assertEqual(float(criterion([1.,2.,1.,2.], dx[:2]*2, False)[2].norm()), 0.)

    def test_acquisition_metric_and_scale(self):
        scores = [.2, -.3, -.1]
        grads = torch.randn(3, 4, 5, dtype=torch.double)
        u = torch.randn(2, 4, 5, dtype=torch.double)
        physical = u.flatten(1)
        metric = torch.linalg.inv(torch.eye(20)+physical.T @ physical)
        dirs = list(u)
        self.assertTrue(torch.allclose(project(grads[0], dirs).flatten(), metric @ grads[0].flatten()))
        _, weights = choose(scores, grads, dirs)
        p = torch.tensor(scores, dtype=torch.double).softmax(0)
        mu = p @ grads.flatten(1)
        expected = sum(w*((g-mu) @ metric @ (g-mu)) for w, g in zip(p, grads.flatten(1)))
        self.assertAlmostEqual(float(expected), sum(a["priority"] for a in weights))
        views = [SimpleNamespace(key=x, target_norm=torch.tensor(4.)) for x in grads[:2]]
        for rate in (0, FRACTION/2, FRACTION, 2*FRACTION):
            delta, eta = step(grads[0], views, rate)
            self.assertAlmostEqual(float(max((v.key@delta.T).norm()/v.target_norm for v in views)), rate)
        self.assertEqual(entropy_rank(torch.zeros(3, 4)), 0.)
        self.assertAlmostEqual(entropy_rank(torch.eye(3, dtype=torch.double)), 3.)

    def test_response_constraint(self):
        i,j = torch.eye(2, dtype=torch.double).reshape(2,1,2)
        self.assertAlmostEqual(coordinate(i,i,j), .5)
        self.assertAlmostEqual(coordinate(j,i,j), -.5)
        self.assertEqual(coordinate(i*0,i,j), 0)
        self.assertEqual(coordinate(i,i,i*0), 1)
        with self.assertRaises(ValueError):
            coordinate(i,j,j)
        torch.testing.assert_close(constrain(i,j-i,[]), (i+j)/2)
        torch.testing.assert_close(constrain(i,2*i,[]), i*0)
        torch.testing.assert_close(constrain(i,0*i,[]), i)
        a,h,g,y,k,l,v = torch.randn(7,4,5, dtype=torch.double)
        alpha = coordinate(v,k,l)
        self.assertAlmostEqual(coordinate(v,l,k), -alpha)
        normal = h-alpha*a
        raw = project(g,[y])
        b = constrain(raw,normal,[y])
        torch.testing.assert_close(constrain(raw,-normal,[y]), b)
        self.assertAlmostEqual(float((normal*b).sum()), 0)
        self.assertAlmostEqual(float((g*b).sum()), float(b.square().sum()+(b*y).sum().square()))
        self.assertGreater(float((g*b).sum()), 0)

    def test_static_and_counterfactual(self):
        bg = torch.randn(1, 3, 1, 6, 12).expand(4, 3, 2, 6, 12).reshape(144, 12)
        self.assertLess(float(difference(bg, bg*0).norm()), 1e-5)
        self.assertEqual(float(difference(bg, bg).norm()), 0.)
        stroke = torch.randn_like(bg)
        self.assertAlmostEqual(float(difference(stroke, bg).norm()), 12., places=4)
        low = parse("ball(1,.2,6,45,0,.4)+bounce(.2)")
        high = apply(low, "edit(e=0.85)")
        a, b = render(low, 12), render(high, 12)
        self.assertTrue(np.array_equal(a[:8], b[:8]))
        self.assertFalse(np.array_equal(a, b))

    def test_credited_field_must_be_new(self):
        base = parse("spring(1,0,0)+hooke(100)")
        first = apply(base, "edit(u0=0.1)")
        second = apply(base, "edit(k=50)")
        combined = apply(first, "edit(k=50)")
        fresh = apply(first, "edit(k=65)")
        # A synthetic exact-match judge with only a stiffness key.
        def evaluate(ref, data):
            x = data["k"]["value"]
            return {"matched":[dict(gt_name="k",pred_name="k",pred_value=x,within_20pct=x == ref)]}
        judge = SimpleNamespace(evaluate_pair=evaluate)
        past = dict(executed=[p.code() for p in (base,first,second)], proposed=[fresh.code()])
        def count(p, ref):
            return novelty(p, evaluate(ref,p.report())["matched"],past,ref,judge,True)
        self.assertEqual(count(combined,50)["recombination"],1)
        self.assertEqual(count(combined,50)["first_hits"],0)
        self.assertEqual(count(fresh,65)["first_hits"],1)
        self.assertEqual(count(fresh,65)["first_unproposed_hits"],0)

    def test_open_programs(self):
        rng = random.Random(5)
        bases = [parse(c) for c in ("pendulum(1,1,-.5,0)", "spring(1,1,0)+hooke(5)", "ball(1,.2,5,45,0,.4)")]
        for base in bases:
            for trial in (False, True):
                for _ in range(80):
                    grammar = Grammar(base, trial)
                    text = ""
                    while (opts := grammar.next(text)) is not None:
                        self.assertTrue(opts, text)
                        text += rng.choice(opts)
                    obj = apply(base, "edit("+text)
                    self.assertEqual(parse(obj.code()), obj)
        self.assertEqual(canonical(bases[0]), canonical(apply(bases[0], "edit(A=1,w=0,b=0)")))
        for raw in ("edit(b=1e309)", "edit(m=-1)", "edit(L=cos(0))", "exec(1)"):
            with self.assertRaises((ValueError, SyntaxError)):
                apply(bases[0], raw)


@unittest.skipUnless(os.environ.get("PSC_GPU_CHECK"), "set PSC_GPU_CHECK=1 for the real VLM")
class Bridge(unittest.TestCase):
    def test_native_and_dormant(self):
        model = GroundedCoder()
        p = parse("ball(1,.2,6,45,0,.4)")
        for text in ("pendulum(L=1.0)", "ball(v0=1.0,angle=45.0)", "spring(k=1.0)"):
            path = torch.tensor([], dtype=torch.long)
            allowed = Grammar().allowed(model.tok, 0)
            while model.tok.decode(path.tolist()) != text:
                options = [idx for idx in allowed(0, path) if text.startswith(model.tok.decode(path.tolist()+[idx]))]
                self.assertTrue(options)
                path = torch.cat((path, torch.tensor(options[:1])))
        # A shorter batch row may receive another mask call after EOS and padding.
        complete = model.tok.encode("e=0.5)", add_special_tokens=False)
        row = torch.tensor(complete+[model.tok.eos_token_id, model.tok.pad_token_id])
        self.assertEqual(Grammar(p, True).allowed(model.tok, 0)(0, row), [model.tok.eos_token_id])
        a = apply(p, "edit(e=0.20)")
        b = apply(p, "edit(e=0.85)")
        prompt = "Base "+TAG+"\nTarget "+TAG+"\nEdit the ball's restitution."
        x = model.view(render(p, 8))
        dormant = model.pair(prompt, x, model.view(render(a, 8)))
        self.assertEqual(float(dormant.key.norm()), 0.)
        self.assertEqual(float(model.score(dormant, model.zero, "edit(e=0.20)")[1].norm()), 0.)
        base = model.view(render(p, 16))
        pair = model.pair(prompt, base, model.view(render(b, 16)))
        native = model.generate(pair.inputs, 48, Grammar(p, True))
        self.assertEqual(native, model.patch(pair, model.zero, p, trial=True)[5:])
        @torch.no_grad()
        def last_logits(inputs, raw):
            with model.visuals(inputs.views, native=raw) as media:
                return model.net(input_ids=inputs.ids, attention_mask=torch.ones_like(inputs.ids),
                                 **media, use_cache=False, logits_to_keep=1).logits
        frozen = last_logits(pair.inputs, False)
        self.assertTrue(torch.equal(frozen, last_logits(pair.read(model.zero), False)))
        raw = last_logits(pair.inputs, True)
        print("Uncached vs cached vision max logit deviation", float((frozen-raw).abs().max()))
        self.assertEqual(int(frozen.argmax()), int(raw.argmax()))
        score0 = model.score(pair, model.zero, "edit(e=0.85)", grad=False)[0]
        score, grad = model.score(pair, model.zero, "edit(e=0.85)")
        self.assertAlmostEqual(score, score0, places=5)
        self.assertTrue(math.isfinite(score) and float(grad.norm()) > 0)
        # The factorized chain rule must reconstruct the full 2048 x 2048 derivative.
        inp = pair.read(model.zero.requires_grad_(True))
        target = inp.views[-1].residual
        joined = model.append(inp, "e=0.85)")
        n = joined.ids.shape[1]-inp.ids.shape[1]
        model.lm.train()
        with model.visuals(inp.views) as media:
            logits = model.net(input_ids=joined.ids, attention_mask=torch.ones_like(joined.ids), **media,
                               use_cache=False, logits_to_keep=n+1).logits
        u, = torch.autograd.grad(-F.cross_entropy(logits[0,:-1], joined.ids[0,-n:]), target)
        torch.testing.assert_close(u.T @ pair.key, grad, atol=2e-6, rtol=1e-4)
        print("GPU chain rule", float((u.T @ pair.key-grad).abs().max()), "max MiB",
              round(torch.cuda.max_memory_allocated()/2**20), "backward seconds", model.backward_times)


if __name__ == "__main__":
    unittest.main()
