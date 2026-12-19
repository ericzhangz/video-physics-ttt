import json
import unittest

import numpy as np

import torch
from torch.nn.functional import normalize

from moments import ExecutionModel, PathWrite, statistic, query, score
from cohort import EXECUTION_RESULTS
from mechanics import Program, parse, render, trajectory
from retention import retained


class Physics(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.base, self.obs, a, b = normalize(torch.randn(4, 9, 12), dim=-1)
        self.exec = torch.stack((a, b))
        self.paths = torch.randn(2, 9, 20)

    def test_shared_prefix_and_null(self):
        inner = ExecutionModel(12, 16, 48)
        k = inner.keys(torch.randn(3, 16), torch.randn(3, 16))
        first = inner.increments(k, self.base, "", ["edit", "pend", "keep"])
        self.assertEqual(first[2].count_nonzero(), 0)
        second = inner.increments(k, self.base, "edit(", ["b", "k", "m"])
        torch.testing.assert_close(second.sum(0), torch.zeros_like(second[0]))
        paths = first[0] + second[:2]
        w = PathWrite(self.base, paths, self.exec)
        torch.testing.assert_close(w.predict(paths, 9), statistic(self.base, self.exec),
                                   atol=3e-6, rtol=1e-5)
        self.assertEqual(float(w.gain(first[2:], self.obs)), 0.)

    def test_duplicate_and_noop(self):
        x = torch.cat([self.paths, self.paths[:1]])
        self.exec[0] = self.base
        y = torch.cat([self.exec, self.exec[:1]])
        w = PathWrite(self.base, x, y)
        torch.testing.assert_close(w.gain(x, self.obs), score(query(self.base, self.obs), statistic(self.base, y)))
        silent = PathWrite(self.base, x, self.base.expand_as(y))
        self.assertEqual(int(silent.predict(x, 9).count_nonzero()), 0)

    def test_common_spring_scale_is_unobservable_in_our_renderer(self):
        for sid in ("022", "072", "122"):
            with self.subTest(sid=sid):
                record = json.loads((EXECUTION_RESULTS / "dev" / f"{sid}.json").read_text())
                a = parse(record["base"])
                self.assertEqual(a.kind, "spring")
                b = Program(a.kind, {k: 2*v if k in ("m", "k", "b") else v for k,v in a.values.items()})
                self.assertNotEqual(a, b)
                np.testing.assert_array_equal(trajectory(a, 60), trajectory(b, 60))
                np.testing.assert_array_equal(render(a, 60), render(b, 60))

    def test_clock_and_direct_read(self):
        self.exec[:, :3] = self.base[:3]
        w = PathWrite(self.base, self.paths, self.exec)
        self.assertEqual(int(w.predict(self.paths, 3).count_nonzero()), 0)
        short = PathWrite(self.base[:5], self.paths[:, :5], self.exec[:, :5])
        torch.testing.assert_close(w.gain(self.paths, self.obs[:5]), short.gain(self.paths, self.obs[:5]))
        with self.assertRaises(ValueError):
            short.gain(self.paths, self.obs)
        expected = ((self.exec-self.base)*self.obs).sum(-1).mean(-1)
        torch.testing.assert_close(w.gain(self.paths, self.obs), expected)

    def test_retention_does_not_see_held(self):
        x = dict(id="anonymous", base="C", initial="init", support=["p", "q"],
                 predictions={"live": dict(executed=["C", "P", "Q", "L"])},
                 calibration=[dict(patch="p", code="P", joint=0.0),
                              dict(patch="q", code="Q", joint=-0.1),
                              dict(patch="x", code="X", joint=10.)])
        self.assertEqual(retained(x)["index"], 0)
        x["calibration"][1]["joint"] = 0.01
        self.assertEqual(retained(x)["index"], 2)

    def test_code_credit_excludes_prior_and_direct_read(self):
        from code_credit import logp, write_gradient
        model = ExecutionModel(12, 16, 48)
        hidden, rows = torch.randn(2, 6, 16)
        initial = (model.gate, model.out)
        for update in (True, False):
            keys = model.keys(hidden, rows)
            trace = [(torch.tensor([1., 0.]), keys[4:].detach(), 0, torch.tensor([False, True]))]
            y = self.exec if update else self.base.expand_as(self.exec)
            state, _, _ = model.adapt([keys[:2], keys[2:4]], self.base, y, meta=True)
            active = torch.ones(len(self.base), dtype=torch.bool)
            # The query is active even with a silent support, so the direct prior derivative survives.
            def read(w):
                return logp(trace, model, w, self.base, self.obs, active)
            objective = read(state)
            parameters = (model.key.weight, model.time.weight, *initial)
            full = torch.autograd.grad(objective, parameters, retain_graph=True)
            direct = read(tuple(p + (w-p).detach() for w, p in zip(state, initial)))
            bypass = torch.autograd.grad(direct, parameters, allow_unused=True)
            self.assertGreater(bypass[-1].norm(), 0.)
            through = write_gradient(model, state, objective)
            for v, total, old in zip(through.values(), full, bypass):
                expected = total if old is None else total-old
                self.assertAlmostEqual(v, float(expected.norm()), places=5)
                self.assertEqual(v > 0, update)
