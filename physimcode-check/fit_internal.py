"""Tiny on-policy outer loop. Only the preconditioner changes across source clips."""
from itertools import islice
import json
from time import perf_counter

from safetensors.torch import save_file
import torch

from causal_blocks import EARLY, LAST, simulate
from cohort import FIT, INTERNAL_RESULTS as OUT
from execution import Decoder, Vision
from flight import Feed, timed, relative
from interaction import SEED, setup, source
from live_execution import sample
from physical_write import Metric


def log_probs(dec, paths, bases):
    """Check the probability of the sampled on-policy path before differentiating it."""
    values, errors = [], []
    for path, basis in zip(paths, bases, strict=True):
        scores = path.scores(dec, basis=basis)
        gap = torch.stack([(l.detach()-s.raw).abs().max() for l,s in zip(scores, path.steps)])
        values.append(sum(l.log_softmax(0)[s.choice] for l,s in zip(scores, path.steps)))
        errors.append(float(gap.max()))
        if not gap.isfinite().all() or errors[-1] > 1.e-5:
            raise ArithmeticError(f"native/cached logit mismatch: {path.text} {errors[-1]}")
    return torch.stack(values), max(errors)


def episode(sid, dec, vision, metric, seed, focus):
    with source(sid, "fit") as stream:
        frames = list(islice(stream, EARLY))
        work, obs = setup(dec, vision, frames, LAST)
        feed = Feed(stream, vision, frames, obs)
        before = [work.basis(metric)]*2
        probes = timed(dec, work, feed, [sample(seed), sample(seed+1)], before, [None]*2,
                       focus, EARLY, 32)
        extra = [work.run(dec, vision, p) for p in probes]
        after = [work.basis(metric, c) for c in extra]
        answers = timed(dec, work, feed, [sample(seed+2), sample(seed+3)], after, extra,
                        focus, 36, 48)
        programs = [dec.rule.execute(a.text, work.origin) for a in answers]
        probe_ll, gap_a = log_probs(dec, probes, before)
        answer_ll, gap_c = log_probs(dec, answers, after)
        # Only now can the answer be judged. No selection or backpropagation into the simulator.
        target = feed.through(LAST)[48:]
        pred = [vision(simulate(c, LAST))[48:] for c in programs]
        rewards = torch.stack([relative(target, work.z[48:], z, focus) for z in pred])
    adv = (rewards - rewards.flip(0)).detach()
    def objective(ll):
        return -(adv*ll).mean()
    losses = [objective(probe_ll), objective(answer_ll)]
    derivatives = [torch.autograd.grad(loss, metric.tri, retain_graph=(j==0))[0]
                   for j, loss in enumerate(losses)]
    if probes[0].text == probes[1].text:
        # Identical histories and actions under opposite advantages cancel analytically.
        torch.testing.assert_close(probe_ll[0], probe_ll[1])
        derivatives[0].zero_()
    grad = sum(derivatives)
    if not grad.isfinite().all() or not rewards.isfinite().all():
        raise FloatingPointError("invalid episode")
    stats = dict(id=sid, seed=seed, focus=focus, **work.info(),
                 actions=[p.text for p in probes], answers=[p.text for p in answers],
                 rewards=rewards.tolist(), actor_grad=float(derivatives[0].norm()),
                 code_grad=float(derivatives[1].norm()), grad=float(grad.norm()),
                 logp_probe=probe_ll.detach().tolist(), logp_code=answer_ll.detach().tolist(),
                 replay_error=max(gap_a, gap_c), last_frame=max(p.steps[-1].at for p in answers))
    return grad, stats


def train():
    folder = OUT/"fit"
    if (OUT/"metric.safetensors").exists() or any(folder.glob("*.json")):
        raise FileExistsError("choose an empty PSC_INTERNAL_RESULTS for a new run")
    folder.mkdir(exist_ok=True, parents=True)
    dec, vision, metric = Decoder(), Vision(), Metric().cuda()
    optim = torch.optim.Adam(metric.parameters(), lr=.001)
    for step, (focus, sid) in enumerate((f,s) for f in ("joint", "motion") for s in FIT):
        start = perf_counter()
        grad, row = episode(sid, dec, vision, metric, SEED+100+4*step, focus)
        if grad.count_nonzero():
            optim.zero_grad(set_to_none=True)
            metric.tri.grad = grad
            optim.step()
        row.update(step=step, metric_norm=float(metric.tri.detach().norm()),
                   seconds=round(perf_counter()-start, 3),
                   peak_mib=round(torch.cuda.max_memory_allocated()/2**20, 1))
        (folder/f"{step:02d}.json").write_text(json.dumps(row, allow_nan=False, indent=2)+"\n")
        print(step, sid, focus, row["actions"], row["answers"], row["rewards"],
              "grad", row["grad"], "replay", row["replay_error"], row["seconds"], flush=True)
    save_file(metric.state_dict(), OUT/"metric.safetensors",
              metadata={"fit":",".join(FIT), "episodes":str(step+1), "seed":str(SEED)})


if __name__ == "__main__":
    train()
