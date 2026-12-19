"""Causal training and matched evaluation clock. A real-time driver can supply the same poll."""
from itertools import islice

import torch

from causal_blocks import EARLY
from internal import decode
from physical_write import FOCUS


class Feed:
    """Only advance the source to requested frame indices. 49..60 score locked training answers."""
    def __init__(self, stream, vision, frames, observed):
        self.stream, self.vision = stream, vision
        self.frames = list(frames)
        self.z = observed

    def through(self, end):
        if not EARLY <= end <= 60:
            raise ValueError("not a visible frame")
        if end > len(self.frames):
            frames = list(islice(self.stream, end - len(self.frames)))
            if len(frames) + len(self.frames) != end:
                raise ValueError("truncated input")
            z = self.vision(frames, previous=self.frames[-1])
            self.z = torch.cat((self.z, z))
            self.frames += frames
        return self.z[:end]


class Redirect(Exception):
    """Cancel a draft before it owns an execution slot."""


class Stop(Exception):
    """End the session without publishing another command."""


def block_read(work, obs, focus, copies):
    """An identical source frontier for all arms, even when their executions diverge."""
    goals = [focus]*len(copies) if isinstance(focus, str) else focus
    values = []
    for goal, c in zip(goals, copies, strict=True):
        if goal == "stale":
            # Negative control. Same clock and local simulations, last observed
            # feature repeated in place of all incoming source features.
            v = torch.cat((obs[:EARLY], obs[EARLY-1].expand(len(obs)-EARLY, -1)))
            values.append(work.observations(v, "motion", c))
        else:
            values.append(work.observations(obs, goal, c))
    return values


def timed(dec, work, feed, policies, bases, copies, focus, start, end, *, cancel_at=None):
    """One token clock per input frame. The environment clock is emulated, not wall time."""
    if end > 48 or end > len(work.z):
        raise ValueError("training/evaluation decisions cannot see future reward frames")

    def poll(step):
        n = min(start+step, end)
        obs = feed.through(n)
        if cancel_at is not None and n >= cancel_at:
            raise Redirect(n)
        return n, block_read(work, obs, focus, copies)
    result = decode(dec, policies, bases, poll)
    if cancel_at is not None:  # a short expression can already be waiting, but not launched
        feed.through(cancel_at)
        raise Redirect(cancel_at)
    return result


def relative(target, base, pred, focus):
    col = FOCUS[focus]
    a = (target[:, col]-base[:, col]).square().sum()
    b = (target[:, col]-pred[:, col]).square().sum()
    return (a-b)/torch.where(a+b>0, a+b, 1.)
