"""Wall-clock pilot with a steerable, revocable live program. No judge in this process."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import json
from threading import Condition, Event
from time import perf_counter

from causal_blocks import EARLY, LAST, simulate
from cohort import FIT, HELD
from evaluate_internal import checkpoint, contrast, greedy
from edits import DOMAINS
from execution import Decoder, Vision, force
from fit_internal import OUT
from flight import Feed, Redirect, Stop
from interaction import SEED, source, setup
from internal import Snapshot, decode
from live_execution import sample
from mechanics import FPS
from physical_write import BLOCK, FOCUS, write

KNOB = {"pendulum": "L", "ball": "e", "spring": "k"}


class Session:
    """One producer, one actor. Only the owner of the current intent may release code."""
    def __init__(self):
        self.cv, self.halt = Condition(), Event()
        self.epoch, self.goal, self.done = 0, "joint", False
        self.n, self.extra, self.latest = 0, None, None
        self.manual = None
        self.log = dict(arrivals=[], writes=[], events=[], rechecks=[])
        self.start = perf_counter()
        self.preview = None
        self.pending, self.phase = "", "loading"

    def stamp(self):
        return dict(ms=round((perf_counter()-self.start)*1000, 2), frame=self.n, epoch=self.epoch)

    def command(self, goal, value=None):
        if goal not in (*FOCUS, "stop", "trial"):
            raise ValueError(goal)
        with self.cv:
            if self.halt.is_set() or self.done or self.goal == goal:
                return
            patch = None
            if goal == "trial":
                name = KNOB[self.work.base.kind]
                lo, hi = DOMAINS[name]
                if not lo <= value <= hi:
                    raise ValueError(name)
                patch = f"edit({name}={round(float(value),3)})"
            else:
                self.goal = goal
            self.epoch += 1
            self.manual = patch
            self.log["events"].append(dict(**self.stamp(), command=goal, phase=self.phase,
                                           revoked=self.pending))
            self.pending = ""
            if goal == "stop":
                self.halt.set()
            self.cv.notify_all()

    def valid(self, epoch):
        if self.halt.is_set():
            raise Stop()
        if epoch != self.epoch:
            raise Redirect()

    def wait(self, n, epoch=None):
        self.cv.wait_for(lambda: self.halt.is_set() or self.n >= n or
                         self.manual is not None or
                         (epoch is not None and epoch != self.epoch))
        self.valid(self.epoch if epoch is None else epoch)

    def refresh(self):
        # Called under cv on every complete block, command and new physical result.
        key = (self.epoch, self.n//BLOCK, self.extra is not None, len(self.work.support))
        if self.latest == key:
            return
        b = self.work.observations(self.obs, self.goal, self.extra)
        w = write(self.basis, b)
        delta = w - self.snapshot.weight if self.latest else w
        self.log["writes"].append(dict(**self.stamp(), goal=self.goal, evidence=b.tolist(),
                                       delta_norm=float(delta.norm())))
        self.snapshot, self.latest = Snapshot(b, w), key

    def release(self, epoch, phase, path):
        with self.cv:
            self.wait(16 if phase == "probe" else LAST, epoch)
            self.log["events"].append(dict(**self.stamp(), released=phase, patch=path.text))
            self.phase = "executing" if phase == "probe" else "committed"
            self.done = phase == "answer"
            self.pending = path.text if self.done else ""

    def still_current(self, dec, path, epoch):
        """A queued greedy program is valid iff every legal choice remains the argmax.

        For a fixed token prefix W enters after KV construction in the final block.
        Thus checking that prefix requires just the cached pointwise suffix.
        """
        last = -1
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.halt.is_set() or self.epoch != epoch or
                                 len(self.log["writes"]) != last)
                self.valid(epoch)
                last = len(self.log["writes"])
                snap, frame = self.snapshot, self.n
            logits = path.scores(dec, constant=snap.weight)
            changed = next((i for i,(s,l) in enumerate(zip(path.steps, logits, strict=True))
                            if s.choice != int(l.argmax())), None)
            with self.cv:
                self.valid(epoch)
                self.log["rechecks"].append(dict(frame=frame, write=last, changed=changed))
                if changed is not None:
                    return False
                if frame == LAST:
                    return True

    def pump(self, feed, scripted):
        """The camera continues to produce evidence even inside a simulator call."""
        try:
            for n in range(EARLY+1, LAST+1):
                if self.halt.wait(max(0., self.start+(n-EARLY)/FPS-perf_counter())):
                    return
                obs = feed.through(n)
                with self.cv:
                    self.valid(self.epoch)
                    self.obs, self.n = obs, n
                    self.log["arrivals"].append(self.stamp()["ms"])
                    if scripted and n == 16:
                        self.command("motion")
                    self.refresh()
                    self.preview = feed.frames[-1], self.render[n-1]
                    self.cv.notify_all()
        finally:
            if self.n < LAST:
                self.command("stop")

    def propose(self, dec, phase, execute):
        probe = phase == "probe"
        while True:
            with self.cv:
                self.wait(EARLY if probe else 36)
                epoch = self.epoch
                self.phase, self.pending = phase, ""
                self.refresh()
                begin = self.stamp()
                trial, self.manual = self.manual, None
                if trial:
                    self.phase = "executing"
                    self.log["events"].append(dict(**begin, released="operator", patch=trial))
            if trial:
                # The operator controls this one copy, not the following autonomous answer.
                forced, = decode(dec, [force(trial)])
                execute(forced, operator=True)
                continue
            # The replacement reuses the random tape. A goal switch cannot buy a reroll.
            choose = [sample(SEED+3) if probe else greedy for _ in range(2)]
            reads = []
            def poll(step):
                with self.cv:
                    self.valid(epoch)
                    reads.append((self.n, len(self.log["writes"])))
                    return self.n, [self.snapshot, None]
            def show(prefix, options, logits, keys):
                j = choose[0](prefix, options, logits, keys)
                with self.cv:
                    self.valid(epoch)
                    self.pending = prefix+options[j]
                return j
            try:
                path, shadow = decode(dec, [show, choose[1]], [self.basis, None], poll)
                end = self.stamp()
                if not probe:
                    with self.cv:
                        self.valid(epoch)
                        self.phase, self.pending = "queued", path.text
                    if not self.still_current(dec, path, epoch):
                        self.log["events"].append(dict(**self.stamp(), redirected=path.text))
                        if begin["frame"] == LAST:
                            raise ArithmeticError("inconsistent final snapshot and greedy decode")
                        continue
                self.release(epoch, phase, path)
            except Redirect:
                self.log["events"].append(dict(**self.stamp(), aborted=phase, reads=reads,
                                               started=begin))
                continue
            self.log[phase] = dict(started=begin, finished=end, reads=reads, patch=path.text,
                                   shadow=shadow.text, **contrast(path, shadow))
            return path


def wall(session, sid, dec, vision, metric, *, scripted, split="fit"):
    t = perf_counter()
    with source(sid, split) as stream:
        frames = list(islice(stream, EARLY))
        work, obs = setup(dec, vision, frames, LAST)
        feed = Feed(stream, vision, frames, obs)
        session.render = simulate(work.base, LAST)
        session.basis = work.basis(metric)
        with session.cv:
            session.valid(session.epoch)
            session.work, session.obs, session.n = work, obs, EARLY
            session.start = perf_counter()
            session.log.update(id=sid, base=work.base.code(), setup_ms=round(1000*(session.start-t), 2))
            session.refresh()
        with ThreadPoolExecutor(max_workers=1) as pool:
            camera = pool.submit(session.pump, feed, scripted)
            def execute(action, operator=False):
                copy = work.run(dec, vision, action)
                render = simulate(dec.rule.execute(copy.text, work.origin), LAST)
                with session.cv:
                    session.valid(session.epoch)
                    if operator:
                        work.support.append(copy)
                    else:
                        session.extra = copy
                    session.basis, session.render = work.basis(metric, session.extra), render
                    session.preview = feed.frames[session.n-1], render[session.n-1]
                    session.refresh()
                    if operator:
                        session.log["events"].append(dict(**session.stamp(), observed=copy.text))
                    else:
                        session.log["executed"] = dict(**session.stamp(), code=copy.code)
            try:
                execute(session.propose(dec, "probe", execute))
                answer = session.propose(dec, "answer", execute)
                session.log["program"] = dec.rule.execute(answer.text, work.origin).code()
            finally:
                if not session.done:
                    session.command("stop")
                camera.result()
    return session.log


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--interactive", choices=FIT, metavar="FIT_ID")
    parser.add_argument("--held", action="store_true")
    args = parser.parse_args()
    if args.interactive and args.held:
        parser.error("interactive steering is restricted to the development split")
    if args.interactive:
        from steering import window
        session = Session()
        def steer():
            return wall(session, args.interactive, Decoder(), Vision(), checkpoint(), scripted=False)
        window(args.interactive, session, steer, KNOB)
    else:
        dec, vision, metric = Decoder(), Vision(), checkpoint()
        for sid in HELD if args.held else FIT[:1]:
            row = wall(Session(), sid, dec, vision, metric, scripted=True,
                       split="held" if args.held else "fit")
            if args.held:
                folder = OUT/"clock"
                folder.mkdir(exist_ok=True)
                with (folder/(sid+".json")).open("x", encoding="utf8") as f:
                    f.write(json.dumps(row, allow_nan=False, indent=2)+"\n")
            print(sid, row["events"], row["executed"], len(row["writes"]), row["program"], flush=True)
