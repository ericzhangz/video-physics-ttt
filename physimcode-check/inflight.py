"""One real Qwen generation per PhySimCode input. No labels or judge code here."""
from collections import deque
import argparse
import json
import math
from threading import Event, Lock, Thread
from time import perf_counter_ns

import av
import numpy as np
import torch
import transformers

from cohort import SMALL
from fast_weight import Snapshot, centroid, digit_rows, features, unit, WINDOW, ETA, TAU
from fetch import CACHE, ROOT
from learner import Coder, TAG
from mechanics import FPS, N, Program, filmstrip, frames_of, parse

PREFIX = 8
OUT = ROOT / "outputs" / "inflight"
ARMS = ("immediate", "delayed", "swapped", "frozen")
KINDS = ("pendulum", "ball", "spring")
FIELDS = {"pendulum": ("L", "1234"), "ball": ("v0", "45678"), "spring": ("k", "123456789")}
PROMPT = """Infer physics from the chronological source frames at 10 fps.
Write a Python experiment. Select kind 1 for a pendulum, 2 for a bouncing projectile,
3 for a horizontal spring. Estimate length L (1-4 m), launch speed v0 (4-8 m/s) or
spring stiffness k (1-9 N/m), respectively. Use unit mass. Choose a low and a high
trial for the unknown drag b (pendulum or spring) or restitution e (ball).
Use tenths 0.0 through 0.4 and 0.5 through 0.9 for the two trials.
Finally write scene using your best estimate between 0.00 and 0.99.
Use physical evidence to match the observed motion. No commentary."""


def base_program(kind, value, origin):
    x, y = origin
    if kind == "pendulum":
        theta = round(math.atan2((x-185)/104, (y-66)/52), 3)
        return Program(kind, dict(L=value, m=1., theta0=theta, omega0=0.))
    if kind == "ball":
        return Program(kind, dict(m=1., r=.2, v0=value, angle=45., x0=0., y0=.4))
    return Program(kind, dict(m=1., u0=round((x-215)/100, 3), v0=0., k=value))


def source_frames(container):
    stream = container.streams.video[0]
    if stream.average_rate != FPS:
        raise ValueError("unexpected input clock")
    for frame in container.decode(video=0):
        if (frame.width, frame.height) != (360, 180):
            raise ValueError("unexpected input geometry")
        yield frame.to_ndarray(format="rgb24")


class Stream(Thread):
    """One wall-clock source shared by all arms, paired simulations and atomic publication."""
    def __init__(self, source, prefix, clock):
        super().__init__()
        self.source, self.clock = source, clock
        self.positions = [centroid(f) for f in prefix]
        self.arrivals = [0] * len(prefix)
        self.stop_event, self.probes_ready = Event(), Event()
        self.lock = Lock()
        self.snapshot = Snapshot.initial()
        self.events = []
        self.error = None

    def launch(self, probes, de):
        self.probes = [frames_of(p, online=True) for p in probes]
        self.de = de
        self.launch_ns = self.clock()
        self.probes_ready.set()

    def run(self):
        try:
            with torch.no_grad():
                self.observe()
        except BaseException as err:
            self.error = err

    def observe(self):
        seen, block = 0, []
        while seen < N and not self.stop_event.is_set():
            deadline = self.start_ns + (len(self.positions)-PREFIX+1)*1_000_000_000//FPS
            wait = max(0, deadline-self.clock()) / 1e9
            if not self.probes_ready.is_set():
                self.probes_ready.wait(wait)
            elif seen == len(self.positions):
                self.stop_event.wait(wait)
            if self.stop_event.is_set():
                return
            if self.clock() >= deadline and len(self.positions) < N:
                self.positions.append(centroid(next(self.source)))
                self.arrivals.append(self.clock())
            if not self.probes_ready.is_set():
                if len(self.positions) == N:
                    self.probes_ready.wait(.02)
                continue
            # At launch replay only the source prefix already available, then keep pace.
            while seen < len(self.positions) and not self.stop_event.is_set():
                xy = np.array([self.positions[seen], *(centroid(next(sim)) for sim in self.probes)])
                obs = self.clock()
                if seen == 0:
                    origin = xy
                block.append(xy - origin)
                seen += 1
                if seen % WINDOW:
                    continue
                dz, residual = features(seen//WINDOW-1, block)
                nxt, info = self.snapshot.advance(self.de, dz, residual)
                with self.lock:
                    if self.stop_event.is_set():
                        return
                    self.snapshot = nxt
                    stamp = self.clock()
                    self.events.append(dict(obs_ns=obs, write_ns=stamp, through=seen, **info,
                                            xy=np.asarray(block, dtype=np.float32).tolist()))
                block = []


class Decode:
    """The streamer timestamps committed tokens. The processor enforces only the grammar."""
    arms = ARMS

    def __init__(self, coder, source, prefix, ball_control):
        self.tok = coder.tok
        self.digits = [self.tok.encode(str(i), add_special_tokens=False)[0] for i in range(10)]
        assert all(self.tok.decode([t]) == str(i) for i, t in enumerate(self.digits))
        self.rows = digit_rows(coder.net.lm_head, self.digits)
        self.stream = Stream(source, prefix, self.clock)
        self.todo, self.tokens, self.commits = deque(), [], []
        self.probe_keys, self.choices = [], {}
        self.prompt_size = None
        self.literal("kind = ")
        self.slot("kind", "2" if ball_control else "123")
        self.start = perf_counter_ns()

    def clock(self):
        return perf_counter_ns() - self.start

    def literal(self, text):
        for tok in self.tok.encode(text, add_special_tokens=False):
            self.todo.append(("", [tok]))

    def slot(self, name, alphabet="0123456789"):
        self.todo.append((name, [self.digits[int(c)] for c in alphabet]))

    def put(self, value):
        if self.prompt_size is None:
            assert value.ndim == 2 and value.size(0) == len(ARMS) and (value == value[:1]).all()
            self.prompt_size = value.size(1)
            return
        committed = self.clock()
        name, allowed = self.todo.popleft()
        ids = value.tolist()
        assert all(i in allowed for i in ids)
        self.commits.append(committed)
        self.tokens.append(ids)
        if len(self.tokens) == 1:
            self.stream.start_ns = committed
            self.stream.start()
        if not name:
            return
        if name == "launch":
            self.launch()
            return
        digits = [self.digits.index(i) for i in ids]
        self.choices[name] = dict(token=len(self.tokens), digits=digits)
        val = digits[0]
        if name not in ("tenths", "hundredths"):
            assert len(set(ids)) == 1
        if name == "kind":
            self.kind = KINDS[val-1]
            field, domain = FIELDS[self.kind]
            self.literal("\n" + field + " = ")
            self.slot("scale", domain)
        elif name == "scale":
            self.base = base_program(self.kind, float(val), self.stream.positions[0])
            self.term = "bounce(e=0." if self.kind == "ball" else "drag(b=0."
            self.literal(".0\nlow = " + self.term)
            self.slot("low", "01234")
            self.literal(")\nhigh = " + self.term)
            self.slot("high", "56789")
            closing = self.tok.encode(")\n", add_special_tokens=False)
            for i, t in enumerate(closing):
                self.todo.append(("launch" if i+1 == len(closing) else "", [t]))
        elif name == "tenths":
            self.slot("hundredths")
        elif name == "hundredths":
            self.literal(")")
            self.todo.append(("", [self.tok.eos_token_id]))

    def launch(self):
        lo, hi = [self.choices[key]["digits"][0] for key in ("low", "high")]
        self.probes = [parse(self.base.code() + " + " + self.term + str(d) + ")") for d in (lo, hi)]
        self.probe_key = unit(self.probe_keys[0] + self.probe_keys[1])
        self.stream.launch(self.probes, self.rows[hi]-self.rows[lo])
        self.literal("scene = " + self.base.code() + " + " + self.term)
        self.slot("tenths")

    def read(self, module, args, output):
        name, _ = self.todo[0]
        if name not in ("low", "high", "tenths"):
            return
        hidden = args[0][:, -1].detach().float().cpu()
        if not torch.equal(hidden, hidden[:1].expand_as(hidden)):
            raise AssertionError("unequal pre-decision states")
        key = unit(hidden[0])
        if name != "tenths":
            self.probe_keys.append(key)
            return
        assert all(len(set(row)) == 1 for row in self.tokens)
        base = output[:, -1, self.digits].float().cpu()
        assert torch.equal(base, base[:1].expand_as(base))
        with self.stream.lock:
            self.at_read = self.stream.snapshot
            self.read_ns = self.clock()
        self.query_gate = float(self.probe_key @ key)
        self.query = self.query_gate * unit(self.at_read.motion)
        self.bias = self.at_read.offsets(self.rows, self.query)
        self.native = base[0]
        logits = output.float()
        logits[:, -1, self.digits] += self.bias.to(output.device)
        return logits

    def __call__(self, input_ids, scores):
        name, choices = self.todo[0]
        assert input_ids.shape[1] == self.prompt_size + len(self.tokens)
        if name == "tenths":
            self.actual = scores[:, self.digits].float().cpu()
            torch.testing.assert_close(self.actual, self.native + self.bias, rtol=0, atol=2e-5)
        masked = torch.full_like(scores, -torch.inf)
        masked[:, choices] = scores[:, choices]
        return masked

    def end(self):
        with self.stream.lock:
            self.end_ns = self.clock()
            self.stream.stop_event.set()

    def result(self, seq):
        assert not self.todo and [list(t) for t in zip(*self.tokens)] == seq
        assert self.choices["tenths"]["digits"] == self.actual.argmax(dim=1).tolist()
        # Reopen visibility only after HF has returned. Use the exact pending version
        # at the read to check late access separately from any later training.
        release_ns = self.clock()
        released = self.at_read.offsets(self.rows, self.query, released=True)
        assert torch.equal(released[0], released[1])
        final = self.stream.snapshot.offsets(self.rows, self.query, released=True)
        assert torch.equal(final[0], final[1])
        texts = [self.tok.decode(row, skip_special_tokens=True) for row in seq]
        for text in texts:
            parse(text.split("scene = ")[1])
        return dict(arms=ARMS, start_source_ns=self.stream.start_ns,
                    launch_ns=self.stream.launch_ns, commits_ns=self.commits,
                    read_ns=self.read_ns, end_ns=self.end_ns, release_ns=release_ns,
                    arrivals_ns=self.stream.arrivals, revision=self.at_read.revision,
                    choices=self.choices, programs=texts, probes=[p.code() for p in self.probes],
                    rows=self.rows.tolist(), gate=self.query_gate, native=self.native.tolist(),
                    actual=self.actual.tolist(), late_matched=released[1].tolist(),
                    late_final=final[1].tolist(), events=self.stream.events)


def run(coder, path, ball_control=False):
    with av.open(str(path)) as container:
        frames = source_frames(container)
        prefix = [next(frames) for _ in range(PREFIX)]
        inputs = coder.prepare(TAG+"\n"+PROMPT, [coder.encode(filmstrip(prefix))])
        experiment = Decode(coder, frames, prefix, ball_control)
        try:
            seq = coder.generate_paired(inputs, experiment)
        finally:
            experiment.stream.stop_event.set()
            if experiment.stream.ident is not None:
                experiment.stream.join()
            if experiment.stream.error:
                raise experiment.stream.error
        return experiment.result(seq)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ball-control", action="store_true",
                        help="separate known-family check for the same three bounce videos")
    control = parser.parse_args().ball_control
    folder = OUT / "ball-control" if control else OUT
    folder.mkdir(exist_ok=True, parents=True)
    coder = Coder(frozen=True)
    assert not any(p.requires_grad for p in coder.net.parameters())
    meta = dict(model="Qwen/Qwen3-VL-2B-Instruct", gpu=torch.cuda.get_device_name(),
                torch=torch.__version__, transformers=transformers.__version__, eta=ETA, tau=TAU,
                fps=FPS, prefix=PREFIX, window=WINDOW, seed=torch.initial_seed())
    for sid in SMALL:
        if control and not sid.endswith("1"):
            continue
        record = run(coder, CACHE/"inputs"/(sid+".mp4"), control)
        target = folder/(sid+".json")
        target.write_text(json.dumps(dict(id=sid, **record), allow_nan=False), encoding="utf8")
        print(sid, record["choices"], "windows", record["revision"], "read (s)",
              round(record["read_ns"]/1e9, 3), flush=True)
    meta["peak_mib"] = round(torch.cuda.max_memory_allocated()/2**20)
    (folder/"run.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
