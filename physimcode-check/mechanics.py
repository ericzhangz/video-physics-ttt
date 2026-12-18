"""Small Python mechanics library for the bounded, executable readout.

Accepted expressions are interpreted with an AST allowlist. No generated
statement or reference script is evaluated on the host.
"""
import ast
from dataclasses import dataclass
import math
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw
from scipy.integrate import solve_ivp

FPS, N = 10, 80
BASE = {"pendulum": ("L", "m", "theta0", "omega0"),
        "ball": ("m", "r", "v0", "angle", "x0", "y0"),
        "spring": ("m", "u0", "v0")}
TERMS = {"drag": ("b",), "drive": ("A", "w"), "bounce": ("e",),
         "friction": ("mu",), "hooke": ("k",)}
LEGAL = {"pendulum": ("drag", "drive"), "ball": ("bounce", "friction"),
         "spring": ("hooke", "drag")}
UNITS = dict(L="m", m="kg", theta0="rad", omega0="rad/s", b="kg/s", A="N m", w="rad/s",
             r="m", v0="m/s", angle="deg", x0="m", y0="m", e="", mu="", u0="m", k="N/m")
SIGNED = {"theta0", "omega0", "u0", "v0", "x0"}
STRICT = {"L", "m", "r", "k"}
LIMITS = {"L": 99.99, "m": 99.99, "r": 9.99, "angle": 90., "theta0": 6.29,
          "e": 1., "mu": 1., "k": 999.99}
API = """Use these Python constructors. Choose one base, optionally add its physical terms with +.
pendulum(L,m,theta0,omega0) + drag(b) + drive(A,w)    # rod, angular drag, sinusoidal torque
ball(m,r,v0,angle,x0,y0) + bounce(e) + friction(mu)    # launch speed, angle in degrees, floor
spring(m,u0,v0) + hooke(k) + drag(b)                   # horizontal displacement, Hooke force, drag
Use SI, g=9.81, pendulum angle in radians from downward (positive right), spring positive right.
Use actual numbers, e and mu in [0,1]. Each term at most once. Use named arguments, no variables."""

def fields(kind):
    return BASE[kind] + sum((TERMS[t] for t in LEGAL[kind]), ())


def validate(key, val):
    if not math.isfinite(val) or abs(val) > LIMITS.get(key, 99.99):
        raise ValueError("out of domain: " + key)
    if (key not in SIGNED and val < 0) or (key in STRICT and val < 0.01):
        raise ValueError("nonphysical: " + key)


@dataclass(frozen=True)
class Program:
    kind: str
    values: dict

    def __post_init__(self):
        required = set(BASE.get(self.kind, TERMS.get(self.kind, ())))
        allowed = set(fields(self.kind)) if self.kind in BASE else required
        if not required or not required <= self.values.keys() <= allowed:
            raise ValueError(f"wrong parameters for {self.kind}")
        for key, val in self.values.items():
            validate(key, val)
        if ("A" in self.values) != ("w" in self.values):
            raise ValueError("incomplete drive")

    def __add__(self, other):
        if other.kind not in LEGAL.get(self.kind, ()) or self.values.keys() & other.values.keys():
            raise ValueError("incompatible or duplicate term")
        return Program(self.kind, self.values | other.values)

    def code(self):
        parts = []
        for key in (self.kind, *LEGAL[self.kind]):
            names = BASE[key] if key in BASE else TERMS[key]
            if names[0] in self.values:
                args = ", ".join(f"{n}={self.values[n]}" for n in names)
                parts.append(f"{key}({args})")
        return " + ".join(parts)

    def report(self):
        return {n: {"value": v, "unit": "kg m^2/s" if n == "b" and self.kind == "pendulum" else UNITS[n]}
                for n, v in self.values.items()}


def constructor(name):
    def call(*args, **kwargs):
        keys = BASE[name] if name in BASE else TERMS[name]
        if len(args) > len(keys) or set(kwargs) & set(keys[:len(args)]):
            raise ValueError("duplicate or excessive arguments")
        data = dict(zip(keys, args)) | kwargs
        if data.keys() != set(keys):
            raise ValueError("wrong arguments for " + name)
        return Program(name, {k: float(data[k]) for k in keys})
    return call


pendulum, ball, spring = (constructor(k) for k in BASE)
drag, drive, bounce, friction, hooke = (constructor(k) for k in TERMS)
CALLS = {name: constructor(name) for name in BASE | TERMS}


def parse(source):
    if not source or len(source) > 1200:
        raise ValueError("empty or oversized")
    def number(n):
        sign = 1
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            sign = -1 if isinstance(n.op, ast.USub) else 1
            n = n.operand
        if not isinstance(n, ast.Constant) or type(n.value) not in (float, int):
            raise ValueError("expected a literal number")
        return sign * float(n.value)
    def expr(n):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
            return expr(n.left) + expr(n.right)
        if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in CALLS):
            raise ValueError("expected a mechanics constructor")
        kwargs = {p.arg: number(p.value) for p in n.keywords}
        if None in kwargs or len(kwargs) != len(n.keywords):
            raise ValueError("invalid keyword arguments")
        return CALLS[n.func.id](*(number(a) for a in n.args), **kwargs)
    obj = expr(ast.parse(source.strip(), mode="eval").body)
    if obj.kind not in BASE:
        raise ValueError("missing base")
    return obj


def trajectory(obj, n=N):
    """SI trajectories with a fixed camera within and across interventions."""
    return np.array(list(points(obj, n)))


def points(obj, n=N, online=False):
    """In online mode, never integrate beyond the requested frame."""
    p, g, t = obj.values, 9.81, np.arange(n) / FPS
    m, b = p["m"], p.get("b", 0.)
    if obj.kind == "ball":
        # Exact free-flight arcs separated by normal and tangential impulses.
        a, r = np.deg2rad(p["angle"]), p["r"]
        x, y = p["x0"], max(p["y0"], r)
        vx, vy = p["v0"] * math.cos(a), p["v0"] * math.sin(a)
        e, mu = p.get("e", 0.), p.get("mu", 0.)
        yield 14 + 18*x, 132 - 18*y
        for _ in t[1:]:
            dt = 1 / FPS
            while dt > 1e-10:
                if y <= r + 1e-10 and abs(vy) < 1e-3:
                    stop = min(dt, abs(vx) / (mu*g)) if mu else dt
                    x += vx*stop - math.copysign(mu*g*stop**2/2, vx)
                    vx = math.copysign(max(0., abs(vx)-mu*g*stop), vx)
                    y, vy = r, 0.
                    break
                hit = (vy + math.sqrt(vy**2 + 2*g*max(0., y-r))) / g
                h = min(dt, hit)
                x += vx*h
                y += vy*h - g*h*h/2
                vy -= g*h
                dt -= h
                if h >= hit:
                    y = r
                    vx = math.copysign(max(0., abs(vx)-mu*(1+e)*abs(vy)), vx)
                    vy = -e*vy
            yield 14 + 18*x, 132 - 18*y
        return
    if obj.kind == "pendulum":
        L = p["L"]
        initial = p["theta0"], p["omega0"]
        def rhs(s, state):
            q, v = state
            torque = p.get("A", 0.)*math.sin(p.get("w", 0.)*s) - b*v
            return v, -g/L*math.sin(q) + torque/(m*L**2)
    else:
        initial = p["u0"], p["v0"]
        def rhs(s, state):
            q, v = state
            return v, -(p.get("k", 0.)*q + b*v)/m
    def project(q):
        if obj.kind == "pendulum":
            return 185 + 104*np.sin(q), 66 + 52*np.cos(q)
        return 215 + 100*q, 90
    if online or n == 1:
        yield project(initial[0])
        for left, right in zip(t, t[1:]):
            step = solve_ivp(rhs, (left, right), initial, rtol=1e-7, atol=1e-9)
            if not step.success or not np.isfinite(step.y).all():
                raise ValueError("online integration did not converge")
            initial = step.y[:, -1]
            yield project(initial[0])
        return
    sol = solve_ivp(rhs, (0, t[-1]), initial, method="LSODA", t_eval=t, rtol=1e-7, atol=1e-9)
    if not sol.success or not np.isfinite(sol.y).all():
        raise ValueError("integration did not converge")
    yield from map(project, sol.y[0])


def render(obj, n=N):
    return np.stack(list(frames_of(obj, n)))


def frames_of(obj, n=N, online=False):
    trail = []
    for x, y in points(obj, n, online):
        im = Image.new("RGB", (360, 180), (24, 25, 46))
        draw = ImageDraw.Draw(im)
        accent, rod = (230, 53, 69), (180, 213, 224)
        if obj.kind == "spring":
            draw.line((45, 102, 324, 102), (73, 76, 92))
            draw.line((215, 35, 215, 147), (45, 46, 67))
            draw.rectangle((50, 56, 62, 125), fill=(96, 99, 119))
            if "k" in obj.values:
                coil = [(62 + (x-74)*i/100, 90 + 8*math.sin(i*math.pi/5)) for i in range(101)]
                draw.line(coil, rod, 2)
            draw.rectangle((x-12, y-12, x+12, y+12), fill=accent, outline="white")
        else:
            if obj.kind == "ball":
                draw.rectangle((0, 132, 360, 180), fill=(50, 53, 79))
                draw.line((0, 132, 360, 132), "gray")
                rx = ry = max(2, 18*obj.values["r"])
            else:
                draw.line((185, 66, x, y), rod, 2)
                draw.ellipse((181, 64, 189, 68), fill="white")
                rx, ry = 7, 4
            trail.append((x, y))
            if len(trail) > 1:
                draw.line(trail[-16:], (102, 40, 58))
            draw.ellipse((x-rx, y-ry, x+rx, y+ry), fill=accent, outline="white")
        yield np.asarray(im)


def video(program, path="video.mp4"):
    frames = render(program)
    with av.open(str(path), mode="w") as out:
        s = out.add_stream("libx264", rate=FPS)
        s.width, s.height, s.pix_fmt = 360, 180, "yuv420p"
        s.options = {"crf": "18", "preset": "veryfast", "threads": "1"}
        for frame in frames:
            for packet in s.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                out.mux(packet)
        for packet in s.encode():
            out.mux(packet)


def read_video(path):
    with av.open(str(Path(path))) as clip:
        if clip.streams.video[0].average_rate != FPS:
            raise ValueError("unexpected frame rate")
        frames = np.stack([f.to_ndarray(format="rgb24") for f in clip.decode(video=0)])
        if frames.shape != (N, 180, 360, 3):
            raise ValueError("bad input or output shape")
        return frames


def filmstrip(frames):
    """Each source or execution occupies exactly 144 visual tokens at 384x384."""
    small = [Image.fromarray(frames[i]).resize((192, 96), Image.Resampling.LANCZOS)
             for i in np.linspace(0, len(frames)-1, 8, dtype=int)]
    strip = Image.new("RGB", (384, 384))
    for i, image in enumerate(small):
        strip.paste(image, (192*(i % 2), 96*(i // 2)))
    return strip


def visible_error(reference, candidate):
    """Visible appearance and temporal-difference residuals, no hidden state."""
    def downsample(x):
        return np.stack([np.asarray(Image.fromarray(f).resize((60, 30), Image.Resampling.BOX),
                                    dtype=np.float32) for f in x])
    residual = downsample(reference) - downsample(candidate)
    return float(np.sqrt((residual**2).mean() + (np.diff(residual, axis=0)**2).mean()))
