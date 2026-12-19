"""Typed Python edit expressions. Generate names and numbers, never execute model text."""
import ast
from functools import lru_cache
from string import digits

from mechanics import Program, fields, validate

# Numerical ranges are bounds of the local experiment, not lists of interventions.
DOMAINS = dict(L=(.1, 20), m=(.1, 20), theta0=(-3.14, 3.14), omega0=(-20, 20),
               b=(0, 20), A=(0, 20), w=(0, 30), r=(.01, 5), v0=(-40, 40),
               angle=(0, 90), x0=(-20, 20), y0=(0, 20), e=(0, 1), mu=(0, 1),
               u0=(-5, 5), k=(.1, 200))
SCALE = {"pendulum":"L", "ball":"v0", "spring":"k"}
INITIAL = {f"{kind}({field}=":kind for kind, field in SCALE.items()}


def kwargs(text):
    expr = ast.parse(text, mode="eval").body
    if not (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and not expr.args):
        raise ValueError("expected a named physics edit")
    data = {}
    for item in expr.keywords:
        if item.arg in data or item.arg not in DOMAINS:
            raise ValueError("invalid edit field")
        x = ast.literal_eval(item.value)
        if type(x) not in (int, float):
            raise ValueError("expected a numerical literal")
        validate(item.arg, x)
        data[item.arg] = float(x)
    return expr.func.id, data


def apply(program, patch):
    name, changes = kwargs(patch)
    if name != "edit" or not changes.keys() <= set(fields(program.kind)):
        raise ValueError("invalid physics edit")
    return Program(program.kind, program.values | changes)


def atoms(patch):
    return set(kwargs(patch)[1]) - {"w"}  # A and w define a single sinusoidal term.


def numeric(prefix, bounds):
    """Prefix grammar for a real literal with one to three fractional digits."""
    lo, hi = bounds
    if prefix.startswith("-"):
        return numeric(prefix[1:], (0., -lo))
    if not prefix:
        return (["-"] if lo < 0 else []) + [d for d in digits if int(d) <= hi], False
    if "." not in prefix:
        options = ["."]
        if prefix != "0":
            options += [d for d in digits if int(prefix+d) <= hi]
        return options, False
    remaining = 3-len(prefix.split(".")[1])
    choices = []
    if remaining:
        for d in digits:
            left = max(lo, float(prefix+d))
            right = min(hi, float(prefix+d+"9"*(remaining-1)))
            if left > right:
                continue
            choices.append(d)
    if prefix.endswith("."):
        return choices, False
    value = float(prefix)
    return choices, lo <= value <= hi


class Grammar:
    """A trial changes one atom. A readout may compose two. Controls affect syntax only."""
    def __init__(self, base=None, trial=False, exclude_field=None):
        self.base, self.trial = base, trial
        if base is not None:
            self.names = set(fields(base.kind)) - {"w", exclude_field}
            if base.kind == "ball":
                self.names.discard("m")  # cancels in free flight and floor impulses

    def next(self, text):
        if text.endswith(")"):
            return None
        if self.base is None:
            initial = next((k for k in INITIAL if text.startswith(k)), None)
            if initial is None:
                return [k[len(text):] for k in INITIAL if k.startswith(text)]
            kind = INITIAL[initial]
            primary = SCALE[kind]
            text = primary + "=" + text[len(initial):]
        else:
            kind = self.base.kind
        parts = text.split(",")
        used = [x.split("=")[0] for x in parts[:-1]]
        tail = parts[-1]
        if "=" not in tail:
            if self.base is None:
                legal = {"angle"}
            elif used[-1:] == ["A"]:
                legal = {"w"}
            else:
                legal = self.names-set(used)
            return [k[len(tail):]+"=" for k in sorted(legal) if k.startswith(tail)]
        field, prefix = tail.split("=", 1)
        lo, hi = DOMAINS[field]
        if kind == "ball" and field == "v0":
            lo = .1
        # A repeated value is a valid negative outcome. Never force an extra digit.
        choices, done = numeric(prefix, (lo, hi))
        if done:
            if (field == "A" or (self.base is None and kind == "ball" and field == "v0")):
                choices.append(",")
            else:
                choices.append(")")
                if self.base is not None and not self.trial and len(set(used+[field])-{"w"}) < 2:
                    choices.append(",")
        return choices

    def allowed(self, tokenizer, start):
        @lru_cache(None)
        def first(s):
            return tokenizer.encode(s, add_special_tokens=False)[0]

        def options(batch, ids):
            suffix = tokenizer.decode(ids[start:].tolist(), skip_special_tokens=True)
            choices = self.next(suffix)
            if choices is None:
                return [tokenizer.eos_token_id]
            if not choices:
                raise ValueError("empty physical grammar at "+suffix)
            return sorted({first(s) for s in choices})
        return options


class Revision(Grammar):
    """An edit, a new physical family or removal of an optional term."""
    def __init__(self, base):
        super().__init__(base)
        from mechanics import LEGAL, TERMS
        self.remove = {f"remove({t})": TERMS[t] for t in LEGAL[base.kind]
                       if TERMS[t][0] in base.values}
        self.starts = {"edit(": None, **{s: k for s, k in INITIAL.items() if k != base.kind}}

    def next(self, text):
        if text.endswith(")"):
            return None
        for start, kind in self.starts.items():
            if text.startswith(start):
                if kind is None:
                    return super().next(text[len(start):])
                return Grammar().next(text)
        return [s[len(text):] for s in (*self.starts, *self.remove, "keep()") if s.startswith(text)]

    def execute(self, text, origin):
        if text == "keep()":
            return self.base
        if text in self.remove:
            return Program(self.base.kind, {k:v for k,v in self.base.values.items()
                                            if k not in self.remove[text]})
        if text.startswith("edit("):
            return apply(self.base, text)
        from inflight import base_program
        kind, data = kwargs(text)
        if kind not in self.starts.values() or kind is None:
            raise ValueError("not a family switch")
        init = base_program(kind, data[SCALE[kind]], origin)
        return Program(kind, init.values | data)
