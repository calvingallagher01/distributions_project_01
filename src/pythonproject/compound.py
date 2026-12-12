"""Compound distributions: sums of independent terms like ``2X^2 + 0.5*Y``.

``X`` and ``Y`` stand for the first two ordinary distributions on the page.
Each term ``k*V^n`` (k real, n a positive integer, V one of X or Y) is treated
as an independent copy, so ``X + X`` is the sum of two independent draws of X,
not ``2X``.

The density of a single term is computed exactly by a change of variables.
For a sum of several terms each term is discretised onto a common grid (using
its CDF, so integrable spikes such as the one in ``X^2`` at 0 are handled
correctly) and the pieces are convolved numerically.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
from scipy import signal

from pythonproject.distributions import DISTRIBUTIONS, Distribution, Params, _n

VARIABLES = ("X", "Y")

# Each term is truncated to the central 1 - 2*_TAIL of its mass before convolving.
_TAIL = 1e-4
# Number of grid cells spanning the (truncated) range of the sum.
_BINS = 1 << 16

_TERM = re.compile(
    r"""
    (?P<signs>[+\-\s]*)                                   # separators / signs
    (?:(?P<coef>(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)  # coefficient k
       \s*\*?\s*)?                                        # optional '*'
    (?P<var>[A-Za-z]\w*)                                  # variable
    \s*(?:(?:\^|\*\*)\s*(?P<pow>[+-]?\d+(?:\.\d*)?))?     # optional power n
    \s*
    """,
    re.VERBOSE,
)


@dataclass(frozen=True)
class Term:
    coef: float
    var: str  # "X" or "Y"
    power: int


def parse_expression(text: str) -> list[Term]:
    """Parse e.g. "2X^2 + 0.5*Y - X" into terms. Raises ValueError."""
    text = text.strip()
    if not text:
        raise ValueError("Enter an expression, e.g. 2X^2 + Y.")
    terms: list[Term] = []
    pos = 0
    while pos < len(text):
        m = _TERM.match(text, pos)
        if m is None or m.end() == pos:
            raise ValueError(f"Could not understand the expression near “{text[pos:]}”.")
        signs = m["signs"]
        if terms and not ({"+", "-"} & set(signs)):
            raise ValueError(f"Separate terms with + signs (near “{text[pos:].strip()}”).")
        var = m["var"].upper()
        if var not in VARIABLES:
            raise ValueError(f"Unknown variable “{m['var']}”: use X or Y.")
        power = 1
        if m["pow"] is not None:
            p = float(m["pow"])
            if p != int(p) or p < 1:
                raise ValueError(f"Powers must be positive integers (got {m['pow']}).")
            power = int(p)
        coef = float(m["coef"]) if m["coef"] is not None else 1.0
        if signs.count("-") % 2:
            coef = -coef
        if not math.isfinite(coef):
            raise ValueError("Coefficients must be finite.")
        terms.append(Term(coef, var, power))
        pos = m.end()
    return terms


def format_expression(terms: list[Term], latex: bool = False) -> str:
    """Canonical text (or LaTeX) for a list of terms, e.g. '2X^2 - Y'."""
    out = []
    for i, t in enumerate(terms):
        k = abs(t.coef)
        coef = "" if k == 1 else (_n(k) if latex else f"{k:g}")
        sep = (" " if latex and coef else "") if coef else ""
        power = "" if t.power == 1 else (f"^{{{t.power}}}" if latex else f"^{t.power}")
        body = f"{coef}{sep}{t.var}{power}"
        if i == 0:
            out.append(f"-{body}" if t.coef < 0 else body)
        else:
            out.append(f" - {body}" if t.coef < 0 else f" + {body}")
    return "".join(out)


def _power_cdf(rv, n: int, u: np.ndarray) -> np.ndarray:
    """CDF of V^n at u, for V with frozen scipy distribution rv."""
    if n % 2:
        return rv.cdf(np.sign(u) * np.abs(u) ** (1 / n))
    r = np.maximum(u, 0.0) ** (1 / n)
    return rv.cdf(r) - rv.cdf(-r)


class CompoundDistribution:
    """The distribution of a sum of independent terms k*V^n."""

    def __init__(self, terms: list[Term], bases: dict[str, tuple[Distribution, Params]]):
        terms = [t for t in terms if t.coef != 0]
        if not terms:
            raise ValueError("The expression needs at least one term with a non-zero coefficient.")
        for t in terms:
            if t.var not in bases:
                raise ValueError(
                    f"{t.var} is not defined: add another ordinary distribution to define it."
                )
        self.terms = terms
        self.name = format_expression(terms)
        self.latex = format_expression(terms, latex=True)
        self._bases = bases
        self._rvs = [bases[t.var][0].rv(bases[t.var][1]) for t in terms]
        self._discretise()

    # --- Numerics -----------------------------------------------------------

    def _term_range(self, t: Term, rv) -> tuple[float, float]:
        """Range of k*V^n holding all but ~2*_TAIL of its mass."""
        a, b = float(rv.ppf(_TAIL)), float(rv.ppf(1 - _TAIL))
        if t.power % 2:
            lo, hi = a**t.power, b**t.power
        else:
            ends = (abs(a) ** t.power, abs(b) ** t.power)
            lo, hi = (0.0 if a < 0 < b else min(ends)), max(ends)
        lo, hi = sorted((t.coef * lo, t.coef * hi))
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise ValueError(f"{self.name} takes values too extreme to plot.")
        return lo, hi

    def _discretise(self) -> None:
        ranges = [self._term_range(t, rv) for t, rv in zip(self.terms, self._rvs)]
        total = sum(hi - lo for lo, hi in ranges)
        if not (math.isfinite(total) and total > 0):
            raise ValueError(f"{self.name} takes values too extreme to plot.")
        h = total / _BINS
        mass = np.ones(1)
        for t, rv, (lo, hi) in zip(self.terms, self._rvs, ranges):
            cells = max(1, math.ceil((hi - lo) / h))
            edges = lo + h * np.arange(cells + 1)
            # Probability of each cell, from the CDF of V^n at edge/k. Taking
            # the absolute difference also covers negative k.
            term_mass = np.abs(np.diff(_power_cdf(rv, t.power, edges / t.coef)))
            mass = signal.fftconvolve(mass, term_mass) if len(self.terms) > 1 else term_mass
        mass = np.clip(mass, 0.0, None)
        # Cell j of the sum is centred on sum(lo) + (j + terms/2) * h.
        start = sum(lo for lo, _ in ranges)
        self._centers = start + (np.arange(len(mass)) + len(self.terms) / 2) * h
        self._density = mass / h
        cum = np.cumsum(mass) / mass.sum()
        q_lo = self._centers[np.searchsorted(cum, 0.0025)]
        q_hi = self._centers[min(np.searchsorted(cum, 0.9975), len(cum) - 1)]
        pad = 0.05 * max(q_hi - q_lo, h)
        self._x_range = (float(q_lo - pad), float(q_hi + pad))

    # --- Interface used by the scene ----------------------------------------

    def pdf(self, x: float) -> float:
        if len(self.terms) > 1:
            return float(np.interp(x, self._centers, self._density, left=0.0, right=0.0))
        # A single term k*V^n: exact density by a change of variables.
        t, rv = self.terms[0], self._rvs[0]
        n, u = t.power, x / t.coef
        if n % 2:
            r = math.copysign(abs(u) ** (1 / n), u)
            num = float(rv.pdf(r))
        else:
            if u < 0:
                return 0.0
            r = u ** (1 / n)
            num = float(rv.pdf(r)) + float(rv.pdf(-r))
        denom = n * abs(r) ** (n - 1) * abs(t.coef)
        if denom == 0:
            return math.inf if num > 0 else 0.0
        return num / denom

    def x_range(self) -> tuple[float, float]:
        return self._x_range

    def jumps(self) -> list[float]:
        """Points where the PDF may jump (only tracked for a single term)."""
        if len(self.terms) > 1:
            return []
        t = self.terms[0]
        dist, params = self._bases[t.var]
        rv = self._rvs[0]
        points = [*dist.jumps(params), *(float(s) for s in rv.support() if math.isfinite(s))]
        return sorted({t.coef * p**t.power + 0.0 for p in points})  # + 0.0 turns -0.0 into 0.0

    def singular_points(self) -> list[float]:
        """Points where the PDF is infinite (only for a single term)."""
        if len(self.terms) > 1:
            return []
        return [p for p in {0.0, *self.jumps()} if not math.isfinite(self.pdf(p))]


def build_items(entries: list[dict]) -> list[tuple[Distribution, Params] | CompoundDistribution]:
    """Turn validated entries into scene items.

    Each entry is ``{"distribution": key, "params": {...}}`` or
    ``{"compound": expression}``. The ordinary distributions, in order, are
    X and Y. Raises ValueError for an invalid compound expression.
    """
    bases = [
        (DISTRIBUTIONS[e["distribution"]], e["params"]) for e in entries if "compound" not in e
    ]
    named = dict(zip(VARIABLES, bases))
    items = []
    for e in entries:
        if "compound" in e:
            items.append(CompoundDistribution(parse_expression(e["compound"]), named))
        else:
            items.append((DISTRIBUTIONS[e["distribution"]], e["params"]))
    return items
