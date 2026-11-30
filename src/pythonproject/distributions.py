"""Probability distribution definitions.

To add a new distribution, create a ``Distribution`` and add it to
``DISTRIBUTIONS``. The web form and the manim scene are both driven by
these definitions, so nothing else needs to change.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from scipy import stats

Params = dict[str, float]


@dataclass(frozen=True)
class Parameter:
    name: str  # key used in code / form fields
    label: str  # human-readable label (shown in the web form)
    symbol: str  # LaTeX symbol (shown in the plot)
    default: float
    min_exclusive: float | None = None  # value must be strictly greater than this


@dataclass(frozen=True)
class Distribution:
    key: str
    name: str
    parameters: tuple[Parameter, ...]
    # Returns a frozen scipy.stats distribution for the given parameters.
    rv: Callable[[Params], stats.rv_continuous]
    # Returns (x_min, x_max) for the plotting window.
    x_range: Callable[[Params], tuple[float, float]]
    # LaTeX for the PDF formula, with the parameter values substituted in.
    formula: Callable[[Params], str]
    # x-values where the PDF jumps (e.g. the ends of a uniform distribution).
    jumps: Callable[[Params], list[float]] = field(default=lambda p: [])
    # Extra validation involving several parameters; returns an error or None.
    check: Callable[[Params], str | None] = field(default=lambda p: None)

    def pdf(self, x: float, params: Params) -> float:
        return float(self.rv(params).pdf(x))

    def validate(self, raw: dict[str, str]) -> Params:
        """Parse and validate raw (string) parameter values. Raises ValueError."""
        values: Params = {}
        for p in self.parameters:
            text = raw.get(p.name, "").strip()
            if not text:
                raise ValueError(f"{p.label} is required.")
            try:
                value = float(text)
            except ValueError:
                raise ValueError(f"{p.label} must be a number.") from None
            if not math.isfinite(value):
                raise ValueError(f"{p.label} must be finite.")
            if p.min_exclusive is not None and value <= p.min_exclusive:
                raise ValueError(f"{p.label} must be greater than {p.min_exclusive:g}.")
            values[p.name] = value
        if error := self.check(values):
            raise ValueError(error)
        return values


# --- LaTeX helpers ----------------------------------------------------------
# These keep the displayed formulas tidy, e.g. "e^{-x}" rather than "1 e^{-1x}".

def _n(x: float) -> str:
    """Format a number for LaTeX, e.g. 0.5, 12, 1.5 \\times 10^{-5}."""
    s = f"{x:.4g}"
    if "e" in s:
        mantissa, exponent = s.split("e")
        return rf"{mantissa} \times 10^{{{int(exponent)}}}"
    return s


def _paren(x: float) -> str:
    """Number, parenthesised if negative (for use after a minus sign)."""
    return f"({_n(x)})" if x < 0 else _n(x)


def _times(c: float, expr: str) -> str:
    """'c expr', omitting a coefficient of 1."""
    return expr if c == 1 else rf"{_n(c)}\, {expr}"


def _pow(base: str, exp: float) -> str:
    """'base^exp', simplified for exponents 0 and 1 (returns '' for exp 0)."""
    if exp == 0:
        return ""
    if exp == 1:
        return base
    return f"{base}^{{{_n(exp)}}}"


def _div(var: str, scale: float) -> str:
    """'var/scale', or just 'var' when scale is 1."""
    return var if scale == 1 else f"{var}/{_n(scale)}"


def _shift(var: str, mu: float) -> str:
    """'var - mu' with sensible signs, e.g. 'x - 2', 'x + 3', or just 'x'."""
    if mu == 0:
        return var
    return f"{var} - {_n(mu)}" if mu > 0 else f"{var} + {_n(-mu)}"


def _gauss_exp(var: str, mu: float, sigma: float) -> str:
    """The exponent of a Gaussian: -(var - mu)^2 / (2 sigma^2)."""
    inner = var if (mu == 0 and var == "x") else f"({_shift(var, mu)})"
    return rf"e^{{-\frac{{{inner}^2}}{{{_n(2 * sigma**2)}}}}}"


# --- Distributions ----------------------------------------------------------

def _exponential_formula(p: Params) -> str:
    lam = p["rate"]
    return rf"f(x) = {_times(lam, f'e^{{-{_times(lam, 'x')}}}')}, \quad x \ge 0"


EXPONENTIAL = Distribution(
    key="exponential",
    name="Exponential",
    parameters=(Parameter("rate", "Rate (λ)", r"\lambda", 1.0, min_exclusive=0.0),),
    rv=lambda p: stats.expon(scale=1 / p["rate"]),
    # Out to 6/λ, which covers ~99.75% of the mass.
    x_range=lambda p: (0.0, 6.0 / p["rate"]),
    formula=_exponential_formula,
)

NORMAL = Distribution(
    key="normal",
    name="Normal",
    parameters=(
        Parameter("mu", "Mean (μ)", r"\mu", 0.0),
        Parameter("sigma", "Std. deviation (σ)", r"\sigma", 1.0, min_exclusive=0.0),
    ),
    rv=lambda p: stats.norm(loc=p["mu"], scale=p["sigma"]),
    x_range=lambda p: (p["mu"] - 4 * p["sigma"], p["mu"] + 4 * p["sigma"]),
    formula=lambda p: (
        rf"f(x) = \frac{{1}}{{{_times(p['sigma'], r'\sqrt{2\pi}')}}}\,"
        + _gauss_exp("x", p["mu"], p["sigma"])
    ),
)

LOGNORMAL = Distribution(
    key="lognormal",
    name="Log-normal",
    parameters=(
        Parameter("mu", "Log-mean (μ)", r"\mu", 0.0),
        Parameter("sigma", "Log-std. deviation (σ)", r"\sigma", 0.5, min_exclusive=0.0),
    ),
    rv=lambda p: stats.lognorm(s=p["sigma"], scale=math.exp(p["mu"])),
    x_range=lambda p: (
        0.0,
        float(stats.lognorm(s=p["sigma"], scale=math.exp(p["mu"])).ppf(0.98)),
    ),
    formula=lambda p: (
        rf"f(x) = \frac{{1}}{{{_times(p['sigma'], r'x\sqrt{2\pi}')}}}\,"
        + _gauss_exp(r"\ln x", p["mu"], p["sigma"])
        + r", \quad x > 0"
    ),
)

UNIFORM = Distribution(
    key="uniform",
    name="Uniform",
    parameters=(
        Parameter("a", "Lower bound (a)", "a", 0.0),
        Parameter("b", "Upper bound (b)", "b", 1.0),
    ),
    rv=lambda p: stats.uniform(loc=p["a"], scale=p["b"] - p["a"]),
    x_range=lambda p: (
        p["a"] - 0.25 * (p["b"] - p["a"]),
        p["b"] + 0.25 * (p["b"] - p["a"]),
    ),
    formula=lambda p: (
        rf"f(x) = \frac{{1}}{{{_n(p['b'])} - {_paren(p['a'])}}} = {_n(1 / (p['b'] - p['a']))},"
        rf"\quad {_n(p['a'])} \le x \le {_n(p['b'])}"
    ),
    jumps=lambda p: [p["a"], p["b"]],
    check=lambda p: None if p["a"] < p["b"] else "Lower bound must be less than upper bound.",
)

PARETO = Distribution(
    key="pareto",
    name="Pareto",
    parameters=(
        Parameter("xm", "Scale (xₘ)", "x_m", 1.0, min_exclusive=0.0),
        Parameter("alpha", "Shape (α)", r"\alpha", 3.0, min_exclusive=0.0),
    ),
    rv=lambda p: stats.pareto(b=p["alpha"], scale=p["xm"]),
    # The tail is very heavy for small α, so stop at the 90th percentile.
    x_range=lambda p: (0.0, float(stats.pareto(b=p["alpha"], scale=p["xm"]).ppf(0.9))),
    formula=lambda p: (
        rf"f(x) = \frac{{{_n(p['alpha'] * p['xm'] ** p['alpha'])}}}"
        rf"{{{_pow('x', p['alpha'] + 1)}}}, \quad x \ge {_n(p['xm'])}"
    ),
    jumps=lambda p: [p["xm"]],
)


def _beta_formula(p: Params) -> str:
    numerator = _pow("x", p["alpha"] - 1) + _pow("(1-x)", p["beta"] - 1) or "1"
    return (
        rf"f(x) = \frac{{{numerator}}}{{B({_n(p['alpha'])}, {_n(p['beta'])})}},"
        r"\quad 0 \le x \le 1"
    )


BETA = Distribution(
    key="beta",
    name="Beta",
    parameters=(
        Parameter("alpha", "Shape (α)", r"\alpha", 2.0, min_exclusive=0.0),
        Parameter("beta", "Shape (β)", r"\beta", 5.0, min_exclusive=0.0),
    ),
    rv=lambda p: stats.beta(a=p["alpha"], b=p["beta"]),
    x_range=lambda p: (0.0, 1.0),
    formula=_beta_formula,
)


def _gamma_formula(p: Params) -> str:
    k, theta = p["k"], p["theta"]
    numerator = rf"{_pow('x', k - 1)}\, e^{{-{_div('x', theta)}}}"
    denominator = rf"\Gamma({_n(k)})" + ("" if theta == 1 else rf"\, {_pow(_n(theta), k)}")
    return rf"f(x) = \frac{{{numerator}}}{{{denominator}}}, \quad x > 0"


GAMMA = Distribution(
    key="gamma",
    name="Gamma",
    parameters=(
        Parameter("k", "Shape (k)", "k", 2.0, min_exclusive=0.0),
        Parameter("theta", "Scale (θ)", r"\theta", 2.0, min_exclusive=0.0),
    ),
    rv=lambda p: stats.gamma(a=p["k"], scale=p["theta"]),
    x_range=lambda p: (0.0, float(stats.gamma(a=p["k"], scale=p["theta"]).ppf(0.995))),
    formula=_gamma_formula,
)


def _weibull_formula(p: Params) -> str:
    k, lam = p["k"], p["lam"]
    ratio = "x" if lam == 1 else rf"\left(\frac{{x}}{{{_n(lam)}}}\right)"
    return (
        rf"f(x) = {_times(k / lam, _pow(ratio, k - 1))}\, e^{{-{_pow(ratio, k)}}},"
        r"\quad x \ge 0"
    )


WEIBULL = Distribution(
    key="weibull",
    name="Weibull",
    parameters=(
        Parameter("k", "Shape (k)", "k", 1.5, min_exclusive=0.0),
        Parameter("lam", "Scale (λ)", r"\lambda", 1.0, min_exclusive=0.0),
    ),
    rv=lambda p: stats.weibull_min(c=p["k"], scale=p["lam"]),
    x_range=lambda p: (
        0.0,
        float(stats.weibull_min(c=p["k"], scale=p["lam"]).ppf(0.995)),
    ),
    formula=_weibull_formula,
)


DISTRIBUTIONS: dict[str, Distribution] = {
    d.key: d
    for d in (NORMAL, UNIFORM, EXPONENTIAL, GAMMA, BETA, LOGNORMAL, WEIBULL, PARETO)
}
