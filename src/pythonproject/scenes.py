import math
from types import SimpleNamespace

from manim import (
    BLUE,
    DOWN,
    GREEN,
    RED,
    RIGHT,
    UL,
    UP,
    Axes,
    Circle,
    Create,
    DashedLine,
    FadeIn,
    MathTex,
    Scene,
    Text,
    VGroup,
    Write,
)

from pythonproject.compound import VARIABLES, CompoundDistribution
from pythonproject.distributions import Distribution


class HelloScene(Scene):
    def construct(self):
        self.play(Create(Circle()), Write(Text("Hello")))
        self.wait()


def _nice_step(span: float, target_ticks: int = 6) -> float:
    """Pick a 'nice' tick spacing (1, 2 or 5 x 10^n) for an axis of length span."""
    raw = span / target_ticks
    magnitude = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 5):
        if raw <= m * magnitude:
            return m * magnitude
    return 10 * magnitude


def _visible_intervals(pdf, a: float, b: float, y_top: float, n: int = 400):
    """Sub-intervals of [a, b] where pdf(x) <= y_top (so the curve stays on screen).

    Crossings of y_top are located precisely with bisection, so a curve that
    shoots off to infinity is drawn right up to the top edge of the plot.
    """

    def ok(x: float) -> bool:
        y = pdf(x)
        return math.isfinite(y) and y <= y_top

    def crossing(lo: float, hi: float) -> float:
        # ok(lo) != ok(hi); find the boundary between them.
        lo_ok = ok(lo)
        for _ in range(40):
            mid = (lo + hi) / 2
            if ok(mid) == lo_ok:
                lo = mid
            else:
                hi = mid
        return lo if lo_ok else hi

    xs = [a + (b - a) * i / n for i in range(n + 1)]
    flags = [ok(x) for x in xs]
    intervals, start = [], (a if flags[0] else None)
    for i in range(1, len(xs)):
        if flags[i] != flags[i - 1]:
            edge = crossing(xs[i - 1], xs[i])
            if flags[i]:
                start = edge
            else:
                intervals.append((start, edge))
                start = None
    if start is not None:
        intervals.append((start, b))
    return [(lo, hi) for lo, hi in intervals if hi - lo > (b - a) * 1e-4]


# Curve colours, in the order the distributions are added.
CURVE_COLORS = (RED, GREEN, BLUE)


def _y_top(pdf, x_min: float, x_max: float, singular=(), n: int = 800) -> float:
    """Height of the y-axis needed to show this PDF over [x_min, x_max].

    ``singular`` lists points where the PDF is known to be infinite.
    """
    width = x_max - x_min
    xs = [x_min + width * i / n for i in range(n + 1)]
    ys = [pdf(x) for x in xs]
    singular = [s for s in singular if x_min <= s <= x_max]
    if singular:
        # Scale to the curve away from the spikes; if the curve rises well
        # above that near a spike, allow some headroom and let it run off the top.
        near = [abs(x - s) < width / 10 for x in xs for s in singular]
        near = [any(near[i * len(singular) : (i + 1) * len(singular)]) for i in range(n + 1)]
        rest = max((y for y, nr in zip(ys, near) if not nr and math.isfinite(y)), default=0.0)
        if rest > 0:
            return max(rest * 1.15, min(max(ys), rest * 3))
    if all(math.isfinite(y) for y in ys):
        return max(ys) * 1.15
    # The PDF blows up at an endpoint (e.g. Beta with α < 1). Scale to the
    # middle of the range and let the spike run off the top.
    return max(ys[n // 10 : n - n // 10]) * 3


class DistributionScene(Scene):
    """Animates the PDFs of up to three distributions on one set of axes.

    ``items`` holds ``(distribution, params)`` pairs and ``CompoundDistribution``
    objects. The axes cover the smallest window containing the window each
    distribution would get on its own.
    """

    def __init__(
        self,
        items: list[tuple[Distribution, dict[str, float]] | CompoundDistribution],
        **kwargs,
    ):
        if not 1 <= len(items) <= len(CURVE_COLORS):
            raise ValueError(f"Expected 1 to {len(CURVE_COLORS)} distributions.")
        self.items = items
        super().__init__(**kwargs)

    def construct(self):
        # Ordinary distributions are named X and Y when a compound refers to them.
        has_compound = any(isinstance(it, CompoundDistribution) for it in self.items)
        variables = iter(VARIABLES)
        entries = []
        for item, color in zip(self.items, CURVE_COLORS):
            if isinstance(item, CompoundDistribution):
                entries.append(SimpleNamespace(
                    name=MathTex(item.latex, font_size=36, color=color),
                    pdf=item.pdf, x_range=item.x_range(), jumps=item.jumps(),
                    singular=item.singular_points(), formula=None, color=color,
                ))
                continue
            dist, params = item
            rv = dist.rv(params)
            var = next(variables, None) if has_compound else None
            label = f"{dist.name} ({var})" if var else dist.name
            support = [float(s) for s in rv.support() if math.isfinite(s)]
            entries.append(SimpleNamespace(
                name=Text(label, font_size=36, color=color), dist=dist, params=params,
                pdf=lambda x, rv=rv: float(rv.pdf(x)), x_range=dist.x_range(params),
                jumps=[*dist.jumps(params), *support], singular=(),
                formula=dist.formula(params), color=color,
            ))

        # --- Shared plotting window ---------------------------------------
        # The union of the windows each distribution would get on its own.
        x_min = min(e.x_range[0] for e in entries)
        x_max = max(e.x_range[1] for e in entries)
        y_max = max(_y_top(e.pdf, *e.x_range, singular=e.singular) for e in entries)
        width = x_max - x_min
        eps = width * 1e-6

        # --- Text ----------------------------------------------------------
        if len(entries) == 1:
            title = Text(f"{entries[0].dist.name} distribution", font_size=36)
        else:
            parts = []
            for i, e in enumerate(entries):
                if i:
                    parts.append(Text("vs", font_size=36))
                parts.append(e.name)
            title = VGroup(*parts).arrange(RIGHT, buff=0.25)
        title.to_edge(UP)
        if title.width > 12:
            title.scale_to_fit_width(12)

        formula_size = 32 if len(entries) == 1 else 28
        formulas = VGroup()
        for e in entries:
            if e.formula is None:  # compound distributions have no formula
                continue
            tex = MathTex(e.formula, font_size=formula_size, color=e.color)
            if tex.width > 12:
                tex.scale_to_fit_width(12)
            formulas.add(tex)
        formulas.arrange(DOWN, buff=0.15).next_to(title, DOWN, buff=0.2)

        param_tex = None
        if len(entries) == 1:
            dist, params = entries[0].dist, entries[0].params
            param_tex = MathTex(
                r",\; ".join(f"{p.symbol} = {params[p.name]:.4g}" for p in dist.parameters),
                font_size=30,
            ).to_corner(UL)

        # --- Axes, sized to the space left below the formulas -------------
        axes_bottom = -3.2  # leaves room for the x-axis numbers
        axes_top = min(1.4, formulas.get_bottom()[1] - 0.55)  # room for "f(x)"
        axes = Axes(
            x_range=[x_min, x_max, _nice_step(width)],
            y_range=[0, y_max, _nice_step(y_max)],
            x_length=10,
            y_length=max(axes_top - axes_bottom, 2.5),
            tips=False,
            axis_config={"include_numbers": True, "font_size": 24},
        )
        axes.shift(UP * (axes_bottom - axes.c2p(x_min, 0)[1]))
        axis_labels = axes.get_axis_labels(MathTex("x"), MathTex("f(x)"))

        # --- Curve pieces --------------------------------------------------
        curves, areas, jump_lines = VGroup(), VGroup(), VGroup()
        for e in entries:
            pdf, color = e.pdf, e.color
            # Split at jump discontinuities (including the ends of the support,
            # which may now lie inside the shared window), then drop anything
            # above the plot.
            jumps = sorted({j for j in e.jumps if x_min < j < x_max})
            bounds = [x_min, *jumps, x_max]
            pieces = []
            for lo, hi in zip(bounds, bounds[1:]):
                lo_ = lo + eps if lo in jumps else lo
                hi_ = hi - eps if hi in jumps else hi
                pieces += _visible_intervals(pdf, lo_, hi_, y_max)

            dist_curves = [
                # Bezier smoothing overshoots (even below zero) next to an
                # infinite spike, so draw those curves as plain polylines.
                axes.plot(pdf, x_range=[lo, hi, (hi - lo) / 200], color=color,
                          use_smoothing=not e.singular)
                for lo, hi in pieces
            ]
            curves.add(*dist_curves)
            areas.add(
                *(axes.get_area(c, x_range=[lo, hi], color=color, opacity=0.25)
                  for c, (lo, hi) in zip(dist_curves, pieces))
            )
            for j in jumps:
                left, right = pdf(j - eps), pdf(j + eps)
                if not (math.isfinite(left) and math.isfinite(right)):
                    top = y_max
                else:
                    if abs(left - right) < y_max * 1e-3:
                        continue  # not actually a jump
                    top = min(max(left, right), y_max)
                jump_lines.add(DashedLine(axes.c2p(j, 0), axes.c2p(j, top), color=color))

        # --- Animate -------------------------------------------------------
        intro = [Write(title)]
        if param_tex is not None:
            intro.append(FadeIn(param_tex))
        self.play(*intro)
        self.play(Create(axes), Write(axis_labels), run_time=1.5)
        self.play(Create(curves, lag_ratio=1), run_time=2 * len(entries))
        finish = [FadeIn(areas), Write(formulas)]
        if len(jump_lines):
            finish.append(Create(jump_lines))
        self.play(*finish)
        self.wait(1.5)
