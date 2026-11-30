import math

from manim import (
    BLUE,
    DOWN,
    GREY_B,
    UL,
    UP,
    YELLOW,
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


class DistributionScene(Scene):
    """Animates the PDF of a distribution with the given parameter values."""

    def __init__(self, distribution: Distribution, params: dict[str, float], **kwargs):
        self.distribution = distribution
        self.params = params
        super().__init__(**kwargs)

    def construct(self):
        dist, params = self.distribution, self.params
        rv = dist.rv(params)
        pdf = lambda x: float(rv.pdf(x))  # noqa: E731
        x_min, x_max = dist.x_range(params)
        width = x_max - x_min

        # --- Choose the y-axis height --------------------------------------
        n = 800
        xs = [x_min + width * i / n for i in range(n + 1)]
        ys = [pdf(x) for x in xs]
        if all(math.isfinite(y) for y in ys):
            y_max = max(ys) * 1.15
        else:
            # The PDF blows up at an endpoint (e.g. Beta with α < 1). Scale to
            # the middle of the range and let the spike run off the top.
            middle = ys[n // 10 : n - n // 10]
            y_max = max(middle) * 3

        axes = Axes(
            x_range=[x_min, x_max, _nice_step(width)],
            y_range=[0, y_max, _nice_step(y_max)],
            x_length=10,
            y_length=4.6,
            tips=False,
            axis_config={"include_numbers": True, "font_size": 24},
        ).shift(DOWN * 0.9)
        axis_labels = axes.get_axis_labels(MathTex("x"), MathTex("f(x)"))

        # --- Curve pieces --------------------------------------------------
        # Split at jump discontinuities, then drop anything above the plot.
        eps = width * 1e-6
        jumps = sorted(j for j in dist.jumps(params) if x_min < j < x_max)
        bounds = [x_min, *jumps, x_max]
        pieces = []
        for lo, hi in zip(bounds, bounds[1:]):
            lo_ = lo + eps if lo in jumps else lo
            hi_ = hi - eps if hi in jumps else hi
            pieces += _visible_intervals(pdf, lo_, hi_, y_max)

        curves = VGroup(
            *(
                axes.plot(pdf, x_range=[lo, hi, (hi - lo) / 200], color=BLUE)
                for lo, hi in pieces
            )
        )
        areas = VGroup(
            *(axes.get_area(c, x_range=[lo, hi], color=BLUE, opacity=0.3)
              for c, (lo, hi) in zip(curves, pieces))
        )
        jump_lines = VGroup(
            *(
                DashedLine(
                    axes.c2p(j, 0),
                    axes.c2p(j, min(max(pdf(j - eps), pdf(j + eps)), y_max)),
                    color=GREY_B,
                )
                for j in jumps
            )
        )

        # --- Text ----------------------------------------------------------
        title = Text(f"{dist.name} distribution", font_size=36).to_edge(UP)
        formula = MathTex(dist.formula(params), font_size=32, color=YELLOW)
        formula.next_to(title, DOWN, buff=0.2)
        if formula.width > 12:
            formula.scale_to_fit_width(12)
        param_tex = MathTex(
            r",\; ".join(f"{p.symbol} = {params[p.name]:.4g}" for p in dist.parameters),
            font_size=30,
        ).to_corner(UL)

        # --- Animate -------------------------------------------------------
        self.play(Write(title), FadeIn(param_tex))
        self.play(Create(axes), Write(axis_labels), run_time=1.5)
        self.play(Create(curves, lag_ratio=1), run_time=2)
        finish = [FadeIn(areas), Write(formula)]
        if jumps:
            finish.append(Create(jump_lines))
        self.play(*finish)
        self.wait(1.5)
