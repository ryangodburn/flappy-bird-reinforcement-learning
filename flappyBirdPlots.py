"""Render scores and prediction errors from the same data used in the report."""

from statistics import mean

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator
from PIL import Image

from flappyBirdLearning import BIN_SIZE, Q_ALPHA, SCORE_LIMIT

INK = "#123A36"
MUTED = "#486460"
GRID = "#DCE7E5"
TEAL = "#007A72"
ORANGE = "#B24D1D"
INDIGO = "#6254AC"
BLUE = "#2C6AAA"
GRAY = "#718683"


def canvas(title, subtitle, height):
    """Reserve space above the axes for a title and a reading guide."""
    fig = Figure(figsize=(10, height), dpi=160, facecolor="white")
    # Dividing by the figure height keeps the top margin fixed in inches.
    fig.text(0.045, 1 - 0.24 / height, title, fontsize=16, color=INK, weight="bold", va="top")
    fig.text(0.045, 1 - 0.63 / height, subtitle, fontsize=10, color=MUTED, va="top")
    return fig


def savePlot(fig, path):
    """Save the rendered pixels without embedding software or author information."""
    # The offscreen canvas lets the experiment runner export figures without opening a window.
    renderer = FigureCanvasAgg(fig)
    renderer.draw()
    pixels = Image.frombuffer("RGBA", renderer.get_width_height(), renderer.buffer_rgba())
    pixels.convert("RGB").save(path, optimize=True)
    fig.clear()


def styleAxes(ax, grid="y"):
    """Keep grid lines behind the data and use the same type sizes on every panel."""
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9.5, length=0, pad=7)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.xaxis.labelpad = 8
    ax.yaxis.labelpad = 8


def scoreLimit(highest):
    """Keep short trials readable while preserving the full range of higher scores."""
    # This limit sets the axis range only. The environment enforces the game score limit.
    return next((n for n in (10, 25, 50, 100, 250, 500) if n >= highest), SCORE_LIMIT)


def plotDistribution(ax, groups, heuristic, limit, spacing=0.088):
    """Separate nearby scores vertically so all runs remain visible at their true x values."""
    styleAxes(ax, "x")
    ax.axvline(heuristic, color=MUTED, linestyle=(0, (4, 3)), linewidth=1.2)
    ax.set_xlim(-0.025 * limit, 1.025 * limit)
    ax.set_ylim(len(groups) - 0.36, -0.62)
    ax.set_yticks(range(len(groups)), [label for label, _, _ in groups], weight="bold", color=INK)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.text(1.02, 1.03, "Mean", transform=ax.transAxes, color=MUTED, weight="bold", fontsize=10)
    for i, (_, scores, color) in enumerate(groups):
        if i:
            ax.axhline(i - 0.5, color=GRID, linewidth=0.7, zorder=0)
        average = mean(scores)
        ordered = sorted(scores)
        # Reserve the center for the mean and alternate the stack above and below it.
        levels = {}
        choices = [0] + [sign * j for j in range(1, len(ordered) + 1) for sign in (-1, 1)]
        for score in ordered:
            for level in choices:
                if level == 0 and abs(score - average) < limit * 0.021:
                    continue
                # Sorting makes the last dot on this level the closest one to the next score.
                if score - levels.get(level, -limit) > limit * 0.018:
                    levels[level] = score
                    break
            offset = level * spacing
            if level and abs(score - average) < limit * 0.021:
                offset += 0.026 if level > 0 else -0.026
            ax.scatter(
                score, i + offset, s=36, color=color, edgecolors="white", linewidths=0.6, zorder=3
            )
        ax.scatter(average, i, s=52, marker="D", color=INK, edgecolors="white", linewidths=1, zorder=4)
        # Anchor the mean to the right margin and align it with the row for this policy.
        ax.text(
            1.02,
            i,
            f"{average:,.2f}",
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=10.5,
            weight="bold",
            color=INK,
        )


def plotScores(folder, tests, heuristic, testEpisodes):
    """Compare each controller and baseline on the common test set."""
    fig = canvas(
        f"Pipes cleared on the same {testEpisodes} test layouts",
        f"Each circle shows one run. Diamonds show means. The dashed line marks the fixed rule ({heuristic:.2f}).",
        5.9,
    )
    ax = fig.add_axes([0.18, 0.16, 0.68, 0.64])
    groups = [
        (name, tests[name], color)
        for name, color in (
            ("Q-learning", TEAL),
            ("Sarsa", ORANGE),
            ("Fixed rule", GRAY),
            ("Random moves", GRAY),
        )
    ]
    highest = max(max(values) for values in tests.values())
    plotDistribution(ax, groups, heuristic, scoreLimit(highest))
    ax.set_xlabel("Mean pipes per game in each run")
    savePlot(fig, folder / "control_test_pipes.png")


def plotLearning(folder, histories, heuristic):
    """Draw all training runs and the mean score within each block of games."""
    episodes, runs = histories["Q-learning"]
    fig = canvas(
        "Pipes cleared during training",
        f"Thin lines show {len(runs)} runs. The thick line is their mean. The dashed line is the fixed rule's test average.",
        5.1,
    )
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.1, right=0.96, top=0.72, bottom=0.18, wspace=0.12)
    # Use the same pipe count for the top of both panels to make the heights comparable.
    top = max(heuristic, max(max(curve) for _, group in histories.values() for curve in group))
    for ax, (name, (ends, curves)), color in zip(axes, histories.items(), (TEAL, ORANGE)):
        styleAxes(ax)
        for values in curves:
            ax.plot(ends, values, color=color, linewidth=0.9, alpha=0.26)
        ax.axhline(heuristic, color=MUTED, linestyle="--", linewidth=1)
        # Each group from zip contains the scores for one training block across all runs.
        ax.plot(ends, [mean(values) for values in zip(*curves)], color=color, linewidth=2.3)
        ax.set_title(name, color=INK, fontsize=12, loc="left", pad=10, weight="bold")
        ax.set_xlabel("Training game")
        ax.set_ylim(-top * 0.02, max(1, top * 1.05))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:,.0f}"))
    axes[0].set_ylabel(f"Mean pipes per game ({episodes[0]}-game blocks)")
    savePlot(fig, folder / "control_learning_curves.png")


def drawErrors(ax, series, colors, targets, bands=True):
    """Display mean errors on log scales and optionally shade the full range across runs."""
    styleAxes(ax)
    for (label, runs), color in zip(series.items(), colors):
        episodes = [episode for episode, _ in runs[0]]
        # Group errors by checkpoint before taking the mean and range across runs.
        values = list(zip(*[[error for _, error in curve] for curve in runs]))
        ax.plot(episodes, [mean(v) for v in values], color=color, linewidth=2, label=label)
        if bands:
            ax.fill_between(
                episodes,
                [min(v) for v in values],
                [max(v) for v in values],
                color=color,
                alpha=0.17,
                linewidth=0,
            )
    for target in targets:
        ax.axhline(target, color=GRAY, linewidth=1, linestyle=(0, (4, 3)), zorder=1.6)
    # Log scales make the early games and the small final errors easier to read.
    ax.set_xscale("log")
    ax.set_yscale("log")
    last = episodes[-1]
    ticks = [t for t in (1, 10, 100, 1000) if t < last] + [last]
    ax.set_xlim(1, last)
    ax.set_ylim(0.018 if last > 100 else 0.1, 8)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_locator(FixedLocator([0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5]))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,g}"))
        axis.set_minor_locator(NullLocator())
        axis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Training games")


def legendAbove(ax, columns, fontsize=9.5):
    """Place labels outside the plotting area so they never conceal measurements."""
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.025),
        borderaxespad=0,
        frameon=False,
        ncol=columns,
        fontsize=fontsize,
        labelcolor=INK,
        handlelength=2,
        handletextpad=0.6,
        columnspacing=1.5,
    )


def plotEvaluation(folder, series, targets):
    """Compare the three prediction methods at the default bin width."""
    runs = len(next(iter(series.values())))
    fig = canvas(
        "How quickly each method predicts the fixed rule's return",
        f"Means and ranges across {runs} runs on logarithmic axes. Dashed lines mark RMSE targets of 1.0 and 0.5.",
        5.8,
    )
    ax = fig.add_axes([0.105, 0.16, 0.835, 0.59])
    drawErrors(ax, series, (TEAL, ORANGE, INDIGO), targets)
    ax.set_ylabel("Root mean square error")
    legendAbove(ax, len(series), 10)
    savePlot(fig, folder / "evaluation_rmse.png")


def plotSensitivity(folder, rates, widths, sweep, heuristic, rateCurves, widthCurves, states, targets):
    """Vary the learning rate and bin width separately for control and prediction."""
    fig = canvas(
        "Q-learning scores by learning rate and bin width",
        f"Circles show individual runs. Diamonds mark means. The dashed line is the fixed rule ({heuristic:.2f}).",
        7.9,
    )
    axes = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [len(rates), len(widths)]})
    fig.subplots_adjust(top=0.815, left=0.16, right=0.86, bottom=0.12, hspace=0.36)
    # Teal marks the same default rate and width in both panels.
    rate_groups = [(f"α = {a:.2f}", sweep[a, BIN_SIZE], TEAL if a == Q_ALPHA else BLUE) for a in rates]
    width_groups = [(f"{b} px", sweep[Q_ALPHA, b], TEAL if b == BIN_SIZE else BLUE) for b in widths]
    for ax, groups, title in zip(
        axes,
        (rate_groups, width_groups),
        (f"Learning rate with {BIN_SIZE}-pixel bins", f"Bin width at α = {Q_ALPHA:.2f}"),
    ):
        plotDistribution(
            ax, groups, heuristic, scoreLimit(max(heuristic, max(map(max, sweep.values())))), 0.15
        )
        ax.set_title(title, color=INK, loc="left", fontsize=11, weight="bold", pad=8)
    axes[1].set_xlabel("Mean test pipes per game in each run")
    savePlot(fig, folder / "sensitivity_q_learning.png")

    fig = canvas(
        "Prediction error by learning rate and bin width",
        "Each line shows mean RMSE. Dashed lines mark the error targets. Both axes use logarithmic scales.",
        9.3,
    )
    grid = fig.add_gridspec(
        2,
        len(widths),
        left=0.095,
        right=0.955,
        bottom=0.095,
        top=0.82,
        hspace=0.61,
        wspace=0.23,
        height_ratios=[1.25, 1],
    )
    top = fig.add_subplot(grid[0, :])
    # The rate curves overlap closely, so the top panel shows just the means.
    drawErrors(top, rateCurves, (TEAL, GRAY, BLUE, ORANGE, INDIGO), targets, bands=False)
    top.set_ylabel("RMSE")
    legendAbove(top, len(rateCurves), 8.4)
    fig.text(
        0.045, 0.88, f"Learning rate with {BIN_SIZE}-pixel bins", fontsize=11, weight="bold", color=INK
    )
    # Report the state count because each width groups positions differently.
    for index, width in enumerate(widths):
        ax = fig.add_subplot(grid[1, index])
        drawErrors(ax, widthCurves[width], (TEAL, ORANGE), targets)
        ax.set_title(
            f"{width} px, {states[width]:,} states",
            loc="left",
            fontsize=10.5,
            color=INK,
            weight="bold",
            pad=9,
        )
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda val, _: f"{val / 1000:g}k" if val >= 1000 else f"{val:g}")
        )
        if index:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("RMSE")
            handles, labels = ax.get_legend_handles_labels()
            fig.legend(
                handles,
                labels,
                frameon=False,
                ncol=2,
                fontsize=9.5,
                labelcolor=INK,
                loc="lower left",
                bbox_to_anchor=(0.085, 0.378),
            )
    savePlot(fig, folder / "sensitivity_evaluation.png")
