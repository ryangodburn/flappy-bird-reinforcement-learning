"""Summarize validated measurements and draw the five experiment figures."""

from pathlib import Path
from statistics import mean, median, stdev

from flappyBirdLearning import ALPHA, BIN_SIZE, Q_ALPHA, SCORE_LIMIT

TARGETS = (1.0, 0.5)
DIRECT = "Direct evaluation"
FIXED = f"TD(0) alpha={ALPHA:.2f}"
DECAY = "TD(0) alpha=1/n"
CONTROLLERS = ("Q-learning", "Sarsa")


def formatMeanStd(values, digits=2):
    """Show the average and sample deviation, omitting the deviation for a single pass."""
    # One deterministic pass provides a mean but gives no estimate of variation across runs.
    if len(values) == 1:
        return f"{values[0]:,.{digits}f}"
    spread = stdev(values)
    return f"{mean(values):,.{digits}f} ± {spread:,.{digits}f}"


def getTable(header, rows, textColumns=1):
    """Build Markdown rows with labels flush left and numeric fields flush right."""
    alignment = "|" + ":---|" * textColumns + "---:|" * (len(header) - textColumns)
    lines = ["| " + " | ".join(header) + " |", alignment]
    return lines + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]


def getLabel(agent):
    """Display the step size and the state-specific visit count."""
    return agent.replace(" alpha=", ", α = ").replace("1/n", "1/n(s)")


def getCurves(rows, binSize, agent):
    """Collect (episode, error) pairs by run for one method and one bin width."""
    curves = {}
    for row in rows:
        if int(row["bin_size"]) == binSize and row["agent"].casefold() == agent.casefold():
            curves.setdefault(int(row["run"]), []).append((int(row["episode"]), float(row["rmse"])))
    # Sort each run by episode so CSV row order cannot affect the first crossing.
    return [sorted(curves[run]) for run in sorted(curves)]


def getRmseAt(curves, episode):
    """Read every run at the same point in training."""
    # Checkpoint spacing changes during training, so look up the episode number directly.
    return [dict(curve)[episode] for curve in curves]


def getEpisodesToTarget(curve, target):
    """Find the earliest recorded error meeting the threshold, or return None."""
    return next((episode for episode, rmse in curve if rmse <= target), None)


def formatEpisodesToTarget(curves, target):
    """Count the first qualifying checkpoint in each run that reached the target."""
    reached = [getEpisodesToTarget(curve, target) for curve in curves]
    # Only runs that reach the target have a crossing time to include in the mean.
    reached = [episode for episode in reached if episode is not None]
    if not reached:
        return "Not reached"
    text = formatMeanStd(reached, 0)
    return text if len(reached) == len(curves) else f"{text} ({len(reached)} of {len(curves)} runs)"


def getControlRows(rows, agent, alpha=None, binSize=None):
    """Select a policy, optionally filter by rate and width, and order by run number."""
    matches = [
        row
        for row in rows
        if row["agent"].casefold() == agent.casefold()
        and (alpha is None or float(row["alpha"]) == alpha)
        and (binSize is None or int(row["bin_size"]) == binSize)
    ]
    return sorted(matches, key=lambda row: int(row["run"]))


def getTestScores(rows):
    """Extract the average pipe count on the test set for each selected run."""
    return [float(row["test_mean_pipes"]) for row in rows]


def getControlCells(rows, heuristic, testEpisodes):
    """Summarize run averages, count wins over the fixed rule and total games at the limit."""
    tests = getTestScores(rows)
    # Each score represents a run average, while the cap count measures individual games.
    capped = sum(int(row["test_games_at_cap"]) for row in rows)
    if len(rows) == 1:
        return [
            f"{tests[0]:,.2f}",
            "Single pass",
            "Single pass",
            "Baseline",
            f"{capped} of {testEpisodes}",
        ]
    return [
        formatMeanStd(tests, 1),
        f"{median(tests):,.1f}",
        f"{min(tests):,.1f} to {max(tests):,.1f}",
        f"{sum(test > heuristic for test in tests)} of {len(tests)}",
        f"{capped:,} of {len(tests) * testEpisodes:,}",
    ]


def getLearningCurves(rows, agent, alpha, binSize):
    """Align the training scores for each run with the shared block endpoints."""
    runs = {}
    for row in getControlRows(rows, agent, alpha, binSize):
        runs.setdefault(int(row["run"]), []).append((int(row["episode"]), float(row["mean_pipes"])))
    for curve in runs.values():
        curve.sort()
    # Validation guarantees that all runs share the same block endpoints.
    episodes = [episode for episode, _ in runs[min(runs)]]
    return episodes, [[pipes for _, pipes in runs[run]] for run in sorted(runs)]


def summarizeTraining(episodes, curves):
    """Compare blocks of equal length, with each candidate window ending on a block boundary."""
    block = episodes[0]
    # A 100-game window spans five 20-game blocks and advances one block at a time.
    window = min(len(episodes), max(1, 100 // block))
    overall = [mean(curve) for curve in curves]
    final = [mean(curve[-window:]) for curve in curves]
    # Find each run's best window separately because runs peak at different times.
    best = [max(mean(curve[i : i + window]) for i in range(len(curve) - window + 1)) for curve in curves]
    return [formatMeanStd(values, 1) for values in (overall, final, best)]


def buildReport(resultsDir, plotsDir, tables, testEpisodes, minVisits):
    """Build the Markdown report and plots from the same groups of runs."""
    from flappyBirdPlots import (
        plotEvaluation,
        plotLearning,
        plotScores,
        plotSensitivity,
    )

    references, errors, scores, training = tables
    plot_dir = Path(plotsDir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    widths = sorted(int(row["bin_size"]) for row in references)
    rates = sorted({float(row["alpha"]) for row in scores if row["agent"] == "Q-learning"})
    fixed_rule = getControlRows(scores, "Heuristic")
    heuristic = getTestScores(fixed_rule)[0]
    policies = {"Random moves": getControlRows(scores, "Random"), "Fixed rule": fixed_rule}
    # Use matching defaults for the headline comparison and keep the parameter sweeps separate.
    policies.update({name: getControlRows(scores, name, Q_ALPHA, BIN_SIZE) for name in CONTROLLERS})
    tests = {name: getTestScores(rows) for name, rows in policies.items()}
    q_scores = tests["Q-learning"]
    # A run must exceed the fixed rule average to count as a win. Ties do not qualify.
    wins = sum(score > heuristic for score in q_scores)
    runs = len(q_scores)
    histories = {name: getLearningCurves(training, name, Q_ALPHA, BIN_SIZE) for name in CONTROLLERS}
    episodes = histories["Q-learning"][0]

    lines = [
        "# Flappy Bird experiment results",
        "",
        (
            f"Q-learning beat the fixed rule in **{wins} of {runs} runs**. "
            f"It averaged **{mean(q_scores):,.1f} pipes per game** across runs. "
            f"The median run averaged **{median(q_scores):,.1f}** and the fixed rule averaged **{heuristic:.2f}**."
        ),
        "",
        "## Pipes cleared on the test layouts",
        "",
        (
            f"Each learned policy trained for {episodes[-1]:,} games and then played the same {testEpisodes} "
            f"test layouts without learning or exploration. The fixed rule is deterministic, so it played "
            f"one set of games. Random moves used {runs} independent action seeds."
        ),
        "",
        (
            "Scores summarize the per-run averages. The ± values are sample standard deviations across runs. "
            "The last column counts individual games that reached the score limit."
        ),
        "",
    ]
    header = [
        "Policy",
        "Test mean",
        "Median",
        "Range",
        "Runs above fixed rule",
        f"Games at {SCORE_LIMIT:,}",
    ]
    rows = [[name] + getControlCells(group, heuristic, testEpisodes) for name, group in policies.items()]
    lines += getTable(header, rows)
    lines += [
        "",
        "[Test scores by run](control_runs.csv) and [score distribution](../plots/control_test_pipes.png)",
        "",
        "### Training scores",
        "",
        (
            f"The training log contains {episodes[0]}-game blocks. For each run, the best 100-game mean "
            f"uses five consecutive blocks. Each candidate window starts on a block boundary."
        ),
        "",
    ]
    header = ["Method", f"All {episodes[-1]:,} games", "Final 100 games", "Best 100-game window"]
    lines += getTable(
        header, [[name] + summarizeTraining(*curves) for name, curves in histories.items()]
    )
    lines += [
        "",
        "[Training blocks](control_learning_curves.csv) and [learning curves](../plots/control_learning_curves.png)",
        "",
    ]

    # Each bin width has its own reference state set.
    states = {int(r["bin_size"]): int(r["reference_states"]) for r in references}
    reference_count = int(references[0]["reference_episodes"])
    last = max(int(row["episode"]) for row in errors)
    # The set keeps game 100 from appearing twice when it also ends the short trial.
    checkpoints = sorted({episode for episode in (10, 100, 1000, last) if episode <= last})
    primary = {getLabel(name): getCurves(errors, BIN_SIZE, name) for name in (DIRECT, FIXED, DECAY)}
    evaluations = len(primary[DIRECT])
    lines += [
        "## Predicting the fixed rule's return",
        "",
        (
            f"Each estimator observed the same flights across {evaluations} runs. The Monte Carlo reference "
            f"used {reference_count:,} separate games. At {BIN_SIZE} pixels per bin, {states[BIN_SIZE]:,} states "
            f"had at least {minVisits} reference visits. Root mean square error (RMSE) weights those states "
            "equally and assigns a prediction of zero to unseen states. Lower RMSE means closer agreement."
        ),
        "",
    ]
    header = ["Training games"] + list(primary)
    rows = [
        [f"{episode:,}"] + [formatMeanStd(getRmseAt(curves, episode)) for curves in primary.values()]
        for episode in checkpoints
    ]
    lines += getTable(header, rows)
    lines += [
        "",
        "### Games to reach the error targets",
        "",
        (
            "The first recorded RMSE at or below each target determines the time for that run. "
            "Checkpoints occur after each game through 100, every 10 through 1,000 and every 50 thereafter. "
            "A partial count identifies how many runs contribute to the mean. The visit count n(s) is specific to each state."
        ),
        "",
    ]
    targets = [f"First RMSE ≤ {target}" for target in TARGETS]
    rows = [
        [name] + [formatEpisodesToTarget(curves, target) for target in TARGETS]
        for name, curves in primary.items()
    ]
    lines += getTable(["Estimator"] + targets, rows)
    lines += [
        "",
        (
            "[Checkpoint errors](evaluation_rmse.csv), [reference statistics](evaluation_reference.csv) "
            "and [prediction curves](../plots/evaluation_rmse.png)"
        ),
        "",
        "## Sensitivity to learning rate and bin width",
        "",
        f"### Q-learning across {len(rates) + len(widths) - 1} settings",
        "",
        (
            f"The default learning rate is {Q_ALPHA:.2f} and the default width is {BIN_SIZE} pixels. "
            "Each comparison changes one of these values. A win means a run exceeded the fixed rule's test average."
        ),
        "",
    ]
    header = ["Rate", "Width", "Training mean", "Test mean", "Median", "Range", "Wins", "Games at limit"]
    rows = []
    # Both panels use the same scores at the default rate and width.
    settings = [(a, BIN_SIZE) for a in rates] + [(Q_ALPHA, b) for b in widths if b != BIN_SIZE]
    sweep = {}
    for rate, width in settings:
        group = getControlRows(scores, "Q-learning", rate, width)
        sweep[rate, width] = getTestScores(group)
        training_mean = formatMeanStd([float(r["train_mean_pipes"]) for r in group], 1)
        rows.append(
            [f"{rate:.2f}", f"{width} px", training_mean]
            + getControlCells(group, heuristic, testEpisodes)
        )
    lines += getTable(header, rows)
    # Select the setting with the highest mean across all its training runs.
    best_rate, best_width = max(sweep, key=lambda key: mean(sweep[key]))
    lines += [
        "",
        (
            f"The highest test mean was {mean(sweep[best_rate, best_width]):,.1f} pipes per game "
            f"at a learning rate of {best_rate:.2f} with {best_width}-pixel bins."
        ),
        "",
        "[Q-learning sensitivity plot](../plots/sensitivity_q_learning.png)",
        "",
        f"### TD(0) learning rates with {BIN_SIZE}-pixel bins",
        "",
    ]
    columns = checkpoints[1:]
    header = ["Estimator"] + [f"RMSE at {n:,}" for n in columns] + targets
    rows = []
    rate_curves = {}
    for name in [DIRECT] + [f"TD(0) alpha={a:.2f}" for a in rates]:
        curves = getCurves(errors, BIN_SIZE, name)
        rate_curves[getLabel(name)] = curves
        rows.append(
            [getLabel(name)]
            + [formatMeanStd(getRmseAt(curves, n)) for n in columns]
            + [formatEpisodesToTarget(curves, t) for t in TARGETS]
        )
    lines += getTable(header, rows)
    lines += [
        "",
        f"### Bin width with the TD(0) learning rate fixed at {ALPHA:.2f}",
        "",
        (
            "Each width groups positions differently. A smaller bin separates more situations, "
            "so the number of states and the set of reference values also change."
        ),
        "",
    ]
    header = ["Width", "Estimator", "States", "Final RMSE"] + targets
    rows = []
    width_curves = {}
    for width in widths:
        pair = {getLabel(name): getCurves(errors, width, name) for name in (DIRECT, FIXED)}
        width_curves[width] = pair
        for label, curves in pair.items():
            rows.append(
                [f"{width} px", label, f"{states[width]:,}", formatMeanStd(getRmseAt(curves, last))]
                + [formatEpisodesToTarget(curves, t) for t in TARGETS]
            )
    lines += getTable(header, rows, textColumns=2)
    lines += [
        "",
        "[Prediction sensitivity plot](../plots/sensitivity_evaluation.png)",
        "",
        "## Interpreting the comparison",
        "",
        (
            "Direct evaluation averages complete returns, as does the independent reference. TD(0) "
            "uses predictions from the next state. With a step size of 1/n(s), early visits can leave "
            "little weight for corrections once later states have better estimates."
        ),
        "",
        (
            "A few strong policies can raise the mean far above the median. The score limit also "
            "hides differences between long flights. All settings reuse the same test layouts, so "
            "a fresh set of layouts would help confirm a proposed setting."
        ),
        "",
    ]
    report = "\n".join(lines)
    (Path(resultsDir) / "summary.md").write_text(report, encoding="utf-8", newline="\n")
    # Build plots from the numeric CSV values so table rounding cannot shift a point.
    plotScores(plot_dir, tests, heuristic, testEpisodes)
    plotLearning(plot_dir, histories, heuristic)
    plotEvaluation(plot_dir, primary, TARGETS)
    plotSensitivity(
        plot_dir, rates, widths, sweep, heuristic, rate_curves, width_curves, states, TARGETS
    )
    print(
        f"Q-learning averaged {mean(q_scores):.2f} test pipes and beat the fixed rule in {wins} of {runs} runs.",
        flush=True,
    )
    print(f"Wrote {Path(resultsDir).name}/summary.md and five figures in {plot_dir.name}/.", flush=True)
