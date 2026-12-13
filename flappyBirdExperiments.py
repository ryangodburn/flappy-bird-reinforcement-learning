"""Compare predictions and playing scores across independent training runs.

For policy evaluation, replay the fixed rule on a separate set of layouts
to estimate the return from each state. Check the learners against those
values at intervals during training. For control, score the final policies
and both baselines on a common set of test layouts. Repeat each comparison
with a different learning rate or bin width to see how sensitive it is.

The full run saves measurements in results/ and figures in plots/. Use
--quick for a small trial in quick/ or --plot-only to read saved CSV data.
Each job derives its seeds from the run number so workers can finish in
any order without changing which layouts an agent sees.
"""

import argparse
import csv
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from statistics import mean, median, stdev
import matplotlib
matplotlib.use("Agg")  # Render figures to disk on machines without a display.
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator
from flappyBirdLearning import (ALPHA, BIN_SIZE, EPISODES, EPSILON, EPSILON_DECAY, EXPLORE_SEED, FIRST_SEED,
                                Q_ALPHA, SCORE_LIMIT, TEST_EPISODES, TEST_SEED, DirectEvaluationAgent,
                                QLearningAgent, RandomAgent, SarsaAgent, TDAgent, flapRule, getState,
                                makeEnv, runEpisode)


# Full schedule and the smaller trial used to check the workflow
EVAL_RUNS = 5                         # Independent repetitions of the fixed policy experiment
EVAL_EPISODES = 4000                  # Flights available to each value estimator
REFERENCE_EPISODES = 5000             # Games used to estimate returns for comparison
REFERENCE_SEED = 3_310_000            # Keep these layouts separate from training and testing.
MIN_REFERENCE_VISITS = 100            # Exclude states with too few return samples.
TARGETS = (1.0, 0.5)                  # Record the first checkpoint at or below each error.
RUNS = 10                             # Training runs for each control configuration
SEED_STRIDE = 10_000                  # Reserve a separate block of layout seeds per run.
ALPHAS = (0.05, 0.15, 0.30, 0.50)     # Step sizes tested with the default bin width
BIN_SIZES = (4, 8, 16)                # All three widths preserve the 16-pixel flap threshold.
TRAIN_BLOCK = 20                      # Average scores within each block before writing a point.
QUICK = (2, 100, 300, 2, 100, 10)     # Evaluation runs, games per run, reference games,
                                      # control runs, training games and test games

# Use the same series colors and neutral reference lines throughout the report.
SERIES_COLORS = ("#257de0", "#f47230", "#00b894")            # Identify methods by hue.
ALPHA_COLORS = ("#84b9f3", "#338ced", "#1b64be", "#0e3d7e")  # Darker shades mark higher rates.
BASELINE_COLOR = "#9c9c9c"            # Fixed rule, score limit and error targets
INK, SECONDARY_INK = "#191919", "#666666"
GRID_COLOR, AXIS_COLOR = "#e7e7e7", "#c2c2c2"


def getRunSeed(run):
    """Locate the first layout in a run. Run zero repeats the demonstration."""
    return FIRST_SEED + run * SEED_STRIDE


def isCheckpoint(episode):
    """Sample every game through 100, every ten through 1,000 and every fifty after that."""
    return episode <= 100 or (episode <= 1000 and episode % 10 == 0) or episode % 50 == 0


def getRmse(values, reference):
    """Compute RMSE with equal weight per reference state and zero for unseen states."""
    return math.sqrt(sum((values[state] - value) ** 2 for state, value in reference.items()) / len(reference))


# Worker functions take one tuple so the pool can map them over a list of jobs.

def getReference(job):
    """Estimate the return for each frequently visited state under the flap rule.

    The job specifies a bin width and a count of reference games. Average
    the return after every visit on those layouts, then keep the entries
    with enough observations to use in the error calculation.
    """
    binSize, episodes = job
    reference = DirectEvaluationAgent()  # Use a fresh table for each bin width.
    with makeEnv() as env:
        for seed in range(REFERENCE_SEED, REFERENCE_SEED + episodes):
            history = []
            runEpisode(env, seed, lambda state: flapRule(state, binSize), history=history,
                       encode=lambda observation: getState(observation, binSize))
            reference.finishEpisode(history)
    return {state: value for state, value in reference.values.items()
            if reference.visits[state] >= MIN_REFERENCE_VISITS}


def runEvaluation(job):
    """Follow the fixed rule once per layout and measure each learner's error.

    The job supplies a bin width, run number, fixed learning rates, episode
    count and reference table. Each TD learner sees every frame. Direct
    Evaluation uses the same sequence once the game ends. Return a list
    of checkpoint errors for each method, including TD with step size 1/N.
    """
    binSize, run, alphas, episodes, reference = job
    start = time.time()
    direct = DirectEvaluationAgent()
    tds = {f"TD(0) alpha={alpha:.2f}": TDAgent(alpha) for alpha in alphas}
    tds["TD(0) alpha=1/N"] = TDAgent(decay=True)
    curves = {"Direct Evaluation": [], **{name: [] for name in tds}}

    def updateAll(state, action, nextState, reward):
        """Share the latest move and reward across all TD step sizes."""
        for td in tds.values():
            td.update(state, action, nextState, reward)

    with makeEnv() as env:
        for episode in range(1, episodes + 1):
            history = []
            runEpisode(env, getRunSeed(run) + episode - 1, lambda state: flapRule(state, binSize), updateAll,
                       history, lambda observation: getState(observation, binSize))
            direct.finishEpisode(history)
            if isCheckpoint(episode):
                curves["Direct Evaluation"].append(getRmse(direct.values, reference))
                for name, td in tds.items():
                    curves[name].append(getRmse(td.values, reference))
    print(f"  evaluation  bin {binSize:2d}  run {run}  done in {time.time() - start:4.0f} s", flush=True)
    return curves


def runControl(job):
    """Collect the training and test scores for one policy in separate lists.

    The job sets the method, step size, bin width, run number and lengths
    of both phases. Layout seeds control which pipes appear. A separate
    seed determines exploratory moves and breaks ties.
    """
    agentName, alpha, binSize, run, episodes, testEpisodes = job
    start = time.time()
    learner = SarsaAgent if agentName == "SARSA" else QLearningAgent
    agent = learner(alpha, binSize, EXPLORE_SEED + run)
    train_scores = []
    with makeEnv() as env:
        for episode in range(1, episodes + 1):
            # Decay the chance of a random move once per episode, starting at EPSILON.
            agent.epsilon = EPSILON * EPSILON_DECAY ** (episode - 1)
            train_scores.append(runEpisode(env, getRunSeed(run) + episode - 1, agent.getAction, agent.update,
                                           encode=agent.getKeys))
        # Disable exploration and omit the update callback to keep the final table fixed.
        agent.epsilon = 0.0
        test_scores = [runEpisode(env, seed, agent.getAction, encode=agent.getKeys)
                       for seed in range(TEST_SEED, TEST_SEED + testEpisodes)]
    print(f"  control     {agentName:10s}  alpha {alpha:.2f}  bin {binSize:2d}  run {run}"
          f"  test {mean(test_scores):7.2f}  done in {time.time() - start:4.0f} s", flush=True)
    return train_scores, test_scores


# Schedule the comparisons and save the measurements before building the report.

def runAllExperiments(schedule, workers, resultsDir):
    """Distribute jobs across workers and save four CSV files in resultsDir.

    The schedule starts with evaluation runs, episodes per run and the
    number of reference games. The last three entries give control runs,
    training episodes per run and the size of the common test set.
    """
    eval_runs, eval_episodes, reference_episodes, runs, episodes, test_episodes = schedule
    os.makedirs(resultsDir, exist_ok=True)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        # Each bin width gives the same policy a different set of table entries.
        print(f"Building Monte Carlo references from {reference_episodes:,} held-out episodes", flush=True)
        reference_jobs = [(b, reference_episodes) for b in BIN_SIZES]
        references = dict(zip(BIN_SIZES, pool.map(getReference, reference_jobs)))
        writeCsv(os.path.join(resultsDir, "evaluation_reference.csv"),
                 ["bin_size", "reference_episodes", "reference_states", "mean_reference_value"],
                 [[b, reference_episodes, len(ref), round(mean(ref.values()), 4)]
                  for b, ref in references.items()])

        # Vary the TD rate only at the standard width so each comparison changes one factor.
        print(f"Policy evaluation: {eval_runs} runs x {eval_episodes:,} episodes per bin size", flush=True)
        eval_jobs = [(b, run, ALPHAS if b == BIN_SIZE else (ALPHA,), eval_episodes, references[b])
                     for b in BIN_SIZES for run in range(eval_runs)]
        checkpoints = [episode for episode in range(1, eval_episodes + 1) if isCheckpoint(episode)]
        rows = []
        for (b, run, *_), curves in zip(eval_jobs, pool.map(runEvaluation, eval_jobs)):
            for name, rmses in curves.items():
                rows += [[b, name, run, episode, round(rmse, 5)] for episode, rmse in zip(checkpoints, rmses)]
        writeCsv(os.path.join(resultsDir, "evaluation_rmse.csv"),
                 ["bin_size", "agent", "run", "episode", "rmse"], rows)

        # Start with both control methods, then add each distinct Q-learning setting once.
        settings = [("Q-learning", Q_ALPHA, BIN_SIZE), ("SARSA", Q_ALPHA, BIN_SIZE)]
        settings += [("Q-learning", alpha, BIN_SIZE) for alpha in ALPHAS if alpha != Q_ALPHA]
        settings += [("Q-learning", Q_ALPHA, b) for b in BIN_SIZES if b != BIN_SIZE]
        print(f"Control: {len(settings)} settings x {runs} runs x {episodes:,} training episodes", flush=True)
        control_jobs = [(*setting, run, episodes, test_episodes)
                        for setting in settings for run in range(runs)]
        run_rows, curve_rows = [], []
        for (name, alpha, b, run, *_), (train, test) in zip(control_jobs, pool.map(runControl, control_jobs)):
            run_rows.append([name, alpha, b, run, round(mean(train), 2), round(mean(test), 2),
                             sum(score >= SCORE_LIMIT for score in test)])
            for start in range(0, len(train), TRAIN_BLOCK):
                curve_rows.append([name, alpha, b, run, start + TRAIN_BLOCK,
                                   round(mean(train[start:start + TRAIN_BLOCK]), 2)])

    # One pass suffices for the fixed rule. Repeat the random policy with each action seed.
    print("Baselines: heuristic and random agent on the test layouts", flush=True)
    test_seeds = range(TEST_SEED, TEST_SEED + test_episodes)
    with makeEnv() as env:
        fixed_test = [runEpisode(env, seed, flapRule) for seed in test_seeds]
        run_rows.append(["Heuristic", "", "", 0, "", round(mean(fixed_test), 2),
                         sum(score >= SCORE_LIMIT for score in fixed_test)])
        for run in range(runs):
            random_agent = RandomAgent(EXPLORE_SEED + run)
            random_test = [runEpisode(env, seed, random_agent.getAction) for seed in test_seeds]
            run_rows.append(["Random", "", "", run, "", round(mean(random_test), 2),
                             sum(score >= SCORE_LIMIT for score in random_test)])
    writeCsv(os.path.join(resultsDir, "control_runs.csv"),
             ["agent", "alpha", "bin_size", "run", "train_mean_pipes", "test_mean_pipes",
              "test_games_at_cap"], run_rows)
    writeCsv(os.path.join(resultsDir, "control_learning_curves.csv"),
             ["agent", "alpha", "bin_size", "run", "episode", "mean_pipes"], curve_rows)


# Build tables and figures from the CSV files so reporting can run independently.

def writeCsv(path, header, rows):
    """Save the column names first, followed by the observations in their current order."""
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def readCsv(path):
    """Load records as dictionaries of strings using the first line for field names."""
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def formatMeanStd(values, digits=2):
    """Show the average and sample deviation, using zero spread for a single result."""
    spread = stdev(values) if len(values) > 1 else 0.0
    return f"{mean(values):,.{digits}f} ± {spread:,.{digits}f}"


def getTable(header, rows, textColumns=1):
    """Build Markdown rows with labels flush left and numeric fields flush right."""
    alignment = "|" + ":---|" * textColumns + "---:|" * (len(header) - textColumns)
    lines = ["| " + " | ".join(header) + " |", alignment]
    return lines + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]


def getLabel(agent):
    """Use the mathematical symbols for step size and visit count in display labels."""
    return agent.replace(" alpha=", ", α = ").replace("1/N", "1/N(s)")


def getCurves(rows, binSize, agent):
    """Collect (episode, error) pairs by run for one method and one bin width."""
    curves = {}
    for row in rows:
        if int(row["bin_size"]) == binSize and row["agent"] == agent:
            curves.setdefault(int(row["run"]), []).append((int(row["episode"]), float(row["rmse"])))
    return [curves[run] for run in sorted(curves)]


def getRmseAt(curves, episode):
    """Read every run at the same point in training."""
    return [dict(curve)[episode] for curve in curves]


def getEpisodesToTarget(curve, target):
    """Find the earliest recorded error meeting the threshold, or return None."""
    return next((episode for episode, rmse in curve if rmse <= target), None)


def formatEpisodesToTarget(curves, target):
    """Average the first qualifying episodes and flag any runs that missed the target."""
    reached = [getEpisodesToTarget(curve, target) for curve in curves]
    reached = [episode for episode in reached if episode is not None]
    if not reached:
        return f"not reached in {curves[0][-1][0]:,}"
    text = formatMeanStd(reached, 0)
    return text if len(reached) == len(curves) else f"{text} ({len(reached)} of {len(curves)} runs)"


def getControlRows(rows, agent, alpha=None, binSize=None):
    """Select a policy, optionally filter by rate and width, and order by run number."""
    matches = [row for row in rows if row["agent"] == agent
               and (alpha is None or float(row["alpha"]) == alpha)
               and (binSize is None or int(row["bin_size"]) == binSize)]
    return sorted(matches, key=lambda row: int(row["run"]))


def getTestScores(rows):
    """Extract the average pipe count on the test set for each selected run."""
    return [float(row["test_mean_pipes"]) for row in rows]


def getControlCells(rows, heuristic, testEpisodes):
    """Summarize run averages, count wins over the fixed rule and total games at the limit."""
    tests = getTestScores(rows)
    capped = sum(int(row["test_games_at_cap"]) for row in rows)
    return [formatMeanStd(tests, 1), f"{median(tests):,.1f}", f"{min(tests):,.1f} to {max(tests):,.1f}",
            f"{sum(test > heuristic for test in tests)} of {len(tests)}",
            f"{capped:,} of {len(tests) * testEpisodes:,}"]


def getLearningCurves(rows, agent, alpha, binSize):
    """Align the training scores for each run with the shared block endpoints."""
    runs = {}
    for row in getControlRows(rows, agent, alpha, binSize):
        runs.setdefault(int(row["run"]), []).append((int(row["episode"]), float(row["mean_pipes"])))
    episodes = [episode for episode, _ in runs[min(runs)]]
    return episodes, [[pipes for _, pipes in runs[run]] for run in sorted(runs)]


def styleAxes(ax, title=None):
    """Set a light horizontal grid and place the title above the left edge of the plot."""
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS_COLOR)
        ax.spines[side].set_linewidth(0.8)
    ax.grid(True, axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=SECONDARY_INK, labelsize=8.5, length=3, width=0.8)
    ax.xaxis.label.set_color(SECONDARY_INK)
    ax.yaxis.label.set_color(SECONDARY_INK)
    if title:
        ax.set_title(title, loc="left", fontsize=10, color=INK, pad=8)


def setLogAxes(ax):
    """Use logarithmic scales on both axes and print ticks as ordinary numbers."""
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5]))
    ax.yaxis.set_minor_locator(NullLocator())
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,g}"))
        axis.set_minor_formatter(NullFormatter())


def showLegend(ax, location):
    """Place the legend at the requested location and match its text to the title."""
    legend = ax.legend(frameon=False, fontsize=8.5, loc=location)
    for text in legend.get_texts():
        text.set_color(INK)


def savePlot(fig, plotsDir, name):
    """Fit the labels into the canvas, write a white-background PNG and close the figure."""
    fig.tight_layout()
    fig.savefig(os.path.join(plotsDir, name), facecolor="white")
    plt.close(fig)


def plotRmseCurves(ax, curves, color, label=None, band=True):
    """Plot the average error at each checkpoint and optionally shade the full run range."""
    episodes = [episode for episode, _ in curves[0]]
    columns = list(zip(*[[rmse for _, rmse in curve] for curve in curves]))
    means = [mean(values) for values in columns]
    ax.plot(episodes, means, color=color, linewidth=1.5, solid_capstyle="round", label=label, zorder=3)
    if band:
        ax.fill_between(episodes, [min(values) for values in columns], [max(values) for values in columns],
                        color=color, alpha=0.10, linewidth=0, zorder=2)
    return episodes[-1], means[-1]


def drawTargets(ax, labels=True):
    """Mark the error thresholds and optionally print their values near the first episode."""
    for target in TARGETS:
        ax.axhline(target, color=BASELINE_COLOR, linewidth=0.8, zorder=1)
        if labels:
            ax.annotate(f"RMSE {target}", (1, target), xytext=(2, 3), textcoords="offset points",
                        fontsize=8, color=SECONDARY_INK)


def plotSeedDots(ax, groups, heuristic, lineLabels=True):
    """Show how individual runs compare with their group mean and the fixed rule.

    Each group supplies a label, a sequence of test scores and a color.
    Offset the points horizontally in score order so close results stay
    visible. Adjacent panels can share the labels for the two guide lines.
    """
    for position, (label, scores, color) in enumerate(groups):
        scores = sorted(scores)
        xs = [position + (index - (len(scores) - 1) / 2) * 0.05 for index in range(len(scores))]
        ax.scatter(xs, scores, s=36, color=color, edgecolors="white", linewidths=1.2, zorder=3)
        average = mean(scores)
        ax.plot([position - 0.3, position + 0.3], [average, average], color=INK, linewidth=1.5, zorder=4)
        ax.annotate(f"{average:,.0f}" if average >= 100 else f"{average:.1f}", (position + 0.3, average),
                    xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
    lines = ((heuristic, f"heuristic {heuristic:.1f}"), (SCORE_LIMIT, f"{SCORE_LIMIT:,}-pipe cap"))
    for value, text in lines:
        ax.axhline(value, color=BASELINE_COLOR, linewidth=0.8, zorder=1)
        if lineLabels:
            ax.annotate(text, (-1.05, value), xytext=(0, 3), textcoords="offset points", fontsize=8,
                        color=SECONDARY_INK)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([label for label, _, _ in groups])
    # Allow extra space beside the first group for the reference labels.
    ax.set_xlim(-1.1 if lineLabels else -0.6, len(groups) - 0.4)
    ax.set_ylim(-40, SCORE_LIMIT * 1.1)


def plotEvaluation(rmseRows, references, plotsDir):
    """Trace the errors of Direct Evaluation and both TD schedules at the default width."""
    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=150)
    learners = ["Direct Evaluation", f"TD(0) alpha={ALPHA:.2f}", "TD(0) alpha=1/N"]
    for agent, color in zip(learners, SERIES_COLORS):
        last_episode, last_rmse = plotRmseCurves(ax, getCurves(rmseRows, BIN_SIZE, agent), color)
        ax.annotate(getLabel(agent), (last_episode, last_rmse), xytext=(0, 5), textcoords="offset points",
                    ha="right", va="bottom", fontsize=9, color=INK)
    drawTargets(ax)
    setLogAxes(ax)
    ax.set_xlabel("Training episodes")
    ax.set_ylabel("RMSE of V(s) vs. Monte Carlo reference")
    runs = len(getCurves(rmseRows, BIN_SIZE, learners[0]))
    styleAxes(ax, f"Policy evaluation of the heuristic, {BIN_SIZE}-px bins: mean of {runs} seeds "
                  f"(band = lowest to highest seed)")
    savePlot(fig, plotsDir, "evaluation_rmse.png")


def plotControlTest(runRows, heuristic, plotsDir):
    """Compare the test scores of the two learned policies with both baselines."""
    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=150)
    groups = [("Random", getTestScores(getControlRows(runRows, "Random")), BASELINE_COLOR),
              ("Heuristic π", getTestScores(getControlRows(runRows, "Heuristic")), BASELINE_COLOR),
              ("Q-learning", getTestScores(getControlRows(runRows, "Q-learning", Q_ALPHA, BIN_SIZE)),
               SERIES_COLORS[0]),
              ("SARSA", getTestScores(getControlRows(runRows, "SARSA", Q_ALPHA, BIN_SIZE)), SERIES_COLORS[1])]
    plotSeedDots(ax, groups, heuristic)
    ax.set_ylabel("Mean pipes per held-out test layout")
    runs = len(groups[2][1])
    styleAxes(ax, f"Greedy test on the held-out layouts: one dot per seed ({runs} seeds), bar = mean")
    savePlot(fig, plotsDir, "control_test_pipes.png")


def plotLearningCurves(curveRows, heuristic, plotsDir):
    """Draw each training run lightly behind the average for its method."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), dpi=150, sharey=True)
    for ax, agent, color in zip(axes, ("Q-learning", "SARSA"), SERIES_COLORS):
        episodes, runs = getLearningCurves(curveRows, agent, Q_ALPHA, BIN_SIZE)
        for pipes in runs:
            ax.plot(episodes, pipes, color=color, linewidth=0.8, alpha=0.35, zorder=2)
        ax.plot(episodes, [mean(values) for values in zip(*runs)], color=color, linewidth=2.0, zorder=3)
        ax.axhline(heuristic, color=BASELINE_COLOR, linewidth=0.8, zorder=1)
        ax.annotate(f"heuristic {heuristic:.1f}", (episodes[-1], heuristic), xytext=(0, 3),
                    textcoords="offset points", ha="right", fontsize=8, color=SECONDARY_INK)
        ax.set_xlabel("Training episode")
        styleAxes(ax, f"{agent}: {len(runs)} seeds (thin) and their mean (thick)")
    axes[0].set_ylabel(f"Pipes per episode ({TRAIN_BLOCK}-episode means)")
    axes[0].set_ylim(0, SCORE_LIMIT * 1.05)
    savePlot(fig, plotsDir, "control_learning_curves.png")


def plotSensitivityEvaluation(rmseRows, references, plotsDir):
    """Compare step sizes in the upper panel and bin widths in the panels below."""
    fig = plt.figure(figsize=(9, 7.4), dpi=150)
    grid = fig.add_gridspec(2, len(BIN_SIZES), height_ratios=(1.15, 1))
    ax = fig.add_subplot(grid[0, :])
    direct_curves = getCurves(rmseRows, BIN_SIZE, "Direct Evaluation")
    plotRmseCurves(ax, direct_curves, BASELINE_COLOR, "Direct Evaluation", band=False)
    for alpha, color in zip(ALPHAS, ALPHA_COLORS):
        plotRmseCurves(ax, getCurves(rmseRows, BIN_SIZE, f"TD(0) alpha={alpha:.2f}"), color,
                       f"TD(0), α = {alpha:.2f}", band=False)
    drawTargets(ax)
    setLogAxes(ax)
    showLegend(ax, "lower left")
    ax.set_xlabel("Training episodes")
    ax.set_ylabel("RMSE vs. reference")
    styleAxes(ax, f"Learning rate: TD(0) at each α, {BIN_SIZE}-px bins (mean of seeds)")

    bin_axes = []
    for column, bin_size in enumerate(BIN_SIZES):
        shared = bin_axes[0] if bin_axes else None
        ax = fig.add_subplot(grid[1, column], sharex=shared, sharey=shared)
        bin_axes.append(ax)
        for agent, color in zip(("Direct Evaluation", f"TD(0) alpha={ALPHA:.2f}"), SERIES_COLORS):
            plotRmseCurves(ax, getCurves(rmseRows, bin_size, agent), color, getLabel(agent))
        drawTargets(ax, labels=False)
        setLogAxes(ax)
        ax.set_xlabel("Training episodes")
        if column > 0:
            ax.tick_params(labelleft=False)
        styleAxes(ax, f"Bin size {bin_size} px ({references[bin_size]:,} states)")
    bin_axes[0].set_ylabel("RMSE vs. reference")
    showLegend(bin_axes[0], "lower left")
    savePlot(fig, plotsDir, "sensitivity_evaluation.png")


def plotSensitivityControl(runRows, heuristic, plotsDir):
    """Show how Q-learning scores vary with the learning rate and the size of a bin."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), dpi=150, sharey=True,
                             gridspec_kw={"width_ratios": (len(ALPHAS), len(BIN_SIZES))})
    alpha_groups = [(f"α = {alpha:.2f}" + ("\n(default)" if alpha == Q_ALPHA else ""),
                     getTestScores(getControlRows(runRows, "Q-learning", alpha, BIN_SIZE)), SERIES_COLORS[0])
                    for alpha in ALPHAS]
    bin_groups = [(f"{bin_size} px" + ("\n(default)" if bin_size == BIN_SIZE else ""),
                   getTestScores(getControlRows(runRows, "Q-learning", Q_ALPHA, bin_size)), SERIES_COLORS[0])
                  for bin_size in BIN_SIZES]
    plotSeedDots(axes[0], alpha_groups, heuristic)
    plotSeedDots(axes[1], bin_groups, heuristic, lineLabels=False)
    axes[0].set_xlabel(f"Learning rate ({BIN_SIZE}-px bins)")
    axes[1].set_xlabel(f"Bin size (α = {Q_ALPHA:.2f})")
    axes[0].set_ylabel("Mean pipes per held-out test layout")
    styleAxes(axes[0], "Q-learning greedy test, one dot per seed, bar = mean")
    styleAxes(axes[1])
    savePlot(fig, plotsDir, "sensitivity_q_learning.png")


def writeReport(resultsDir, plotsDir, testEpisodes):
    """Read the saved measurements once to produce the Markdown tables and five charts."""
    os.makedirs(plotsDir, exist_ok=True)
    rmse_rows = readCsv(os.path.join(resultsDir, "evaluation_rmse.csv"))
    reference_rows = readCsv(os.path.join(resultsDir, "evaluation_reference.csv"))
    references = {int(row["bin_size"]): int(row["reference_states"]) for row in reference_rows}
    run_rows = readCsv(os.path.join(resultsDir, "control_runs.csv"))
    curve_rows = readCsv(os.path.join(resultsDir, "control_learning_curves.csv"))
    heuristic = getTestScores(getControlRows(run_rows, "Heuristic"))[0]
    last = max(int(row["episode"]) for row in rmse_rows)
    columns = sorted({episode for episode in (10, 100, 1000, last) if episode <= last})
    eval_runs = len(getCurves(rmse_rows, BIN_SIZE, "Direct Evaluation"))
    runs = len(getControlRows(run_rows, "Q-learning", Q_ALPHA, BIN_SIZE))
    lines = ["# Results summary", "",
             "Written by `python flappyBirdExperiments.py`. Cells show mean ± sample std over seeds.", ""]

    # Report error at selected episodes and record when each threshold was first met.
    lines += [f"## 1. Policy evaluation ({BIN_SIZE}-px bins, {eval_runs} seeds)", "",
              f"Reference: {int(reference_rows[0]['reference_episodes']):,} held-out episodes; "
              f"states visited at least {MIN_REFERENCE_VISITS} times: "
              + ", ".join(f"{references[b]:,} ({b}-px bins)" for b in BIN_SIZES) + ".", ""]
    header = (["Learner"] + [f"RMSE after {episode:,} episodes" for episode in columns]
              + [f"Episodes to RMSE ≤ {target}" for target in TARGETS])
    rows = []
    for agent in ("Direct Evaluation", f"TD(0) alpha={ALPHA:.2f}", "TD(0) alpha=1/N"):
        curves = getCurves(rmse_rows, BIN_SIZE, agent)
        rows.append([getLabel(agent)] + [formatMeanStd(getRmseAt(curves, episode)) for episode in columns]
                    + [formatEpisodesToTarget(curves, target) for target in TARGETS])
    lines += getTable(header, rows) + [""]

    # Summarize the common test set first and the training histories separately.
    lines += [f"## 2. Control ({runs} seeds, {testEpisodes} held-out test layouts, "
              f"{SCORE_LIMIT:,}-pipe cap)", ""]
    header = ["Agent", "Mean test pipes", "Median seed", "Worst to best seed", "Seeds above heuristic",
              "Test games at cap"]
    rows = [["Random agent"] + getControlCells(getControlRows(run_rows, "Random"), heuristic, testEpisodes),
            ["Heuristic π"] + getControlCells(getControlRows(run_rows, "Heuristic"), heuristic,
                                              testEpisodes)]
    for agent in ("Q-learning", "SARSA"):
        rows.append([agent] + getControlCells(getControlRows(run_rows, agent, Q_ALPHA, BIN_SIZE), heuristic,
                                              testEpisodes))
    rows[1][4] = "n/a"  # The fixed policy supplies the score that defines a win.
    lines += getTable(header, rows) + [""]
    header = ["Agent", "Mean training pipes (all episodes)", "Last 100 training episodes",
              "Best 100-episode stretch"]
    rows = []
    for agent in ("Q-learning", "SARSA"):
        episodes, curves = getLearningCurves(curve_rows, agent, Q_ALPHA, BIN_SIZE)
        window = max(1, 100 // TRAIN_BLOCK)
        rows.append([agent, formatMeanStd([mean(curve) for curve in curves], 1),
                     formatMeanStd([mean(curve[-window:]) for curve in curves], 1),
                     formatMeanStd([max(mean(curve[i:i + window]) for i in range(len(curve) - window + 1))
                                    for curve in curves], 1)])
    lines += getTable(header, rows) + [""]

    # Hold the bin width fixed for the rate comparison, then hold the rate fixed.
    lines += ["## 3. Sensitivity (one factor at a time)", "",
              f"### TD(0) learning rate ({BIN_SIZE}-px bins)", ""]
    header = (["Learner"] + [f"RMSE after {episode:,} episodes" for episode in columns[1:]]
              + [f"Episodes to RMSE ≤ {target}" for target in TARGETS])
    rows = []
    for agent in ["Direct Evaluation"] + [f"TD(0) alpha={alpha:.2f}" for alpha in ALPHAS]:
        curves = getCurves(rmse_rows, BIN_SIZE, agent)
        rows.append([getLabel(agent)] + [formatMeanStd(getRmseAt(curves, episode)) for episode in columns[1:]]
                    + [formatEpisodesToTarget(curves, target) for target in TARGETS])
    lines += getTable(header, rows) + ["", f"### State bin size (TD(0) with α = {ALPHA:.2f})", ""]
    header = (["Bin size", "Learner", "Reference states", f"RMSE after {last:,} episodes"]
              + [f"Episodes to RMSE ≤ {target}" for target in TARGETS])
    rows = []
    for bin_size in BIN_SIZES:
        for agent in ("Direct Evaluation", f"TD(0) alpha={ALPHA:.2f}"):
            curves = getCurves(rmse_rows, bin_size, agent)
            rows.append([f"{bin_size} px", getLabel(agent), f"{references[bin_size]:,}",
                         formatMeanStd(getRmseAt(curves, last))]
                        + [formatEpisodesToTarget(curves, target) for target in TARGETS])
    lines += getTable(header, rows, textColumns=2) + ["", f"### Q-learning ({runs} seeds each)", ""]
    header = ["Setting", "Mean training pipes", "Mean test pipes", "Median seed", "Worst to best seed",
              "Seeds above heuristic", "Test games at cap"]
    rows = []
    settings = [(alpha, BIN_SIZE) for alpha in ALPHAS] + [(Q_ALPHA, b) for b in BIN_SIZES if b != BIN_SIZE]
    for alpha, bin_size in settings:
        setting_rows = getControlRows(run_rows, "Q-learning", alpha, bin_size)
        default = " (default)" if (alpha, bin_size) == (Q_ALPHA, BIN_SIZE) else ""
        rows.append([f"α = {alpha:.2f}, {bin_size}-px bins{default}",
                     formatMeanStd([float(row["train_mean_pipes"]) for row in setting_rows], 1)]
                    + getControlCells(setting_rows, heuristic, testEpisodes))
    lines += getTable(header, rows) + [""]

    with open(os.path.join(resultsDir, "summary.md"), "w", encoding="utf-8") as file:
        file.write("\n".join(lines))
    print("\n".join(lines), flush=True)

    plotEvaluation(rmse_rows, references, plotsDir)
    plotControlTest(run_rows, heuristic, plotsDir)
    plotLearningCurves(curve_rows, heuristic, plotsDir)
    plotSensitivityEvaluation(rmse_rows, references, plotsDir)
    plotSensitivityControl(run_rows, heuristic, plotsDir)
    print(f"\nWrote {resultsDir}/summary.md and 5 plots to {plotsDir}/", flush=True)


def runExperiments():
    """Read the run options and rebuild the report after any requested training."""
    parser = argparse.ArgumentParser(description="Reproduce every result in the README.")
    parser.add_argument("--quick", action="store_true",
                        help="tiny schedule that only checks the pipeline; writes to quick/ instead")
    parser.add_argument("--workers", type=int, default=os.cpu_count(),
                        help="parallel worker processes (default: every CPU core)")
    parser.add_argument("--plot-only", action="store_true",
                        help="skip the experiments; rebuild the summary and plots from the saved CSV tables")
    args = parser.parse_args()

    # Give trial runs a separate folder so they cannot overwrite the full measurements.
    schedule = QUICK if args.quick else (EVAL_RUNS, EVAL_EPISODES, REFERENCE_EPISODES, RUNS, EPISODES,
                                         TEST_EPISODES)
    base_dir = "quick" if args.quick else "."
    results_dir, plots_dir = os.path.join(base_dir, "results"), os.path.join(base_dir, "plots")

    start = time.time()
    if not args.plot_only:
        runAllExperiments(schedule, args.workers, results_dir)
    writeReport(results_dir, plots_dir, schedule[-1])
    print(f"Finished in {(time.time() - start) / 60:.1f} minutes.")


if __name__ == "__main__":
    runExperiments()
