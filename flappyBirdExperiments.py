"""Compare predictions and playing scores across independent training runs.

For policy evaluation, replay the fixed rule on a separate set of layouts
to estimate the return from each state. Check the learners against those
values at intervals during training. For control, score the final policies
and both baselines on a common set of test layouts. Repeat each comparison
with a different learning rate or bin width to see how sensitive it is.

The full run saves measurements in results/ and figures in plots/. Use
--quick for a small trial in quick/ or --plot-only to read saved tables.
Each job derives its seeds from the run number so workers can finish in
any order without changing which layouts an agent sees.
"""

import argparse
import csv
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from flappyBirdLearning import (
    ALPHA,
    BIN_SIZE,
    EPISODES,
    EXPLORE_SEED,
    FIRST_SEED,
    Q_ALPHA,
    SCORE_LIMIT,
    TEST_EPISODES,
    TEST_SEED,
    DirectEvaluationAgent,
    QLearningAgent,
    RandomAgent,
    SarsaAgent,
    TDAgent,
    flapRule,
    getState,
    makeEnv,
    runEpisode,
    trainAndTest,
)

# The reference, training and test seeds occupy disjoint ranges.
EVAL_RUNS = 5
EVAL_EPISODES = 4000
REFERENCE_EPISODES = 5000
REFERENCE_SEED = 3_310_000
MIN_REFERENCE_VISITS = 100
RUNS = 10
# Spacing the starting seeds farther apart than the longest run prevents seed overlap.
SEED_STRIDE = 10_000
ALPHAS = (0.05, 0.15, 0.30, 0.50)
BIN_SIZES = (4, 8, 16)
TRAIN_BLOCK = 20

# The first three counts describe evaluation and the last three describe control.
FULL = (EVAL_RUNS, EVAL_EPISODES, REFERENCE_EPISODES, RUNS, EPISODES, TEST_EPISODES)
QUICK = (2, 100, 300, 2, 100, 10)


def controlSettings():
    """Vary one Q-learning parameter at a time and compare Sarsa at the default setting."""
    settings = [("Q-learning", Q_ALPHA, BIN_SIZE), ("Sarsa", Q_ALPHA, BIN_SIZE)]
    # Both sweeps share the default Q-learning run, so count that setting just once.
    settings.extend(("Q-learning", alpha, BIN_SIZE) for alpha in ALPHAS if alpha != Q_ALPHA)
    settings.extend(("Q-learning", Q_ALPHA, width) for width in BIN_SIZES if width != BIN_SIZE)
    return settings


def getRunSeed(run):
    """Use the same layout sequence for every method in a given run."""
    return FIRST_SEED + run * SEED_STRIDE


def isCheckpoint(episode):
    """Sample every game through 100, every ten through 1,000 and every fifty after that."""
    return episode <= 100 or (episode <= 1000 and episode % 10 == 0) or episode % 50 == 0


def getRmse(values, reference):
    """Compute root mean square error with equal weight per reference state and zero for unseen states."""
    # Include every reference state so unseen states also contribute to the error.
    return math.sqrt(
        sum((values[state] - value) ** 2 for state, value in reference.items()) / len(reference)
    )


def getReference(job):
    """Estimate the return for each frequently visited state under the flap rule.

    The job specifies a bin width and a count of reference games. Average
    the return after every visit on those layouts, then keep the entries
    with enough observations to use in the error calculation.
    """
    binSize, episodes = job
    reference = DirectEvaluationAgent()
    with makeEnv() as env:
        for seed in range(REFERENCE_SEED, REFERENCE_SEED + episodes):
            history = []
            runEpisode(
                env,
                seed,
                lambda state: flapRule(state, binSize),
                history=history,
                encode=lambda observation: getState(observation, binSize),
            )
            reference.finishEpisode(history)
    # Rare states have few returns to average and can give an unreliable reference value.
    return {
        state: value
        for state, value in reference.values.items()
        if reference.visits[state] >= MIN_REFERENCE_VISITS
    }


def runEvaluation(job):
    """Follow the fixed rule once per layout and measure each learner's error.

    The job supplies a bin width, run number, fixed learning rates, episode
    count and reference table. Each TD(0) learner sees every frame. Direct
    evaluation uses the same sequence once the game ends. Return a list
    of checkpoint errors for each method, including TD(0) with step size 1/n.
    """
    binSize, run, alphas, episodes, reference = job
    start = time.time()
    direct = DirectEvaluationAgent()
    # Each learning rate needs its own value estimates and visit counts for the shared flight.
    tds = {f"TD(0) alpha={alpha:.2f}": TDAgent(alpha) for alpha in alphas}
    tds["TD(0) alpha=1/n"] = TDAgent(decay=True)
    curves = {"Direct evaluation": [], **{name: [] for name in tds}}

    def updateAll(state, action, nextState, reward):
        """Share the latest move and reward across all TD(0) step sizes."""
        for td in tds.values():
            td.update(state, action, nextState, reward)

    with makeEnv() as env:
        for episode in range(1, episodes + 1):
            history = []
            runEpisode(
                env,
                getRunSeed(run) + episode - 1,
                lambda state: flapRule(state, binSize),
                updateAll,
                history,
                lambda observation: getState(observation, binSize),
            )
            # Finish the return calculation before comparing methods at the same checkpoint.
            direct.finishEpisode(history)
            if isCheckpoint(episode):
                curves["Direct evaluation"].append(getRmse(direct.values, reference))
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
    learner = {"Sarsa": SarsaAgent, "Q-learning": QLearningAgent}[agentName]
    # Matching run numbers start with the same action seed across settings.
    agent = learner(alpha, binSize, EXPLORE_SEED + run)
    train_scores, test_scores = trainAndTest(agent, getRunSeed(run), episodes, testEpisodes)
    print(
        f"  control     {agentName:10s}  alpha {alpha:.2f}  bin {binSize:2d}  run {run}"
        f"  test {mean(test_scores):7.2f}  done in {time.time() - start:4.0f} s",
        flush=True,
    )
    return train_scores, test_scores


def runAllExperiments(schedule, workers, resultsDir):
    """Distribute jobs across workers and save four data files in resultsDir.

    The schedule starts with evaluation runs, episodes per run and the
    number of reference games. The last three entries give control runs,
    training episodes per run and the size of the common test set.
    """
    eval_runs, eval_episodes, reference_episodes, runs, episodes, test_episodes = schedule
    os.makedirs(resultsDir, exist_ok=True)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        # Each bin width gives the same policy a different set of table entries.
        print(
            f"Building Monte Carlo references from {reference_episodes:,} held-out episodes", flush=True
        )
        reference_jobs = [(b, reference_episodes) for b in BIN_SIZES]
        # RMSE uses the full reference table. The CSV summarizes each width.
        references = dict(zip(BIN_SIZES, pool.map(getReference, reference_jobs)))
        writeCsv(
            os.path.join(resultsDir, "evaluation_reference.csv"),
            ["bin_size", "reference_episodes", "reference_states", "mean_reference_value"],
            [
                [b, reference_episodes, len(ref), round(mean(ref.values()), 4)]
                for b, ref in references.items()
            ],
        )

        # Vary the TD(0) rate only at the standard width so each comparison changes one factor.
        print(
            f"Policy evaluation with {eval_runs} runs x {eval_episodes:,} episodes per bin size",
            flush=True,
        )
        eval_jobs = [
            (b, run, ALPHAS if b == BIN_SIZE else (ALPHA,), eval_episodes, references[b])
            for b in BIN_SIZES
            for run in range(eval_runs)
        ]
        checkpoints = [episode for episode in range(1, eval_episodes + 1) if isCheckpoint(episode)]
        rows = []
        # The pool returns results in job order even when some flights take longer than others.
        for (b, run, *_), curves in zip(eval_jobs, pool.map(runEvaluation, eval_jobs)):
            for name, rmses in curves.items():
                rows += [
                    [b, name, run, episode, round(rmse, 5)] for episode, rmse in zip(checkpoints, rmses)
                ]
        writeCsv(
            os.path.join(resultsDir, "evaluation_rmse.csv"),
            ["bin_size", "agent", "run", "episode", "rmse"],
            rows,
        )

        settings = controlSettings()
        print(
            f"Control with {len(settings)} settings x {runs} runs x {episodes:,} training episodes",
            flush=True,
        )
        control_jobs = [
            (*setting, run, episodes, test_episodes) for setting in settings for run in range(runs)
        ]
        run_rows, curve_rows = [], []
        for (name, alpha, b, run, *_), (train, test) in zip(
            control_jobs, pool.map(runControl, control_jobs)
        ):
            run_rows.append(
                [
                    name,
                    alpha,
                    b,
                    run,
                    round(mean(train), 2),
                    round(mean(test), 2),
                    sum(score >= SCORE_LIMIT for score in test),
                ]
            )
            # Label a block by its last game. Games 1 through 20 give the point at 20.
            for start in range(0, len(train), TRAIN_BLOCK):
                curve_rows.append(
                    [
                        name,
                        alpha,
                        b,
                        run,
                        min(start + TRAIN_BLOCK, len(train)),
                        round(mean(train[start : start + TRAIN_BLOCK]), 2),
                    ]
                )

    # One pass suffices for the fixed rule. Repeat the random policy with each action seed.
    print("Testing the heuristic and random baselines", flush=True)
    test_seeds = range(TEST_SEED, TEST_SEED + test_episodes)
    with makeEnv() as env:
        # Use the same held-out layouts as the trained agents so pipe placement is comparable.
        fixed_test = [runEpisode(env, seed, flapRule) for seed in test_seeds]
        run_rows.append(
            [
                "Heuristic",
                "",
                "",
                0,
                "",
                round(mean(fixed_test), 2),
                sum(score >= SCORE_LIMIT for score in fixed_test),
            ]
        )
        for run in range(runs):
            random_agent = RandomAgent(EXPLORE_SEED + run)
            random_test = [runEpisode(env, seed, random_agent.getAction) for seed in test_seeds]
            run_rows.append(
                [
                    "Random",
                    "",
                    "",
                    run,
                    "",
                    round(mean(random_test), 2),
                    sum(score >= SCORE_LIMIT for score in random_test),
                ]
            )
    writeCsv(
        os.path.join(resultsDir, "control_runs.csv"),
        [
            "agent",
            "alpha",
            "bin_size",
            "run",
            "train_mean_pipes",
            "test_mean_pipes",
            "test_games_at_cap",
        ],
        run_rows,
    )
    writeCsv(
        os.path.join(resultsDir, "control_learning_curves.csv"),
        ["agent", "alpha", "bin_size", "run", "episode", "mean_pipes"],
        curve_rows,
    )


def writeCsv(path, header, rows):
    """Write one table in a stable order regardless of worker completion times."""
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def readCsv(path):
    """Read the saved measurements by column name."""
    with open(path, encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def loadResults(resultsDir, schedule):
    """Check the complete experiment design before summarizing any measurements."""
    root = Path(resultsDir)
    evaluations, games, reference_games, runs, training, tests = schedule
    references = readCsv(root / "evaluation_reference.csv")
    errors = readCsv(root / "evaluation_rmse.csv")
    scores = readCsv(root / "control_runs.csv")
    curves = readCsv(root / "control_learning_curves.csv")

    def checkKeys(rows, fields, expected, filename):
        """A missing or duplicate checkpoint would bias the averages."""
        # Counts reveal duplicates. The key set reveals missing or unexpected rows.
        keys = {tuple(row[field] for field in fields) for row in rows}
        if len(keys) != len(rows) or keys != {tuple(map(str, key)) for key in expected}:
            raise ValueError(f"Missing, unexpected or duplicate entries in {filename}.csv")

    checkKeys(references, ("bin_size",), ((b,) for b in BIN_SIZES), "evaluation_reference")
    for row in references:
        if (
            int(row["reference_episodes"]) != reference_games
            or int(row["reference_states"]) < 1
            or not math.isfinite(float(row["mean_reference_value"]))
        ):
            raise ValueError("Invalid reference statistics in evaluation_reference.csv")

    # Derive the expected checkpoints from the schedule to detect gaps in the CSV.
    points = [i for i in range(1, games + 1) if isCheckpoint(i)]
    methods = []
    for width in BIN_SIZES:
        rates = ALPHAS if width == BIN_SIZE else (ALPHA,)
        methods.extend(
            (width, name)
            for name in (
                "Direct evaluation",
                "TD(0) alpha=1/n",
                *(f"TD(0) alpha={a:.2f}" for a in rates),
            )
        )
    checkKeys(
        errors,
        ("bin_size", "agent", "run", "episode"),
        ((width, name, r, e) for width, name in methods for r in range(evaluations) for e in points),
        "evaluation_rmse",
    )
    if any(not 0 <= float(row["rmse"]) < math.inf for row in errors):
        raise ValueError("Invalid error in evaluation_rmse.csv")

    fields = ("agent", "alpha", "bin_size", "run")
    learned = [(*setting, r) for setting in controlSettings() for r in range(runs)]
    baselines = [("Heuristic", "", "", 0)] + [("Random", "", "", r) for r in range(runs)]
    checkKeys(scores, fields, learned + baselines, "control_runs")
    blocks = [min(start + TRAIN_BLOCK, training) for start in range(0, training, TRAIN_BLOCK)]
    checkKeys(
        curves,
        fields + ("episode",),
        ((*key, e) for key in learned for e in blocks),
        "control_learning_curves",
    )

    # The sum of the block scores must reproduce each run's training mean.
    totals = {}
    for row in curves:
        key = tuple(row[f] for f in fields)
        # An endpoint of 45 with 20-game blocks means the last block holds five games.
        size = (int(row["episode"]) - 1) % TRAIN_BLOCK + 1
        value = float(row["mean_pipes"])
        # Multiplying a block mean by its size should recover a whole number of pipes.
        if not 0 <= value <= SCORE_LIMIT or not math.isclose(
            value * size, round(value * size), abs_tol=1e-7
        ):
            raise ValueError(f"Invalid block mean for {key}")
        totals[key] = totals.get(key, 0) + round(value * size)
    for row in scores:
        key = tuple(row[f] for f in fields)
        if key in totals:
            if round(totals[key] / training, 2) != float(row["train_mean_pipes"]):
                raise ValueError(f"Training mean disagrees with the learning curve for {key}")
        elif row["train_mean_pipes"]:
            raise ValueError(f"Unexpected baseline training score for {key}")
        capped = int(row["test_games_at_cap"])
        total = float(row["test_mean_pipes"]) * tests
        # Each capped game contributes exactly SCORE_LIMIT pipes. Each other game can
        # contribute at most SCORE_LIMIT - 1.
        if (
            not 0 <= capped <= tests
            or not capped * SCORE_LIMIT <= total <= tests * (SCORE_LIMIT - 1) + capped
            or not math.isclose(total, round(total), abs_tol=1e-7)
        ):
            raise ValueError(f"Inconsistent test score or cap count for {key}")
    return references, errors, scores, curves


def writeReport(resultsDir, plotsDir, schedule):
    """Validate the saved measurements before importing the plotting code."""
    from flappyBirdReport import buildReport

    tables = loadResults(resultsDir, schedule)
    buildReport(resultsDir, plotsDir, tables, schedule[-1], MIN_REFERENCE_VISITS)


def runExperiments():
    """Read the run options and rebuild the report after any requested training."""
    parser = argparse.ArgumentParser(
        description="Reproduce the policy comparisons and sensitivity tests."
    )
    parser.add_argument("--quick", action="store_true", help="run a small trial in quick/")
    parser.add_argument(
        "--workers",
        type=int,
        metavar="count",
        default=min(4, os.cpu_count() or 1),
        help="parallel workers (defaults to at most four cores)",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="rebuild the summary and plots from saved data without retraining",
    )
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers requires a positive integer")
    # Keep the trial separate from the full study.
    schedule = QUICK if args.quick else FULL
    base_dir = Path(__file__).resolve().parent
    if args.quick:
        base_dir /= "quick"
    results_dir, plots_dir = base_dir / "results", base_dir / "plots"

    start = time.time()
    try:
        # Both modes use the precision stored in the CSV files to build the report.
        if not args.plot_only:
            runAllExperiments(schedule, args.workers, results_dir)
        writeReport(results_dir, plots_dir, schedule)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Could not build the report. {error}\n")
    print(f"Finished in {(time.time() - start) / 60:.1f} minutes.")


# Worker processes can import these functions without starting another pool.
if __name__ == "__main__":
    runExperiments()
