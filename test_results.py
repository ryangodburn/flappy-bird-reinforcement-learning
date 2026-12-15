"""Check experiment coverage, statistical summaries and the saved control policies."""

import csv
import tempfile
import unittest
from pathlib import Path
from statistics import mean

import flappyBirdExperiments as study
import flappyBirdReport as report
from flappyBirdDemo import TableReader, loadAgent

ROOT = Path(__file__).resolve().parent


class ResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load the full schedule once so each check uses the same validated measurements.
        cls.references, cls.errors, cls.scores, cls.curves = study.loadResults(
            ROOT / "results", study.FULL
        )

    def test_default_test_scores_and_fixed_rule(self):
        rule = report.getTestScores(report.getControlRows(self.scores, "Heuristic"))
        self.assertEqual(rule, [62.49])
        self.assertEqual(
            report.getTestScores(report.getControlRows(self.scores, "Random")), [0.0] * study.RUNS
        )
        for method, expected, wins in (("Q-learning", 329.5, 9), ("Sarsa", 207.8, 7)):
            group = report.getControlRows(self.scores, method, study.Q_ALPHA, study.BIN_SIZE)
            values = report.getTestScores(group)
            # Use the reported precision for the mean and the full scores to count wins.
            self.assertEqual(round(mean(values), 1), expected)
            self.assertEqual(sum(score > rule[0] for score in values), wins)

    def test_prediction_targets_use_the_first_measured_crossing(self):
        for name, final, reached in (
            (report.DIRECT, 0.04, 49),
            (report.FIXED, 0.61, 798),
            (report.DECAY, 4.93, None),
        ):
            runs = report.getCurves(self.errors, study.BIN_SIZE, name)
            self.assertEqual(round(mean(report.getRmseAt(runs, study.EVAL_EPISODES)), 2), final)
            # Averaging first crossings can differ from timing the mean error curve.
            first = [report.getEpisodesToTarget(curve, 1.0) for curve in runs]
            if reached is None:
                self.assertEqual(first, [None] * study.EVAL_RUNS)
            else:
                self.assertEqual(round(mean(first)), reached)

    def test_training_reproduces_the_first_five_blocks(self):
        for name, agent_type in (("Q-learning", study.QLearningAgent), ("Sarsa", study.SarsaAgent)):
            ends, curves = report.getLearningCurves(self.curves, name, study.Q_ALPHA, study.BIN_SIZE)
            # Replay the first 100 training games of run zero without any test flights.
            training, _ = study.trainAndTest(agent_type(), study.getRunSeed(0), ends[4], 0)
            blocks = [mean(training[end - study.TRAIN_BLOCK : end]) for end in ends[:5]]
            self.assertEqual(blocks, curves[0][:5])

    def test_demo_tables_match_the_first_run(self):
        for key, label in (("q", "Q-learning"), ("sarsa", "Sarsa")):
            path = ROOT / f"{key}_table.pkl"
            agent = loadAgent(key, path)
            with path.open("rb") as source:
                saved = TableReader(source).load()
            # Match the saved policy to its own setting before selecting run zero.
            run = report.getControlRows(self.scores, label, agent.alpha, agent.bin_size)[0]
            self.assertEqual(saved["episodes"], study.EPISODES)
            self.assertEqual(saved["test_mean_pipes"], float(run["test_mean_pipes"]))
            self.assertEqual(agent.epsilon, 0.0)

    def test_duplicate_measurements_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for path in (ROOT / "results").glob("*.csv"):
                target = Path(directory) / path.name
                target.write_bytes(path.read_bytes())
            path = Path(directory) / "evaluation_rmse.csv"
            # Repeat a valid row so only the duplicate check should fail.
            with path.open("a", encoding="utf-8", newline="") as output:
                csv.writer(output).writerow(self.errors[0].values())
            with self.assertRaisesRegex(ValueError, "duplicate"):
                study.loadResults(directory, study.FULL)


if __name__ == "__main__":
    unittest.main()
