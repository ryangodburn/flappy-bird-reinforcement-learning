"""Check the demo commands, table loading and score-free playback."""

import os
import pickle
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

from flappy_bird_gymnasium import FlappyBirdEnv

import flappyBirdDemo as demo


class DemoTests(unittest.TestCase):
    def runDemo(self, *args):
        output = StringIO()
        with redirect_stdout(output):
            demo.main(list(args))
        return output.getvalue()

    def test_default_runs_all_methods_without_a_window(self):
        # Fail immediately if terminal playback opens a window or trains either controller.
        with (
            patch.object(demo.pygame.display, "set_mode", side_effect=AssertionError),
            patch.object(demo.QLearningAgent, "update", side_effect=AssertionError),
        ):
            output = self.runDemo()
        for label in demo.LABELS.values():
            self.assertIn(label, output)
        # Three estimators share the flight flown by the fixed rule.
        self.assertEqual(output.count("Game 1 "), 4)
        self.assertEqual(output.count("observed return"), 3)
        self.assertIn("visits 2", output)
        self.assertIn("step size 0.5", output)

    def test_evaluation_uses_real_returns_and_online_updates(self):
        # These first three capped flights each give 60 survival rewards and one pipe.
        # The last two share an opening state, so its second update uses the first estimate.
        output = self.runDemo("--agent", "evaluation", "--games", "3", "--score-limit", "1")
        observed = sum(0.1 * demo.DISCOUNT**i for i in range(60)) + demo.DISCOUNT**60
        self.assertEqual(output.count("limit reached"), 3)
        self.assertEqual(output.count(f"observed return {observed:.3f}"), 3)
        # The second visit to this state gives the decaying estimator a step size of 1/2.
        last = output.split("Game 3")[-1]
        self.assertRegex(last, rf"Direct evaluation\s+estimate\s+{observed:.3f}")
        self.assertRegex(last, r"fixed rate\s+estimate\s+0\.060\s+step size 0\.3")
        self.assertRegex(last, r"decaying rate\s+estimate\s+0\.149\s+step size 0\.5")

    def test_single_method_choices(self):
        for name, label in demo.LABELS.items():
            with self.subTest(name=name):
                result = self.runDemo(
                    "--agent", name, "--headless", "--games", "1", "--score-limit", "1"
                )
                self.assertIn(label, result)
                self.assertEqual(result.count("Game 1 "), 1)
                for key in demo.ESTIMATORS:
                    self.assertEqual(demo.LABELS[key] in result, key == name)

    def test_sarsa_reuses_the_action_it_sampled(self):
        sarsa = demo.SarsaAgent(alpha=1)
        sarsa.epsilon = 1
        current, following = ((1, 2, 3), (1, 2)), ((2, 2, 3), (2, 2))
        sarsa.q_values = {following[0]: 2.0, following[1]: 9.0}
        # Force idle so Sarsa uses 2 in its target even though the greedy move is worth 9.
        with patch.object(sarsa.rng, "randrange", return_value=0) as sample:
            sarsa.update(current, 1, following, 0.1)
            self.assertAlmostEqual(sarsa.q_values[current[1]], 0.1 + demo.DISCOUNT * 2.0)
            self.assertEqual(sarsa.getAction(following), 0)
            # Taking the pending action must leave the random stream untouched.
            sample.assert_called_once()
        sarsa.update(following, 0, None, -1)
        self.assertIsNone(sarsa.next_action)
        self.assertEqual(sarsa.q_values[following[0]], -1)

    def test_training_and_loading_keep_the_methods_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            # Temporary paths protect the bundled tables during these short training runs.
            q = Path(directory) / "q.pkl"
            sarsa = Path(directory) / "sarsa.pkl"
            self.runDemo(
                "--train",
                "--agent",
                "all",
                "--episodes",
                "3",
                "--q-table",
                str(q),
                "--sarsa-table",
                str(sarsa),
            )
            self.assertIs(type(demo.loadAgent("q", q)), demo.QLearningAgent)
            agent = demo.loadAgent("sarsa", sarsa)
            self.assertIsInstance(agent, demo.SarsaAgent)
            self.assertEqual(agent.epsilon, 0)
            with self.assertRaises(ValueError):
                demo.loadAgent("sarsa", q)
            with self.assertRaises(ValueError):
                demo.loadAgent("q", sarsa)

    def test_malformed_action_tables_fail_before_playback(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.pkl"
            # Check a nonfinite value, an invalid phase, a malformed key and an empty table.
            for entry in ({(1, 0): float("nan")}, {(4, 0): 1.0}, {"flap": 1}, {}):
                saved = {"agent": "q", "alpha": 0.15, "bin_size": 8, "q_values": entry}
                path.write_bytes(pickle.dumps(saved))
                with self.subTest(entry=entry), self.assertRaises(ValueError):
                    demo.loadAgent("q", path)

    def test_invalid_options_fail_before_playback(self):
        for args in (
            ["--games", "0"],
            ["--score-limit", "-1"],
            ["--train", "--agent", "td"],
            ["--train", "--episodes", "0"],
            ["--q-table", "a", "--sarsa-table", "a"],
        ):
            with (
                self.subTest(args=args),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit) as exit,
            ):
                demo.main(args)
            self.assertEqual(exit.exception.code, 2)

    @patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"})
    def test_playback_has_no_score_overlay_and_matches_terminal(self):
        args = ("--agent", "evaluation", "--games", "1", "--score-limit", "1")
        # Use the same layout for both runs so rendering is the only difference between them.
        terminal = self.runDemo(*args)
        with (
            patch.object(FlappyBirdEnv, "_draw_score", side_effect=AssertionError),
            patch.object(demo.pygame.time, "Clock"),
            patch.object(demo.pygame.display, "flip") as flip,
        ):
            watched = self.runDemo(*args, "--watch")
            self.assertGreater(flip.call_count, 1)
        # Skip the window instructions and compare the scores and estimates that follow.
        self.assertEqual(watched.split("Heuristic")[1:], terminal.split("Heuristic")[1:])
        self.assertFalse(demo.pygame.display.get_init())

    @patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"})
    def test_close_stops_playback(self):
        pygame = demo.pygame
        with patch.object(pygame.event, "get", return_value=[pygame.event.Event(pygame.QUIT)]):
            output = self.runDemo("--watch", "--agent", "random")
        self.assertIn("Stopped.", output)
        self.assertFalse(pygame.display.get_init())


if __name__ == "__main__":
    unittest.main()
