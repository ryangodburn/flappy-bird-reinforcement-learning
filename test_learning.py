"""Check the state encoder, learning targets and shared episode loop."""

import unittest
from unittest.mock import Mock

from flappyBirdLearning import (
    DISCOUNT,
    INITIAL_Q,
    DirectEvaluationAgent,
    QLearningAgent,
    TDAgent,
    flapRule,
    getOffsets,
    getState,
    runEpisode,
)


class StateTests(unittest.TestCase):
    def test_ignore_pipe_only_when_its_far_edge_clears_the_bird(self):
        # The first pipe ends at x = 5 + 52 = 57, exactly at the bird's back edge.
        observation = [5, 120, 220, 115, 138, 238, 250, 110, 210, 200, 4, 0]
        self.assertEqual(getOffsets(observation), (24, 14, 4))
        self.assertEqual(getState(observation), (3, 2, 4))
        self.assertEqual(QLearningAgent().getKeys(observation), ((2, 0, 2), (2, 1)))
        # A one-pixel overlap keeps the first pipe relevant for collision avoidance.
        observation[0] = 6
        self.assertEqual(getOffsets(observation), (-85, -4, 4))

    def test_fixed_rule_uses_the_same_threshold_at_each_width(self):
        for width in (4, 8, 16):
            # Check the inclusive cutoff, each way to miss it and a bird already below the gap.
            for gap, speed, expected in ((16, 4, 1), (17, 4, 0), (16, 3, 0), (-1, 4, 1)):
                with self.subTest(width=width, gap=gap, speed=speed):
                    observation = [90, 124 + gap, 224 + gap, 0, 0, 0, 0, 0, 0, 200, speed, 0]
                    state = getState(observation, width)
                    self.assertEqual(state[0], -1)
                    self.assertEqual(flapRule(state, width), expected)


class LearningTests(unittest.TestCase):
    def test_direct_evaluation_counts_every_visit(self):
        learner = DirectEvaluationAgent()
        learner.finishEpisode([("a", 1.0), ("b", 0.1), ("a", -1.0)])
        # State A earns the full return on its first visit and the final penalty on its second.
        first = 1.0 + DISCOUNT * (0.1 - DISCOUNT)
        self.assertEqual(learner.visits["a"], 2)
        self.assertAlmostEqual(learner.values["a"], (first - 1.0) / 2)
        self.assertAlmostEqual(learner.values["b"], 0.1 - DISCOUNT)

    def test_td_bootstraps_and_counts_visits_per_state(self):
        for learner in (TDAgent(alpha=0.3), TDAgent(decay=True)):
            # A terminal reward of 1 gives state B a known value for the transition from A.
            learner.update("b", 1, None, 1.0)
            rate = 1.0 if learner.decay else 0.3
            learner.update("a", 0, "b", 0.1)
            first = rate * (0.1 + DISCOUNT * rate)
            self.assertAlmostEqual(learner.values["a"], first)
            learner.update("a", 1, None, -1.0)
            # The visit to state B has no effect on the step size for state A.
            rate = 0.5 if learner.decay else 0.3
            self.assertAlmostEqual(learner.values["a"], (1 - rate) * first - rate)
            self.assertEqual(dict(learner.visits), {"a": 2, "b": 1})

    def test_q_learning_uses_the_maximum_and_updates_only_the_selected_move(self):
        agent = QLearningAgent(alpha=0.25)
        current = ((1, 0, 0), (1, 0))
        following = ((2, 0, 1), (2, 0))
        agent.q_values = {following[0]: 7.0, following[1]: 1.0}
        # Flap earns 0.1 now. Idle supplies the maximum next value of 7.
        agent.update(current, 1, following, 0.1)
        target = 0.1 + DISCOUNT * 7.0
        self.assertAlmostEqual(agent.getQValue(current[1]), 0.75 * INITIAL_Q + 0.25 * target)
        self.assertEqual(agent.getQValue(current[0]), INITIAL_Q)
        self.assertNotIn(current[0], agent.q_values)
        agent.epsilon = 0
        self.assertEqual(agent.getAction(following), 0)

    def test_crashes_and_score_limits_end_the_return(self):
        for terminated, capped, reward in ((True, False, -1), (False, True, 1)):
            with self.subTest(terminated=terminated, capped=capped):
                env = Mock()
                env.reset.return_value = ("start", {})
                env.step.return_value = ("end", reward, terminated, capped, {"score": 1})
                update, history = Mock(), []
                score = runEpisode(env, 7, lambda _: 1, update, history, encode=str)
                env.reset.assert_called_once_with(seed=7)
                # Both endings pass the final reward and leave no successor to bootstrap from.
                update.assert_called_once_with("start", 1, None, reward)
                self.assertEqual(history, [("start", reward)])
                self.assertEqual(score, 1)


if __name__ == "__main__":
    unittest.main()
