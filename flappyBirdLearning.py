"""Learn when to flap and estimate the return of a fixed policy.

Actions are idle (0) and flap (1). The environment returns one reward per
frame. A flight's score counts pipes, while the agents learn from rewards.
Run this module to follow one training run and its held-out test.
"""

import math
import os
import random
from bisect import bisect_left
from collections import Counter
from statistics import mean

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import gymnasium
from flappy_bird_gymnasium.envs.constants import PIPE_WIDTH, PLAYER_HEIGHT, PLAYER_WIDTH

# Each run uses separate seeds for layouts and action selection.
EPISODES = 1000
FIRST_SEED = 1_110_000
TEST_SEED = 6_310_000
TEST_EPISODES = 100
SCORE_LIMIT = 1000
EXPLORE_SEED = 11

# A constant reward of 0.1 per frame has a discounted value of 5.
ALPHA = 0.30
# TD(0) uses ALPHA for state predictions. Both controllers use Q_ALPHA for action values.
Q_ALPHA = 0.15
DISCOUNT = 0.98
# The survival estimate solves Q = 0.1 + DISCOUNT * Q.
INITIAL_Q = 5.0
EPSILON = 0.25
EPSILON_DECAY = 0.96

# Positions use pixels and speeds use pixels per frame.
BIN_SIZE = 8
SCREEN_SIZE = (288, 512)
# The bird stays one fifth of the screen width from the left as pipes move past it.
BIRD_X = int(SCREEN_SIZE[0] * 0.2)
FLAP_CLEARANCE = 16
FLAP_SPEED = 4
HEIGHT_RANGE = (-64, 144)


def makeEnv(scoreLimit=SCORE_LIMIT, renderMode=None):
    """Use the same pixel observations for training, tests and optional playback."""
    # Raw pixel coordinates let the encoders account for the bird and pipe widths.
    return gymnasium.make(
        "FlappyBird-v0",
        render_mode=renderMode,
        use_lidar=False,
        normalize_obs=False,
        screen_size=SCREEN_SIZE,
        score_limit=scoreLimit,
        disable_env_checker=True,
    )


def getOffsets(observation):
    """Return horizontal distance, vertical clearance and vertical speed.

    Measure dx from the front of the bird to the near side of the pipe.
    A negative dx means the front has crossed that side. Measure dy from
    the bottom of the bird to the top of the lower pipe. The bird has room
    below it when dy is positive. Screen y increases downward, so a fall
    has positive speed and reduces the clearance.
    """
    # Three (x, gap top, gap bottom) triples precede the bird's y, speed and tilt.
    # A pipe remains relevant until its far edge clears the back of the bird.
    for pipe_index in (0, 3, 6):
        pipe_x = float(observation[pipe_index])
        if pipe_x + PIPE_WIDTH > BIRD_X:
            dx = pipe_x - (BIRD_X + PLAYER_WIDTH)
            # The lower edge of the bird is one sprite height below its observed y coordinate.
            dy = float(observation[pipe_index + 2]) - (float(observation[9]) + PLAYER_HEIGHT)
            return dx, dy, int(observation[10])
    raise ValueError("The observation is missing the next pipe.")


def getState(observation, binSize=BIN_SIZE):
    """Group the two distances into bins and keep the exact vertical speed.

    Rounding clearance up puts 16 pixels in bin 2 and 17 in bin 3 at the
    default width. That distinction lets flapRule use an inclusive cutoff.
    Rounding the horizontal distance down separates a negative dx from zero.
    """
    dx, dy, velocity = getOffsets(observation)
    return math.floor(dx / binSize), math.ceil(dy / binSize), velocity


def flapRule(state, binSize=BIN_SIZE):
    """Flap when the bird is low enough and falling fast enough.

    Use the width that encoded the state. With widths of 4, 8 or 16 pixels,
    the same 16-pixel cutoff applies to every flight in the comparison.
    """
    return int(state[1] <= FLAP_CLEARANCE // binSize and state[2] >= FLAP_SPEED)


class RandomAgent:
    """Choose idle or flap with equal probability on each frame."""

    def __init__(self, seed=EXPLORE_SEED):
        self.rng = random.Random(seed)

    def getAction(self, state):
        """Draw a move without consulting the observation."""
        return self.rng.randrange(2)


class TDAgent:
    """Estimate the return under a fixed policy with one TD(0) step per frame."""

    def __init__(self, alpha=ALPHA, decay=False):
        # A missing Counter entry gives an unseen state a value of zero.
        self.values = Counter()
        self.visits = Counter()
        self.alpha = alpha
        self.decay = decay

    def learningRate(self, state):
        """Return the step size for the latest visit, or the first if still unseen."""
        return 1 / max(1, self.visits[state]) if self.decay else self.alpha

    def update(self, state, action, nextState, reward):
        """Bootstrap from the next state unless the flight ends on this frame."""
        # The fixed rule chooses the action, so all visits to this state inform the same V(s).
        sample = reward
        if nextState is not None:
            sample += DISCOUNT * self.values[nextState]
        # Count this visit first so the decaying rate starts at 1, then falls to 1/2 and 1/3.
        self.visits[state] += 1
        alpha = self.learningRate(state)
        self.values[state] = (1 - alpha) * self.values[state] + alpha * sample


class DirectEvaluationAgent:
    """Estimate state values from the returns observed on completed flights."""

    def __init__(self):
        self.values = Counter()
        self.visits = Counter()

    def finishEpisode(self, history):
        """Include every visit in this flight, even if a state occurs several times.

        The recorder stores (state, reward) pairs in the order the bird
        encountered them. Each reward follows the move made in that state.
        """
        # Walking backward computes every return in one pass.
        direct_return = 0.0
        for state, reward in reversed(history):
            direct_return = reward + DISCOUNT * direct_return
            self.visits[state] += 1
            # Weighting return n by 1/n gives every visit equal weight in the mean.
            self.values[state] += (direct_return - self.values[state]) / self.visits[state]


class QLearningAgent:
    """Use the best next action value to estimate the return from each move.

    The two moves use different keys. An untried key starts with the value
    of an indefinite stream of survival rewards, which encourages the
    agent to try alternatives to actions with poor returns.
    """

    def __init__(self, alpha=Q_ALPHA, binSize=BIN_SIZE, seed=EXPLORE_SEED):
        self.q_values = {}
        # Exploration and tie breaking share a stream independent of the pipe layout.
        self.rng = random.Random(seed)
        self.epsilon = EPSILON
        self.alpha = alpha
        self.bin_size = binSize

    def getKeys(self, observation):
        """Build the idle and flap keys in action order.

        An idle move preserves momentum. Estimate the clearance two frames
        ahead at the current speed and group nearby speeds together. A flap
        resets speed, so its key only needs the current height and pipe phase.

        A two-element flap key cannot collide with a three-element idle key.
        """
        dx, dy, velocity = getOffsets(observation)
        # As a pipe moves left, the phase falls from 3 to 0. The bird is
        # close at dx <= 48, entering at dx <= 0 and leaving at dx <= -48.
        phase = bisect_left((-48, 0, 48), dx)

        # Clamping groups rare clearances outside the useful range.
        low, high = HEIGHT_RANGE[0] // self.bin_size, HEIGHT_RANGE[1] // self.bin_size
        # At a fall speed of 4, a clearance of 14 projects to 6 pixels after two frames.
        idle_height = min(high, max(low, math.floor((dy - 2 * velocity) / self.bin_size)))
        flap_height = min(high, max(low, math.floor(dy / self.bin_size)))
        # Action 0 selects the idle key and action 1 selects the flap key.
        return (phase, idle_height, velocity // 2), (phase, flap_height)

    def getQValue(self, key):
        """Look up a move without inserting an entry for an untried key."""
        return self.q_values.get(key, INITIAL_Q)

    def getAction(self, keys):
        """Choose the higher estimate unless this frame is for exploration.

        An exploratory move and a tie both use a fair draw. Even with
        epsilon set to zero, either move can win a tie.
        """
        idle, flap = self.getQValue(keys[0]), self.getQValue(keys[1])
        # Exploration samples from both moves, so it can still choose the greedy action.
        if self.rng.random() < self.epsilon or idle == flap:
            return self.rng.randrange(2)
        return int(flap > idle)

    def getNextValue(self, nextKeys):
        """Use the larger prediction even if the policy will explore on the next turn."""
        return max(self.getQValue(nextKeys[0]), self.getQValue(nextKeys[1]))

    def update(self, keys, action, nextKeys, reward):
        """Update the chosen action using the method's next-value rule."""
        sample = reward
        if nextKeys is not None:
            # Q-learning takes the maximum here. Sarsa supplies the value of its sampled move.
            sample += DISCOUNT * self.getNextValue(nextKeys)
        # Only the move that earned the reward receives a learning step.
        key = keys[action]
        self.q_values[key] = (1 - self.alpha) * self.getQValue(key) + self.alpha * sample


class SarsaAgent(QLearningAgent):
    """Train on the move the policy selects for the next frame.

    The action in the Sarsa target must be the action taken on the next
    frame, even if exploration selected it.
    """

    def __init__(self, alpha=Q_ALPHA, binSize=BIN_SIZE, seed=EXPLORE_SEED):
        super().__init__(alpha, binSize, seed)
        self.next_action = None

    def getAction(self, keys):
        """Use the pending move, or draw one if the episode has just begun."""
        if self.next_action is None:
            return super().getAction(keys)
        # Consume the pending choice once so a later frame cannot reuse it.
        action, self.next_action = self.next_action, None
        return action

    def getNextValue(self, nextKeys):
        """Choose the next move once and return the estimate for that move."""
        # Sample before the current update can change the action rankings.
        self.next_action = super().getAction(nextKeys)
        return self.getQValue(nextKeys[self.next_action])


def runEpisode(env, seed, getAction, update=None, history=None, encode=getState):
    """Play one seeded pipe layout and return the number of pipes cleared.

    Reset env with seed to choose the layout. On each frame, encode maps
    the observation to a state or a pair of action keys. The policy
    getAction receives that encoding and returns 0 for idle or 1 for flap.

    When supplied, update receives the state, move, next state and reward
    after every frame. Leave it out to test a frozen table. Pass a list
    as history to collect (state, reward) pairs for direct evaluation.
    Both hooks can follow the same flight.
    """
    observation, _ = env.reset(seed=seed)
    state = encode(observation)
    while True:
        action = getAction(state)
        observation, reward, terminated, truncated, info = env.step(action)
        # A crash or a score limit ends the return, so neither has a successor value.
        next_state = None if terminated or truncated else encode(observation)
        if update is not None:
            update(state, action, next_state, reward)
        if history is not None:
            # Credit this reward to the state where the bird chose the action.
            history.append((state, reward))
        if next_state is None:
            return info["score"]
        state = next_state


def trainAndTest(agent, firstSeed, episodes, testEpisodes, progress=None):
    """Train a controller, freeze its table and score it on the shared test layouts."""
    training = []
    with makeEnv() as env:
        for episode in range(1, episodes + 1):
            # Decay once per game so a long flight and a short flight each count as one step.
            agent.epsilon = EPSILON * EPSILON_DECAY ** (episode - 1)
            score = runEpisode(
                env, firstSeed + episode - 1, agent.getAction, agent.update, encode=agent.getKeys
            )
            training.append(score)
            if progress is not None:
                progress(episode, agent.epsilon, score)

        # Zero epsilon stops exploration. Omitting the update callback freezes the table.
        agent.epsilon = 0.0
        tests = [
            runEpisode(env, seed, agent.getAction, encode=agent.getKeys)
            for seed in range(TEST_SEED, TEST_SEED + testEpisodes)
        ]
    return training, tests


def runLearning():
    """Compare the fixed rule and Q-learning during training, then score three policies."""
    td = TDAgent()
    direct = DirectEvaluationAgent()
    q_agent = QLearningAgent()
    fixed_scores, q_scores = [], []
    block_start = 0
    block_size = max(1, EPISODES // 10)

    with makeEnv() as env:
        # Track the same state even when the opening pipe changes.
        opening, _ = env.reset(seed=FIRST_SEED)
        tracked_state = getState(opening)
        print(f"Pipe columns are means over each range. Both value columns track state {tracked_state}.")
        print("   Episodes  Fixed pipes   Q pipes     TD(0)    Direct")

        for episode in range(1, EPISODES + 1):
            seed = FIRST_SEED + episode - 1

            # Both estimators learn from the same flight.
            history = []
            fixed_scores.append(runEpisode(env, seed, flapRule, td.update, history))
            direct.finishEpisode(history)

            # Q-learning plays its own flight on the same layout.
            q_agent.epsilon = EPSILON * EPSILON_DECAY ** (episode - 1)
            q_scores.append(
                runEpisode(env, seed, q_agent.getAction, q_agent.update, encode=q_agent.getKeys)
            )

            # Pipe scores cover this block. Value estimates use all visits so far.
            if episode % block_size == 0 or episode == EPISODES:
                print(
                    f"{block_start + 1:5d}-{episode:<5d} {mean(fixed_scores[block_start:]):10.2f}"
                    f"  {mean(q_scores[block_start:]):8.2f}  {td.values[tracked_state]:8.3f}"
                    f"  {direct.values[tracked_state]:8.3f}",
                    flush=True,
                )
                block_start = episode

        print(f"\nMean training pipes over {EPISODES} games")
        print(f"Fixed rule  {mean(fixed_scores):.2f}    Q-learning  {mean(q_scores):.2f}")
        print(
            f"Q-learning passed {sum(q_scores)} pipes and scored in {sum(s > 0 for s in q_scores)} games."
        )
        start_keys = q_agent.getKeys(opening)
        print(
            f"Opening action values    Idle {q_agent.getQValue(start_keys[0]):.3f}"
            f"    Flap {q_agent.getQValue(start_keys[1]):.3f}"
        )

        # A greedy policy with no update callback keeps its table fixed during testing.
        q_agent.epsilon = 0.0
        random_agent = RandomAgent()
        test_seeds = range(TEST_SEED, TEST_SEED + TEST_EPISODES)
        print(
            f"\nMean test pipes on {TEST_EPISODES} fresh layouts ({SCORE_LIMIT:,}-pipe cap)", flush=True
        )
        random_test = [runEpisode(env, seed, random_agent.getAction) for seed in test_seeds]
        fixed_test = [runEpisode(env, seed, flapRule) for seed in test_seeds]
        q_test = [
            runEpisode(env, seed, q_agent.getAction, encode=q_agent.getKeys) for seed in test_seeds
        ]
        print(
            f"Random  {mean(random_test):.2f}    Fixed rule  {mean(fixed_test):.2f}"
            f"    Greedy Q-learning  {mean(q_test):.2f}"
        )


if __name__ == "__main__":
    runLearning()
