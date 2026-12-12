"""Train and evaluate tabular policies in the Flappy Bird environment.

Run this module to follow one training run. Direct Evaluation and TD(0)
estimate the return from following the fixed flap rule. Q-learning plays
a separate game on each of the same layouts and learns when to flap.
The experiment runner also tests SARSA and repeats the comparisons
with different seeds, learning rates and bin widths.

Each frame takes one action. Idle (0) lets gravity act on the bird.
Flap (1) sets its vertical speed to -9 pixels per frame. The environment
awards 0.1 for survival and 1.0 for passing a pipe. Touching the ceiling
costs 0.5 and crashing costs 1.0. The score counts pipes, while the
learners use discounted rewards.
"""

import math
import random
from bisect import bisect_left
from collections import Counter
from statistics import mean
import flappy_bird_gymnasium  # Importing the package registers FlappyBird-v0.
import gymnasium
from flappy_bird_gymnasium.envs.constants import PIPE_WIDTH, PLAYER_HEIGHT, PLAYER_WIDTH


# The same training and test layouts are available to every policy.
EPISODES = 1000                       # Games in one control run
FIRST_SEED = 1_110_000                # First layout in the training sequence
TEST_SEED = 6_310_000                 # Start of the separate test sequence
TEST_EPISODES = 100                   # Layouts reserved for scoring a frozen policy
SCORE_LIMIT = 1000                    # Stop a game once the bird clears this many pipes.

# Default weights, initial estimates and exploration schedule
ALPHA = 0.30                          # Fraction of the TD error applied to V(s)
Q_ALPHA = 0.15                        # Fraction of the prediction error applied to Q(s, a)
DISCOUNT = 0.98                       # Weight on a reward one frame farther away
INITIAL_Q = 5.0                       # Survival alone is worth 0.1 / (1 - 0.98).
EPSILON = 0.25                        # Chance of sampling a random move in game one
EPSILON_DECAY = 0.96                  # Keep 96% of that chance after each game.
EXPLORE_SEED = 11                     # Seed for action choices, independent of pipe placement

# Distances use pixels. Vertical speed uses pixels per frame.
BIN_SIZE = 8                          # Width of one interval in each position table
SCREEN_SIZE = (288, 512)              # Width followed by height
BIRD_X = int(SCREEN_SIZE[0] * 0.2)    # Pipes move past a fixed player position.
FLAP_CLEARANCE = 16                   # Maximum clearance for a flap under the fixed rule
FLAP_SPEED = 4                        # Minimum fall speed for the same flap
HEIGHT_RANGE = (-64, 144)             # Map more extreme clearances to the nearest endpoint.


# Each of the first three groups of observations describes one pipe pair.
# Groups start at 0, 3 and 6 in order from left to right. Within each group
# the entries give x, the bottom of the upper pipe and the top of the lower
# pipe. The last three entries give the bird's top edge, speed and tilt.


def makeEnv():
    """Open a game without a display and request positions in screen coordinates."""
    # The offset calculation subtracts sprite sizes in pixels from the observations.
    return gymnasium.make("FlappyBird-v0", render_mode=None, use_lidar=False, normalize_obs=False,
                          screen_size=SCREEN_SIZE, score_limit=SCORE_LIMIT, disable_env_checker=True)


def getOffsets(observation):
    """Return horizontal distance, vertical clearance and vertical speed.

    Measure dx from the front of the bird to the near side of the pipe.
    A negative dx means the front has crossed that side. Measure dy from
    the bottom of the bird to the top of the lower pipe. The bird has room
    below it when dy is positive. Screen y increases downward, so a fall
    has positive speed and reduces the clearance.
    """
    # Skip a pipe only after its far edge passes the back of the bird.
    for pipe_index in (0, 3, 6):
        pipe_x = float(observation[pipe_index])
        if pipe_x + PIPE_WIDTH > BIRD_X:
            dx = pipe_x - (BIRD_X + PLAYER_WIDTH)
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
    """Provide a baseline that gives both moves the same chance on every frame."""

    def __init__(self, seed=EXPLORE_SEED):
        self.rng = random.Random(seed)   # Keep these draws independent of the learners.

    def getAction(self, state):
        """Draw a move without consulting the observation."""
        return self.rng.randrange(2)


class TDAgent:
    """Estimate the return under a fixed policy with one TD step per frame."""

    def __init__(self, alpha=ALPHA, decay=False):
        self.values = Counter()  # A missing entry predicts zero.
        self.visits = Counter()  # Count each visit, including repeats in one game.
        self.alpha = alpha       # Weight of a new target in the fixed-rate version
        self.decay = decay       # If enabled, give all past targets equal weight.

    def update(self, state, action, nextState, reward):
        """Move the prediction toward the reward plus the discounted next value.

        The episode loop passes the action to every learner. This table
        stores one value per state, so the action does not select an entry.
        """
        # On the last frame the immediate reward is the entire target.
        sample = reward
        if nextState is not None:
            sample += DISCOUNT * self.values[nextState]
        self.visits[state] += 1
        alpha = 1 / self.visits[state] if self.decay else self.alpha
        self.values[state] = (1 - alpha) * self.values[state] + alpha * sample


class DirectEvaluationAgent:
    """Estimate state values from the returns observed on completed flights."""

    def __init__(self):
        self.values = Counter()  # Mean of the returns following each state
        self.visits = Counter()  # Number of returns in each mean

    def finishEpisode(self, history):
        """Include every visit in this flight, even if a state occurs several times.

        The recorder stores (state, reward) pairs in the order the bird
        encountered them. Each reward follows the move made in that state.
        """
        # Work backward to reuse the return from the next frame in a single pass.
        direct_return = 0.0
        for state, reward in reversed(history):
            direct_return = reward + DISCOUNT * direct_return
            self.visits[state] += 1
            # Update the average without storing the returns of past games.
            self.values[state] += (direct_return - self.values[state]) / self.visits[state]


class QLearningAgent:
    """Use the best next action value to estimate the return from each move.

    The two moves use different keys. An untried key starts with the value
    of an indefinite stream of survival rewards, which encourages the
    agent to try alternatives to actions with poor returns.
    """

    def __init__(self, alpha=Q_ALPHA, binSize=BIN_SIZE, seed=EXPLORE_SEED):
        self.q_values = {}               # Only visited keys take up space.
        self.rng = random.Random(seed)   # Use one stream for exploration and ties.
        self.epsilon = EPSILON           # The caller adjusts this before each game.
        self.alpha = alpha               # Weight assigned to each new target
        self.bin_size = binSize          # Pixels per interval on the vertical axis

    def getKeys(self, observation):
        """Build the idle and flap keys in action order.

        An idle move preserves momentum. Estimate the clearance two frames
        ahead at the current speed and group nearby speeds together. A flap
        resets speed, so its key only needs the current height and pipe phase.

        For example, with dx = 24, dy = 14, speed = 4 and 8-pixel bins,
        the projected clearance is 6 pixels. The keys are (2, 0, 2) for
        idle and (2, 1) for flap. Their lengths keep them distinct in the
        same dictionary.

        The size of the idle table depends on how speeds are grouped. At the
        default width, four phases and 27 heights give 108 positions. Keeping all
        20 speeds from -9 to 10 would allow 2,160 keys. Floor division by two
        gives 11 speed bins from -5 to 5 and cuts that upper bound to 1,188.
        """
        dx, dy, velocity = getOffsets(observation)
        # As a pipe moves left, the phase falls from 3 to 0. The bird is
        # close at dx <= 48, entering at dx <= 0 and leaving at dx <= -48.
        phase = bisect_left((-48, 0, 48), dx)

        # Clamp after converting the limits to bins. At the default width
        # both heights range from -8 to 18, including the endpoints.
        low, high = HEIGHT_RANGE[0] // self.bin_size, HEIGHT_RANGE[1] // self.bin_size
        idle_height = min(high, max(low, math.floor((dy - 2 * velocity) / self.bin_size)))
        flap_height = min(high, max(low, math.floor(dy / self.bin_size)))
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
        if self.rng.random() < self.epsilon or idle == flap:
            return self.rng.randrange(2)
        return int(flap > idle)

    def getNextValue(self, nextKeys):
        """Use the larger prediction even if the policy will explore on the next turn."""
        return max(self.getQValue(nextKeys[0]), self.getQValue(nextKeys[1]))

    def update(self, keys, action, nextKeys, reward):
        """Update only the entry for the move the bird just made.

        The target includes the next value discounted by one frame.
        The subclass supplies its own rule for choosing that value.
        """
        # A crash and a game stopped at the score limit both end the return.
        sample = reward
        if nextKeys is not None:
            sample += DISCOUNT * self.getNextValue(nextKeys)
        key = keys[action]
        self.q_values[key] = (1 - self.alpha) * self.getQValue(key) + self.alpha * sample


class SarsaAgent(QLearningAgent):
    """Train on the move the policy selects for the next frame.

    Remembering the move keeps an exploratory choice in the trajectory
    that produced the SARSA target.
    """

    def __init__(self, alpha=Q_ALPHA, binSize=BIN_SIZE, seed=EXPLORE_SEED):
        super().__init__(alpha, binSize, seed)
        self.next_action = None   # Pending move for the following frame

    def getAction(self, keys):
        """Use the pending move, or draw one if the episode has just begun."""
        if self.next_action is None:
            return super().getAction(keys)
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
    as history to collect (state, reward) pairs for Direct Evaluation.
    Both hooks can follow the same flight.
    """
    observation, _ = env.reset(seed=seed)
    state = encode(observation)
    while True:
        action = getAction(state)
        observation, reward, terminated, truncated, info = env.step(action)
        # Signal the end of a game before the learner handles its final reward.
        next_state = None if terminated or truncated else encode(observation)
        if update is not None:
            update(state, action, next_state, reward)
        if history is not None:
            history.append((state, reward))
        if next_state is None:
            return info["score"]
        state = next_state


def runLearning():
    """Compare the fixed rule and Q-learning during training, then score three policies."""
    td = TDAgent()
    direct = DirectEvaluationAgent()
    q_agent = QLearningAgent()
    fixed_scores, q_scores = [], []
    block_start = 0
    block_size = max(1, EPISODES // 10)  # Aim for ten reports, even on short schedules.

    with makeEnv() as env:
        # Use one opening position for every value comparison in the log.
        opening, _ = env.reset(seed=FIRST_SEED)
        tracked_state = getState(opening)
        print(f"Pipe columns are means over each range. Both V columns track state {tracked_state}.")
        print("   Episodes  Fixed pipes   Q pipes   TD(0) V  Direct V")

        for episode in range(1, EPISODES + 1):
            seed = FIRST_SEED + episode - 1

            # Play the fixed rule once. TD learns during the flight and
            # Direct Evaluation gets the same rewards in the recorded history.
            history = []
            fixed_scores.append(runEpisode(env, seed, flapRule, td.update, history))
            direct.finishEpisode(history)

            # Replay this layout under Q-learning. By episode 100 the
            # chance of an exploratory move has fallen to about 0.004.
            q_agent.epsilon = EPSILON * EPSILON_DECAY ** (episode - 1)
            q_scores.append(runEpisode(env, seed, q_agent.getAction, q_agent.update, encode=q_agent.getKeys))

            if episode % block_size == 0 or episode == EPISODES:
                print(f"{block_start + 1:5d}-{episode:<5d} {mean(fixed_scores[block_start:]):10.2f}"
                      f"  {mean(q_scores[block_start:]):8.2f}  {td.values[tracked_state]:8.3f}"
                      f"  {direct.values[tracked_state]:8.3f}", flush=True)
                block_start = episode

        # Compare overall scores and inspect both choices on the opening frame.
        print(f"\nMean training pipes over {EPISODES} games")
        print(f"Fixed rule  {mean(fixed_scores):.2f}    Q-learning  {mean(q_scores):.2f}")
        print(f"Q-learning passed {sum(q_scores)} pipes and scored in {sum(s > 0 for s in q_scores)} games.")
        start_keys = q_agent.getKeys(opening)
        print(f"Final Q at the opening state    Idle {q_agent.getQValue(start_keys[0]):.3f}"
              f"    Flap {q_agent.getQValue(start_keys[1]):.3f}")

        # Reserve the next set of layouts for the final comparison. With
        # no update callback, the same Q-table serves all test games.
        q_agent.epsilon = 0.0
        random_agent = RandomAgent()
        test_seeds = range(TEST_SEED, TEST_SEED + TEST_EPISODES)
        print(f"\nMean test pipes on {TEST_EPISODES} fresh layouts ({SCORE_LIMIT:,}-pipe cap)", flush=True)
        random_test = [runEpisode(env, seed, random_agent.getAction) for seed in test_seeds]
        fixed_test = [runEpisode(env, seed, flapRule) for seed in test_seeds]
        q_test = [runEpisode(env, seed, q_agent.getAction, encode=q_agent.getKeys) for seed in test_seeds]
        print(f"Random  {mean(random_test):.2f}    Fixed rule  {mean(fixed_test):.2f}"
              f"    Greedy Q-learning  {mean(q_test):.2f}")


if __name__ == "__main__":
    runLearning()
