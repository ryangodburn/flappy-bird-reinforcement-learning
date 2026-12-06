# flappyBirdLearning.py
# Ryan Godburn and Yung Brinney - CSCI 6660
# python -m pip install flappy-bird-gymnasium gymnasium

"""
Compare TD(0), Direct Evaluation, and Q-Learning on Flappy Bird.
"""

#
# Environment & RL Overview
#
# Actions:
#   0 = Idle (do nothing; gravity accelerates the bird downward)
#   1 = Flap (reset vertical velocity to a fixed upward impulse)
#
# State Representations:
#   - Fixed-policy evaluation (getState): 3-tuple (dx_bin, dy_bin, velocity_y)
#     with 8-pixel bins (floor for dx, ceil for dy) and exact integer velocity.
#   - Q-learning (QLearningAgent.getKeys): pair of action-specific keys
#     (idle_key, flap_key) using 4 horizontal pipe phases and clearance heights
#     in 8-pixel bins clamped to [-8, 18]:
#       * idle_key = (phase, projected_height_bin, velocity // 2)
#         Idling keeps the bird's momentum, so the idle key bins the clearance
#         projected 2 frames ahead, dy - 2 * velocity (falling shrinks it, rising
#         grows it), and also includes coarse velocity.
#       * flap_key = (phase, height_bin)
#         Flapping resets vertical speed to -9, so the flap key bins the current
#         clearance and ignores incoming velocity, sharing experience across speeds.
#
# Rewards (FlappyBird-v0 built-in reward schedule):
#   +0.1  each frame the bird stays alive
#   +1.0  each pipe successfully cleared
#   -0.5  touching the top edge of the screen
#   -1.0  dying (colliding with a pipe or the ground)
#
# Info & Episode Termination:
#   - env.step(action) returns (observation, reward, terminated, truncated, info).
#   - info["score"] holds the total number of pipes cleared so far in the episode.
#   - Episodes end when terminated (crash) or truncated (hitting score_limit=1000).
#
# Policies & Learners (update rules follow Lecture 11, Reinforcement Learning II):
#   - Fixed policy (flapRule): deterministic heuristic that flaps when vertical
#     clearance is <= 16 px (dy_bin <= 2) and downward speed is >= 4 px/frame.
#   - TD(0) (TDAgent): temporal difference value learning for flapRule. After every
#     transition, sample = r + gamma * V(s') and
#     V(s) <- (1 - alpha) * V(s) + alpha * sample.
#   - Direct Evaluation (DirectEvaluationAgent): every-visit Monte Carlo evaluation
#     for flapRule; averages exact discounted episode returns after each flight.
#   - Q-Learning (QLearningAgent): off-policy, sample-based Q-value iteration.
#     After every transition, sample = r + gamma * max_a' Q(s', a') and
#     Q(s, a) <- (1 - alpha) * Q(s, a) + alpha * sample. Explores epsilon-greedily on
#     the current Q-values: each frame, act randomly with probability epsilon,
#     otherwise take argmax_a Q(s, a).
#
# Key Hyperparameters:
#   - ALPHA (0.30): learning rate (alpha) for TD(0).
#   - Q_ALPHA (0.15): learning rate (alpha) for Q-learning.
#   - DISCOUNT (0.98): discount factor (gamma) weighting future rewards vs. immediate.
#   - INITIAL_Q (5.0): optimistic starting Q(s, a) near the steady-survival return
#     (~0.1 / (1 - 0.98) = 5.0), so untried actions look good until they are tried
#     ("optimism in the face of uncertainty", the idea behind exploration functions).
#   - EPSILON (0.25) and EPSILON_DECAY (0.96): epsilon is lowered over time as
#     EPSILON * EPSILON_DECAY^(ep - 1): 0.25 at episode 1, ~0.004 by episode 100,
#     and effectively 0 after ~150 episodes; 0.0 in testing.
# =============================================================================

# Imports
import math
import random
from bisect import bisect_left
from collections import Counter
from statistics import mean
import flappy_bird_gymnasium  # Side-effect import: registers "FlappyBird-v0" with Gymnasium
import gymnasium
from flappy_bird_gymnasium.envs.constants import PIPE_WIDTH, PLAYER_HEIGHT, PLAYER_WIDTH


# Training/test schedule and disjoint RNG seed ranges
EPISODES = 1000                       # Training layouts shared across all three agents
FIRST_SEED = 1_110_000                # Starting seed for training layouts
TEST_SEED = 6_310_000                 # Disjoint starting seed for held-out evaluation layouts
TEST_EPISODES = 100                   # Number of fresh test layouts for final benchmarking

# RL hyperparameters
ALPHA = 0.30                          # Learning rate (alpha) for TD(0)
Q_ALPHA = 0.15                        # Learning rate (alpha) for Q-learning
DISCOUNT = 0.98                       # Discount factor (gamma) for all learners
INITIAL_Q = 5.0                       # Optimistic initial Q(s, a) for unvisited pairs
EPSILON = 0.25                        # Starting epsilon-greedy exploration rate for Q-learning
EPSILON_DECAY = 0.96                  # Per-episode multiplier applied to epsilon during training

# Environment geometry and state discretization
BIN_SIZE = 8                          # Shared pixel bucket width for getState(), flapRule(), and QLearningAgent
SCREEN_SIZE = (288, 512)              # Standard Flappy Bird canvas (width, height) in pixels
BIRD_X = int(SCREEN_SIZE[0] * 0.2)    # Bird's fixed horizontal x-coordinate (pipes scroll left)


# Observation layout (use_lidar=False, normalize_obs=False):
# Index | Meaning
# ------+--------------------------------------------------
#   0   | Last (leftmost) pipe horizontal x position
#   1   | Last top pipe bottom-edge y position
#   2   | Last bottom pipe top-edge y position
#   3   | Next (middle) pipe horizontal x position
#   4   | Next top pipe bottom-edge y position
#   5   | Next bottom pipe top-edge y position
#   6   | Next-next (rightmost) pipe horizontal x position
#   7   | Next-next top pipe bottom-edge y position
#   8   | Next-next bottom pipe top-edge y position
#   9   | Bird vertical y position (top of sprite, 0=top)
#  10   | Bird vertical velocity (px/frame, + = falling)
#  11   | Bird tilt/rotation angle (degrees)


def getOffsets(observation):
    """
    Extract raw pixel offsets to the next uncleared pipe and the bird's vertical velocity.

    Returns:
        tuple[float, float, int]: `(dx, dy, velocity)` in screen coordinates (y increases down):
- `dx`: horizontal pixels from bird's front edge to pipe's left edge (negative inside pipe)
- `dy`: vertical clearance from bird's feet to lower pipe's top lip (positive = above lip)
- `velocity`: vertical speed in pixels/frame (negative = rising, positive = falling)
    """
    # Pipes appear left-to-right at indices 0, 3, and 6; select the first pipe whose
    # right edge has not yet cleared the bird's left edge.
    for pipe_index in (0, 3, 6):
        pipe_x = float(observation[pipe_index])
        if pipe_x + PIPE_WIDTH > BIRD_X:
            dx = pipe_x - (BIRD_X + PLAYER_WIDTH)
            dy = float(observation[pipe_index + 2]) - (float(observation[9]) + PLAYER_HEIGHT)
            return dx, dy, int(observation[10])
    raise ValueError("The observation is missing the next pipe.")


def getState(observation):
    """
    Turn raw offsets into the 8-pixel states used by TD(0), Direct Eval, and flapRule.

    Uses ceil for dy so clearances <= 0 px map to bin <= 0 and 1..16 px map to bins 1..2,
    aligning the bin boundary with the <= 16 px threshold in flapRule().
    """
    dx, dy, velocity = getOffsets(observation)
    return math.floor(dx / BIN_SIZE), math.ceil(dy / BIN_SIZE), velocity


def flapRule(state):
    """
    Fixed deterministic policy evaluated by TD(0) and Direct Evaluation.

    Returns 1 (flap) when clearance above the lower pipe is at most 16 px
    (dy_bin <= 2) and downward speed is at least 4 px/frame; otherwise 0 (idle).
    """
    return int(state[1] <= 2 and state[2] >= 4)


class TDAgent:
    """Online tabular TD(0) value learning for a fixed policy (policy evaluation)."""

    def __init__(self):
        self.values = Counter()  # Sparse V(s) table; unseen states default to 0.0

    def update(self, state, action, nextState, reward):
        """
        Fold one transition into V(s) as a running average:
            sample = r + DISCOUNT * V(s')
            V(s)   <- (1 - ALPHA) * V(s) + ALPHA * sample

        Accepts `action` (unused) to match the callback signature of QLearningAgent.update.
        """
        # Terminal/truncated transitions (nextState is None) have no future value to bootstrap.
        sample = reward
        if nextState is not None:
            sample += DISCOUNT * self.values[nextState]
        self.values[state] = (1 - ALPHA) * self.values[state] + ALPHA * sample


class DirectEvaluationAgent:
    """Every-visit Monte Carlo policy evaluation using exact discounted episode returns."""

    def __init__(self):
        self.values = Counter()  # Running mean discounted return V(s) per state
        self.visits = Counter()  # Total visit count N(s) across completed episodes

    def finishEpisode(self, history):
        """
        Update V(s) for every state visit in an episode from its true discounted return.

        Args:
            history: Chronological list of `(state, reward)` pairs recorded during one flight.
        """
        # Iterate backward so G_t = r_t + gamma * G_{t+1} runs in O(T) time.
        # Repeated visits within the same episode each count toward the running average.
        direct_return = 0.0
        for state, reward in reversed(history):
            direct_return = reward + DISCOUNT * direct_return
            self.visits[state] += 1
            # Incremental mean: new_mean = old_mean + (sample - old_mean) / count
            self.values[state] += (direct_return - self.values[state]) / self.visits[state]


class QLearningAgent:
    """
    Off-policy tabular Q-learning (sample-based Q-value iteration) with action-specific keys,
    optimistic initial values, and epsilon-greedy exploration on the current Q-values.
    """

    def __init__(self):
        self.q_values = {}             # Q(s, a) table updated after every frame
        self.rng = random.Random(11)   # Dedicated RNG for reproducible exploration and tie-breaking
        self.epsilon = EPSILON         # Current epsilon-greedy exploration probability

    def getKeys(self, observation):
        """
        Encode an observation as a pair of action-specific Q-table keys: `(idle_key, flap_key)`.

        Both keys use the pipe phase and a clearance height in 8-pixel bins clamped to [-8, 18]
        to keep the table compact. They differ in how they treat velocity:
        - Idling keeps the bird's momentum, so the idle height is the clearance projected
          2 frames ahead (dy - 2 * velocity), and the idle key also includes coarse velocity.
        - Flapping resets vertical speed, so the flap height is the current clearance and
          the flap key ignores velocity.
        """
        dx, dy, velocity = getOffsets(observation)
        # 4 horizontal zones via bisect_left((-48, 0, 48), dx):
        # 0: exiting (dx <= -48) | 1: inside gap (-48 < dx <= 0)
        # 2: near approach (0 < dx <= 48) | 3: far approach (dx > 48)
        phase = bisect_left((-48, 0, 48), dx)

        # Idling for 2 frames moves the bird about 2 * velocity px (down when velocity > 0),
        # changing the clearance by that much; gravity adds ~3 px more, under half a bin.
        idle_height = min(18, max(-8, math.floor((dy - 2 * velocity) / BIN_SIZE)))
        flap_height = min(18, max(-8, math.floor(dy / BIN_SIZE)))
        return (phase, idle_height, velocity // 2), (phase, flap_height)

    def getQValue(self, key):
        """Return Q(s, a) for one action-specific key; unvisited pairs read as optimistic INITIAL_Q."""
        return self.q_values.get(key, INITIAL_Q)

    def getAction(self, keys):
        """
        Choose 0 (idle) or 1 (flap) epsilon-greedily from the current Q-values.

        Every frame, flip a coin: with probability epsilon act randomly, otherwise act on the
        current policy argmax_a Q(s, a), breaking ties randomly.
        """
        idle, flap = self.getQValue(keys[0]), self.getQValue(keys[1])
        if self.rng.random() < self.epsilon or idle == flap:
            return self.rng.randrange(2)
        return int(flap > idle)

    def update(self, keys, action, nextKeys, reward):
        """
        Fold one transition into Q(s, a) as a running average:
            sample  = r + DISCOUNT * max_a' Q(s', a')
            Q(s, a) <- (1 - Q_ALPHA) * Q(s, a) + Q_ALPHA * sample
        """
        # Off-policy: the sample uses the best next action, whatever action is actually taken next.
        # Terminal/truncated transitions (nextKeys is None) have no future value to bootstrap.
        sample = reward
        if nextKeys is not None:
            sample += DISCOUNT * max(self.getQValue(nextKeys[0]), self.getQValue(nextKeys[1]))
        key = keys[action]
        self.q_values[key] = (1 - Q_ALPHA) * self.getQValue(key) + Q_ALPHA * sample


def runEpisode(env, seed, getAction, update=None, history=None, encode=getState):
    """
    Run one deterministic Flappy Bird episode for any policy and state encoder.

    Args:
        env: Headless Gymnasium Flappy Bird environment.
        seed: RNG seed fixing the pipe layout for reproducible comparisons.
        getAction: Policy callable mapping encoded state -> action (0 or 1).
        update: Optional online learner callback `(state, action, next_state, reward)`.
            Omit during testing to keep learned values frozen.
        history: Optional list collecting `(state, reward)` pairs for post-episode
            Monte Carlo evaluation.
        encode: Callable converting raw `observation` into the agent's state representation
            (`getState` for TD/Direct/flapRule, `q_agent.getKeys` for Q-learning).

    Returns:
        int: Total number of pipes cleared during the episode.
    """
    observation, _ = env.reset(seed=seed)
    state = encode(observation)
    while True:
        action = getAction(state)
        observation, reward, terminated, truncated, info = env.step(action)
        # Either a crash (terminated) or reaching score_limit=1000 (truncated) ends the flight.
        next_state = None if terminated or truncated else encode(observation)
        if update is not None:
            update(state, action, next_state, reward)
        if history is not None:
            history.append((state, reward))
        if next_state is None:
            return info["score"]
        state = next_state


def runLearning():
    """Train all three agents across shared layouts, log block averages, and test on fresh seeds."""
    td = TDAgent()
    direct = DirectEvaluationAgent()
    q_agent = QLearningAgent()
    fixed_scores, q_scores = [], []
    block_start = 0
    block_size = max(1, EPISODES // 10)  # Report mean scores in 10 evenly sized training blocks

    # Raw pixel observations (use_lidar=False, normalize_obs=False) are required by getOffsets().
    with gymnasium.make("FlappyBird-v0", render_mode=None, use_lidar=False, normalize_obs=False,
                        screen_size=SCREEN_SIZE, score_limit=1000, disable_env_checker=True) as env:
        # Capture episode 1's opening state so TD(0) and Direct V track the same state over time.
        opening, _ = env.reset(seed=FIRST_SEED)
        tracked_state = getState(opening)
        print(f"Pipe columns are means over each range. Both V columns track state {tracked_state}.")
        print("   Episodes  Fixed pipes   Q pipes   TD(0) V  Direct V")

        for episode in range(1, EPISODES + 1):
            seed = FIRST_SEED + episode - 1

            # Part 1 - Evaluate the Fixed Rule
            # TD(0) learns every frame; Direct Evaluation replays the exact same recorded
            # trajectory after the episode ends for a direct comparison.
            history = []
            fixed_scores.append(runEpisode(env, seed, flapRule, td.update, history))
            direct.finishEpisode(history)

            # Part 2 - Train Q-Learning on the Same Layout
            # Lower epsilon over time: exponential decay from 0.25 at episode 1 to ~0.004
            # at episode 100, effectively 0 after ~150 episodes.
            q_agent.epsilon = EPSILON * EPSILON_DECAY ** (episode - 1)
            q_scores.append(runEpisode(env, seed, q_agent.getAction, q_agent.update, encode=q_agent.getKeys))

            if episode % block_size == 0 or episode == EPISODES:
                print(f"{block_start + 1:5d}-{episode:<5d} {mean(fixed_scores[block_start:]):10.2f}"
                      f"  {mean(q_scores[block_start:]):8.2f}  {td.values[tracked_state]:8.3f}"
                      f"  {direct.values[tracked_state]:8.3f}", flush=True)
                block_start = episode

        # Summarize training performance and learned opening-state Q-values.
        print(f"\nMean training pipes over {EPISODES} games")
        print(f"Fixed rule  {mean(fixed_scores):.2f}    Q-learning  {mean(q_scores):.2f}")
        print(f"Q-learning passed {sum(q_scores)} pipes and scored in {sum(s > 0 for s in q_scores)} games.")
        start_keys = q_agent.getKeys(opening)
        print(f"Final Q at the opening state    Idle {q_agent.getQValue(start_keys[0]):.3f}"
              f"    Flap {q_agent.getQValue(start_keys[1]):.3f}")

        # Part 3 - Test the Learned Policy on Held-Out Layouts
        # Act greedily on the final Q-values (epsilon = 0) and omit `update` to freeze Q.
        q_agent.epsilon = 0.0
        test_seeds = range(TEST_SEED, TEST_SEED + TEST_EPISODES)
        print(f"\nMean test pipes on {TEST_EPISODES} fresh layouts (1,000-pipe cap)", flush=True)
        fixed_test = [runEpisode(env, seed, flapRule) for seed in test_seeds]
        q_test = [runEpisode(env, seed, q_agent.getAction, encode=q_agent.getKeys) for seed in test_seeds]
        print(f"Fixed rule  {mean(fixed_test):.2f}    Greedy Q-learning  {mean(q_test):.2f}")


if __name__ == "__main__":
    runLearning()
