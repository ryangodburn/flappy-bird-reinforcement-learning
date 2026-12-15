"""Compare Flappy Bird policies and value estimates in the terminal.

python flappyBirdDemo.py
python flappyBirdDemo.py --agent sarsa --watch --games 1 --score-limit 5
python flappyBirdDemo.py --agent evaluation
python flappyBirdDemo.py --train --agent sarsa
"""

import argparse
import math
import os
import pickle
import sys
from pathlib import Path
from statistics import mean

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import gymnasium
import pygame

from flappyBirdLearning import (
    DISCOUNT,
    EPISODES,
    FIRST_SEED,
    SCREEN_SIZE,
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

# Find both saved policies beside the script even when the terminal starts elsewhere.
HERE = Path(__file__).resolve().parent
Q_TABLE_PATH = HERE / "q_table.pkl"
SARSA_TABLE_PATH = HERE / "sarsa_table.pkl"
DEMO_SCORE_LIMIT = 100
DEMO_GAMES = 3
CONTROLLERS = {"q": QLearningAgent, "sarsa": SarsaAgent}
ESTIMATORS = ("direct", "td", "td-decay")
LABELS = {
    "q": "Q-learning",
    "sarsa": "Sarsa",
    "random": "Random moves",
    "heuristic": "Heuristic flap rule",
    "direct": "Direct evaluation",
    "td": "TD(0), fixed rate",
    "td-decay": "TD(0), decaying rate",
}


def trainTable(name, path, episodes=EPISODES):
    """Train the chosen control method, test greedily and save its own action table."""
    agent = CONTROLLERS[name]()
    unit = "episode" if episodes == 1 else "episodes"
    print(f"Training {LABELS[name]} for {episodes:,} {unit}", flush=True)

    def progress(episode, epsilon, score):
        if episode % max(1, episodes // 10) == 0 or episode == episodes:
            print(f"  Episode {episode:5d}    exploration {epsilon:.4f}    pipes {score}", flush=True)

    # The demo uses the layout and action seeds for run zero of the control experiment.
    _, scores = trainAndTest(agent, FIRST_SEED, episodes, TEST_EPISODES, progress)
    print(f"Greedy test on {TEST_EPISODES} held-out layouts averaged {mean(scores):.2f} pipes.")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Store the bin width with the values so playback can reconstruct the same action keys.
    with path.open("wb") as file:
        pickle.dump(
            {
                "agent": name,
                "q_values": agent.q_values,
                "alpha": agent.alpha,
                "bin_size": agent.bin_size,
                "episodes": episodes,
                "test_mean_pipes": mean(scores),
            },
            file,
        )
    print(f"Saved {len(agent.q_values):,} entries to {path.name}.", flush=True)


class TableReader(pickle.Unpickler):
    """Tables only need plain dictionaries, tuples, strings and numbers."""

    def find_class(self, module, name):
        """Reject objects that require a Python class or function to reconstruct."""
        raise pickle.UnpicklingError("Unexpected object in the action table.")


def loadAgent(name, path):
    """Load a matching policy for greedy play or train it if the file is missing."""
    if not path.exists():
        print(f"No saved {LABELS[name]} table. Training one first.")
        trainTable(name, path)
    try:
        with path.open("rb") as file:
            saved = TableReader(file).load()
        # Both methods use the same key shapes, so the method name identifies the controller.
        if not isinstance(saved, dict) or saved.get("agent") != name:
            raise ValueError("Wrong method")
        width, alpha = saved["bin_size"], saved["alpha"]
        values = saved["q_values"]
        if type(width) is not int or width <= 0 or type(alpha) not in (int, float) or not 0 < alpha <= 1:
            raise ValueError("Invalid controller settings")
        if not isinstance(values, dict) or not values:
            raise ValueError("Empty table")
        # Each key starts with a pipe phase and height bin. Only idle keys include a speed bin.
        for key, value in values.items():
            if (
                not isinstance(key, tuple)
                or len(key) not in (2, 3)
                or any(type(part) is not int for part in key)
                or not 0 <= key[0] <= 3
                or type(value) not in (float, int)
                or not math.isfinite(value)
            ):
                raise ValueError("Invalid action value")
        agent = CONTROLLERS[name](alpha, width)
        agent.q_values = values
    except (pickle.UnpicklingError, EOFError, KeyError, OverflowError, TypeError, ValueError) as error:
        raise ValueError(
            f"Expected a {LABELS[name]} table at {path}. Check the path or retrain it."
        ) from error
    agent.epsilon = 0.0
    return agent


class GameWindow(gymnasium.Wrapper):
    """Display only the game's score-free frames. All labels and scores stay in the terminal."""

    def __init__(self, env):
        super().__init__(env)
        pygame.display.init()
        pygame.display.set_caption(" ")
        self.screen = pygame.display.set_mode(SCREEN_SIZE)
        self.clock = pygame.time.Clock()

    def showFrame(self):
        """Draw one frame and stop on Escape or window close."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                raise KeyboardInterrupt
        # Gymnasium indexes pixels by row and pygame indexes them by column.
        pygame.surfarray.blit_array(self.screen, self.env.render().swapaxes(0, 1))
        pygame.display.flip()
        # Only the display needs a frame rate limit. Headless games run at full speed.
        self.clock.tick(self.metadata["render_fps"])

    def reset(self, **kwargs):
        """Display the opening frame before the first move."""
        result = self.env.reset(**kwargs)
        self.score = 0
        self.showFrame()
        return result

    def step(self, action):
        """Advance the flight and show the running score in interactive terminals."""
        result = self.env.step(action)
        self.showFrame()
        _, _, ended, capped, info = result
        # Redraw the counter in a terminal and keep redirected logs to one score per game.
        if info["score"] != self.score and sys.stdout.isatty():
            self.score = info["score"]
            print(f"\r  Pipes {self.score}", end="", flush=True)
        if (ended or capped) and self.score:
            print("\r", end="")
        return result


def makeEstimators(name):
    """Keep one set of visit counts per requested estimator across all games."""
    methods = ESTIMATORS if name == "evaluation" else (name,)
    return {
        key: DirectEvaluationAgent() if key == "direct" else TDAgent(decay=key == "td-decay")
        for key in methods
        if key in ESTIMATORS
    }


def reportEstimates(estimators, history):
    """Compare each opening-state prediction with the observed return."""
    opening = history[0][0]
    observed = 0.0
    # Working backward gives the first reward weight 1 and the second weight DISCOUNT.
    for _, reward in reversed(history):
        observed = reward + DISCOUNT * observed
    # Every estimator saw the same states, so they share the same opening-state visit count.
    visits = next(iter(estimators.values())).visits[opening]
    print(f"    Opening state {opening}    visits {visits}    observed return {observed:.3f}")
    for key, learner in estimators.items():
        rate = (
            f"    step size {learner.learningRate(opening):.3g}" if isinstance(learner, TDAgent) else ""
        )
        print(f"    {LABELS[key]:<22}  estimate {learner.values[opening]:6.3f}{rate}", flush=True)


def playGames(env, name, games, scoreLimit, controller=None):
    """Choose one policy. Value estimators all observe the same heuristic flight."""
    estimators = makeEstimators(name)
    label = LABELS["heuristic" if estimators else name]
    print(f"\n{label}", flush=True)
    if estimators:
        if name in ESTIMATORS:
            print(f"  Estimator    {LABELS[name]}")
        print("  The rule chooses each move. Estimates predict discounted reward.", flush=True)
    # A controller compares two action keys. The fixed rule reads one binned state.
    if controller is not None:
        getAction, encode = controller.getAction, controller.getKeys
    elif name == "random":
        getAction, encode = RandomAgent().getAction, getState
    else:
        getAction, encode = flapRule, getState

    # TD(0) learns after each move. Direct evaluation needs the rewards from the entire game.
    online = [learner for learner in estimators.values() if isinstance(learner, TDAgent)]

    def update(state, action, nextState, reward):
        for learner in online:
            learner.update(state, action, nextState, reward)

    scores = []
    for game in range(1, games + 1):
        # Each flight has its own rewards. The estimates carry over between flights.
        history = [] if estimators else None
        score = runEpisode(
            env,
            TEST_SEED + game - 1,
            getAction,
            update=update if online else None,
            history=history,
            encode=encode,
        )
        if "direct" in estimators:
            estimators["direct"].finishEpisode(history)
        scores.append(score)
        capped = "  (limit reached)" if score >= scoreLimit else ""
        unit = "pipe" if score == 1 else "pipes"
        print(f"  Game {game}    {score} {unit}{capped}", flush=True)
        if estimators:
            reportEstimates(estimators, history)
    return label, mean(scores)


def runDemo(agentName, games, scoreLimit, path=Q_TABLE_PATH, sarsaPath=SARSA_TABLE_PATH, watch=False):
    """Replay the same seeds for every policy, with no updates to either control table."""
    # The evaluation flight also supplies the fixed rule score in the four-policy comparison.
    names = ("random", "evaluation", "q", "sarsa") if agentName == "all" else (agentName,)
    paths = {"q": Path(path), "sarsa": Path(sarsaPath)}
    agents = {key: loadAgent(key, paths[key]) for key in names if key in CONTROLLERS}
    print(f"Flappy Bird    Games per policy {games}    Pipe limit {scoreLimit}", flush=True)
    with makeEnv(scoreLimit, "rgb_array" if watch else None) as env:
        if watch:
            print("Press escape or close the window to stop playback.")
            env = GameWindow(env)
        results = [playGames(env, name, games, scoreLimit, agents.get(name)) for name in names]
    print("\nMean pipes per game")
    for label, average in results:
        print(f"  {label:<20}  {average:7.2f}")


def positiveInt(value):
    """Accept positive whole numbers as command-line counts."""
    try:
        number = int(value)
    except ValueError:
        number = 0
    if number < 1:
        raise argparse.ArgumentTypeError("choose a positive whole number")
    return number


def main(argv=None):
    """Select playback or training and validate the requested options."""
    parser = argparse.ArgumentParser(
        description="Compare Flappy Bird policies and value estimates in the terminal."
    )
    choices = ("all", "random", "heuristic", *CONTROLLERS, "evaluation", *ESTIMATORS)
    parser.add_argument(
        "--agent",
        choices=choices,
        type=str.lower,
        metavar="method",
        help="choose " + ", ".join(choices) + ". The default demo includes all methods. "
        "Use evaluation to compare the three estimators on one flight.",
    )
    parser.add_argument(
        "--games",
        type=positiveInt,
        metavar="count",
        default=DEMO_GAMES,
        help=f"games per policy (default {DEMO_GAMES})",
    )
    parser.add_argument(
        "--score-limit",
        type=positiveInt,
        metavar="pipes",
        default=DEMO_SCORE_LIMIT,
        help=f"stop each demo game at this pipe count (default {DEMO_SCORE_LIMIT})",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--watch", action="store_true", help="also show gameplay without text or scores")
    mode.add_argument("--headless", action="store_true", help="use the terminal only (default)")
    parser.add_argument(
        "--train", action="store_true", help="train and save q (default), sarsa or both (all)"
    )
    parser.add_argument(
        "--episodes", type=positiveInt, metavar="count", help=f"training games (default {EPISODES})"
    )
    parser.add_argument(
        "--q-table", type=Path, metavar="path", default=Q_TABLE_PATH, help="Q-learning table file"
    )
    parser.add_argument(
        "--sarsa-table", type=Path, metavar="path", default=SARSA_TABLE_PATH, help="Sarsa table file"
    )
    args = parser.parse_args(argv)

    paths = {"q": args.q_table, "sarsa": args.sarsa_table}
    # Resolve relative paths before training so saving one policy cannot overwrite the other.
    if args.q_table.resolve() == args.sarsa_table.resolve():
        parser.error("use separate files for Q-learning and Sarsa")
    if args.episodes and not args.train:
        parser.error("--episodes requires --train. Use --games to change the demo length.")
    if args.train and args.watch:
        parser.error("training runs in the terminal. Use --watch after training.")
    try:
        if args.train:
            if args.agent not in (None, "all", *CONTROLLERS):
                parser.error("--train supports q, sarsa or all. Estimators learn during the demo.")
            methods = CONTROLLERS if args.agent == "all" else (args.agent or "q",)
            for name in methods:
                trainTable(name, paths[name], args.episodes or EPISODES)
        else:
            runDemo(
                args.agent or "all",
                args.games,
                args.score_limit,
                args.q_table,
                args.sarsa_table,
                args.watch,
            )
    except KeyboardInterrupt:
        print("\nStopped.")
    except pygame.error:
        parser.exit(1, "Could not display gameplay. Run without --watch to use just the terminal.\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
