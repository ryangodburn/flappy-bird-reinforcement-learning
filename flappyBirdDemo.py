"""Save a trained Q-table and watch agents play Flappy Bird.

    python flappyBirdDemo.py --train             # train Q-learning and save q_table.pkl
    python flappyBirdDemo.py                     # watch the trained Q-learning agent
    python flappyBirdDemo.py --agent random      # watch the random baseline
    python flappyBirdDemo.py --agent heuristic   # watch the fixed flap rule
"""

import argparse
import os
import pickle
from statistics import mean
import gymnasium
from flappyBirdLearning import (BIN_SIZE, EPISODES, EPSILON, EPSILON_DECAY, EXPLORE_SEED, FIRST_SEED, Q_ALPHA,
                                SCREEN_SIZE, TEST_EPISODES, TEST_SEED, QLearningAgent, RandomAgent, flapRule,
                                makeEnv, runEpisode)


Q_TABLE_PATH = "q_table.pkl"
DEMO_SCORE_LIMIT = 100                # Keeps demo games short enough for the video
DEMO_GAMES = 3


def trainQTable(path=Q_TABLE_PATH, episodes=EPISODES):
    """Train one Q-learning agent, test it greedily and save the table."""
    agent = QLearningAgent(Q_ALPHA, BIN_SIZE, EXPLORE_SEED)
    with makeEnv() as env:
        for episode in range(1, episodes + 1):
            agent.epsilon = EPSILON * EPSILON_DECAY ** (episode - 1)
            score = runEpisode(env, FIRST_SEED + episode - 1, agent.getAction, agent.update,
                               encode=agent.getKeys)
            if episode % max(1, episodes // 10) == 0:
                print(f"  episode {episode:5d}  epsilon {agent.epsilon:.4f}  pipes {score}", flush=True)

        agent.epsilon = 0.0
        test = [runEpisode(env, seed, agent.getAction, encode=agent.getKeys)
                for seed in range(TEST_SEED, TEST_SEED + TEST_EPISODES)]
    print(f"Greedy test over {TEST_EPISODES} held-out layouts: {mean(test):.1f} mean pipes")

    with open(path, "wb") as file:
        pickle.dump({"q_values": agent.q_values, "alpha": Q_ALPHA, "bin_size": BIN_SIZE,
                     "episodes": episodes, "test_mean_pipes": mean(test)}, file)
    print(f"Saved {len(agent.q_values):,} Q-table entries to {path}")


def loadQAgent(path=Q_TABLE_PATH):
    """Load a saved table into a greedy Q-learning agent."""
    with open(path, "rb") as file:
        saved = pickle.load(file)
    agent = QLearningAgent(saved["alpha"], saved["bin_size"], EXPLORE_SEED)
    agent.q_values = saved["q_values"]
    agent.epsilon = 0.0
    print(f"Loaded {len(agent.q_values):,} entries from {path} "
          f"(trained {saved['episodes']:,} episodes, test mean {saved['test_mean_pipes']:.1f} pipes)")
    return agent


def runDemo(agentName, games, scoreLimit, path):
    """Play held-out layouts in a game window with the chosen agent."""
    if agentName == "q":
        if not os.path.exists(path):
            print(f"No saved table at {path}, training one first.")
            trainQTable(path)
        agent = loadQAgent(path)
        getAction, encode = agent.getAction, agent.getKeys
    elif agentName == "random":
        getAction, encode = RandomAgent().getAction, None
    else:
        getAction, encode = flapRule, None

    labels = {"q": "Q-learning (greedy)", "random": "Random agent", "heuristic": "Heuristic flap rule"}
    with gymnasium.make("FlappyBird-v0", render_mode="human", use_lidar=False, normalize_obs=False,
                        screen_size=SCREEN_SIZE, score_limit=scoreLimit, disable_env_checker=True) as env:
        for game, seed in enumerate(range(TEST_SEED, TEST_SEED + games), start=1):
            kwargs = {"encode": encode} if encode else {}
            score = runEpisode(env, seed, getAction, **kwargs)
            capped = "  (hit the demo cap)" if score >= scoreLimit else ""
            print(f"{labels[agentName]}  game {game}: {score} pipes{capped}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train/save a Q-table or watch an agent play.")
    parser.add_argument("--train", action="store_true", help="train Q-learning and save the table")
    parser.add_argument("--agent", choices=("q", "random", "heuristic"), default="q",
                        help="agent to show (default: q)")
    parser.add_argument("--games", type=int, default=DEMO_GAMES, help=f"games to show (default: {DEMO_GAMES})")
    parser.add_argument("--score-limit", type=int, default=DEMO_SCORE_LIMIT,
                        help=f"end a game after this many pipes (default: {DEMO_SCORE_LIMIT})")
    parser.add_argument("--q-table", default=Q_TABLE_PATH, help=f"saved table path (default: {Q_TABLE_PATH})")
    args = parser.parse_args()

    if args.train:
        trainQTable(args.q_table)
    else:
        runDemo(args.agent, args.games, args.score_limit, args.q_table)


if __name__ == "__main__":
    main()
