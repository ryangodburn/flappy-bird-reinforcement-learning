# Flappy Bird with 3 RL Methods

**CSCI 6660 · Artificial Intelligence · University of New Haven**
**Team:** Ryan Godburn and Yung Brinney

**Video demo:** TODO: add YouTube link

## Problem and objectives

The agent sees only numbers (pipe positions, its own height and vertical speed) and has to choose **flap** or **idle** 30 times a second. One mistimed flap ends the game, rewards arrive late, and the agent doesn't know the game's transition or reward model. That makes it a good fit for learning from samples.

We answer three questions:

1. **Policy evaluation:** for a fixed hand-coded flap policy π, which learns V^π(s) faster and more accurately, Direct Evaluation or TD(0)?
2. **Control:** can Q-learning, starting from an empty table, learn a policy that passes more pipes than the hand-coded heuristic and a random agent?
3. **Sensitivity:** how do state bin size and learning rate α change the gap between DE and TD, and how well Q-learning plays?

Following some feedback on our proposal, we also run SARSA next to Q-learning for an on-policy vs. off-policy comparison, and limit the sensitivity study to state bin size and α.

## AI techniques and where they are in the code

All learners are written from scratch and are tabular. The update rules follow Lecture 11 (Reinforcement Learning II).

| Technique | Type | Code | Update |
|:---|:---|:---|:---|
| Direct Evaluation | Passive, fixed π | `DirectEvaluationAgent` in `flappyBirdLearning.py` | Every-visit Monte Carlo: V(s) is the running mean of the discounted returns seen after each visit to s |
| TD(0) value learning | Passive, fixed π | `TDAgent` | V(s) ← (1 − α)·V(s) + α·[r + γ·V(s′)], with a fixed α or α = 1/N(s) |
| Q-learning | Active, off-policy | `QLearningAgent` | Q(s,a) ← (1 − α)·Q(s,a) + α·[r + γ·max_a′ Q(s′,a′)], decaying ε-greedy exploration |
| SARSA | Active, on-policy | `SarsaAgent` | Same as Q-learning but uses the action the policy actually takes next |

**Fixed policy π** (`flapRule`): flap when the bird is within 16 px above the lower pipe and falling at 4 px/frame or faster. DE and TD both evaluate this policy, and it's also the baseline Q-learning has to beat.

**State for DE and TD** (`getState`): (Δx, Δy, v_y), with Δx and Δy grouped into pixel bins (8 px by default) and v_y kept as an exact integer.

**State for Q-learning** (`QLearningAgent.getKeys`): one key per action. The idle key is (pipe phase, clearance projected 2 frames ahead, v_y // 2), since idling keeps momentum. The flap key is (pipe phase, current clearance), since a flap resets speed. This keeps the table small (about 1,200 entries at most) and lets flap experience be shared across speeds.

**Environment:** `FlappyBird-v0` from flappy-bird-gymnasium with `use_lidar=False` (12-number observation), `normalize_obs=False` (pixel values) and `score_limit=1000`. Rewards are the environment's defaults: +0.1 per frame alive, +1.0 per pipe, −0.5 for touching the top of the screen, −1.0 for dying. Discount γ = 0.98.

## Installation

Requires Python 3.10 to 3.13. (pygame has no prebuilt Windows install for Python 3.14 yet. On 3.14, run `python -m pip install pygame-ce gymnasium matplotlib numpy` and then `python -m pip install flappy-bird-gymnasium==0.4.0 --no-deps` in place of the requirements line below.)

```bash
git clone https://github.com/USERNAME/flappy-bird-reinforcement-learning.git
cd flappy-bird-reinforcement-learning
python -m pip install -r requirements.txt
```

## Usage

| Command | What it does | Time |
|:---|:---|:---|
| `python flappyBirdLearning.py` | One training run of all three methods with a progress log, then a test on 100 held-out layouts | a few minutes |
| `python flappyBirdExperiments.py --quick` | Tiny version of the full experiment to check that everything works (writes to `quick/`) | under a minute |
| `python flappyBirdExperiments.py` | Full experiment: every result and plot in this README (writes `results/` and `plots/`) | about 1 hour on 2 cores, faster with more |
| `python flappyBirdExperiments.py --plot-only` | Rebuild `results/summary.md` and the plots from saved CSVs without retraining | seconds |
| `python flappyBirdDemo.py --train` | Train one Q-learning agent and save it to `q_table.pkl` | about 2 minutes |
| `python flappyBirdDemo.py` | Watch the trained Q-learning agent play in a game window | |
| `python flappyBirdDemo.py --agent random` | Watch the random baseline | |
| `python flappyBirdDemo.py --agent heuristic` | Watch the hand-coded flap rule | |

Demo options: `--games N` (default 3) and `--score-limit N` (default 100) end each shown game after N pipes so it doesn't run forever.

## Evaluation method

- **Policy evaluation:** RMSE of each learner's V(s) against a Monte Carlo reference V^π built from 5,000 separate games (only states visited at least 100 times). We track RMSE as training episodes accumulate and record how many episodes each method needs to reach RMSE ≤ 1.0 and ≤ 0.5. 5 seeds per setting.
- **Control:** mean pipes passed over 100 held-out test layouts with greedy play (ε = 0), compared with the random agent and the heuristic on the same layouts. 10 seeds per setting, 1,000 training games per seed.
- **Sensitivity:** one factor at a time. TD α ∈ {0.05, 0.15, 0.30, 0.50}, Q-learning α ∈ {0.05, 0.15, 0.30, 0.50}, bin size ∈ {4, 8, 16} px.

## Results

Full tables are in `results/summary.md`, written by `python flappyBirdExperiments.py`.

TODO: paste the key numbers from `results/summary.md` into the tables below.

### 1. Policy evaluation (8-px bins, 5 seeds)

![Policy evaluation RMSE](plots/evaluation_rmse.png)

| Learner | RMSE after 4,000 episodes | Episodes to RMSE ≤ 1.0 | Episodes to RMSE ≤ 0.5 |
|:---|---:|---:|---:|
| Direct Evaluation | TODO | TODO | TODO |
| TD(0), α = 0.30 | TODO | TODO | TODO |
| TD(0), α = 1/N(s) | TODO | TODO | TODO |

TODO: 2 to 3 sentences on which one won and why.

### 2. Control (10 seeds, 100 held-out layouts)

![Control test scores](plots/control_test_pipes.png)
![Learning curves](plots/control_learning_curves.png)

| Agent | Mean test pipes | Worst to best seed | Seeds above heuristic |
|:---|---:|---:|---:|
| Random agent | TODO | TODO | n/a |
| Heuristic π | TODO | TODO | n/a |
| Q-learning | TODO | TODO | TODO |
| SARSA | TODO | TODO | TODO |

TODO: 2 to 3 sentences, including how on-policy SARSA compares with off-policy Q-learning.

### 3. Sensitivity

![Sensitivity, evaluation](plots/sensitivity_evaluation.png)
![Sensitivity, Q-learning](plots/sensitivity_q_learning.png)

TODO: 2 to 3 sentences on the effects of α and bin size.

## Limitations

- **Seed-to-seed spread is large.** At the default settings, single Q-learning seeds ranged from about 55 to 1,000 test pipes, so the 10-seed average is itself uncertain by roughly 100 pipes. Differences between α and bin-size settings are mostly within that noise.
- **Score cap.** Strong Q-learning runs hit the 1,000-pipe limit, so test score can't separate them further. Reaching the cap is also treated as the end of the episode, with no bootstrapping.
- **DE has a built-in advantage.** The Monte Carlo reference is computed the same way as Direct Evaluation, just on more games, so DE converges to it by construction. TD converges to the fixed point of the binned state space, which isn't exactly Markov, so it keeps some bias.
- **Different state for control.** Q-learning uses its own action-specific keys rather than the (Δx, Δy, v_y) bins used for policy evaluation.
- **γ and crash penalty not swept.** The proposal listed these, but the professor's feedback marked them as optional, so we kept the sensitivity study to α and bin size and used the environment's default rewards and γ = 0.98.

## Repository contents

| File | Contents |
|:---|:---|
| `flappyBirdLearning.py` | Environment setup, state encoding, the fixed policy and all agents |
| `flappyBirdExperiments.py` | Multi-seed experiments, CSV output, summary tables and plots |
| `flappyBirdDemo.py` | Saves a trained Q-table and plays agents on screen for the demo |
| `requirements.txt` | Python dependencies |
| `results/`, `plots/` | Output of the full experiment |
| TODO: slides file name | Slides used in the video |

## Credits

- [flappy-bird-gymnasium](https://github.com/markub3327/flappy-bird-gymnasium) by Martin Kubovčík: the Flappy Bird environment (MIT License)
- [Gymnasium](https://gymnasium.farama.org/) by the Farama Foundation: environment API
- [pygame](https://www.pygame.org/): rendering, used by the environment
- [Matplotlib](https://matplotlib.org/): plots
- Update rules follow the CSCI 6660 Lecture 11 notes (Reinforcement Learning II) and Russell & Norvig, *Artificial Intelligence: A Modern Approach*, 4th ed., Ch. 22

All agent, experiment and demo code was written by the team.
