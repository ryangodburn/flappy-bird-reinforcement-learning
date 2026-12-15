# Flappy Bird with 3 RL Methods

**CSCI 6660 · Artificial Intelligence · University of New Haven**
**Team:** Ryan Godburn and Yung Brinney

**Video demo:** https://www.youtube.com/watch?v=Mvhv9xya9b8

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
git clone https://github.com/ryangodburn/flappy-bird-reinforcement-learning.git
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

**Headline:** Q-learning beat the hand-coded heuristic in 9 of 10 training runs, averaging 329.5 pipes per test game vs. 62.5 for the heuristic and 0 for the random agent. For policy evaluation, Direct Evaluation reached RMSE ≤ 1.0 in 49 episodes on average, while TD(0) at α = 0.30 needed 798.

### 1. Policy evaluation (8-px bins, 5 seeds)

![Policy evaluation RMSE](plots/evaluation_rmse.png)

The reference covers 3,714 states visited at least 100 times in 5,000 held-out games. Values are mean ± sample std over 5 seeds.

| Learner | RMSE after 100 episodes | RMSE after 4,000 episodes | Episodes to RMSE ≤ 1.0 | Episodes to RMSE ≤ 0.5 |
|:---|---:|---:|---:|---:|
| Direct Evaluation | 0.48 ± 0.12 | 0.04 ± 0.01 | 49 ± 10 | 92 ± 19 |
| TD(0), α = 0.30 | 4.31 ± 0.15 | 0.61 ± 0.02 | 798 ± 35 | not reached |
| TD(0), α = 1/N(s) | 5.33 ± 0.01 | 4.93 ± 0.01 | not reached | not reached |

Direct Evaluation won clearly. It learns from each episode's full return, so one game updates every state on the path, while TD(0) has to pass value back one frame at a time. TD(0) also levels off around 0.61 and never reaches 0.5, because the binned state isn't fully Markov: states that look the same in the table can lead to different futures, so bootstrapping from V(s′) leaves some bias that DE's full returns don't have. TD with α = 1/N(s) barely moved: its step size shrinks so fast that the early, badly wrong bootstrapped targets keep their weight forever.

### 2. Control (10 seeds, 100 held-out layouts)

![Control test scores](plots/control_test_pipes.png)
![Learning curves](plots/control_learning_curves.png)

Each seed trains for 1,000 games, then plays the same 100 held-out layouts greedily (ε = 0).

| Agent | Mean test pipes | Median seed | Worst to best seed | Seeds above heuristic | Test games at 1,000 cap |
|:---|---:|---:|---:|---:|---:|
| Random agent | 0.0 ± 0.0 | 0.0 | 0.0 to 0.0 | 0 of 10 | 0 of 1,000 |
| Heuristic π | 62.5 | 62.5 | 62.5 | n/a | 0 of 100 |
| Q-learning | 329.5 ± 317.9 | 176.9 | 54.6 to 1,000.0 | 9 of 10 | 177 of 1,000 |
| SARSA | 207.8 ± 274.8 | 128.4 | 42.9 to 961.0 | 7 of 10 | 98 of 1,000 |

Q-learning met the main objective: starting from an empty table, it beat the heuristic in 9 of 10 runs, and its median run scored almost 3 times the heuristic. Results vary a lot between runs, though, with the worst seed at 54.6 and the best clearing all 100 test games at the cap. Off-policy Q-learning also beat on-policy SARSA in mean, median and number of wins. A likely reason is that SARSA learns the value of the ε-greedy policy it's following, including its random flaps, which makes it more cautious, while Q-learning learns the greedy policy that's actually used at test time.

### 3. Sensitivity (one factor at a time)

![Sensitivity, evaluation](plots/sensitivity_evaluation.png)
![Sensitivity, Q-learning](plots/sensitivity_q_learning.png)

| TD(0) α (8-px bins) | RMSE after 1,000 | RMSE after 4,000 | Episodes to RMSE ≤ 1.0 |
|:---|---:|---:|---:|
| 0.05 | 3.57 ± 0.07 | 1.25 ± 0.04 | not reached |
| 0.15 | 1.67 ± 0.07 | 0.61 ± 0.01 | 1,610 ± 65 |
| 0.30 | 0.78 ± 0.03 | 0.61 ± 0.02 | 798 ± 35 |
| 0.50 | 0.65 ± 0.02 | 0.62 ± 0.02 | 484 ± 30 |

| Bin size (TD α = 0.30) | States | DE final RMSE | TD final RMSE | DE episodes to ≤ 1.0 | TD episodes to ≤ 1.0 |
|:---|---:|---:|---:|---:|---:|
| 4 px | 10,434 | 0.04 ± 0.00 | 0.36 ± 0.02 | 80 ± 13 | 2,230 ± 84 |
| 8 px | 3,714 | 0.04 ± 0.01 | 0.61 ± 0.02 | 49 ± 10 | 798 ± 35 |
| 16 px | 1,238 | 0.04 ± 0.01 | 0.93 ± 0.02 | 26 ± 3 | 522 ± 16 |

| Q-learning setting | Mean test pipes | Median seed | Seeds above heuristic |
|:---|---:|---:|---:|
| α = 0.05, 8 px | 138.3 ± 111.1 | 86.5 | 9 of 10 |
| α = 0.15, 8 px (default) | 329.5 ± 317.9 | 176.9 | 9 of 10 |
| α = 0.30, 8 px | 165.1 ± 183.1 | 113.4 | 7 of 10 |
| α = 0.50, 8 px | 194.7 ± 262.6 | 97.4 | 6 of 10 |
| α = 0.15, 4 px | 200.5 ± 198.6 | 130.9 | 8 of 10 |
| α = 0.15, 16 px | 144.9 ± 264.0 | 78.9 | 6 of 10 |

For TD(0), a larger α reaches the 1.0 target sooner, but α = 0.15 to 0.50 all end at the same error of about 0.61, so α mainly changes speed, not where TD ends up. Bin size changes the gap between DE and TD more than α does. Smaller bins lower TD's final error (0.93 → 0.61 → 0.36) because finer states are closer to Markov, but they also mean more states to fill in, so TD takes longer to get there. DE reaches about 0.04 at every bin size. For Q-learning, the default α = 0.15 with 8-px bins gave the best mean and median, but most of the differences between settings are smaller than the run-to-run spread (see Limitations).

## Limitations

- **Seed-to-seed spread is large.** At the default settings, single Q-learning seeds ranged from 54.6 to 1,000 test pipes, so the 10-seed average is itself uncertain by roughly 100 pipes. Differences between α and bin-size settings are mostly within that noise.
- **Score cap.** Strong Q-learning runs hit the 1,000-pipe limit (177 of 1,000 test games at the default setting), so test score can't separate them further. Reaching the cap is also treated as the end of the episode, with no bootstrapping.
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
| `Reinforcement_Learning_in_Flappy_Bird.pptx` | Slides used in the video |

## Credits

- [flappy-bird-gymnasium](https://github.com/markub3327/flappy-bird-gymnasium) by Martin Kubovčík: the Flappy Bird environment (MIT License)
- [Gymnasium](https://gymnasium.farama.org/) by the Farama Foundation: environment API
- [pygame](https://www.pygame.org/): rendering, used by the environment
- [Matplotlib](https://matplotlib.org/): plots
- Update rules follow the CSCI 6660 Lecture 11 notes (Reinforcement Learning II) and Russell & Norvig, *Artificial Intelligence: A Modern Approach*, 4th ed., Ch. 22

All agent, experiment and demo code was written by the team.
