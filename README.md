# Reinforcement Learning in Flappy Bird

**Ryan Godburn and Yung Brinney**  
CSCI 6660, Artificial Intelligence, University of New Haven

[Watch the presentation](https://youtu.be/Mvhv9xya9b8) · [View the slides (PDF)](slides/presentation.pdf) · [Read the full results](results/summary.md)

Can a bird learn when to flap well enough to beat a hand-coded rule? We trained Q-learning and Sarsa agents from empty tables, then tested them on the same pipe layouts as the fixed rule and a random policy. **Q-learning beat the fixed rule in 9 of 10 runs**, averaging 329.5 pipes per game against 62.49 for the rule.

We also asked how quickly an agent could predict the return from following that rule. Direct evaluation reached our error target after 49 games on average. Temporal difference learning with a fixed step size took 798 games.

## Run the demo

Open a terminal in the folder containing `README.md` and `flappyBirdDemo.py`. The project was tested with Python 3.12. Both trained tables are included, so you can play the demo immediately after installing the dependencies.

On macOS or Linux, create and activate a virtual environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

On Windows, use PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Then run these commands on either platform.

```bash
python -m pip install -r requirements.txt
python flappyBirdDemo.py
```

NOTE: On Python 3.14 install pygame-ce instead of pygame.

The default demo plays three games per policy in the terminal. Each policy gets the same three layouts and a 100-pipe limit. The final lines report mean pipes per game. A score of 100 means the bird reached the demo limit.

To see the game, run a short comparison on a computer with a display.

```bash
python flappyBirdDemo.py --watch --games 1 --score-limit 5
```

The window shows the flight at 30 frames per second. Keep the terminal in view for the policy name and score. Press Escape or close the window to stop. Omit `--watch` for a terminal-only run.

### Choose a policy or estimator

| Command | Behavior |
|---|---|
| `python flappyBirdDemo.py --agent random` | Choose idle or flap with equal probability each frame. |
| `python flappyBirdDemo.py --agent heuristic` | Fly with the fixed rule. |
| `python flappyBirdDemo.py --agent q` | Play greedily with the saved Q-learning table. |
| `python flappyBirdDemo.py --agent sarsa` | Play greedily with the saved Sarsa table. |
| `python flappyBirdDemo.py --agent evaluation` | Estimate the fixed rule's return with all three estimators on the same flights. |

Use `--agent direct`, `--agent td` or `--agent td-decay` to follow a single estimator. Use `--games` and `--score-limit` with positive integers. Run `python flappyBirdDemo.py --help` for all options.

### Read the estimates

A **score** counts pipes. The **observed return** is the discounted sum of rewards from the opening frame through the end of the game. An **estimate** is a prediction of that return. All three estimators observe the same fixed policy, so they share one score per layout. Their tables start at zero and persist between games in a single demo.

Run `python flappyBirdDemo.py --agent evaluation`. Games two and three begin in the same binned state, `(24, -4, -9)`. The two observed returns are 5.446 and 5.511. After game three, direct evaluation estimates 5.479 by averaging the complete returns. The fixed-rate TD(0) estimate is 0.060 and the decaying-rate estimate is 0.149. Both TD methods have seen the opening state only twice and still rely on small estimates for its successors.

## How the agents learn

[flappyBirdLearning.py](flappyBirdLearning.py) creates `FlappyBird-v0` with 12 numerical observations per frame. The bird can idle or flap. Survival earns 0.1, passing a pipe earns 1, crossing the top gives a reward of -0.5 and a crash gives -1. A flight ends at a crash or the score limit. The discount factor is 0.98.

All methods use the same three measurements from `getOffsets`. Horizontal distance runs from the bird's front edge to the next pipe. Vertical clearance runs from the bird's bottom edge to the top of the lower pipe. Vertical speed is positive when falling. The next pipe remains relevant until its far edge clears the bird.

| Method | Implementation |
|---|---|
| Fixed rule | `flapRule` flaps when clearance is at most 16 pixels and downward speed is at least 4 pixels per frame. |
| Direct evaluation | `DirectEvaluationAgent.finishEpisode` works backward through the flight, averaging the discounted returns from every visit to each state. |
| TD(0) | `TDAgent.update` moves the state value toward the immediate reward plus the discounted next value. The step size is 0.30 or the reciprocal of the state's visit count. |
| Q-learning | `QLearningAgent.update` uses the largest next action value, even if the agent explores. This is an off-policy update. |
| Sarsa | `SarsaAgent.getNextValue` samples the next action once, uses its value in the update and keeps that action for the next frame. This is an on-policy update. |

For prediction, `getState` bins the two distances in 8-pixel intervals and keeps the exact speed. For control, `getKeys` groups horizontal distance into four phases of passing a pipe. The idle key uses projected clearance two frames ahead and grouped speed. The flap key uses current clearance because flapping resets vertical speed. These keys let similar situations share action values.

Both controllers start unseen actions at 5, the value of receiving 0.1 per frame indefinitely at the chosen discount. The learning rate is 0.15. Exploration begins at 25% and the probability is multiplied by 0.96 after each game. During testing, the tables stay fixed and the agents choose the move with the higher value. Ties use a seeded random draw.

## Results

### Playing on unseen layouts

Each learned policy trained for 1,000 games per run. Each frozen policy then played the same 100 held-out layouts with a 1,000-pipe cap. The random baseline used ten action seeds. The deterministic fixed rule needed a single pass. The table summarizes the mean pipes per game for each run. The ± values give the sample standard deviation across runs.

| Policy | Mean pipes per game | Median run | Runs above fixed rule | Games at cap |
|---|---:|---:|---:|---:|
| Random moves | 0.0 ± 0.0 | 0.0 | 0 of 10 | 0 of 1,000 |
| Fixed rule | 62.49 | Single pass | Baseline | 0 of 100 |
| Q-learning | 329.5 ± 317.9 | 176.9 | 9 of 10 | 177 of 1,000 |
| Sarsa | 207.8 ± 274.8 | 128.4 | 7 of 10 | 98 of 1,000 |

![Run averages for Q-learning, Sarsa and the two baselines on the shared test layouts](plots/control_test_pipes.png)

The weakest Q-learning run averaged 54.61 pipes, below the fixed rule. The strongest reached the cap on every layout. A few high scores pulled both learned policies' means above their medians.

**The saved tables represent run zero, the strongest run for each method.** To replay those particular policies over the full test set, run the following command.

```bash
python flappyBirdDemo.py --games 100 --score-limit 1000
```

The saved Q-learning policy averages 1,000.00 pipes, Sarsa 961.03, the fixed rule 62.49 and random moves 0.00. Use the ten-run results above to judge how reliably training produces a strong policy.

### Predicting the fixed rule's return

We compared five runs against a Monte Carlo reference from 5,000 separate games. At the default bin width, 3,714 states had at least 100 reference visits. Root mean square error (RMSE) weights these states equally. An unseen state starts with a prediction of zero. Time to target is the first recorded checkpoint at or below 1.0 in each run.

| Estimator | RMSE at 100 games | RMSE at 4,000 games | Games to target |
|---|---:|---:|---:|
| Direct evaluation | 0.48 ± 0.12 | 0.04 ± 0.01 | 49 ± 10 |
| TD(0), fixed step size | 4.31 ± 0.15 | 0.61 ± 0.02 | 798 ± 35 |
| TD(0), decaying step size | 5.33 ± 0.01 | 4.93 ± 0.01 | Not reached |

![Mean prediction error and range across five training runs on logarithmic axes](plots/evaluation_rmse.png)

Direct evaluation and the independent reference both average complete returns. TD(0) must propagate rewards through predictions of later states. With a step size of 1/n(s), early visits can give small initial predictions lasting influence as later updates shrink.

### Sensitivity and limitations

At a learning rate of 0.15, Q-learning averaged 200.5, 329.5 and 144.9 pipes for 4-, 8- and 16-pixel bins, respectively. With 8-pixel bins, raising the rate from 0.05 to 0.15 raised the mean from 138.3 to 329.5. The higher rates of 0.30 and 0.50 yielded 165.1 and 194.7. The 8-pixel, 0.15 setting had the highest mean and median among the six settings tested.

For TD(0) at 0.30, narrowing bins from 16 to 4 pixels reduced final RMSE from 0.93 to 0.36. It also increased average time to target from 522 to 2,230 games. Finer bins distinguish more situations, but the agent visits each one less often. Each width also changes which states qualify for the reference.

The study varied bin width and learning rate one at a time, keeping the discount and environment rewards fixed. Ten runs leave substantial uncertainty about the ranking of settings. The cap hides differences between long flights, and all settings share the same test layouts. An independent set of layouts would help confirm the ranking. The Monte Carlo reference is itself an estimate, and the error metric excludes rare states.

[Training curves](plots/control_learning_curves.png) · [Q-learning sensitivity](plots/sensitivity_q_learning.png) · [Prediction sensitivity](plots/sensitivity_evaluation.png)

## Reproduce the study

Run commands from the project root. The full experiment trains 70 policies and can take considerable CPU time. The quick trial has a smaller schedule and writes only to `quick/`.

| Command | Purpose |
|---|---|
| `python -m unittest discover -v` | Test the learning updates, demo, playback, saved tables and supplied results. |
| `python flappyBirdExperiments.py --plot-only` | Check the four CSV files and rebuild the summary and five figures without training. |
| `python flappyBirdExperiments.py --quick --workers 2` | Run a small end-to-end trial with two workers. |
| `python flappyBirdExperiments.py` | Run the complete study and replace the data, summary and figures in `results/` and `plots/`. |
| `python flappyBirdLearning.py` | Follow one training run in the terminal and score Q-learning against both baselines. |

[flappyBirdExperiments.py](flappyBirdExperiments.py) uses up to four workers by default. Run number `r` starts with layout seed `1110000 + 10000 * r` and action seed `11 + r`. The reference starts at seed `3310000`. The common test set uses seeds `6310000` through `6310099`. The [report generator](flappyBirdReport.py) and [plotting code](flappyBirdPlots.py) use the same measurements. The [results summary](results/summary.md) links to each CSV.

### Train a demo policy

[flappyBirdDemo.py](flappyBirdDemo.py) loads `q_table.pkl` and `sarsa_table.pkl` beside the script. If a requested file is missing, the demo trains that policy first. To experiment without overwriting either saved policy, give the trial its own path.

```bash
python flappyBirdDemo.py --train --agent sarsa --episodes 25 --sarsa-table trial.pkl
python flappyBirdDemo.py --agent sarsa --sarsa-table trial.pkl --games 1
```

Use `--agent q` with `--q-table` for Q-learning. To regenerate both bundled tables with the full run-zero schedule, use `python flappyBirdDemo.py --train --agent all`. This replaces both files. The experiment runner leaves the demo tables alone.

## Credits

- The learning rules follow Dr. Vahid Behzadan's CSCI 6660 lectures 10 and 11 on reinforcement learning and Russell and Norvig, *Artificial Intelligence: A Modern Approach*, fourth edition, chapter 22.
- Martin Kubovčík's [flappy-bird-gymnasium](https://github.com/markub3327/flappy-bird-gymnasium) supplies the game, rewards and graphics. It builds on Gabriel Nogueira's [flappy-bird-gym](https://github.com/Talendar/flappy-bird-gym) and [FlapPyBird](https://github.com/sourabhv/FlapPyBird).
- [Gymnasium](https://gymnasium.farama.org/) provides the environment interface. [NumPy](https://numpy.org/) supports numerical observations and layout generation. [pygame](https://www.pygame.org/) handles collisions and playback. [Matplotlib](https://matplotlib.org/) and [Pillow](https://python-pillow.org/) produce the figures.
- All measurements come from simulated games. The project uses no external training dataset.
