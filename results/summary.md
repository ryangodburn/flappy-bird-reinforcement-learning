# Flappy Bird experiment results

Direct Evaluation reached the first error target in **49 episodes** on average. TD(0) needed **798** at its default learning rate. On the test layouts, Q-learning beat the fixed rule in **9 of 10 runs**. Its median score was 176.9 pipes per game, well below the mean of 329.5.

The tables use the four CSV files in this folder. Values with ± give the mean and sample standard deviation across runs. The [project guide](../README.md) explains the state representation and training procedure.

## Predicting the return from the fixed rule

Five runs used 8-pixel bins. The reference came from 5,000 separate games. A state needed at least 100 visits to qualify, leaving 3,714 states. Each state carries the same weight in the root mean square error (RMSE). Smaller values indicate closer agreement with the reference.

| Episodes | Direct Evaluation | TD(0) at 0.30 | TD(0) at 1/N(s) |
|:---|---:|---:|---:|
| 10 | 3.01 ± 0.33 | 5.66 ± 0.06 | 5.63 ± 0.03 |
| 100 | 0.48 ± 0.12 | 4.31 ± 0.15 | 5.33 ± 0.01 |
| 1,000 | 0.07 ± 0.01 | 0.78 ± 0.03 | 5.08 ± 0.01 |
| 4,000 | 0.04 ± 0.01 | 0.61 ± 0.02 | 4.93 ± 0.01 |

### Episodes needed to reach each target

Each entry uses the first recorded episode at which the error met the threshold. **Missed** means that no run met it within 4,000 episodes. With the variable learning rate, N(s) counts visits to the current state.

| Estimator | First RMSE ≤ 1.0 | First RMSE ≤ 0.5 |
|:---|---:|---:|
| Direct Evaluation | 49 ± 10 | 92 ± 19 |
| TD(0) at 0.30 | 798 ± 35 | Missed |
| TD(0) at 1/N(s) | Missed | Missed |

## Pipes cleared on new layouts

Each run played the same 100 test layouts. The fixed rule needed one pass through the layouts because it always makes the same move for a given state. Each of the other policies had ten runs. The mean, median and range summarize the average pipe count from each run. The final column counts individual games.

| Policy | Test mean | Median | Range | Runs above 62.49 | Games at 1,000 |
|:---|---:|---:|---:|---:|---:|
| Random moves | 0.0 ± 0.0 | 0.0 | 0.0–0.0 | 0/10 | 0/1,000 |
| Fixed rule | 62.5 | 62.5 | 62.5–62.5 | Baseline | 0/100 |
| Q-learning | 329.5 ± 317.9 | 176.9 | 54.6–1,000.0 | 9/10 | 177/1,000 |
| SARSA | 207.8 ± 274.8 | 128.4 | 42.9–961.0 | 7/10 | 98/1,000 |

### Scores during training

The training log groups scores into blocks of 20 games. For each run, the best stretch is the highest mean across five consecutive blocks. The last five blocks give the final 100-game mean.

| Method | All 1,000 games | Final 100 games | Best 100 games in a row |
|:---|---:|---:|---:|
| Q-learning | 198.7 ± 144.3 | 344.9 ± 296.6 | 372.0 ± 297.7 |
| SARSA | 158.0 ± 196.2 | 209.1 ± 283.1 | 296.9 ± 360.6 |

## What changed with the learning rate and bin width

### TD(0) step size with 8-pixel bins

The three game columns show RMSE. The last two give episode counts. A step size of 0.50 reached 1.0 fastest among the TD runs. The final errors for 0.15, 0.30 and 0.50 differed by only 0.01 after rounding.

| Estimator | Game 100 | Game 1,000 | Game 4,000 | First RMSE ≤ 1.0 | First RMSE ≤ 0.5 |
|:---|---:|---:|---:|---:|---:|
| Direct Evaluation | 0.48 ± 0.12 | 0.07 ± 0.01 | 0.04 ± 0.01 | 49 ± 10 | 92 ± 19 |
| TD(0) at 0.05 | 5.51 ± 0.04 | 3.57 ± 0.07 | 1.25 ± 0.04 | Missed | Missed |
| TD(0) at 0.15 | 4.97 ± 0.09 | 1.67 ± 0.07 | 0.61 ± 0.01 | 1,610 ± 65 | Missed |
| TD(0) at 0.30 | 4.31 ± 0.15 | 0.78 ± 0.03 | 0.61 ± 0.02 | 798 ± 35 | Missed |
| TD(0) at 0.50 | 3.61 ± 0.19 | 0.65 ± 0.02 | 0.62 ± 0.02 | 484 ± 30 | Missed |

### Bin width with a TD(0) step size of 0.30

Each width has its own reference table. TD(0) reached the tighter target only with 4-pixel bins. Direct Evaluation reached it at all three widths.

| Bin width | Estimator | States | Final RMSE | First RMSE ≤ 1.0 | First RMSE ≤ 0.5 |
|:---|:---|---:|---:|---:|---:|
| 4 px | Direct Evaluation | 10,434 | 0.04 ± 0.00 | 80 ± 13 | 136 ± 19 |
| 4 px | TD(0) at 0.30 | 10,434 | 0.36 ± 0.02 | 2,230 ± 84 | 3,360 ± 147 |
| 8 px | Direct Evaluation | 3,714 | 0.04 ± 0.01 | 49 ± 10 | 92 ± 19 |
| 8 px | TD(0) at 0.30 | 3,714 | 0.61 ± 0.02 | 798 ± 35 | Missed |
| 16 px | Direct Evaluation | 1,238 | 0.04 ± 0.01 | 26 ± 3 | 56 ± 13 |
| 16 px | TD(0) at 0.30 | 1,238 | 0.93 ± 0.02 | 522 ± 16 | Missed |

### Q-learning across six settings

All scores count pipes per game. Each row covers ten runs with 1,000 training games per run. A win means that a run's test average exceeded 62.49. The last column counts games that ended at the score limit. The default setting uses α = 0.15 and 8-pixel bins.

| α | Width | Training mean | Test mean | Median | Range | Wins | At limit |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 8 px | 63.2 ± 65.6 | 138.3 ± 111.1 | 86.5 | 42.2–399.3 | 9/10 | 17/1,000 |
| 0.15 | 8 px | 198.7 ± 144.3 | 329.5 ± 317.9 | 176.9 | 54.6–1,000.0 | 9/10 | 177/1,000 |
| 0.30 | 8 px | 125.2 ± 122.2 | 165.1 ± 183.1 | 113.4 | 27.6–646.3 | 7/10 | 40/1,000 |
| 0.50 | 8 px | 103.9 ± 146.7 | 194.7 ± 262.6 | 97.4 | 6.0–707.4 | 6/10 | 87/1,000 |
| 0.15 | 4 px | 76.1 ± 58.6 | 200.5 ± 198.6 | 130.9 | 19.2–598.5 | 8/10 | 52/1,000 |
| 0.15 | 16 px | 95.9 ± 106.2 | 144.9 ± 264.0 | 78.9 | 12.9–892.0 | 6/10 | 77/1,000 |

The default produced the highest mean and median. At α = 0.05 the same number of runs beat the fixed rule, but the median fell from 176.9 to 86.5 pipes.
