# Flappy Bird experiment results

Q-learning beat the fixed rule in **9 of 10 runs**. It averaged **329.5 pipes per game** across runs. The median run averaged **176.9** and the fixed rule averaged **62.49**.

## Pipes cleared on the test layouts

Each learned policy trained for 1,000 games and then played the same 100 test layouts without learning or exploration. The fixed rule is deterministic, so it played one set of games. Random moves used 10 independent action seeds.

Scores summarize the per-run averages. The ± values are sample standard deviations across runs. The last column counts individual games that reached the score limit.

| Policy | Test mean | Median | Range | Runs above fixed rule | Games at 1,000 |
|:---|---:|---:|---:|---:|---:|
| Random moves | 0.0 ± 0.0 | 0.0 | 0.0 to 0.0 | 0 of 10 | 0 of 1,000 |
| Fixed rule | 62.49 | Single pass | Single pass | Baseline | 0 of 100 |
| Q-learning | 329.5 ± 317.9 | 176.9 | 54.6 to 1,000.0 | 9 of 10 | 177 of 1,000 |
| Sarsa | 207.8 ± 274.8 | 128.4 | 42.9 to 961.0 | 7 of 10 | 98 of 1,000 |

[Test scores by run](control_runs.csv) and [score distribution](../plots/control_test_pipes.png)

### Training scores

The training log contains 20-game blocks. For each run, the best 100-game mean uses five consecutive blocks. Each candidate window starts on a block boundary.

| Method | All 1,000 games | Final 100 games | Best 100-game window |
|:---|---:|---:|---:|
| Q-learning | 198.7 ± 144.3 | 344.9 ± 296.6 | 372.0 ± 297.7 |
| Sarsa | 158.0 ± 196.2 | 209.1 ± 283.1 | 296.9 ± 360.6 |

[Training blocks](control_learning_curves.csv) and [learning curves](../plots/control_learning_curves.png)

## Predicting the fixed rule's return

Each estimator observed the same flights across 5 runs. The Monte Carlo reference used 5,000 separate games. At 8 pixels per bin, 3,714 states had at least 100 reference visits. Root mean square error (RMSE) weights those states equally and assigns a prediction of zero to unseen states. Lower RMSE means closer agreement.

| Training games | Direct evaluation | TD(0), α = 0.30 | TD(0), α = 1/n(s) |
|:---|---:|---:|---:|
| 10 | 3.01 ± 0.33 | 5.66 ± 0.06 | 5.63 ± 0.03 |
| 100 | 0.48 ± 0.12 | 4.31 ± 0.15 | 5.33 ± 0.01 |
| 1,000 | 0.07 ± 0.01 | 0.78 ± 0.03 | 5.08 ± 0.01 |
| 4,000 | 0.04 ± 0.01 | 0.61 ± 0.02 | 4.93 ± 0.01 |

### Games to reach the error targets

The first recorded RMSE at or below each target determines the time for that run. Checkpoints occur after each game through 100, every 10 through 1,000 and every 50 thereafter. A partial count identifies how many runs contribute to the mean. The visit count n(s) is specific to each state.

| Estimator | First RMSE ≤ 1.0 | First RMSE ≤ 0.5 |
|:---|---:|---:|
| Direct evaluation | 49 ± 10 | 92 ± 19 |
| TD(0), α = 0.30 | 798 ± 35 | Not reached |
| TD(0), α = 1/n(s) | Not reached | Not reached |

[Checkpoint errors](evaluation_rmse.csv), [reference statistics](evaluation_reference.csv) and [prediction curves](../plots/evaluation_rmse.png)

## Sensitivity to learning rate and bin width

### Q-learning across 6 settings

The default learning rate is 0.15 and the default width is 8 pixels. Each comparison changes one of these values. A win means a run exceeded the fixed rule's test average.

| Rate | Width | Training mean | Test mean | Median | Range | Wins | Games at limit |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 8 px | 63.2 ± 65.6 | 138.3 ± 111.1 | 86.5 | 42.2 to 399.3 | 9 of 10 | 17 of 1,000 |
| 0.15 | 8 px | 198.7 ± 144.3 | 329.5 ± 317.9 | 176.9 | 54.6 to 1,000.0 | 9 of 10 | 177 of 1,000 |
| 0.30 | 8 px | 125.2 ± 122.2 | 165.1 ± 183.1 | 113.4 | 27.6 to 646.3 | 7 of 10 | 40 of 1,000 |
| 0.50 | 8 px | 103.9 ± 146.7 | 194.7 ± 262.6 | 97.4 | 6.0 to 707.4 | 6 of 10 | 87 of 1,000 |
| 0.15 | 4 px | 76.1 ± 58.6 | 200.5 ± 198.6 | 130.9 | 19.2 to 598.5 | 8 of 10 | 52 of 1,000 |
| 0.15 | 16 px | 95.9 ± 106.2 | 144.9 ± 264.0 | 78.9 | 12.9 to 892.0 | 6 of 10 | 77 of 1,000 |

The highest test mean was 329.5 pipes per game at a learning rate of 0.15 with 8-pixel bins.

[Q-learning sensitivity plot](../plots/sensitivity_q_learning.png)

### TD(0) learning rates with 8-pixel bins

| Estimator | RMSE at 100 | RMSE at 1,000 | RMSE at 4,000 | First RMSE ≤ 1.0 | First RMSE ≤ 0.5 |
|:---|---:|---:|---:|---:|---:|
| Direct evaluation | 0.48 ± 0.12 | 0.07 ± 0.01 | 0.04 ± 0.01 | 49 ± 10 | 92 ± 19 |
| TD(0), α = 0.05 | 5.51 ± 0.04 | 3.57 ± 0.07 | 1.25 ± 0.04 | Not reached | Not reached |
| TD(0), α = 0.15 | 4.97 ± 0.09 | 1.67 ± 0.07 | 0.61 ± 0.01 | 1,610 ± 65 | Not reached |
| TD(0), α = 0.30 | 4.31 ± 0.15 | 0.78 ± 0.03 | 0.61 ± 0.02 | 798 ± 35 | Not reached |
| TD(0), α = 0.50 | 3.61 ± 0.19 | 0.65 ± 0.02 | 0.62 ± 0.02 | 484 ± 30 | Not reached |

### Bin width with the TD(0) learning rate fixed at 0.30

Each width groups positions differently. A smaller bin separates more situations, so the number of states and the set of reference values also change.

| Width | Estimator | States | Final RMSE | First RMSE ≤ 1.0 | First RMSE ≤ 0.5 |
|:---|:---|---:|---:|---:|---:|
| 4 px | Direct evaluation | 10,434 | 0.04 ± 0.00 | 80 ± 13 | 136 ± 19 |
| 4 px | TD(0), α = 0.30 | 10,434 | 0.36 ± 0.02 | 2,230 ± 84 | 3,360 ± 147 |
| 8 px | Direct evaluation | 3,714 | 0.04 ± 0.01 | 49 ± 10 | 92 ± 19 |
| 8 px | TD(0), α = 0.30 | 3,714 | 0.61 ± 0.02 | 798 ± 35 | Not reached |
| 16 px | Direct evaluation | 1,238 | 0.04 ± 0.01 | 26 ± 3 | 56 ± 13 |
| 16 px | TD(0), α = 0.30 | 1,238 | 0.93 ± 0.02 | 522 ± 16 | Not reached |

[Prediction sensitivity plot](../plots/sensitivity_evaluation.png)

## Interpreting the comparison

Direct evaluation averages complete returns, as does the independent reference. TD(0) uses predictions from the next state. With a step size of 1/n(s), early visits can leave little weight for corrections once later states have better estimates.

A few strong policies can raise the mean far above the median. The score limit also hides differences between long flights. All settings reuse the same test layouts, so a fresh set of layouts would help confirm a proposed setting.
