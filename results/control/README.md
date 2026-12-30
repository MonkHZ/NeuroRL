# Can the agent learn when to let go of stress?

[Home](../../README.md) · [Plan recorded before training](../../docs/control.md) · [Colab notebook](../../notebooks/NeuroRL-Control.ipynb) · [What comes next](../../docs/roadmap.md)

**Learning when to reset stress helped. Measuring control over danger added no survival benefit over a learner without that information.** The agent with an escape estimate survived 89.560% of episodes. A regulator that learned one rule across both environments survived 89.563%. Both improved on the 87.548% achieved by automatically clearing stress after a safe turn.

## A decision that really changed

In seed 14192, the forager is in a food-poor meadow with three energy units, two health points, maximum stress and a nearby predator. Compare the same learned agent in that exact state, changing only its estimate of how much moving helps it escape.

| Measured advantage of moving over gathering | Stress decision | Physical action |
| ---: | --- | --- |
| +12.5 percentage points | Retain stress | Shelter and heal |
| +54.7 percentage points | Clear stress | Move to the other patch |

This is a selected example from the [trained policies](policies.csv). Such changes were rare. Across all seeds, exchanging the two estimates changed the stress decision on **0.309% of visited turns** and the immediate physical action on **0.012%**. These percentages weight states by how often the informed agent actually visited them.

## What we changed

When a predator is nearby, shelter still protects the agent from injury and can restore health. In this version it leaves the predator nearby as often as gathering does. We vary only whether **moving** helps the agent get away. A new injury can still raise stress just after a reset.

| Condition | Chance of clearing danger by gathering | By moving | True benefit of moving | Mean estimate |
| --- | ---: | ---: | ---: | ---: |
| Training, low | 35% | 35% | 0 points | 0.25 points |
| Training, high | 35% | 95% | 60 points | 59.39 points |
| Held out, low | 35% | 50% | 15 points | 14.58 points |
| Held out, high | 35% | 80% | 45 points | 44.12 points |

The probabilities in this table refer to the healthy probe states where neither action can kill the agent. The agent estimates the difference from observed outcomes. Both test conditions fall between the two training conditions. The agent encounters new escape probabilities in the same two-patch world.

We trained 96 paired seeds on Google Colab. Each seed used 110,592 sampled physical transitions shared across methods. The first learner acquired a foraging policy using the earlier adaptive reward with alarm and four stress levels. We then froze its action choices. A second learner estimated the future survival value of **keeping versus clearing stress** before consulting that policy. It could change the current action and the level carried forward. It received no reward for variety.

- **Informed** learned the value difference between clearing and keeping in each training condition. At test time it interpolated those differences using the measured escape advantage. It reset only when the predicted gain was positive.
- **Blind** learned a single value difference from the pooled transitions. It saw all the same physical variables and current stress. This is the primary comparison. Each informed table has half as many samples per state and action as the pooled table.
- **Stale** used the same two learned tables with the estimate from the opposite test environment. This isolates changing the estimate while keeping the fitted tables identical.

The agent learns the value of resetting. The four-level stress dynamics, available reset operation, trial design and interpolation formula remain hand-designed. The base forager retains its earlier health-based alarm and exposure costs.

## Survival and successful behavior

The table averages the two held-out settings equally within each training seed. Every policy starts from the same eight physical states at zero stress. Survival is the exact probability of reaching turn 60 alive. For each start and policy, we simulated 512 paths, totaling **7,077,888 episodes**. Among pairs of successful paths from that same start, variety measures how often their food and defensive action patterns differ. Persistence requires two distinct patterns that each last across both halves. The denominator is all successful pairs.

| Strategy for stress or reward | Survival | Different patterns | Distinct and persistent | Drought survival | Higher danger survival |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary memory | 86.823% | 49.90% | 6.75% | 51.49% | 85.33% |
| Fast recovery after safety | 87.548% | 49.98% | 6.79% | 52.88% | 86.07% |
| Fast recovery plus earlier food opportunity rule | 89.142% | 49.72% | 7.09% | 55.69% | 87.73% |
| Always clear stress | 89.374% | 50.30% | 7.20% | 56.22% | 87.98% |
| Learned, blind | **89.563%** | 49.81% | 7.23% | 56.52% | 88.18% |
| Learned, stale estimate | 89.559% | 49.80% | 7.24% | 56.51% | 88.17% |
| Learned, current estimate | **89.560%** | 49.80% | 7.24% | 56.51% | 88.18% |
| Fixed reward | 95.823% | 43.60% | **7.95%** | 73.60% | 94.95% |
| Survival reward alone | **96.795%** | 43.14% | 7.43% | 77.37% | 95.88% |

The last two rows learn their own actions directly on pooled experience. The other rows share a frozen base policy. The fixed setting comes from the earlier online study. These are comparisons across all seeds, without matching survival. The new shelter rule means previous experiments are not directly comparable.

### Did the planned test pass?

Paired differences below are informed minus the named comparison in percentage points. Brackets show 95% percentile intervals over 2,000 resamples of the **96 training seeds**. Small differences use extra digits to show their direction.

| Comparison | Survival | Variety | Persistence | All three criteria |
| --- | ---: | ---: | ---: | --- |
| Blind learner, primary | −0.0035 [−0.0059, −0.0016] | −0.010 [−0.023, +0.003] | +0.014 [+0.006, +0.023] | **Failed** |
| Fast recovery | +2.011 [+1.889, +2.140] | −0.187 [−0.447, +0.094] | +0.452 [+0.356, +0.549] | **Passed** |
| Stale estimate | +0.0010 [+0.0003, +0.0019] | −0.002 [−0.008, +0.004] | +0.003 [−0.0004, +0.0073] | Descriptive |

The planned lower bounds were above zero for survival, −1 point for variety and −0.5 point for persistence. Compared with fast recovery, starvation fell from 11.77% to 9.74%, while deaths from injuries rose from 0.68% to 0.70%. The average delay before trying food again after danger cleared rose from 0.45 to 0.56 quiet turns. This delay ends at renewed danger, death or the time limit. The gain did not require faster feeding immediately after safety returned.

**Preservation depends on the diversity metric.** Against fast recovery, moving the category boundaries reduced the estimated variety from 61.40% to 58.78%, a 2.61-point loss [−3.06, −2.15]. Continuous squared distance between action shares also declined slightly, from 0.01218 to 0.01201. Against the blind learner all three measures were much closer. There is no robust evidence of increased overall variety.

### Does the finding change with escape effectiveness?

| Setting | Informed survival | Blind survival | Fast recovery survival | Informed minus blind |
| --- | ---: | ---: | ---: | ---: |
| Low control | 89.3354% | 89.3375% | 87.1651% | −0.0021 points |
| High control | 89.7837% | 89.7885% | 87.9314% | −0.0048 points |

The primary comparison went in the same direction in both settings. Giving the agent a fresh estimate instead of a stale one helped very slightly on average. The small effect reversed direction in the high-control setting.

## What happened after the escape rule changed?

We gave the agent the old estimate from the other setting and then replaced it with increasingly many independent trials under the new rule. Each trial pair compares moving and gathering at the same starting state. The change was signaled, and these trials occurred outside the scored episodes. This experiment leaves autonomous detection and the cost of learning during play open.

| Observations per action | Mean absolute control error | Survival |
| --- | ---: | ---: |
| Previous setting only | 29.77 points | 89.5586% |
| 4 new trials | 25.73 points | 89.5545% |
| 16 new trials | 13.91 points | 89.5583% |
| 64 new trials | 5.75 points | 89.5596% |

### Why was the effect so small?

Two **post hoc checks** point to a limit in the actions the regulator can influence.

1. Keep the two learned tables and always use their midpoint. Survival was 89.5625%. Giving the same tables the true escape advantage for each condition produced 89.5591%. More accurate estimates alone appear unlikely to help this controller.
2. At every visited state, ask whether resetting stress could change the next physical action. The answer was yes on 4.57% of turns. Only **0.74%** of turns offered a choice involving movement while the predator was present. Exchanging the estimates changed such a choice on just 0.0025% of turns. A reset can still affect future behavior even if the current action stays the same.

**Next experiment.** Give the agent several viable ways to escape. Compare feeding the escape estimate directly into action choice, into stress regulation, into both, or into neither. Measure how often each route is actually available. Then change the route without announcing it and include the cost of probing in survival.

## Reproduce or inspect

- [Training notebook](../../notebooks/NeuroRL-Control.ipynb) · [Training source](../../neurorl/forage/control_train.py) · [Colab runtime record](runtime.json) · [Learned values, actions and trial observations](policies.csv)
- [Evaluation source](../../neurorl/forage/control.py) · [Per-seed scores](scores.csv) · [Means](means.csv) · [Paired intervals](contrasts.csv) · [Control estimates, reversal and diagnostic checks](probes.csv)
- [Test plan](../../docs/control.md) · [Definitions of variety and persistence](../../docs/strategies.md) · [Automated checks](../../tests/test_control.py)

From the repository root, use Python 3.11 or later to replay the saved policies without retraining.

```powershell
python -m pip install -r requirements-rl.txt
python -B -m unittest discover -s tests
python -B -m neurorl.forage.control
```

For a new training run, upload the notebook to Google Colab and select **Run all**. The output archive contains only `policies.csv` and `runtime.json`. To preserve the reference results, unpack it into a separate directory such as `results/control-rerun`, then run the following from the repository root.

```powershell
python -B -c "from pathlib import Path; from neurorl.forage.control import replay; replay(Path('results/control-rerun'))"
```

The notebook is built with `python -B tools/build_control_notebook.py`. The tests check its embedded training source against the recorded fingerprint. Reference training used Python 3.13.18 and NumPy 2.4.6 in Colab. Evaluation used the exported values with no additional fitting. CSV probabilities are fractions. The reported means give both test settings equal weight. Across individual arms and test settings, the largest gap between exact and simulated mean survival was under 0.08 percentage points.
