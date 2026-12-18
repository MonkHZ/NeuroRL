# Does adaptation produce different ways to survive?

**Yes for variation in food choices against fixed weights. No clear advantage for persistent strategies or against the simplest reward.** We also found that remembering harm changes decisions, especially when there is enough energy to wait.

[Read the test plan saved before training](../../docs/strategies.md) · [See the environment](../../docs/forage.md) · [Return to NeuroRL](../../README.md)

## 1. Compare agents with similar survival

We trained 160 seeds for each of four rewards, for 640 greedy Q-learning policies. For each policy we simulated 512 paths from each of eight starts, a total of 2,621,440 episodes. All paths last at most 60 turns.

**What counts as a strategy?** Consider two successful runs of one trained agent starting in the same meadow, with identical energy, health, food and danger. In one it mostly gathers food and frequently relocates. In the other it mixes in more hunting and tends to shelter. We ask how often two runs end up in different categories. We group by the share of food attempts spent hunting and the share of other decisions spent sheltering. Movement can also lead to food, so these are descriptions of behavior and carry no assumptions about intent.

**What counts as persistent?** Each run must keep its own category from turns 1–30 through turns 31–60, and the two runs must differ. The denominator is still all pairs of successes. A lower score can mean frequent changes *within* a run. It need not mean a less capable agent.

### Primary comparison

We computed exact survival before examining the trajectory scores. We kept policies with at least 80% survival and gave both groups identical weight in every shared half-percentage-point survival band. The matched comparison drew on 126 adaptive and 139 tuned fixed policies. Summing the smaller counts in the shared bands gave 66, above the minimum of 30.

| Within the same start and policy | Tuned fixed | Adaptive | Change in percentage points, 95% interval |
| --- | ---: | ---: | ---: |
| Survival after matching | 85.58% | 85.56% | −0.02 [−0.06, +0.02] |
| **Different overall patterns** | **50.58%** | **55.11%** | **+4.53 [+1.53, +7.30]** |
| Different food patterns | 15.12% | 25.78% | +10.66 [+6.18, +14.46] |
| Different shelter or movement patterns | 41.63% | 39.40% | −2.23 [−4.65, −0.07] |
| One path keeps its category across halves | 40.56% | 34.49% | −6.07 [−8.12, −3.37] |
| **Two distinct patterns that both persist** | **6.74%** | **5.22%** | **−1.52 [−2.10, −0.87]** |

The primary result passed the planned test. The increase came from greater variation in how the agent fed itself. The two components can overlap, so the overall change is not their sum. The stronger claim that agents acquired a larger repertoire of persistent strategies is unsupported.

### Does the comparison depend on the baseline?

Each comparison matches its own subset of policies. Differences are adaptive minus the control. The final two columns are percentage points with paired seed bootstrap intervals.

| Control | Matched survival, adaptive / control | Overlap | Different overall patterns | Distinct and persistent |
| --- | ---: | ---: | ---: | ---: |
| Tuned fixed | 85.56 / 85.58% | 66 | +4.53 [+1.53, +7.30] | −1.52 [−2.10, −0.87] |
| Balanced fixed | 86.45 / 86.50% | 46 | +5.42 [+1.95, +8.56] | −1.05 [−1.72, −0.41] |
| Survival alone | 85.57 / 85.58% | 67 | −1.80 [−4.65, +1.07] | −0.07 [−0.59, +0.50] |

**Sensitivity.** Against tuned fixed, the overall difference was +4.68 points using 0.25-point bands and +4.86 using 1-point bands. Alternative category thresholds gave +4.86 points. A measure without categories, mean squared distance between action-share vectors, also increased from 0.01485 to 0.01784. Against survival alone, alternative thresholds reversed the sign to +7.24 points while the continuous distance favored survival alone. The definition matters.

**What selection leaves out.** Before matching, mean survival over all 160 seeds was 82.99% for adaptive, 87.59% for tuned fixed, 88.86% for balanced fixed and 86.93% for survival alone. Respectively 130, 158, 159 and 153 policies reached the 80% floor. Matching answers a conditional question. It cannot make the original survival loss disappear or establish that changing the reward would improve a particular agent at fixed survival.

## 2. What changes when stress has a memory?

We trained a separate set of 160 fitted Q policies, 32 paired seeds per variant. The original adaptive formula stays in every variant. An immediate alarm penalizes exposed actions when a predator is near. A four-level memory rises after injury or continuing danger and falls as conditions improve. The urgency rule reduces the extra penalty when hunger makes waiting dangerous. All variants see the memory state and share the same training samples. Compare rows within this experiment because the learner differs from section 1.

| Variant | Shelter or move with predator near | Death by injury | Starvation | Survive | Survive drought | Survive higher injury risk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original adaptive | 41.39% | 0.89% | 10.74% | 88.37% | 54.54% | 86.87% |
| Add alarm | 67.12% | 0.72% | 11.56% | 87.72% | 53.37% | 86.56% |
| Alarm and constant caution | 68.90% | 0.55% | 16.45% | 83.00% | 45.12% | 82.03% |
| **Alarm and memory** | **68.76%** | **0.56%** | **11.68%** | **87.75%** | **53.19%** | **86.69%** |
| Alarm and memory without the urgency rule | 67.59% | 0.46% | 11.31% | 88.23% | 53.99% | 87.23% |

- **A controlled change.** In quiet states with at least three energy, forcing load from zero to three changed 23.63% of decisions. Mean action exposure fell by 0.0934 on a 0–1 scale relative to alarm alone (95% interval −0.0980 to −0.0884). At one energy the quiet-state change was zero. The variant without the urgency rule also showed zero there. The experiment does not establish that the urgency rule was necessary.
- **An example.** In a quiet, food-rich grove at four energy and two health, 18 of 32 memory policies gathered and 14 sheltered at load zero. At load two all 32 sheltered. These are different trained policies. Each individual policy is deterministic.
- **What actually occurred.** The forced comparison includes rare and potentially unreachable histories. During ordinary play, memory was positive for 12.36% of decisions. On 2.06% of all decisions, reading the current load changed the chosen action compared with reading zero at that same physical state.
- **Timing matters.** Memory beat constant caution by 4.76 survival points [+3.33, +6.22]. The constant matches the mean coefficient across possible load levels. Agents spent most of their time at zero load, so the applied penalties differed. Against alarm alone survival changed by +0.04 points [−0.40, +0.55]. Most of the immediate defensive shift came from alarm.

### Exploratory follow-up after seeing the stress results

We applied the strategy measures to the fitted agents and also forced the trained memory policy to read zero on every turn without retraining. Each comparison uses all 32 seeds with the same starts and environment draws. No survival filtering was applied here.

| Policy | Exact survival | Different overall patterns | Distinct and persistent |
| --- | ---: | ---: | ---: |
| Alarm alone | 87.72% | 53.42% | 4.72% |
| Alarm and memory | 87.75% | 50.94% | 5.35% |
| Memory trained, zero at evaluation | 88.87% | 51.07% | 5.61% |

At almost equal mean survival, memory versus alarm increased the strict persistence score by 0.63 points [+0.32, +0.98] and reduced the overall score by 2.49 points [−4.36, −0.67]. Alternative thresholds reversed the latter result. Forcing memory to zero improved survival by 1.12 points and slightly increased persistence. The training comparison alone therefore cannot attribute an advantage to reading stress at decision time. A [64-seed follow-up](../timing/) has since replicated the survival cost and checked the effect of shuffled stress levels.

## Reproduce and inspect

Run `python -B -m neurorl strategies --replay` from the project root with the [RL dependencies](../../requirements-rl.txt). Omit `--replay` to retrain both experiments. The commands regenerate the CSVs. This interpretation summarizes the archived run.

The analysis averages scores within each policy across eight starts. Intervals use 2,000 paired training-seed resamples, repeating matching inside each resample. Millions of episodes help estimate behavior but do not provide millions of independent agents. Only the tuned fixed comparison on the original overall categories was primary. The other comparisons are exploratory, with no adjustment for multiple testing.

- **Q-learning** · [policies and exact survival](policies.csv) · [per-start scores](paths.csv) · [unmatched means](unmatched.csv) · [all matching widths and intervals](matched.csv)
- **Stress** · [policies](stress_policies.csv) · [scores](stress_scores.csv) · [means](stress_means.csv) · [memory contrasts](stress_contrasts.csv) · [exploratory paths](stress_paths.csv) · [path contrasts](stress_path_contrasts.csv)
- **Code** · [strategy scoring](../../neurorl/forage/strategies.py) · [stress dynamics](../../neurorl/forage/stress.py) · [tests](../../tests/test_strategies.py)

CSV rates are fractions. Action codes 0–3 mean gather, hunt, shelter and move. Preserve leading zeros by reading decisions as text. Policies follow the [144-state order](../../data/forage/observations.json). Stress policies concatenate four such blocks from load zero to three. The start column uses zero-based physical state indices.
