# When stress costs a meal

[Project home](../../README.md) · [Study plan](../../docs/recovery.md) · [Follow-up plan](../../docs/meal-window.md) · [Next experiments](../../docs/roadmap.md)

**Faster recovery helped a little.** Clearing stress after an uninjured turn ending in quiet raised survival by 0.18 percentage points and preserved both measures of successful behavior. The larger opportunity appeared while danger was still present. In a fresh test, temporarily ignoring past stress during a good feeding opportunity raised survival by another 0.59 points, with current danger still visible.

## 1. Where did the agent miss food?

We took the 64 memory policies from the [timing study](../timing/) and replayed every possible state transition. At each decision, we asked what the exact same policy would do if it saw zero recent stress. The patch, food, energy, health and predator stayed unchanged.

We counted a **skipped attempt** when the actual agent sheltered or moved but its zero-load choice was to gather or hunt. An attempt can fail. We therefore distinguish food opportunities from food actually received.

**55.90% of episodes** included at least one skipped attempt. Among these episodes, the first skip came on turn 24.0 on average. The alternative action would have yielded an expected 1.80 units of retained food that turn. Later changes in food intake can offset part of this amount.

| Circumstance | Share of all skipped attempts |
| --- | ---: |
| Food plentiful here | 95.10% |
| Sheltered instead of gathering | 94.19% |
| Four energy units out of six | 82.01% |
| Predator still nearby | 63.62% |
| Full health | 62.44% |
| **All of full health, four energy, plentiful food and predator near** | **51.56%** |

These rows overlap. They describe where skips occurred, not the probability of skipping conditional on a particular state. The most common failure happened while the agent still had energy to spare. It passed up a chance to build reserves for later.

### What if we changed just one decision?

We forced the action that would have been taken at zero load once. Afterward the agent resumed its normal policy and updated stress from what actually happened. The calculations integrate food uncertainty, injury, predator movement and future decisions over the remaining turns.

| One-time intervention | Fraction of episodes reached | Survival change across all episodes | Survival change when reached |
| --- | ---: | ---: | ---: |
| First action changed by load, any kind | 61.54% | +0.54 pp [+0.50, +0.59] | +0.88 pp [+0.82, +0.95] |
| First skipped food attempt | 55.90% | **+0.51 pp [+0.47, +0.56]** | **+0.91 pp [+0.85, +0.99]** |

The interventions overlap and should not be added together. Restoring the first skipped attempt reduced starvation by 0.55 points and increased injury deaths by 0.04 points across all episodes. Simply comparing agents in dangerous and safe states would miss that tradeoff.

A separate calculation accounts for the entire **1.15-point** survival difference between ordinary memory and always reading zero. For each actual visit, compare the two possible actions assuming zero readout on *all subsequent turns*. Weight this difference by the probability of the visit and sum over states and turns. Skipped attempts contributed 1.01 points, or about 88% of the total. Changes between sheltering and moving contributed 0.15 points. Changes between the two food actions offset about 0.01 points. This attribution depends on the continuation rule. We verified the sum for both causes of death in every seed.

[Decisions by state and seed](decisions.csv) · [Breakdown](breakdown.csv) · [Per-seed diagnosis](diagnosis.csv) · [One-time interventions](interventions.csv) · [Calculation](../../neurorl/forage/meals.py)

## 2. Faster recovery after danger clears

We trained on 96 fresh seeds. In the primary comparison we kept the learned action table identical. Ordinarily the agent loses one unit of stress on a quiet turn, or two following quiet shelter. **Fast recovery** clears all remaining stress when the turn ends without injury and without a nearby predator. A new injury still raises stress. The agent learns no new actions during this intervention.

| Standard world | Ordinary memory | Fast recovery | Change, percentage points [95% interval] |
| --- | ---: | ---: | ---: |
| Survive all 60 turns | 87.80% | 87.98% | **+0.177 [+0.163, +0.191]** |
| At least one skipped attempt | 56.33% | 49.52% | −6.82 [−7.37, −6.27] |
| Starvation | 11.63% | 11.43% | −0.191 [−0.206, −0.177] |
| Injury death | 0.57% | 0.58% | +0.014 [+0.012, +0.017] |
| Successful pairs with different patterns | 50.28% | 50.40% | **+0.116 [+0.018, +0.210]** |
| Successful pairs with distinct, persistent patterns | 5.62% | 5.64% | **+0.017 [−0.014, +0.047]** |

The three planned criteria passed. The survival interval was above zero. The lower interval endpoints for different and persistent patterns were above our chosen tolerances of −1 and −0.5 points. Using alternative category cutoffs, the change in overall diversity was −0.02 points [−0.09, +0.05]. The continuous measure of action-mix differences rose from 0.01500 to 0.01506. **Preservation is the robust conclusion.** The survival gain corresponds to roughly two additional successes per thousand episodes.

### Comparisons and transfer

| Method | Standard survival | Drought | Higher injury risk | Different patterns | Distinct and persistent |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary memory | 87.80% | 53.30% | 86.75% | 50.28% | 5.62% |
| Fast recovery during play | 87.98% | 53.72% | 86.95% | 50.40% | 5.64% |
| Retrain with fast recovery | 87.94% | 53.62% | 86.88% | 50.83% | 5.52% |
| Fast only after reaching scarce food in quiet | 87.84% | 53.40% | 86.79% | 50.39% | 5.61% |
| Train with memory, read zero during play | 88.98% | 55.68% | 87.94% | 50.72% | 5.89% |
| Immediate alarm alone on top of adaptive reward | 88.05% | 54.00% | 86.91% | 53.16% | 5.18% |
| Alarm and calibrated constant caution | 88.34% | 54.45% | 87.27% | 50.61% | 5.54% |
| Survival reward alone | **97.11%** | **78.77%** | **96.45%** | 44.94% | **7.80%** |

Fast recovery during play gained 0.43 points in drought [+0.40, +0.46] and 0.19 points under higher danger [+0.18, +0.21]. Retraining with fast recovery gave a less certain standard-world gain of 0.136 points [−0.004, +0.246]. Reading zero during play still outperformed fast recovery for survival. The survival-only benchmark is especially important. Its lower overall diversity came with much higher survival and more distinct patterns that lasted across both halves. These comparisons use every seed without matching on survival.

## 3. Four other emotion-inspired rules

![Paired changes in survival, different successful patterns and persistent patterns](effects.svg)

We added each signal separately to the agent **trained with fast recovery**. The labels name specific computations, not measurements of human feelings. The learner discovered its own actions. No diversity score entered training.

| Signal | Observed behavior versus retrained fast recovery | Survival | Different patterns | Distinct and persistent |
| --- | --- | ---: | ---: | ---: |
| No added signal | Reference | 87.94% | 50.83% | 5.52% |
| Relief | Shelter or move near a predator rose from 68.96% to 81.71% | 86.59% | 49.30% | 5.42% |
| Frustration | Retrying the same failed food action fell from 75.02% to 44.60% | 86.30% | **57.47%** | 4.84% |
| Curiosity | Moving to the other patch within ten turns rose from 84.95% to 96.02% | 87.38% | 55.50% | 5.42% |
| Liking | Gathering at energy one or two rose from 77.55% to 79.75% | 87.36% | 46.96% | **6.72%** |

**All four reduced survival at the strengths tested.** Frustration increased overall diversity by 6.64 points but reduced persistence by 0.69. Curiosity increased overall diversity by 4.67 points, with a smaller survival loss of 0.56. Alternative cutoffs erased the apparent advantage for frustration and reversed it for curiosity. Liking increased persistence by 1.20 points but narrowed overall variety. Relief increased visits with a predator nearby from 9.98 to 13.86 turns per episode despite more defensive choices. This warrants testing whether the agent is creating opportunities to earn relief.

[Exact reward terms and predictions](../../docs/recovery.md) · [All means](means.csv) · [All contrasts](contrasts.csv) · [Training and evaluation code](../../neurorl/forage/recovery.py)

## 4. What if food is available while the predator is still there?

We used another 96 fresh seeds. The candidate rule applies in a food-rich patch, with at most four energy and at least two health. When it applies, the agent consults the action values for zero recent stress **for one decision**. It still sees the predator. It keeps updating its real stress history. We never force it to eat. This is a rule suggested by the earlier diagnosis, so the results are exploratory.

| When to ignore past stress | Standard survival | Drought | Injury deaths in standard world | Different patterns | Distinct and persistent |
| --- | ---: | ---: | ---: | ---: | ---: |
| Never, use fast recovery alone | 88.38% | 54.35% | 0.557% | 48.94% | 5.78% |
| Only when a predator is near at a qualifying patch | **88.98%** | **55.55%** | **0.556%** | 48.81% | 5.96% |
| Only in quiet at a qualifying patch | 88.52% | 54.61% | 0.560% | 48.93% | 5.81% |
| Both cases at qualifying patches | 89.11% | 55.82% | 0.560% | 48.80% | 5.99% |
| Always read zero | 89.28% | 56.15% | 0.634% | 49.15% | 6.09% |

The predator-present rule changed only **1.05% of live choices** and restored 0.60 feeding attempts per episode. Its survival gain versus fast recovery alone was +0.59 points [+0.53, +0.66], with no clear change in injury deaths. It gained 1.20 points in drought and 0.58 under increased danger. Overall diversity changed by −0.13 points [−0.26, +0.03], and distinct persistent patterns increased by 0.18 points [+0.13, +0.22]. The alternative category definition showed a 0.70-point diversity decline, still inside the original one-point tolerance.

The follow-up also reproduced the smaller gain from fast recovery alone, +0.17 points over ordinary memory. This is a second seed sample in the same environment. The next challenge is to learn when the agent can afford the risk on unfamiliar maps.

[Follow-up means](window/means.csv) · [Intervals](window/contrasts.csv) · [Policies](window/policies.csv) · [Code](../../neurorl/forage/window.py)

## Reading and reproducing the results

Survival and behavioral rates use exact probability propagation over 60 turns. To measure diversity, we simulated **4,718,592 paths in the recovery study and 2,359,296 in the follow-up**, reusing random draws within each seed. From each start, we compare successful paths from one deterministic policy. We classify the mix of hunting versus gathering and sheltering versus moving. Persistence requires both paths to keep their own distinct category over both 30-turn halves. Movement can also serve food seeking. These measures describe patterns and cannot prove deliberate planning. See [original definitions](../../docs/strategies.md).

We average within each policy and across eight starts, then resample paired training seeds 4,000 times for two-sided 95% intervals. No multiplicity adjustment was made for exploratory comparisons. All changes use unrounded numbers. CSV rates are fractions. A zero skip rate for an agent without memory follows by definition because it cannot disagree with its own zero readout.

Run `python -B -m neurorl recovery --replay` from the repository root with the [RL dependencies](../../requirements-rl.txt). Omit `--replay` to retrain the two new studies. The diagnosis uses the archived policies of the timing study in either case.

- Main study · [policies](policies.csv) · [exact scores](scores.csv) · [simulated paths summarized by seed](paths.csv)
- Follow-up · [exact scores](window/scores.csv) · [simulated paths summarized by seed](window/paths.csv)
- Decisions are text strings. Codes 0–3 mean gather, hunt, shelter and move. The [144 physical states](../../data/forage/observations.json) repeat for load levels 0–3. Frustration has three such blocks for no failure, failed gathering and failed hunting. Curiosity has two blocks for before and after the first move.
