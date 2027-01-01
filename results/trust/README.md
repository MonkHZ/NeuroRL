# When should the agent trust its escape forecast?

[Home](../../README.md) · [Plan before training](https://github.com/MonkHZ/NeuroRL/blob/4a7f09c3ad714c85c003d2d92522811c1c45dc05/docs/trust.md) · [Google Colab notebook](../../notebooks/NeuroRL-Trust.ipynb) · [Next experiments](../../docs/roadmap.md)

**The agent learned to use hunger, recent danger and time since escape. None of the four planned comparisons showed improved survival with both diversity measures preserved.** It preserved both diversity measures against the split policy and lost 0.047 percentage points of survival. Against joint choice it gained 1.72 points of survival and lost 3.57 points of variety.

An exploratory replay found a small gain when the agent could only **cancel** an escape. A rule that accepted every cancellation proposed by the forecast performed at least as well as the learned rule. The evidence favors testing that restriction on fresh training seeds.

![Changes in survival and variety relative to keeping escape timing separate, with the planned study above three exploratory cancellation rules](comparison.svg)

## What the agent learned

A predator can follow the forager over a ridge or through the woods. Both crossings cost time and energy. The ridge offers better food prospects and greater injury risk. A [learned filter](../confidence/) estimates which route is likely to clear danger. It sees outcomes of its own nonfatal escape attempts. It never sees which route really works or when that changes.

Suppose the forager would gather food, but a recent successful crossing makes the ridge look particularly promising. Should it leave the meal? We tested three ways to decide.

- **Split** decides whether to flee without route evidence. If it chooses to flee, the forecast helps choose where to go.
- **Joint** uses the forecast to compare both crossings with gathering, hunting and shelter. It can initiate an escape or cancel one.
- **Learned timing** starts from split. When joint proposes a different action, a learned rule predicts which proposal is better for survival. Positive predicted gains trigger the change. Otherwise the agent keeps the split action.

The three share action values, a stress regulator, a route predictor and the [same adaptive reward](../../docs/rewards.md). We measured the value of using a forecast for a decision. We did not change how the forecast estimates route reliability.

### Training on Google Colab

For each of 96 new seeds, we fit the foraging policy, learned stress resets and the previous route filter on fresh training samples. We then ran 8,192 split-policy episodes per seed. At each disagreement a copy tried the joint action once, returned to the split rule and experienced the same underlying random events as the original trajectory. Each copy updated its own physical state and beliefs. A win meant the copy alone survived 60 turns (+1), a loss meant the original alone survived (−1) and a tie scored zero.

This produced **1,792,961 paired decisions**. In training, starting an extra crossing saved 23,158 lives and cost 37,731. Cancelling saved 1,124 and cost 957. The model learned separate rules for these directions using regularized linear regression with categorical inputs.

| Input | What enters the timing decision |
| --- | --- |
| Confidence | Higher predicted chance of clearing danger, below 60%, 60% to below 70%, or at least 70% |
| Hunger | Remaining energy from one to six units |
| Recent danger | Predator nearby on 0, 1–2 or 3–4 of the previous four turns |
| Time since escape | No prior success, 1–3 turns, 4–9 turns or at least 10 turns since a crossing cleared a nearby predator |

These rules predict **survival gain** from using the forecast. Rewards contain no diversity bonus. The simulator copies exist only during training. At test time each agent pays for every attempt. Training estimates the effect of a one-time override followed by split behavior. The deployed agent can override repeatedly. Limited observations, additive effects and this difference in later behavior may all matter.

## Planned results

Each trained policy faced the same physical starts, initial routes, switches and random events as the others. In the two primary environments the favored route changed twice without warning. Clearance chances were 94% versus 6% and 75% versus 25%. We averaged these worlds equally within seed. The two extra settings had stable noisy routes or four changes on reliable routes. The full experiment ran **12,976,128 episodes** across 11 policies per seed.

| Rule | Survival | Different successful patterns | Persistent differences | Favored route chosen |
| --- | ---: | ---: | ---: | ---: |
| **Learned timing, all inputs** | **85.14%** | **42.65%** | **4.59%** | **61.51%** |
| Always split | 85.19% | 42.54% | 4.61% | 61.24% |
| Always joint | 83.42% | 46.23% | 4.78% | 64.10% |
| Learn from confidence and proposal direction alone | 85.20% | 42.73% | 4.61% | 61.28% |
| Adaptive reward without route evidence | 85.28% | 42.19% | 4.70% | 51.08% |
| Fixed reward weights | 93.33% | 34.86% | 5.04% | 50.79% |
| Survival reward alone | 94.76% | 28.42% | 3.83% | 47.70% |

**Variety** is the chance that two surviving paths from the same policy, physical start and initial favored route differ in their food and defense patterns. **Persistent differences** require each path to keep its own distinct pattern across both halves. Both percentages use all successful pairs as the denominator. Ridge and woods count as the same movement action. The categories summarize observed behavior, which also reflects chance events and who survives.

### Did it improve survival and keep diversity?

All entries are percentage-point differences for learned timing minus the comparison. Brackets give 98.75% paired bootstrap intervals from 6,000 resamples of the 96 training seeds, adjusting for four comparisons. The lower limits must exceed 0 for survival, −1 point for variety and −0.5 points for persistent differences. All three conditions must hold together.

| Comparison | Survival | Variety | Persistent differences | Failed condition |
| --- | ---: | ---: | ---: | --- |
| Split | −0.047 [−0.076, −0.019] | +0.117 [−0.199, +0.449] | −0.024 [−0.068, +0.019] | Survival |
| Joint | +1.720 [+1.479, +1.961] | −3.573 [−5.426, −1.725] | −0.187 [−0.448, +0.066] | Variety |
| Confidence alone | −0.062 [−0.092, −0.033] | −0.079 [−0.348, +0.191] | −0.024 [−0.065, +0.014] | Survival |
| No route evidence | −0.138 [−0.236, −0.045] | +0.462 [−0.282, +1.238] | −0.109 [−0.231, +0.002] | Survival |

Compared with split, alternate category boundaries showed a small increase in variety (+0.35 points), while the difference in squared action-share distance was uncertain. Compared with joint, both alternate categories (−3.00 points) and continuous distance showed less variety. Pairs with different dominant crossing choices increased by 1.01 points against joint. That narrower measure describes route preferences.

| Environment | Learned survival | Survival vs split | Variety vs split | Survival vs joint | Variety vs joint |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two changes, 94% | 85.28% | −0.034 | +0.139 | +1.823 | −4.123 |
| Two changes, 75% | 84.99% | −0.060 | +0.094 | +1.617 | −3.024 |
| Stable, 75% | 85.15% | −0.008 | +0.079 | +1.549 | −3.183 |
| Four changes, 94% | 84.87% | −0.069 | −0.025 | +1.691 | −3.546 |

## Did each input change decisions?

We evaluated every learned rule on the same 1,799,243 disputed decisions encountered by the full agent in the two primary worlds. We then let each rule control its own episodes to measure survival and diversity. Each reduced rule was trained separately on the same paired outcomes.

| Input omitted from learned rule | Decisions changed on identical histories | Own survival | Own variety | Own persistence |
| --- | ---: | ---: | ---: | ---: |
| Hunger | 4.10% | 85.140% | 42.719% | 4.614% |
| Recent danger | 3.05% | 85.156% | 42.532% | 4.577% |
| Time since successful escape | 4.12% | 85.168% | 42.532% | 4.585% |
| Confidence magnitude | 2.82% | 85.144% | 42.645% | 4.590% |
| No omissions | — | 85.139% | 42.652% | 4.589% |

None of the three context inputs showed a survival benefit in this comparison. Omitting time since escape gave the largest numerical gain, 0.029 points. These are descriptive checks. Removing an input from the rule still allows correlated information through the proposals, stress and route forecast.

**When did the agent listen?** The full rule accepted 6.06% of proposals to start an escape and 65.53% of proposals to cancel one. Additional escapes were much more common proposals. Out of 1,763,058 proposed starts it accepted 106,862. Out of 36,185 proposed cancellations it accepted 23,711.

- At four energy units, it accepted 1.15% of additional escapes. At six units, 24.18%. The relationship was uneven across energy levels.
- After three or four recent turns near danger, it accepted 8.82% of extra escapes, versus 3.85% after none.
- Within three turns of a successful escape, it accepted 4.08% of extra escapes. After at least ten turns it accepted 6.21%. With no prior success, it accepted 9.25%.

These are percentages within the situations the agent reached. Other inputs and opportunity frequencies can differ across groups.

## Where did the survival difference arise?

This exploratory breakdown groups the 786,432 paired primary episodes by the **first** action that differed between the learned and split policies. Their actions matched throughout 674,099 episodes. The table counts every later consequence of the policies. It does not isolate the effect of a single move.

| How learned timing first differed from split | Episodes | Only learned survived | Only split survived | Net lives |
| --- | ---: | ---: | ---: | ---: |
| Left a gathering opportunity | 35,298 | 604 | 861 | −257 |
| Left a hunting opportunity | 2,146 | 153 | 161 | −8 |
| Crossed instead of sheltering | 55,550 | 1,109 | 1,308 | −199 |
| Cancelled a crossing to gather | 9,979 | 171 | 111 | +60 |
| Cancelled a crossing to hunt | 3,843 | 303 | 266 | +37 |
| Cancelled a crossing to shelter | 5,517 | 184 | 185 | −1 |

The learned agent suffered **346 additional starvation deaths and 22 additional lethal injuries**. New crossings accounted for a net loss of 464 survivors across the first three groups. Cancellations accounted for a gain of 96 across the others. This prompted a separate test.

## Exploratory replay with cancellations only

We [recorded the follow-up](https://github.com/MonkHZ/NeuroRL/blob/eb85d9244ce3a3de997652a78e1c4fce714aa747/docs/trust-veto.md) before running it. We reused the 96 trained policies and generated fresh held-out events for both primary worlds. A veto can cancel a crossing only when joint recommends staying and split would cross. It cannot initiate an escape. The agent still chooses a route using the forecast when it crosses.

| Rule on fresh episodes | Survival | Variety | Persistent differences | Survival change vs split, points |
| --- | ---: | ---: | ---: | ---: |
| Split | 85.180% | 42.758% | 4.616% | — |
| Learned veto | 85.199% | 42.879% | 4.617% | +0.0187 [+0.0063, +0.0325] |
| Confidence-only veto | 85.202% | 42.881% | 4.614% | +0.0215 [+0.0079, +0.0370] |
| Accept every proposed cancellation | 85.206% | 42.953% | 4.620% | +0.0256 [+0.0083, +0.0435] |
| No route evidence | 85.307% | 42.372% | 4.719% | — |

The learned veto added about **two survivors per 10,000 episodes** relative to split. Its variety difference was +0.121 points [+0.035, +0.218] and persistent differences changed by +0.0002 points [−0.0145, +0.0154]. Both stayed within the planned tolerances. Accepting every proposed cancellation reached a slightly higher survival estimate. The learned veto's survival difference from that simple rule was −0.0069 points [−0.0170, +0.0027]. The adaptive agent without route evidence still survived more often than the learned veto.

Intervals in this section are descriptive. We chose the intervention after examining the main results and reused the same trained policies. The [subsequent replication](../meals/) specified the simple veto in advance and repeated the test on 128 fresh training seeds.

## Reproduction and data

To repeat training, run [NeuroRL-Trust.ipynb](../../notebooks/NeuroRL-Trust.ipynb) on a Google Colab CPU. It exports [policies.csv](policies.csv) and [runtime.json](runtime.json). The receipt records the training source hash and runtime. Each policy row includes the paired outcome counts and the learned decisions for all 432 combinations of proposal direction and context. [Training code](../../neurorl/forage/trust_train.py) · [Notebook builder](../../tools/build_trust_notebook.py)

To replay the saved fits locally from the repository root with Python 3.11 or later, run the following commands.

```powershell
python -m pip install -r requirements-rl.txt
python -B -m neurorl.forage.trust
python -B -m neurorl.forage.trust_veto
python -B tools/plot_trust.py
python -B -m unittest discover -s tests
```

- [Primary evaluator](../../neurorl/forage/trust.py) · [Scores by seed](scores.csv) · [Means](summary.csv) · [Paired contrasts](contrasts.csv) · [Decision criteria](decisions.csv)
- [Training counts](training.csv) · [Usage by feature](usage.csv) · [Different decisions on common histories](disagreements.csv) · [First differing actions](paired.csv)
- [Veto evaluator](../../neurorl/forage/trust_veto.py) · [Veto scores](veto_scores.csv) · [Veto means](veto_summary.csv) · [Veto contrasts](veto_contrasts.csv)

CSV rates and probability differences are fractions. Crossing, feeding, proposal and override counts in scores are per episode. Skipped and restored opportunities compare the chosen action with the split proposal at the same decision. They count attempts, regardless of finding food. The usage table counts the same opportunities separately under each feature, so sum within one feature only. The raw number of simulated lives does not replace the training seed as the unit of replication.
