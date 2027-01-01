# When should the forager run, and which route should it take?

[Home](../../README.md) · [Plan committed before training](https://github.com/MonkHZ/NeuroRL/blob/3297426a7a1cb45eab6c6e9bae54e645cc2fa96c/docs/confidence.md) · [Training notebook](../../notebooks/NeuroRL-Confidence.ipynb) · [Roadmap](../../docs/roadmap.md)

**Separating the decisions saved lives but lost diversity.** With the full history, survival rose from 83.71% to 85.42%. Successful pairs with different strategies fell from 43.46% to 37.74%. The forager that ignored route history survived 85.51% of the time.

**Longer memory helped a little once the decisions were separate.** It added about two survivors per 10,000 episodes over a split agent that remembered only its latest outcome and its age. This comparison met the planned diversity tolerances. The effect was small relative to the cost of using route information to decide when to flee.

![Changes in survival and diversity, with predicted and observed reversal rates after a failure on noisy routes](comparison.svg)

## What changed in the agent?

The forager can gather, hunt, shelter, cross a ridge with better food prospects or take the less exposed woods. Each crossing costs one turn and one energy unit. If a predator is near, a successful escape supports the chosen crossing. A failure supports the other one. Only a surviving agent receives this feedback. Neither the better crossing nor its reliability is visible.

Each seed trained one set of pooled action values and a rule for keeping or clearing stress. All six new variants share these values, stress rule and rewards. They use two ways of acting on a forecast.

- **Joint decision** adjusts the values of both crossings near a predator and then compares all five options. Confidence in a promising route can make the agent leave a feeding opportunity.
- **Split decision** first chooses an action using the pooled values alone. Only if a crossing was already chosen near danger does the forecast decide which one. The agent can still choose a different route, changing later food and danger. Equal initial rules do not imply equal lifetime escape counts.

The three memories use the same learned parameters. The shortest keeps one outcome and its age. A three-attempt vote averages up to three observed directions, with decay from the most recent attempt. The full filter carries four probabilities forward, one for each combination of favored route and reliability level. Elapsed turns weaken old evidence. A run of consistent observations can raise confidence that this episode has reliable feedback. These are beliefs about the environment. The [adaptive reward and stress costs](../../docs/rewards.md) stay fixed across the six agents.

## Survival and successful strategies

Primary results average two environments equally within each of 96 fresh training seeds. In both, routes reverse twice without warning during 60 turns. One has 94% versus 6% clearance chances, the other 75% versus 25%. The same starting conditions, switch times and random draws apply to every agent in a comparison.

| Memory or reward | Decision | Survival | Different patterns | Persistent differences | Better crossing chosen |
| --- | --- | ---: | ---: | ---: | ---: |
| No route evidence | Pooled | 85.51% | 37.05% | 4.19% | 50.91% |
| Latest outcome and age | Joint | 83.36% | 44.88% | 4.61% | 64.34% |
| Latest outcome and age | Split | 85.40% | 37.86% | 4.19% | 61.43% |
| Three-attempt vote | Joint | 84.21% | 40.63% | 4.31% | 55.93% |
| Three-attempt vote | Split | 85.31% | 37.51% | 4.16% | 54.05% |
| Full history | Joint | 83.71% | 43.46% | 4.59% | 63.95% |
| **Full history** | **Split** | **85.42%** | **37.74%** | **4.19%** | **60.95%** |
| Previous action learner | Unrestricted | 84.40% | 46.61% | 4.74% | 64.13% |
| Previous recommendation | Restricted | 85.22% | 38.13% | 4.17% | 61.08% |
| Fixed weights | Pooled | 93.25% | 35.63% | 5.18% | 50.76% |
| Survival reward alone | Pooled | 94.75% | 29.10% | 3.92% | 47.70% |

**How to read diversity.** Compare two surviving paths from the same policy, physical start and initially favored route. A pattern describes how often the agent hunts versus gathers and shelters versus moves. Both crossings count as movement. Persistent differences require two different patterns, each repeated in both halves of its own episode. The denominator for both measures is all successful pairs. These scores capture variation in behavior among survivors. They cannot establish that a policy intended multiple plans. Chance events and differences in which paths survive also affect the scores.

### Which comparisons passed?

Changes below are **full history, split decision minus the named comparison**, in percentage points. Brackets give two-sided 98.33% paired percentile intervals from 6,000 resamples of training seeds, adjusted for the three comparisons. To pass, the three lower limits must exceed 0, −1 and −0.5 points respectively. A small measurable loss of variety can fall inside the planned tolerance.

| Comparison | Survival | Different patterns | Persistent differences | Outcome |
| --- | ---: | ---: | ---: | --- |
| Full history, joint | +1.710 [+1.477, +1.948] | −5.72 [−7.57, −3.89] | −0.400 [−0.672, −0.124] | Failed both diversity criteria |
| Latest outcome and age, split | +0.0224 [+0.0028, +0.0425] | −0.123 [−0.181, −0.067] | +0.0025 [−0.0164, +0.0230] | Passed all three, small effect |
| No route evidence | −0.083 [−0.162, −0.003] | +0.69 [+0.03, +1.32] | −0.001 [−0.089, +0.084] | Failed survival |

**Where the gain came from.** Splitting reduced attempted escapes near danger from 7.57 to 6.35 per episode. Starvation fell by 1.594 points and lethal injury fell by 0.116 points. The split agent chose the favored route less often on attempts. Its advantage came mainly from avoiding starvation. The previous action learner showed the same tradeoff on these fresh seeds. Restricting its recommendations raised survival by 0.815 points and cost 8.48 points of variety.

**Was variety just a matter of definitions?** Changing category cutoffs still gave a 4.22-point loss versus joint. Mean squared distance between action shares fell from 0.01516 to 0.01440. In contrast, the chances of two survivors having different dominant routes rose by 1.43 points. This last measure distinguishes ridge, woods, ties and no movement. It asks a narrower question about routes. The full split agent also showed 0.69 points more variety than the agent without evidence, with nearly identical persistence and slightly lower survival.

### Did the environment matter?

These descriptive comparisons use the same frozen policies. The stable and four-switch settings provide additional checks. Changes are percentage points.

| Better route clearance and changes | Full split survival | Survival vs joint | Variety vs joint | Persistence vs joint | Survival vs no evidence |
| --- | ---: | ---: | ---: | ---: | ---: |
| 94%, twice | 85.52% | +1.75 | −6.48 | −0.48 | +0.09 |
| 75%, twice | 85.33% | +1.67 | −4.97 | −0.33 | −0.26 |
| 75%, stable | 85.44% | +1.61 | −5.02 | −0.40 | −0.10 |
| 94%, four times | 85.39% | +1.82 | −5.82 | −0.45 | −0.05 |

The split agent lost variety relative to joint in all four environments. Its small survival gain over the latest-outcome split agent came mainly from the noisy two-change setting (+0.050 points). The corresponding difference on the more reliable two-change routes was −0.005 points.

## Can the agent tell bad luck from a change?

In separate, identical observation streams for all estimators, we monitored the same crossing at random times. We selected failures after an observed success when the crossing really was favorable at that earlier success. Of 493,525 qualifying failures, 275,743 followed a net reversal and 217,782 were unlucky. Two reversals leave the identity unchanged. Only scoring used these labels. The agents did not see these diagnostic sequences during play.

A **Brier score** is the average squared probability error, so smaller is better. **AUC** measures how often a true change gets a higher probability than an unlucky failure, with half credit for ties. Decisions call a change when probability exceeds 50%. Rates below average seeds and the two settings equally.

| Evidence after a failure | Brier score | AUC | Unlucky failures called changes | Real changes missed |
| --- | ---: | ---: | ---: | ---: |
| Failure alone | 0.3124 | 0.500 | 100% | 0% |
| Previous success, elapsed time and failure | 0.2219 | **0.785** | 100% | 0% |
| Full observation history | 0.2249 | 0.672 | **79.57%** | 7.17% |

Full history improved ranking over a failure alone. The simpler success–failure pair ranked changes better than full history by 0.1135 AUC [0.1102, 0.1168]. Its estimated probabilities were always above 50% after this specific sequence, so good ranking did not translate to useful decisions at that threshold. The pair comparison applies only to this diagnostic. It was never used as a policy during play.

**A clue for the next test.** In an exploratory breakdown on the noisy routes, only 13.4% of selected failures one or two turns after success were reversals. The full model assigned an average 53.1%. After eleven or more turns the actual rate was 81.8% and the estimate was 76.5%. The plot pools events within each gap. These selected cases require a truly favorable previous crossing, a fact unavailable to a playing agent. The training simulator also allows changes on any turn, while the test schedules have limited windows. Both differences matter when interpreting these probabilities.

**During play**, the split filter's mean squared error on actual nonfatal escapes was 0.2357, slightly worse than 0.2346 using the latest observation and age. The three-attempt vote scored 0.2471. Lower error in the separate failure diagnostic did not carry over consistently. Each playing agent chooses which outcomes it sees, unlike the common diagnostic streams.

## Training and reproduction

Google Colab trained 96 independent sets of values and confidence models on a CPU. Each used 138,240 sampled transitions and 512 separate sparse sequences of 60 turns. Across seeds the confidence models saw 591,077 outcomes. A hidden Markov model learned a reversal probability of 3.96% per turn and clearance rates of 68.1% and 94.8%, with 60.4% weight on the higher rate on average. Training used 3.5%, 72%, 96% and 50%. The 16 estimation iterations recovered the ordering but left bias. The assumed two complementary routes and two reliability levels were specified by design.

We applied each predicted clearance probability to the learned crossing value. The adjustment is the probability change from 0.5 times the discounted difference in continuation value between quiet and threatened outcomes, weighted by surviving the move. This approximation keeps later values fixed. There is no long-term planning over future information. Changing how evidence enters the decision is a designed intervention. The split itself was not learned.

1. To retrain, upload [NeuroRL-Confidence.ipynb](../../notebooks/NeuroRL-Confidence.ipynb) to Google Colab and run all cells on CPU. It exports the two files [policies.csv](policies.csv) and [runtime.json](runtime.json). For an independent run, retain them in a separate checkout under `results/confidence/`. [Training source](../../neurorl/forage/confidence_train.py) · [Notebook builder](../../tools/build_confidence_notebook.py)
2. To replay the saved policies, run the following from the repository root with Python 3.11 or later. The local [evaluator](../../neurorl/forage/confidence.py) performs no fitting. The 11 policies per seed and four settings account for **12,976,128 simulated episodes**, plus 393,216 separate diagnostic sequences. The unit of replication is the training seed.

```powershell
python -m pip install -r requirements-rl.txt
python -B -m neurorl.forage.confidence
python -B tools/plot_confidence.py
python -B -m unittest discover -s tests
```

[Scores by seed](scores.csv) · [Means](summary.csv) · [Paired differences](contrasts.csv) · [Decision checks](decisions.csv) · [Failure scores](diagnostic.csv) · [Diagnostic means](diagnostic_summary.csv) · [Diagnostic differences](diagnostic_contrasts.csv) · [Time gaps](gaps.csv)

In the CSVs, rates and probability differences are fractions. `stable` as a metric denotes persistent differences. `stable` as a world means no changes. `switch` and `noisy` are the primary settings. `frequent` has four changes. The diagnostic summary reports mean event counts per seed. The [roadmap](../../docs/roadmap.md) proposes testing a confidence threshold learned on separate validation episodes.
