# Route history at comparable survival

[Home](../../README.md) · [Plan](../../docs/history-match.md) · [Validation lock](https://github.com/MonkHZ/NeuroRL/commit/23e32521e04c5da3676814688071c4fa41a386a6) · [Independent replication plan](../../docs/history-repeat.md) · [Roadmap](../../docs/roadmap.md)

## Independent replication with 512 fresh fits

**Survival matched. We found no clear increase in overall successful variety, and a small drop in persistent differences.** The full learner varied its food choices more. Its defense patterns and dominant escape routes varied less.

We compare two surviving paths from the same trained policy, physical start and initially favored route. Successful variety is the probability that they differ in their food or defense category. A persistent difference requires both paths to retain their own distinct category across both 30-turn halves. A percentage point is abbreviated pp.

We ran this [separate test](../../docs/history-repeat.md) after the first survival interval narrowly missed the match. We froze the same rules, margin and measures. The 512 new policy sets each faced 16,384 test lives per arm. The main comparison paired 8,388,608 lives. We used 12,000 paired bootstrap draws of training seeds, with no pooling across studies.

| Outcome | History | Context at +40 | History minus context, 95% interval |
| --- | ---: | ---: | ---: |
| Survival | 85.5996% | 85.5823% | +1.72 lives per 10,000 [+0.58, +2.88] |
| Successful variety | 40.1170% | 40.1064% | +0.011 pp [−0.074, +0.095] |
| Persistent differences | 4.3344% | 4.3633% | −0.029 pp [−0.043, −0.015] |

The survival difference is small enough to meet the prespecified ±3 margin even though its interval also excludes zero. This is a match in the average across settings. It does not imply identical outcomes for each agent, setting or training seed. The variety interval allows small effects in either direction.

![Independent replication comparing history against selected context](repeat/comparison.svg)

### Did different survivors explain the result?

There were **7,112,428 lives that both policies survived**. Only history survived in 68,184 cases and only context survived in 66,739. Among the common survivors, the variety difference was −0.009 pp [−0.092, +0.074] and the persistent difference was −0.030 pp [−0.043, −0.016]. Holding the surviving episodes fixed left the conclusion unchanged.

### Which parts of a strategy changed?

| Pairwise measure | History | Context | Difference in pp, 95% interval |
| --- | ---: | ---: | ---: |
| Food pattern | 17.555% | 17.366% | +0.189 [+0.135, +0.241] |
| Defense pattern | 27.527% | 27.669% | −0.141 [−0.221, −0.060] |
| Dominant route | 16.941% | 18.211% | −1.271 [−1.786, −0.765] |

A pair can differ on both food and defense, so the two effects do not add up to the overall difference. The main measure counts both routes as movement. The separate route measure distinguishes which route was used more, equal use and no moves.

The answer also depends on the definition of variety. The [main categories](../../neurorl/forage/strategies.py) split the share of hunts among food attempts at 10% and 40%, and the share of shelter among defensive actions around one third and two thirds. Moving those cutoffs to 5% and 30%, and one quarter and three quarters, gave **+0.260 pp** [+0.208, +0.311]. With no category boundaries, mean squared distance between action shares rose by **0.000046** [+0.000032, +0.000061]. These small increases show more variation on some measures. Neither establishes a larger set of lasting strategies.

### How much does the context cutoff matter?

| Minimum predicted gain for context | Survival difference per 10,000 | Variety difference, pp | Persistent difference, pp |
| --- | ---: | ---: | ---: |
| +0.40 pp, selected | +1.72 [+0.58, +2.88] | +0.011 [−0.074, +0.095] | −0.029 [−0.043, −0.015] |
| −0.40 pp, permissive | +2.78 [+1.67, +3.90] | −0.207 [−0.292, −0.123] | +0.001 [−0.013, +0.014] |
| Zero, original | −3.75 [−4.54, −2.96] | +0.176 [+0.130, +0.220] | +0.005 [−0.003, +0.014] |

History accepted 51.60% of disputed proposals on average. Selected context accepted 18.10%, permissive context 82.51% and unadjusted context 52.19%. The original context policy had the highest survival. History's variety advantage over that policy came with lower survival. The two sensitivity comparisons both failed the survival criterion.

### Where did survival change?

The favored route clears with probability 94% in clear conditions and 70% in noisy conditions. The safer route flips with probability 0.5% per turn under slow reversals or 14% under fast reversals. In changing settings both parameters switch to their opposite values at an unannounced turn from 21 through 40. The labels below describe the initial conditions. The table reports history minus selected context. Intervals for individual settings are descriptive.

| Conditions | Initial test, lives per 10,000 | Replication, lives per 10,000 | Replication variety, pp |
| --- | ---: | ---: | ---: |
| Steady, clear, slow | +13.28 [+9.00, +17.65] | +13.37 [+10.69, +16.06] | +0.075 [−0.088, +0.238] |
| Steady, clear, fast | +1.53 [−2.37, +5.37] | −1.56 [−4.19, +1.00] | +0.034 [−0.064, +0.130] |
| Steady, noisy, slow | −1.27 [−4.93, +2.29] | +0.25 [−2.24, +2.66] | −0.007 [−0.094, +0.079] |
| Steady, noisy, fast | −2.57 [−6.28, +1.17] | −5.31 [−7.90, −2.75] | −0.018 [−0.104, +0.068] |
| Changing, clear, slow | −0.20 [−4.40, +4.09] | +4.83 [+2.12, +7.60] | +0.008 [−0.103, +0.115] |
| Changing, clear, fast | −1.81 [−5.37, +1.86] | +0.14 [−2.40, +2.71] | −0.034 [−0.127, +0.059] |
| Changing, noisy, slow | −2.11 [−5.90, +1.65] | −1.37 [−3.82, +1.10] | +0.049 [−0.040, +0.137] |
| Changing, noisy, fast | +3.79 [+0.15, +7.43] | +3.44 [+0.74, +6.11] | −0.023 [−0.135, +0.085] |

History helped most where the safer route was reliable and changed rarely. In the replication it cost lives when route outcomes were noisy and the safer route reversed often. In all eight settings the variety interval included zero. Comparing across the two studies requires care. Individual training seeds varied considerably, with a standard deviation of about 11.7 pp in the history policy's successful variety in each run. The paired differences within a run are much more precise than the absolute levels.

This two-route simulation tests extra history inputs under the same reward and proposal mechanism. It cannot establish an advantage over survival-only rewards, generalization to unseen maps or a benefit from changing the reward itself. The [next test](../../docs/roadmap.md) should separate when to use history from what opportunities the environment offers.

## How we chose the comparison

Both agents get the same forecast proposal when they would escape. It can switch routes or cancel the escape. Both see the proposed actions, energy, health, food abundance, patch, stress and stage of life. History adds forecast confidence, estimated reliability, the count and recency of observations and agreement of the two most recent signals. Context still sees what the forecast recommends. This isolates the extra inputs at the decision to accept advice. The adaptive reward is the same in both.

The [original trainer](../../docs/history.md) learns the change in survival probability from accepting each proposal. We kept history at a cutoff of zero and tried 15 cutoffs for context on 96 separate validation seeds, using survival alone. Across 786,432 lives per cutoff, 673,933 survived with history, 673,876 with context at +40 basis points, and 673,851 at −40. The [closest cutoff](selection.csv) requires a predicted improvement above **0.40 percentage points** before acting. The negative cutoff accepts a predicted loss smaller than 0.40 points. We committed the selection before the test replay. The purpose was to match survival, so this comparison does not represent the best available survival for context.

The initial test used 3,145,728 paired lives per policy in eight settings. We resampled the 192 training seeds together across all arms and settings 12,000 times. The primary comparison required the **entire** 95% survival interval to fall within ±3 lives per 10,000 and the lower 95% variety bound to exceed zero. The rest of the comparisons are descriptive.

## Initial test with 192 independent fits

**The initial test was inconclusive.** The estimated survival rates were close, but the 95% interval for their difference extended beyond the prespecified margin. We also could not distinguish the overall difference in successful strategies from zero. Both requirements failed. These results motivated a separate replication with unchanged cutoffs.

| Policy | Survival | Successful variety | Persistent differences |
| --- | ---: | ---: | ---: |
| History | 85.7633% | 38.5163% | 4.0714% |
| Selected context | 85.7500% | 38.4407% | 4.0809% |
| Difference | +1.33 lives per 10,000 | +0.076 pp | −0.009 pp |
| 95% interval | [−0.50, +3.17] | [−0.041, +0.196] | [−0.028, +0.009] |

![History versus selected context for the first 192 independent fits](comparison.svg)

## What changed in the first test?

- **Who survived?** Both agents survived 2,673,769 of the same lives. Another 24,112 survived only under history and 23,694 only under context. Restricting both policies to the shared survivors gave a variety difference of +0.064 pp [−0.052, +0.182] and a persistent difference of −0.010 pp [−0.028, +0.008]. This check conditions on both outcomes.
- **Which choices varied?** Food patterns differed more with history (+0.217 pp), while defense showed no clear gain (−0.093 pp). Dominant routes differed less (−1.393 pp). Moving the category boundaries raised the estimated overall effect to +0.210 pp [+0.143, +0.279]. The mean squared distance between action shares rose by 0.000042 [0.000022, 0.000063]. There is evidence of changes in behavior, but broad claims depend on how a strategy is defined.
- **Did changing conditions matter?** Across the four changing settings the survival interval fit the margin (−0.08 lives per 10,000 [−2.37, +2.21]), while the variety interval still included zero (+0.070 pp [−0.047, +0.189]). The largest survival gain came when routes stayed reliable and rarely reversed.

### Other policies on the same lives

Differences below are history minus each comparator. Each interval is a separate 95% estimate. The controls do not determine the primary result.

| Comparator | Survival per 10,000 | Successful variety, pp | Persistent differences, pp |
| --- | ---: | ---: | ---: |
| Context, −40 | +1.18 [−0.71, +3.04] | −0.225 [−0.360, −0.094] | −0.007 [−0.028, +0.014] |
| Context, zero | −3.89 [−5.26, −2.56] | +0.187 [+0.113, +0.263] | −0.003 [−0.018, +0.012] |
| Context plus confidence, +30 | −0.21 [−1.77, +1.29] | +0.023 [−0.054, +0.102] | −0.007 [−0.022, +0.008] |
| Context plus confidence, zero | −2.29 [−3.56, −1.07] | +0.037 [−0.008, +0.082] | −0.013 [−0.024, −0.001] |
| Random by action pair | +2.68 [+0.96, +4.43] | −0.029 [−0.078, +0.019] | −0.011 [−0.024, +0.002] |
| Always follow | +15.01 [+12.79, +17.15] | −0.967 [−1.196, −0.740] | −0.029 [−0.061, +0.005] |
| Always ignore | +13.12 [+10.09, +16.14] | −0.060 [−0.211, +0.093] | −0.031 [−0.055, −0.007] |

With its original threshold, context again survived more often but showed less variety, as in the [previous study](../history/). Context plus confidence at +30 was the only pooled control to pass the first test's survival match. Its variety and persistence were indistinguishable from full history at this precision.

### Can randomized decisions explain the variety?

For every seed we measured how often history followed each proposed change on separate calibration trajectories. The randomized policy drew a fresh decision with that probability for the corresponding proposal. Calibration used 64 lives per start per setting and the seed-wide acceptance rate for an unseen proposal. The table pools offers, so it weights seeds with more proposals more heavily than the means in [summary.csv](summary.csv).

| Change | Calibration | History on test | Random on test |
| --- | ---: | ---: | ---: |
| Ridge to woods | 33.03% | 33.02% | 33.06% |
| Woods to ridge | 68.10% | 68.09% | 68.07% |
| Ridge to gather | 73.42% | 72.61% | 72.99% |
| Woods to gather | 75.26% | 74.73% | 75.01% |
| Ridge to hunt | 73.24% | 73.62% | 73.84% |
| Ridge to shelter | 70.18% | 68.89% | 69.20% |
| Woods to shelter | 51.72% | 51.98% | 52.41% |
| All offers | 51.44% | 51.43% | 51.37% |

There were no woods-to-hunt offers. Despite similar acceptance and variety, randomized decisions had lower survival. This control holds acceptance rates approximately constant and leaves the survival match unresolved.

## Reproduction and data

The [study plan](https://github.com/MonkHZ/NeuroRL/blob/e829c9dcf9ba2e865f5a02680f017099c8de632a/docs/history-match.md) preceded training. The [pinned notebook](https://colab.research.google.com/github/MonkHZ/NeuroRL/blob/cba42b344b7660ae25f3f026fb58b0545c70da44/notebooks/NeuroRL-Match.ipynb) ran on a Google Colab CPU. It trained 96 validation and 192 independent test policy sets, with 8,192 paired training lives per seed. The [receipt](runtime.json) records the software versions, seed counts and source digest. The [replication notebook](https://colab.research.google.com/github/MonkHZ/NeuroRL/blob/4882b5beefdbe2591ea85dd37303e3a1e02d17ec/notebooks/NeuroRL-Repeat.ipynb) trained another 512 policy sets on a Google Colab CPU using the same trainer. The offline CPU replay used the exported coefficients. No test episodes were used to choose cutoffs. To retrain, run all cells in each notebook. In a separate checkout extract the first archive into `results/history-match/` and the second into `results/history-match/repeat/`. Use the included files for exact replay.

From the repository root with Python 3.11 or later, run

```powershell
python -m pip install -r requirements-rl.txt
python -B -m neurorl.forage.history_match --stage validation --workers 3
python -B -m neurorl.forage.history_match --stage test --workers 3
python -B -m neurorl.forage.history_match --stage repeat --workers 3
python -B tools/plot_history_match.py
python -B -m unittest discover -s tests
```

- [Trainer](../../neurorl/forage/history_train.py) · [Seed ranges](../../neurorl/forage/match_config.py) · [Builder](../../tools/build_match_notebook.py) · [Validation fits](validation.csv) · [Test fits](policies.csv)
- [Replay](../../neurorl/forage/history_match.py) · [Validation survival counts](validation_scores.csv) · [Selection](selection.csv) · [Test scores](scores.csv) · [Shared survivors](common.csv) · [Acceptance rates](rates.csv)
- [Means](summary.csv) · [History minus each comparator](contrasts.csv) · [Decision flags](decisions.csv) · [Plot](../../tools/plot_history_match.py) · [Tests](../../tests/test_history_match.py)
- [Replication builder](../../tools/build_repeat_notebook.py) · [Training runner](../../neurorl/forage/match_repeat_train.py) · [Receipt](repeat/runtime.json) · [Fits](repeat/policies.csv) · [Scores](repeat/scores.csv) · [Shared survivors](repeat/common.csv) · [Means](repeat/summary.csv) · [Contrasts](repeat/contrasts.csv) · [Decisions](repeat/decisions.csv)

CSV proportions are fractions. Each score row covers one seed, setting and policy. In the summary and contrasts, `primary` pools all eight settings equally. Only the all-survivor comparison against selected context in this group is primary. Counts in the summary are means per seed and setting. The shared cohort compares exactly the same surviving lives under both policies. `stable` counts pairs with distinct categories that persist across both halves, using all surviving pairs as the denominator. `retained` counts individual paths keeping the same category. `distance` is mean squared Euclidean distance between action shares.
