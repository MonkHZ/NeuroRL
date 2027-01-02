# Route history at comparable survival

[Home](../../README.md) · [Plan](../../docs/history-match.md) · [Validation lock](https://github.com/MonkHZ/NeuroRL/commit/23e32521e04c5da3676814688071c4fa41a386a6) · [Independent replication plan](../../docs/history-repeat.md) · [Roadmap](../../docs/roadmap.md)

## Initial test with 192 independent fits

**Inconclusive.** The estimated survival rates were close, but the 95% interval for their difference extended beyond the prespecified margin. We also could not distinguish the overall difference in successful strategies from zero. Both requirements failed. These results motivated a separate replication with unchanged cutoffs.

| Policy | Survival | Successful variety | Persistent differences |
| --- | ---: | ---: | ---: |
| History | 85.7633% | 38.5163% | 4.0714% |
| Selected context | 85.7500% | 38.4407% | 4.0809% |
| Difference | +1.33 lives per 10,000 | +0.076 pp | −0.009 pp |
| 95% interval | [−0.50, +3.17] | [−0.041, +0.196] | [−0.028, +0.009] |

![History versus selected context for the first 192 independent fits](comparison.svg)

We compare two surviving paths from the same trained policy, physical start and initially favored route. Successful variety is the probability that they differ in their food or defense category. A persistent difference requires both paths to retain their own distinct category across both 30-turn halves. A percentage point is abbreviated pp.

## How we chose the comparison

Both agents get the same forecast proposal when they would escape. It can switch routes or cancel the escape. Both see the proposed actions, energy, health, food abundance, patch, stress and stage of life. History adds forecast confidence, estimated reliability, the count and recency of observations and agreement of the two most recent signals. Context still sees what the forecast recommends. This isolates the extra inputs at the decision to accept advice. The adaptive reward is the same in both.

The [original trainer](../../docs/history.md) learns the change in survival probability from accepting each proposal. We kept history at a cutoff of zero and tried 15 cutoffs for context on 96 separate validation seeds, using survival alone. Across 786,432 lives per cutoff, 673,933 survived with history, 673,876 with context at +40 basis points, and 673,851 at −40. The [closest cutoff](selection.csv) requires a predicted improvement above **0.40 percentage points** before acting. The negative cutoff accepts a predicted loss smaller than 0.40 points. We committed the selection before the test replay. The purpose was to match survival, so this comparison does not represent the best available survival for context.

The test used 3,145,728 paired lives per policy in eight settings. We resampled the 192 training seeds together across all arms and settings 12,000 times. The primary comparison required the **entire** 95% survival interval to fall within ±3 lives per 10,000 and the lower 95% variety bound to exceed zero. The rest of the comparisons are descriptive.

## Reproduction and data

The [study plan](https://github.com/MonkHZ/NeuroRL/blob/e829c9dcf9ba2e865f5a02680f017099c8de632a/docs/history-match.md) preceded training. The [pinned notebook](https://colab.research.google.com/github/MonkHZ/NeuroRL/blob/cba42b344b7660ae25f3f026fb58b0545c70da44/notebooks/NeuroRL-Match.ipynb) ran on a Google Colab CPU. It trained 96 validation and 192 independent test policy sets, with 8,192 paired training lives per seed. The [receipt](runtime.json) records the software versions, seed counts and source digest. The offline CPU replay used the exported coefficients. No test episodes were used to choose cutoffs. To retrain, run all cells and extract the three exported files into `results/history-match/` in a separate checkout. Use the included files for exact replay.

From the repository root with Python 3.11 or later, run

```powershell
python -m pip install -r requirements-rl.txt
python -B -m neurorl.forage.history_match --stage validation --workers 3
python -B -m neurorl.forage.history_match --stage test --workers 3
python -B tools/plot_history_match.py
python -B -m unittest discover -s tests
```

- [Trainer](../../neurorl/forage/history_train.py) · [Seed ranges](../../neurorl/forage/match_config.py) · [Builder](../../tools/build_match_notebook.py) · [Validation fits](validation.csv) · [Test fits](policies.csv)
- [Replay](../../neurorl/forage/history_match.py) · [Validation survival counts](validation_scores.csv) · [Selection](selection.csv) · [Test scores](scores.csv) · [Shared survivors](common.csv) · [Acceptance rates](rates.csv)
- [Means](summary.csv) · [History minus each comparator](contrasts.csv) · [Decision flags](decisions.csv) · [Plot](../../tools/plot_history_match.py) · [Tests](../../tests/test_history_match.py)

CSV proportions are fractions. Each score row covers one seed, setting and policy. In the summary and contrasts, `primary` pools all eight settings equally. Only the all-survivor comparison against selected context in this group is primary. Counts in the summary are means per seed and setting. The shared cohort compares exactly the same surviving lives under both policies. `stable` counts pairs with distinct categories that persist across both halves, using all surviving pairs as the denominator. `retained` counts individual paths keeping the same category. `distance` is mean squared Euclidean distance between action shares.
