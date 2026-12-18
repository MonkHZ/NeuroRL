# Stress helped during training. Reading it later had a cost.

[NeuroRL](../../README.md) · [Plan saved before training](../../docs/stress-timing.md) · [How rewards work](../../docs/rewards.md) · [Next steps](../../docs/roadmap.md)

The earlier [stress study](../strategies/) raised a puzzle. The agent sometimes did better when it could no longer use the history of recent harm. We repeated that test on **64 fresh training seeds** and added two controls.

**The survival cost replicated.** After training with stress memory, showing the agent its true load instead of zero reduced standard-world survival by **1.15 percentage points** (paired 95% interval −1.28 to −1.04). It prevented 0.08 points of injury deaths but added 1.23 points of starvation. A smaller number of injuries alone would have been a misleading success metric.

## What changed?

We held the learned action values fixed and changed only the load the agent saw. Every variant retained the physical observations, the adaptive reward design and immediate alarm during training. At evaluation, every agent selected actions from its learned values. There was no further training or reward optimization.

| Training and evaluation | Standard survival | Injury death | Starvation | Drought survival | Higher danger survival |
| --- | ---: | ---: | ---: | ---: | ---: |
| Alarm alone | 88.05% | 0.67% | 11.28% | 53.87% | 86.95% |
| Alarm and calibrated constant caution | 88.34% | 0.63% | 11.03% | 54.28% | 87.30% |
| Memory trained, read own load | 87.95% | 0.54% | 11.51% | 53.46% | 86.92% |
| **Memory trained, read zero** | **89.10%** | 0.62% | 10.28% | **55.82%** | **88.08%** |
| Memory trained, read shuffled load | 87.11% | 0.66% | 12.23% | 51.19% | 85.83% |

- **Can training with memory help even when the final policy ignores it?** Reading zero after memory training beat training with alarm alone by 1.05 survival points [+0.80, +1.30]. The agent still knows whether a predator is present. It uses the action values learned for low load, including the consequences it learned to anticipate during training.
- **Does correct timing carry information?** True load beat shuffled load by 0.84 points [+0.72, +0.96]. For the shuffle we kept the distribution of load at each turn among surviving paths and broke its connection to a particular agent's experience. This also introduces choice randomness. The difference alone cannot identify a benefit from information.
- **Would a simpler cost do as well?** True memory trailed calibrated constant caution by 0.40 points [−0.61, −0.17]. The earlier constant of 0.5 was too strong relative to actual exposure. Calibrating on another 16 seeds selected 0.025. This was the closest point on our grid. Test agents paid, on average, 0.000870 per live decision for the constant term and 0.000987 for memory. The match is approximate.

### Was the memory agent simply hiding too much?

The recorded behavior gives no clear support for that explanation. With true load, agents sheltered on 24.47% of quiet, full-health decisions versus 25.32% at zero load. After danger cleared, they spent 0.262 versus 0.265 live turns before food seeking resumed, a difference of −0.002 turns [−0.007, +0.002]. This delay stops at a new threat, death or the time limit. It is an incomplete measure of recovery. The extra starvation warrants a closer look at **which** meals the agent missed.

## Exploratory check on diversity

After observing the survival results we repeated the [successful-path measures](../strategies/) on the four deterministic policies. We used the same 64 seeds and eight starts, with 512 paths per start. All policies were included. These are unadjusted comparisons with different survival rates. The original [survival-matched comparison](../strategies/) remains the main test of diversity.

| Policy | Different successful patterns | Distinct patterns that persist in both halves |
| --- | ---: | ---: |
| Alarm alone | 51.92% | 5.65% |
| Calibrated constant | 49.81% | 6.13% |
| Memory trained, read own load | 49.84% | 6.00% |
| Memory trained, read zero | 50.11% | 6.18% |

Reading zero improved survival without a clear change in overall diversity versus true load (+0.27 points [−0.04, +0.63]). The strict persistence score rose by 0.18 points [+0.12, +0.25]. Changing category cutoffs favored true load instead. The continuous distance between action mixes barely changed. There is no robust broad diversity advantage for live memory here.

## Limits and files

Fitted Q-learning used 192 shared outcome samples per physical state and action, 100 learning iterations and four load levels. Exact survival comes from propagating live and terminal probabilities over 60 turns. The primary comparison was true versus zero in the standard world. The remaining contrasts are exploratory. Intervals use 4,000 paired seed bootstrap samples. Simulations concern this synthetic environment and these hand-set rules.

- [Calibration](calibration.csv) · [Learned policies](policies.csv) · [Per-seed evaluation](scores.csv) · [Mean outcomes](means.csv) · [Paired contrasts](contrasts.csv)
- [Successful path scores](paths.csv) · [Diversity contrasts](path_contrasts.csv) · [Code](../../neurorl/forage/timing.py) · [Tests](../../tests/test_timing.py)

Run `python -B -m neurorl timing --replay` to evaluate the saved policies. Omit `--replay` to repeat calibration and training. The separate `python -B -m neurorl strategies --replay` command covers the primary matched comparison. Rates in the CSVs are fractions. Delay uses turns. Cost measures the added caution term beyond alarm per live decision under the presented load. The alarm and constant arms cannot use load, so their zero and shuffled rows copy the verified load-invariant result.
