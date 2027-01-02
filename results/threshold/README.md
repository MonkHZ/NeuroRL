# How much evidence should it take to start an extra escape?

[Project](../../README.md) · [Plan before fitting](https://github.com/MonkHZ/NeuroRL/blob/2800e255fcbb21fb8b48ee75a131ab23a435bbbd/docs/threshold.md) · [Choice before testing](https://github.com/MonkHZ/NeuroRL/blob/50e2bc00a1f3a8cf2f06ce9ccdde175d0345d541/results/threshold/selection.csv) · [Colab notebook](../../notebooks/NeuroRL-Threshold.ipynb)

**Keep cancellation alone as the default for agents that use the route forecast.** A stricter rule for starting extra crossings improved survival over accepting any positive estimate. The agent still did better when the forecast could only cancel a crossing. Both diversity measures stayed within the planned tolerances in all three comparisons.

In 1,048,576 paired primary episodes per policy, a one-point threshold saved 653 lives compared with a zero threshold, mostly by preventing starvation. Cancellation alone saved another 139. The adaptive agent that ignored route evidence survived most often of these four policies. It had less overall variety than the one-point rule.

![Survival relative to cancellation alone, extra starts, feeding attempts skipped and successful variety for each threshold](comparison.svg)

## What counts as stronger evidence?

The **split** agent first decides whether to flee, then uses its forecast to choose the ridge or woods. The **joint** agent lets the forecast affect both decisions. They can disagree in two ways.

- If split would cross and joint would stay, **cancel the crossing**. Every threshold rule accepts every such proposal.
- If split would stay and joint would cross, **start the extra escape only if the predicted survival gain exceeds the threshold**. At the chosen threshold, an estimate of +0.8 percentage points keeps the original action. An estimate of +1.2 points starts the escape. An exact tie keeps the original action.

Ordinary escapes that both policies favor still happen. Cancellation alone prevents only additional starts proposed by the forecast. The threshold applies to the estimated gain in survival to turn 60. A route can be very likely to clear a predator yet still be a poor choice if leaving costs the agent an important meal.

The [previous direct learner](../meals/#learning-the-value-of-food) compares crossing with gathering, hunting or sheltering from the same state. Both simulated copies resume the split rule with their own observations. The regression uses confidence, energy, danger history, time since escape, health, patch, abundance and proposed actions. We kept its features, stress dynamics, reward and training procedure fixed. Every threshold uses the same coefficients within each seed. No separate food penalty enters this decision. The separate cost model remains in the shared training export for reproducibility.

## Validation and test design

We trained **160 independent policy sets on a Google Colab CPU**. The timing model saw 8,192 training lives per seed. There were 624,326 disputed decisions across 32 validation fits and 2,555,150 across 128 test fits. We used the Colab exports for local CPU selection and held-out replay. The training cell never scored test episodes.

The [validation data](selection.csv) determined which single positive threshold to test. A candidate had to trigger at least one extra start per 100 lives on average and stay within both diversity limits against zero and cancellation alone. We picked the eligible rule with highest validation survival, breaking ties toward the higher cutoff.

| Minimum predicted gain | Validation survival | Extra starts per 100 | Eligible |
| --- | ---: | ---: | :---: |
| 0.25 points | 85.489% | 8.74 | Yes |
| 0.50 points | 85.494% | 5.11 | Yes |
| **1 point** | **85.515%** | **2.13** | **Yes** |
| 2 points | 85.525% | 0.47 | No |
| 4 points | 85.527% | 0.13 | No |

The two higher cutoffs came closer to cancellation alone. The activity floor kept the experiment focused on an agent that still initiates extra crossings. We published the selection before running the test trajectories. No threshold was changed after testing.

Each test seed faced the same simulated events across 13 policies and eight physical starts, balanced by which route was initially favored. The primary estimate averages two worlds where the favored route changes twice without warning, with 94% or 75% clearance. Each includes 512 trials per start. Two secondary worlds have 256 trials per start. This gives **20,447,232 scored agent episodes**, excluding validation, the separate prediction checks and the exploratory replay.

## Three planned comparisons

Each cell gives the selected rule minus the named reference, with a paired 98⅓% interval. Survival is per 10,000 lives. Both diversity differences are in percentage points. We resampled all 128 test seeds together across policies and worlds 12,000 times, with a correction for the three planned comparisons. Training seeds are the statistical units.

| Reference | Net survivors per 10,000 | Successful variety | Persistent differences | Pass |
| --- | ---: | ---: | ---: | :---: |
| Accept any positive gain | **+6.23 [+3.71, +8.87]** | −0.218 [−0.501, +0.066] | −0.031 [−0.078, +0.016] | Yes |
| Cancellation alone | **−1.33 [−2.51, −0.28]** | −0.025 [−0.123, +0.066] | +0.003 [−0.007, +0.014] | No |
| Ignore route evidence | **−7.49 [−14.90, −0.33]** | +0.735 [+0.259, +1.254] | −0.039 [−0.105, +0.028] | No |

A pass requires a lower limit above zero for survival, above −1 point for successful variety and above −0.5 points for persistent differences. Recommending the change required passes on the first two rows. **Only the first passed.**

Variety measures how often two survivors from the same policy and starting conditions differ in their mix of feeding or defense actions. Both routes count as movement. For persistent differences, both survivors must retain their distinct patterns across both halves of life. Passing the limits allows a small decline. Against zero, both diversity estimates declined slightly. Using alternative category boundaries, the estimated decline in variety was 0.298 points [0.207, 0.389]. The continuous distance and dominant-route differences were less certain. These checks do not establish a diversity gain.

### Absolute performance

| How the agent uses route evidence | Survival | Successful variety | Persistent differences |
| --- | ---: | ---: | ---: |
| Accept any positive gain and every cancellation | 85.295% | 40.095% | 4.220% |
| **Require more than 1 point and accept every cancellation** | **85.357%** | **39.876%** | **4.189%** |
| Cancellation alone | 85.371% | 39.901% | 4.186% |
| Direct learner chooses both starts and cancellations | 85.292% | 40.030% | 4.225% |
| Choose the route after deciding to flee | 85.348% | 39.730% | 4.189% |
| Joint timing and route selection | 83.516% | 45.012% | 4.549% |
| Adaptive agent ignoring route evidence | 85.432% | 39.141% | 4.228% |
| Fixed reward weights | 93.236% | 36.644% | 5.274% |
| Survival reward alone | 94.748% | 28.994% | 3.960% |

Fixed and survival-only rewards remain strong controls. The route and timing rules operate on an adaptive forager with much lower survival. Their diversity figures cannot establish an advantage at matched survival against those controls.

## What changed in the agent's behavior?

Compared with accepting any positive prediction, the one-point rule cut extra starts from 213,190 to 29,772. Skipped feeding attempts fell from 75,790 to 4,909 across primary lives, a **93.5% reduction**. Skipped gathers fell from 66,498 to 650. A skipped attempt could have failed even if the agent stayed. The rule prevented 632 starvation deaths and 21 fatal injuries. The number of cancellations differed slightly because changed actions led to different future states.

Among skips with five scheduled turns left, 715 of 68,894 under zero and 213 of 4,500 under the selected rule had no successful nonfatal meal within five turns. The fraction increased from 1.04% to 4.73% as the number of skips fell. These are different sets of opportunities and multiple skips can occur in one life.

### The first decision that differed

For each pair we grouped whole episodes by the first different action. The net survivor counts include all later consequences. In the first row the selected rule stayed while the zero rule crossed. In the second row the selected rule crossed while cancellation alone stayed.

| Selected rule versus | Gather replaced or preserved | Hunt | Shelter | Net survivors |
| --- | ---: | ---: | ---: | ---: |
| Zero threshold | +408 | +3 | +242 | **+653** |
| Cancellation alone | −5 | −34 | −100 | **−139** |

The selected rule preserved many gathers. Its remaining costs were concentrated in trajectories where an extra crossing replaced shelter. A first difference alone cannot establish that a single action caused the entire later difference.

### Were large predicted gains reliable?

We used 262,144 independent split trajectories to compare one crossing with staying and then resuming split in both copies. The 635,631 proposed starts included 577,732 with a nonpositive estimate. The rest fall into two groups.

| Predicted gain | Proposed starts | Average prediction | Observed survival change |
| --- | ---: | ---: | ---: |
| Above zero through 1 point | 50,239 | +0.302 points | −0.295 points |
| Above 1 point | 7,660 | +1.639 points | +0.026 points |

In the higher group crossing saved 248 lives and cost 246. A net gain of two on these probes gives little support to the predicted magnitude. The probes follow split after one change. The full policy can change many decisions, making the two measurements distinct. See [counts by gain and action](probes.csv).

### Sensitivity to route changes

Net survivors per 10,000 for the selected rule relative to each reference are descriptive within environments.

| Environment | Zero threshold | Cancellation alone | Ignore route evidence |
| --- | ---: | ---: | ---: |
| Two changes, 94% clearance | +7.57 | −1.70 | +9.73 |
| Two changes, 75% clearance | +4.88 | −0.95 | −24.70 |
| Stable, 75% clearance | +8.01 | +0.61 | −1.14 |
| Four changes, 94% clearance | +8.66 | −0.27 | −15.72 |

The stricter rule outperformed zero in all four settings. The comparison with ignoring route evidence reversed between the two primary settings. This suggests testing whether the agent can recognize when route history is informative enough to use.

## Exploratory replay on fresh episodes

We added this [follow-up](../../docs/threshold-followup.md) after seeing the first differences. It reuses the same 128 fits and one-point cutoff with new paired events. Each restriction keeps the simple cancellation rule. Intervals here are descriptive 95% intervals.

| Restriction on additional starts | Net survivors per 10,000 vs one-point rule | Versus cancellation alone |
| --- | ---: | ---: |
| Never replace shelter | +0.60 [+0.06, +1.19] | −0.34 [−0.89, +0.21] |
| Never replace gathering or hunting | +0.34 [−0.22, +0.91] | −0.60 [−1.20, −0.06] |

Protecting shelter recovered some of the loss. Neither restriction established an advantage over cancellation alone. The separate replay also found a loss of 0.94 survivors per 10,000 for the original one-point rule against cancellation alone. A fresh training study would be needed to confirm either restriction.

## Reproduction and data

Run the [training notebook](../../notebooks/NeuroRL-Threshold.ipynb) on a Colab CPU to produce the [validation fits](validation.csv), [test fits](policies.csv) and [training receipt](runtime.json). To reproduce from the saved fits, use Python 3.11 or later at the repository root.

```powershell
python -m pip install -r requirements-rl.txt
python -B -m neurorl.forage.threshold --stage validation --workers 2
python -B -m neurorl.forage.threshold --stage test --workers 2
python -B -m neurorl.forage.threshold_followup --workers 2
python -B tools/plot_threshold.py
python -B -m unittest discover -s tests
```

- [Training](../../neurorl/forage/threshold_train.py) · [Notebook builder](../../tools/build_threshold_notebook.py) · [Evaluation](../../neurorl/forage/threshold.py) · [Exploratory replay](../../neurorl/forage/threshold_followup.py) · [Tests](../../tests/test_threshold.py)
- [Validation scores](validation_scores.csv) · [Selection](selection.csv) · [Test scores](scores.csv) · [Means](summary.csv) · [Paired differences](contrasts.csv) · [Decisions](decisions.csv)
- [First differences](first.csv) · [Meal delays](delays.csv) · [One-decision probes](probes.csv) · [Exploratory scores](exploratory_scores.csv) · [Exploratory differences](exploratory_contrasts.csv)

CSV probabilities are fractions. Counts in the scores are per episode. Names starting with `bp` give the threshold in basis points, so `bp100` means one percentage point. In the probes, `above` is the exclusive lower edge of the bin, up to and including the next cutoff. The highest bin is open-ended. Divide the sum of predictions or the difference between saved and lost counts by offers to obtain mean effects. Other comparisons and diagnostics outside the three planned tests are descriptive.
