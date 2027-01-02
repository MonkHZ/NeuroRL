# Can the agent learn when to trust route history?

[Study plan](https://github.com/MonkHZ/NeuroRL/blob/026d106546e49fb228143dd73786ca13dc83672a/docs/history.md) · [Choices frozen before testing](https://github.com/MonkHZ/NeuroRL/blob/3513ca95532182aa11a9d258d68526ca1a216c5e/results/history/selection.csv) · [Colab notebook](../../notebooks/NeuroRL-History.ipynb) · [Next steps](../../docs/roadmap.md)

**The agent adjusted how often it followed route advice. The extra history features did not establish a survival advantage over a simpler learner.** Across eight settings, selective use of history improved survival relative to either following every recommendation or ignoring them all. Only the comparison with ignoring history also passed both diversity criteria.

Against the simpler learner, the full model produced slightly more varied successful paths but lost 4.04 survivors per 10,000 lives. The evidence points to a trade-off between survival and variety. We would keep the simpler learner as a benchmark for survival and retain the always-follow rule as a benchmark for diversity.

![Frequency of following route advice before and after opposite changes and three planned comparisons](comparison.svg)

## What does the agent learn?

An adaptive forager already knows how to choose among gathering, hunting, sheltering and two escape routes. Its [stress regulator and action values](../../docs/rewards.md) supply a base decision. A [route forecast](../../docs/confidence.md) uses the history of nonfatal crossings to propose a different route or cancel a planned crossing. As in the [cancellation study](../threshold/), it cannot start an additional escape.

When the two actions differ, a second learner estimates whether following the proposal raises the chance of living through turn 60. During training, two simulated copies try the different actions with common random events. Both resume the base policy afterward. The target is survival with the proposed action minus survival with the base action. We fit a regularized linear model with categorical inputs and follow the proposal only for a positive estimate. During play the agent sees only its own outcomes and continues to collect observations even when it rejects advice.

| Rule | Information available when deciding whether to follow |
| --- | --- |
| Ignore | Always use the base action. |
| Always | Accept all forecast reroutes and cancellations. |
| Context | See the two proposed actions, energy, health, patch, food availability, stress and stage of life. |
| Context plus confidence | Add the estimated chance of clearing the better route. |
| Full history learner | Also use estimated reliability, observation count, time since the last observed crossing and agreement of the last two signals. |

The context model sees the history-based recommendation itself. It can therefore use history indirectly. This is the key control for testing whether **additional observations about uncertainty** improve the decision. The full learner summarizes history with a filter and recent observations. No rule is told which environment it is in, the current true reliability, the favored route or the times of changes.

## What happened on new seeds?

Each policy faced the same 2,097,152 held-out lives. The primary estimate averages the eight settings equally within each of 128 independent training seeds. Variety measures how often two successful lives of one policy from the same physical start and initial favored route differ in their food or defense strategies. For persistence each life must also keep its own distinct pattern in both halves. The main measure groups both routes as movement.

| Policy | Survival | Successful variety | Persistent differences | Starvation | Fatal injury |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Full history learner** | **85.773%** | **38.529%** | **3.974%** | 12.620% | 1.607% |
| Context | 85.813% | 38.370% | 3.974% | 12.580% | 1.607% |
| Context plus confidence | 85.786% | 38.484% | 3.979% | 12.604% | 1.610% |
| Always follow | 85.594% | 39.258% | 3.973% | 12.817% | 1.589% |
| Ignore history | 85.598% | 38.887% | 4.031% | 12.761% | 1.641% |
| Use the latest signal for route choice | 85.004% | 39.771% | 3.983% | 13.473% | 1.523% |
| Fixed reward weights | 93.233% | 35.181% | 5.011% | 5.687% | 1.080% |
| Survival reward alone | 94.751% | 29.481% | 3.999% | 4.107% | 1.142% |

### Three planned comparisons

Each cell gives the full learner minus the reference with its paired 98⅓% interval. Survival is per 10,000 lives. Variety and persistence are in percentage points.

| Reference | Net survivors | Variety | Persistent differences | All criteria passed? |
| --- | ---: | ---: | ---: | :---: |
| Ignore history | +17.48 [+11.50, +23.80] | −0.358 [−0.627, −0.096] | −0.058 [−0.095, −0.021] | **Yes** |
| Always follow | +17.92 [+14.00, +21.76] | −0.729 [−1.030, −0.433] | +0.001 [−0.042, +0.045] | No |
| Context | −4.04 [−6.04, −2.10] | +0.160 [+0.067, +0.253] | −0.0002 [−0.019, +0.018] | No |

The lower bounds must exceed zero for survival, −1 point for variety and −0.5 points for persistent differences. Small losses are allowed. Both diversity estimates fell against ignoring history and remained within tolerance. Compared with always following, the estimated loss was within 1 point but its lower limit reached −1.030. **We cannot rule out a larger loss than allowed.** The study required both fixed rules to pass before recommending a change.

Most of the survival advantage over always following came from 4,135 fewer starvation deaths, partly offset by 377 more fatal injuries. Against the context learner the full agent had 854 more starvation deaths and six fewer fatal injuries. Extra history therefore changed the balance between feeding and safety without securing a survival win.

The full model had 0.160 points more successful variety than the context model. Different category boundaries gave +0.168 points. Continuous action-share distance increased by 0.0000515, and dominant-route differences rose 1.862 points. Against always following, all three alternative measures decreased. Relative to ignoring history, dominant-route differences fell 5.399 points. The three main criteria capture only part of the behavioral change.

## Does trust change when uncertainty changes?

In the four steady worlds, the better route cleared danger with probability 94% (clear) or 70% (noisy). Its identity could reverse each turn with probability 0.5% (slow) or 14% (fast). These two factors varied independently. Four more worlds switched both parameters to their opposite values at a random turn from 21 to 40. A parameter change did not force the route to reverse.

We tested decisions on **1,142,008 disagreements** across 524,288 separate base-policy probe lives. All three learned rules saw the same proposals on the same histories. The full learner disagreed with the context learner on 23.04% of these decisions. Their similar average acceptance rates hide substantial differences in which proposals they accepted.

| Direction of change | Before | First 10 turns after | Later |
| --- | ---: | ---: | ---: |
| Noisy, fast → clear, slow | 53.25% | 53.97% | 54.45% |
| Clear, slow → noisy, fast | 55.64% | 54.98% | 52.34% |
| Noisy, slow → clear, fast | 53.87% | 53.40% | 52.71% |
| Clear, fast → noisy, slow | 54.43% | 54.06% | 52.50% |

When both changes made prediction easier, the acceptance rate rose by 1.20 points. In the opposite direction it fell by 3.31 points. Subtracting the two changes gives a 4.51-point response. The context model showed a 2.00-point response. The additional response in the full learner was **2.51 points** [0.92, 4.13] late in life and −0.01 [−1.09, +1.09] during the first ten turns. This suggests a gradual adjustment. When one change helped prediction and the other hurt, the extra late response was uncertain at −0.32 [−1.24, +0.57].

These contrasts are exploratory. We used 12,000 paired resamples of whole training seeds and descriptive 95% intervals. Opposite transitions help account for time within a life. The mix of opportunities and surviving agents can still change. The results do not establish that the agent identifies an exact switch time.

### Did the agent separate good advice from bad?

| Decision on common histories | Opportunities | Predicted benefit of following | Observed benefit of following |
| --- | ---: | ---: | ---: |
| Follow | 614,495 | +0.518 points | +0.181 points |
| Reject | 527,513 | −0.581 points | −0.160 points |

The predictions separated better and worse advice on average, but exaggerated both effects. Following accepted recommendations saved 7,654 lives and cost 6,541 in the paired continuations. Following rejected ones would have saved 6,725 and cost 7,571. A single life can supply multiple decisions. Those counts cannot be added to the independent whole-policy survival result.

The full learner accepted 53.81% of pooled probe disagreements. In its own test lives the mean acceptance fraction across seeds and settings was 53.00%. These numbers have different denominators and histories.

## In which environments did learning help?

Descriptive differences in survivors per 10,000 lives. A positive number favors the full learner. Changing settings are named by their starting conditions.

| Setting | vs always follow | vs ignore | vs context |
| --- | ---: | ---: | ---: |
| Steady clear, slow | −8.43 | +30.10 | −1.11 |
| Steady clear, fast | +16.33 | +16.86 | −8.35 |
| Steady noisy, slow | +23.65 | +7.02 | −6.90 |
| Steady noisy, fast | +33.19 | +8.70 | −4.46 |
| Clear, slow → noisy, fast | +15.98 | +21.51 | −3.78 |
| Clear, fast → noisy, slow | +25.29 | +20.26 | +0.53 |
| Noisy, slow → clear, fast | +22.62 | +11.75 | −6.37 |
| Noisy, fast → clear, slow | +14.72 | +23.65 | −1.91 |
| **All changing settings** | **+19.66** | **+19.29** | **−2.88** |

Always following was particularly effective in the clear, slow environment. Under noisy, fast conditions the full learner gained 33.19 lives per 10,000 over always following. The context learner had higher survival estimates in seven of eight settings. The [next study](../../docs/roadmap.md) should test whether the additional signals improve variety at matched survival while keeping the context learner as a control.

## Reproduction and data

Run the [portable notebook](../../notebooks/NeuroRL-History.ipynb) on a Colab CPU to train. It generated 32 validation and 128 test fits with independent seeds, each with 8,192 training lives for the decision models. The validation and test fits saw 601,056 and 2,292,833 disputed training decisions respectively. Independent validation lives selected the ridge penalty from 32, 128 and 512. Context and full history both selected 512. Confidence selected 32. The [design](../../docs/history.md) specifies the different training conditions.

The frozen fits were evaluated locally on CPU. The 16,777,216 test episodes cover eight policies, eight settings, eight physical starts, 256 trials per start and 128 training seeds. We used 12,000 paired bootstrap draws of seeds and adjusted intervals across the three planned comparisons. The other settings, probes and controls are descriptive. All worlds share two complementary routes. No claim of generalization to new maps or survival-matched superiority over simpler rewards follows from this test.

To reproduce the results from the saved fits, run from the repository root with Python 3.11 or later.

```powershell
python -m pip install -r requirements-rl.txt
python -B -m neurorl.forage.history --workers 2
python -B -m neurorl.forage.history_analysis
python -B tools/plot_history.py
python -B -m unittest discover -s tests
```

- [Training](../../neurorl/forage/history_train.py) · [Builder](../../tools/build_history_notebook.py) · [Receipt](runtime.json) · [Validation fits](validation.csv) · [Test fits](policies.csv)
- [Evaluator](../../neurorl/forage/history.py) · [Validation scores](validation_scores.csv) · [Selection](selection.csv) · [Scores](scores.csv) · [Means](summary.csv) · [Contrasts](contrasts.csv) · [Decisions](decisions.csv)
- [Probe analysis](../../neurorl/forage/history_analysis.py) · [Probes](probes.csv) · [Phases](phases.csv) · [Adaptation](adaptation.csv) · [Calibration](calibration.csv) · [Tests](../../tests/test_history.py)

CSV probabilities are fractions. Counts in the scores are per episode. The trust column averages within-seed fractions of disputed actions that followed the forecast. Phase and calibration tables pool offers. The probe field `saved` counts copies surviving only when following, and `lost` counts copies surviving only when ignoring. The calibration table's `all` rows combine the reroute and cancellation rows.
