# When is an escape worth a missed meal?

[Project](../../README.md) · [Plan published before training](https://github.com/MonkHZ/NeuroRL/blob/419df210868b10c92dc20b2fb301bde88f9dad07/docs/meals.md) · [Colab notebook](../../notebooks/NeuroRL-Meals.ipynb) · [Next steps](../../docs/roadmap.md)

**The small benefit of cancelling escapes replicated. Learning a separate cost for missed meals did not improve survival.** We trained 128 fresh sets of policies on Google Colab and tested each on four held-out environments. The main comparison averages the two environments where the better escape route changes twice without warning.

- **Simple cancellation saved 2.50 lives per 10,000** compared with using the forecast only to pick a route. The adjusted 99.5% interval was +0.44 to +5.08. Both measures of successful diversity stayed within the planned limits. The previous [exploratory estimate](../trust/#exploratory-replay-with-cancellations-only) was +2.56.
- **Estimating the lost food separately cost 3.49 lives per 10,000** compared with learning the difference in survival directly from the same situations (−6.24 to −1.05). Both measures of diversity stayed within limits. Restricting these two learners to cancellations left a smaller, uncertain difference of −0.36 (−1.37 to +0.30).
- **The choice of baseline matters.** With the same adaptive reward, ignoring route evidence entirely saved 9.51 lives per 10,000 relative to simple cancellation, with 0.843 percentage points less overall variety. Survival reward alone reached 94.678% survival. The cancellation gain applies to an agent already using a route forecast.

![Ten paired comparisons with survival intervals and changes in successful variety and persistence](comparison.svg)

## What changed in the agent?

A forager chooses among gathering, hunting, sheltering and two escape routes. The adaptive reward and stress regulator work as in the [earlier experiment](../../docs/trust.md). A forecast estimates which crossing is more likely to clear danger. The **split** rule decides whether to flee first, then uses that forecast to choose the route. The **joint** rule lets the forecast affect both choices.

When they disagree, a **veto** may accept a proposed cancellation but can never start an extra crossing. The simple veto accepts every such cancellation. The learned veto checks whether similar cancellations helped in training, using confidence, energy, recent danger and time since escape. The confidence veto uses only forecast confidence to make that check. The earlier full rule can also approve extra crossings.

### Learning the value of food

At 2,716,344 disputed training decisions, the simulator replayed the choice from the same history. It compared crossing, staying with normal food and staying with food withheld on that turn. The last two alternatives use the same injury and danger draws. Shelter and unsuccessful food draws have zero food effect. After the choice each copy resumed the split rule with its own subsequent observations. The outcome was survival to turn 60.

| Estimate | Training target |
| --- | --- |
| Value of the feeding opportunity | Survival after staying normally minus survival after staying without food |
| Gain from crossing if there were no meal | Survival after crossing minus survival after staying without food |
| Direct advantage of crossing | Survival after crossing minus survival after staying normally |

**Meal** learns the first two quantities separately and subtracts the estimated food value from the estimated crossing gain. **Direct** learns the third. Both choose the crossing for positive estimates and stay for negative ones, keeping split on ties. The targets agree exactly before fitting. Pooling food effects by energy, feeding action and abundance, with shrinkage toward broader averages, can change a decision after fitting. Both crossing regressions use the same features, paired examples and regularization. No food outcome, future event or hidden route label is visible to the playing agent.

This tests how to use survival estimates at a disputed decision. We did not add a bonus for eating or for producing diverse behavior. The [method](../../docs/meals.md) details the regressions and costs. The simulation provides counterfactual training examples that a forager learning solely from its own actions would lack.

## Primary results

Each row represents 1,048,576 simulated lives. Each pair of agents experienced the same random events. The 128 independent training seeds are the units of uncertainty. Variety is the probability that two surviving lives from the same policy, physical start and initial route have different food or defense patterns. Persistent differences require both lives to keep their own distinct patterns across both halves. Both routes count as movement. Percentages are rounded individually.

| Policy | Survival | Variety | Persistent differences | Starvation | Fatal injury |
| --- | ---: | ---: | ---: | ---: | ---: |
| Simple veto | 85.653% | 39.166% | 4.070% | 12.778% | 1.568% |
| Learned veto | 85.650% | 39.112% | 4.074% | 12.785% | 1.565% |
| Confidence veto | 85.650% | 39.110% | 4.074% | 12.786% | 1.565% |
| Earlier full rule | 85.592% | 39.017% | 4.067% | 12.850% | 1.557% |
| Direct | 85.570% | 39.044% | 4.070% | 12.871% | 1.559% |
| Meal | 85.535% | 39.156% | 4.079% | 12.911% | 1.554% |
| Direct veto | 85.649% | 39.109% | 4.075% | 12.786% | 1.565% |
| Meal veto | 85.645% | 39.102% | 4.080% | 12.793% | 1.562% |
| Meal with food cost set to zero | 84.288% | 43.119% | 4.372% | 14.069% | 1.643% |
| Split | 85.629% | 39.073% | 4.084% | 12.809% | 1.563% |
| Joint | 83.799% | 45.123% | 4.508% | 14.487% | 1.714% |
| No route evidence | 85.749% | 38.323% | 4.116% | 12.623% | 1.628% |
| Fixed weights | 93.281% | 35.541% | 5.351% | 5.671% | 1.048% |
| Survival reward alone | 94.678% | 28.818% | 3.949% | 4.169% | 1.153% |

### Ten planned comparisons

Differences are candidate minus reference. Each cell gives the estimate and its 99.5% paired bootstrap interval. Survival is per 10,000 episodes. Variety and persistent differences are in percentage points. To pass, the lower bounds must exceed zero for survival, −1 point for variety and −0.5 points for persistence. These limits allow small declines. They do not require both measures to increase.

| Comparison | Survival per 10,000 | Variety | Persistent differences | Passed all three? |
| --- | ---: | ---: | ---: | :---: |
| Simple veto vs Split | +2.50 [+0.44, +5.08] | +0.093 [+0.001, +0.189] | −0.014 [−0.028, −0.002] | Yes |
| Learned veto vs Split | +2.11 [+0.66, +4.43] | +0.038 [−0.028, +0.099] | −0.011 [−0.021, −0.001] | Yes |
| Confidence veto vs Split | +2.11 [+0.66, +4.44] | +0.037 [−0.030, +0.098] | −0.011 [−0.021, −0.001] | Yes |
| Simple veto vs No route evidence | −9.51 [−17.80, −0.95] | +0.843 [+0.283, +1.430] | −0.047 [−0.131, +0.039] | No |
| Learned veto vs Simple veto | −0.39 [−1.55, +0.85] | −0.055 [−0.109, −0.010] | +0.004 [−0.003, +0.011] | No |
| Meal veto vs Simple veto | −0.82 [−2.38, +0.65] | −0.064 [−0.127, −0.013] | +0.010 [+0.002, +0.019] | No |
| Meal veto vs Direct veto | −0.36 [−1.37, +0.30] | −0.007 [−0.027, +0.009] | +0.005 [+0.001, +0.010] | No |
| Meal vs Direct | −3.49 [−6.24, −1.05] | +0.113 [−0.013, +0.239] | +0.010 [−0.013, +0.033] | No |
| Meal vs Earlier full rule | −5.73 [−8.86, −2.75] | +0.139 [−0.046, +0.336] | +0.012 [−0.022, +0.044] | No |
| Meal vs Simple veto | −11.85 [−15.88, −8.15] | −0.010 [−0.363, +0.332] | +0.009 [−0.042, +0.059] | No |

Only the first three comparisons passed. Simple cancellation prevented 320 starvation deaths and added 58 fatal injuries across the paired primary lives, for a net gain of 262. It cancelled about 352 crossings and restored 187 feeding attempts per 10,000 episodes. Overall variety rose by 0.093 points. Persistent differences declined by 0.014 points, within tolerance. The alternative categories, continuous action distance and dominant-route comparison also moved slightly upward. The two learned vetoes gave the same total number of survivors but made different choices.

The statistical plan uses 12,000 paired resamples of training seeds, with the two primary environments averaged equally within each seed. We used a two-sided 99.5% interval for each planned comparison to account for ten comparisons. The additional contrasts, individual environments and diagnostics below are descriptive.

## Did the agent learn what food was worth?

Yes, approximately on average. We evaluated the frozen food estimates on 262,144 separate split-policy trajectories. Each disputed decision contributes one observation. The value is the change in survival probability from allowing the usual food draw on the same action, measured in percentage points. It includes the chance that the feeding attempt fails.

| Disputed action or energy | Opportunities | Predicted value | Observed value |
| --- | ---: | ---: | ---: |
| All feeding attempts | 582,117 | 1.31 | 1.35 |
| Gather | 574,895 | 1.16 | 1.18 |
| Hunt | 7,222 | 12.58 | 15.36 |
| Energy 2 | 1,235 | 26.49 | 36.60 |
| Energy 3 | 6,006 | 9.69 | 10.97 |
| Energy 4 | 135,097 | 2.03 | 2.18 |
| Energy 5 | 439,779 | 0.90 | 0.87 |
| Shelter | 104,368 | 0.00 | 0.00 |

The feeding rows overlap the energy rows. No disputed feeding attempts appeared at energy 1 or 6 in these probes. All disputed gathers were in abundant patches and all disputed hunts were in scarce patches, so these data cannot separate action from abundance. About 99% of disputed feeding attempts were gathers. Average agreement hides underestimation on the small group of very hungry decisions.

Setting the estimated food cost to zero while keeping the fitted crossing gain fixed reduced survival to 84.288%. Restoring the cost added 124.72 survivors per 10,000 but reduced variety by 3.96 points. This diagnostic removes the food term from a model trained to assume no meal. Direct already accounts for food through its survival target and is the relevant test of a separate estimate.

## Where were lives lost?

Relative to Direct, Meal passed up **302 more feeding attempts per 10,000 episodes**, including 299 extra missed gathers. A skip means crossing when split would have tried to feed. These are opportunities, and some would have failed. Across the primary episodes Meal recorded 426 more starvation deaths and 60 fewer fatal injuries, leaving **366 fewer survivors**.

| After skipping a feeding attempt | Eligible skips | Ate next turn | Ate within two turns | No nonfatal meal within five turns |
| --- | ---: | ---: | ---: | ---: |
| Direct | 67,729 | 63.94% | 91.28% | 1.02% |
| Meal | 96,194 | 62.82% | 91.13% | 0.98% |

Only skips with five scheduled turns remaining count. Death before eating counts as no meal. Multiple skips can occur in one life. The two agents skip different opportunities, so these percentages do not measure the causal effect of a skip.

### Exploratory checks after the primary analysis

The two agents chose identical actions in 912,982 primary episodes. We grouped the other 135,594 by their first disagreement. The numbers include all later consequences of following each agent's own policy.

| First disagreement | Episodes | Net survivors for Meal versus Direct |
| --- | ---: | ---: |
| Meal crossed, Direct gathered | 53,677 | −423 |
| Meal crossed, Direct hunted | 2,969 | −69 |
| Meal crossed, Direct sheltered | 30,561 | −90 |
| Direct crossed, Meal gathered | 28,393 | +172 |
| Direct crossed, Meal hunted | 1,415 | +21 |
| Direct crossed, Meal sheltered | 18,579 | +23 |

On the separate probes, Meal alone favored crossing over gathering at 17,773 decisions. For those decisions the average estimated food value was 1.00 points and the observed value was 1.28. Crossing reduced survival by 0.84 points compared with gathering when both copies resumed split. Both policies also lost some lives crossing instead of sheltering, where food had no value. The data point to a broader issue with when the agents initiate crossings. They cannot attribute every loss to undervaluing food.

## How did the result vary by environment?

| Hidden route schedule | Simple cancellation vs split, lives per 10,000 | Meal vs Direct, lives per 10,000 |
| --- | ---: | ---: |
| Two changes, 94% favored clearance | +2.57 | −5.34 |
| Two changes, 75% favored clearance | +2.42 | −1.64 |
| Stable, 75% favored clearance | +2.29 | −4.01 |
| Four changes, 94% favored clearance | +1.75 | −1.95 |

The signs agreed across the four settings. Several individual intervals included zero. All settings share the same small world and complementary route reliabilities. The [next experiment](../../docs/roadmap.md) should test a higher evidence requirement for initiating a crossing, evaluated against simple cancellation and ignoring route history entirely.

## Reproduction and data

The [training notebook](../../notebooks/NeuroRL-Meals.ipynb) runs on a Google Colab CPU. It fits the base policies, stress and confidence models and decision rules from scratch on seeds 18200–18327. Each seed uses 8,192 split training trajectories for the timing rules. The [runtime receipt](runtime.json) identifies Python, NumPy and the training source hash. The notebook exports [frozen policies and training counts](policies.csv). The [builder](../../tools/build_meals_notebook.py) assembles the notebook from the [training modules](../../neurorl/forage/meals_train.py).

We replayed the frozen fits locally with 14 policies, eight starts, balanced initial routes and 512 trials per start in each primary world, 256 in each secondary world. That gives 22,020,096 scored agent episodes plus independent diagnostics. To reproduce the tables and figure from the saved fits, run these commands from the repository root with Python 3.11 or later.

```powershell
python -m pip install -r requirements-rl.txt
python -B -m neurorl.forage.meal_cost --workers 2
python -B tools/plot_meals.py
python -B -m unittest discover -s tests
```

- [Evaluator](../../neurorl/forage/meal_cost.py) · [Tests](../../tests/test_meals.py) · [Plot](../../tools/plot_meals.py)
- [Scores by seed](scores.csv) · [Means](summary.csv) · [Paired contrasts](contrasts.csv) · [Planned decisions](decisions.csv)
- [Time until eating](delays.csv) · [Predicted and observed food effects](probes.csv) · [First differing action](first.csv) · [Decisions on the same probes](offers.csv)

Rates in CSV files are fractions. Counts in the scores are per episode. Delay and first-difference files contain raw counts. In the probe file, observed value is (better − worse) divided by all offers in a cell. In the exploratory offers file, divide the predicted sum, food gain or crossing gain by offers for the mean predicted food value, observed food value or observed advantage of crossing over staying. A positive gain favors the first action in each comparison.
