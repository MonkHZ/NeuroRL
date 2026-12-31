# Escape routes that change without warning

[Home](../../README.md) · [Plan saved before training](https://github.com/MonkHZ/NeuroRL/blob/0557ed8b352ddc655cb5fcc85d304cf558e1fe5c/docs/routes.md) · [Google Colab notebook](../../notebooks/NeuroRL-Routes.ipynb) · [Next steps](../../docs/roadmap.md)

**Route information helped the agent choose a better crossing and varied the ways it survived. None of the three ways of using it improved survival over the matched baseline.** When information guided action selection, the agent attempted more escapes, and starvation accounted for most of the survival loss. Giving the stress regulator the same information added little.

![Survival, variety and persistence changes for the three candidates with paired intervals](comparison.svg)

## 1. Where should the agent use its sense of control?

We trained 96 paired test seeds on Google Colab. All four primary agents learn both foraging actions and when to clear stress. We vary which learner can use the outcome of the most recent escape. All four share training samples. We scored 60-turn survival by simulation with the same changes and random draws across agents.

| Where escape evidence enters | Survival | Different successful patterns | Distinct patterns lasting both halves | Better route chosen when escaping |
| --- | ---: | ---: | ---: | ---: |
| Neither decision | **85.46%** | 39.40% | 4.35% | 50.89% |
| Stress regulation only | 85.44% | 39.56% | 4.36% | 51.49% |
| Action selection only | 84.41% | **47.43%** | 4.57% | **68.27%** |
| Both decisions | 84.43% | 47.25% | 4.52% | 68.19% |

A successful pair compares two surviving paths from one trained policy, the same physical start and the same initial favorable route. Patterns describe hunting versus gathering and shelter versus movement. Both routes count as movement. In a persistent pair, each path must keep its own category from turns 1–30 through 31–60, and the categories must differ. Both percentages use all successful pairs as the denominator. Neither score enters training.

### Planned comparisons

Differences are in percentage points against the learner with neither input. Brackets are two-sided 98.33% paired bootstrap intervals. We resampled the 96 seeds 6,000 times and adjusted for three candidate agents. To pass, the lower endpoints must exceed zero for survival, −1 point for variety and −0.5 points for persistence.

| Input | Survival change | Variety change | Persistence change | Result |
| --- | ---: | ---: | ---: | --- |
| Stress | −0.02 [−0.05, +0.005] | +0.16 [−0.13, +0.50] | +0.01 [−0.04, +0.06] | No clear survival change |
| Action | −1.05 [−1.43, −0.70] | +8.03 [+5.44, +10.63] | +0.21 [−0.13, +0.55] | Lower survival |
| Both | −1.04 [−1.41, −0.69] | +7.85 [+5.33, +10.38] | +0.17 [−0.16, +0.50] | Lower survival |

All three met both planned diversity tolerances. No interval established a gain in persistent variety. Adding evidence to the stress regulator when actions already used it shifted survival by just +0.012 points [−0.017, +0.040]. Stress still influenced behavior. Giving both learners the information reduced deliberate resets from 9.23% to 7.19% of live turns compared with action selection alone.

## 2. What happened during an escape?

The predator can follow the agent across a ridge or through the woods. Both routes cost one energy, take a turn and lead to the other patch. The ridge offers an 88% chance of reaching plentiful food, compared with 60% through the woods. Base injury risks near a predator are 18% and 6% respectively, multiplied by 0.8 in the grove or 1.2 in the meadow.

One route clears the predator 94% of the time and the other 6% conditional on surviving the move. We reverse these odds without warning before a random turn from 14–23 and again from 35–46. The initial favorable route is balanced. No learner sees the schedule. Stress and route memory persist across changes. There are no separate probe trials.

For example, the agent escapes by the ridge. It now favors the ridge. A reversal can make that memory wrong while the agent is feeding. Only after trying a crossing near a predator can the agent update the memory. A failure favors the other crossing. A success favors the one it took. The inference rule uses one observation and assumes the routes have opposing strengths. The **values of acting or clearing stress** given this memory are learned.

| Near-predator behavior | Neither | Stress only | Action only | Both |
| --- | ---: | ---: | ---: | ---: |
| Crossings per episode | 6.45 | 6.47 | 7.84 | 7.81 |
| Fraction of live danger turns spent crossing | 27.37% | 27.51% | 37.29% | 37.06% |
| Death by starvation | 12.95% | 12.99% | 13.87% | 13.85% |
| Death by injury | 1.59% | 1.57% | 1.71% | 1.72% |

Action selection raised the chance of choosing the better escape by 17.38 points. It also led to **1.39 additional escape attempts** per episode. Starvation rose 0.92 points and injury deaths rose 0.13 points. Each extra crossing consumes a turn that could be spent feeding. The next section tests one way to separate those effects.

### Recovery after a reversal

| Within eight turns | Neither | Stress only | Action only | Both |
| --- | ---: | ---: | ---: | ---: |
| Wrong or missing route memory corrected | 58.44% | 58.49% | 67.16% | 67.03% |
| Reached safety when initially threatened | 93.45% | 93.49% | 94.75% | 94.62% |
| Subsequently attempted food in the same window | 89.12% | 89.13% | 91.36% | 91.15% |
| Mean turns from reversal to safety, capped at eight | 3.07 | 3.08 | 3.22 | 3.23 |
| Mean turns from reversal to post-escape feeding, capped at eight | 4.54 | 4.55 | 4.54 | 4.55 |

The first row uses live agents with wrong or missing memory at a change. Even for agents that ignore memory, we track what the observation rule would have inferred. The remaining rows use agents with a predator nearby at a change. The two samples can differ across policies. A death before the event counts as a failure. An event on the reversal turn counts as one turn. These observations measure the first correction, not sustained recognition of the new route.

## 3. What if route information only decides which crossing to take?

We [specified an exploratory follow-up](../../docs/route-choice.md) after seeing the extra crossings. We reused all 96 frozen policy sets and made fresh draws of hazards, food and change times. The baseline decides whether to cross and whether to reset stress. Only when it already chose an escape can the second policy recommend a different crossing. If that second policy prefers to stay, we keep the original crossing. This preserves the immediate decision to flee at a given state. Resulting states and later actions can differ.

| Separate replay | Survival | Variety | Persistence | Crossings per episode |
| --- | ---: | ---: | ---: | ---: |
| Neither decision uses evidence | 85.48% | 39.46% | 4.37% | 6.46 |
| Unrestricted action selection | 84.34% | 47.42% | 4.56% | 7.84 |
| Use the learned recommendation only between crossings | **85.40%** | **40.31%** | 4.26% | 6.27 |
| Always take the route favored by the last outcome when known | 85.03% | 40.44% | 4.27% | 6.26 |

**The restricted recommendation recovered 1.06 survival points over unrestricted action selection** [+0.74, +1.38]. Compared with neither, the survival change was −0.08 [−0.21, +0.05], variety rose +0.84 [+0.11, +1.61] and persistence changed by −0.12 [−0.25, +0.01]. This is a promising compromise to test on fresh training seeds. It did not establish a survival improvement over neither. Its survival effect versus neither was +0.38 points with fixed routes but −0.57 with less reliable feedback.

### Did diversity increase among policies with comparable survival?

For a second exploratory analysis, we matched policies using survival in the independent replay. We scored the original paths in the resulting groups. We used a floor of 80% survival, shared half-point bands weighted by the smaller group count, and 2,000 paired seed bootstrap samples with rematching. Estimates below use 95% intervals.

| Candidate versus neither | Overlap | Scoring survival, candidate / neither | Variety difference | Persistence difference |
| --- | ---: | ---: | ---: | ---: |
| Stress | 87 | 85.49% / 85.52% | +0.22 [−0.44, +0.96] | −0.01 [−0.10, +0.08] |
| Action | 56 | 84.64% / 84.63% | **+5.04 [+1.98, +7.78]** | +0.04 [−0.37, +0.40] |
| Both | 57 | 84.63% / 84.62% | **+4.49 [+1.46, +7.23]** | −0.06 [−0.43, +0.29] |

For the action-only comparison, different successful patterns rose from 42.65% to 47.69%. Matching selects a subset of policies. It does not remove the average survival cost of changing the learner. The matched differences in alternative categories and continuous distances had intervals spanning zero.

**A different definition changes the interpretation.** In the full sample, action selection increased food-pattern differences by 6.84 points and defensive-pattern differences by 3.88. Alternative cutoffs and continuous distances also favored action selection there. Yet classifying paths specifically by whether they favored the ridge, the woods, neither or tied reduced measured route variety from 21.25% to 12.40%. Following the better path more consistently can narrow route preferences even while feeding strategies vary more.

## 4. How strong are the controls?

| Agent | Survival with reversals | No reversals | Weaker 75% / 25% feedback with reversals |
| --- | ---: | ---: | ---: |
| Neither | 85.46% | 85.41% | 85.42% |
| Stress only | 85.44% | 85.44% | 85.38% |
| Action only | 84.41% | 84.95% | 83.72% |
| Both | 84.43% | 84.96% | 83.72% |
| Automatic fast recovery | 82.24% | 82.24% | 82.18% |
| Fixed reward | 93.28% | 93.18% | 93.23% |
| Fixed with route evidence | 93.04% | 93.45% | 92.77% |
| Survival only | 94.66% | 94.61% | 94.74% |
| Survival with route evidence | 94.62% | 94.71% | 94.57% |
| Both, inverted evidence | 81.74% | 80.52% | 82.70% |
| Both, perfect evidence | 85.41% | 85.38% | 84.51% |

The survival-only reward was strongest in the primary test. Its successful behavior patterns differed on 28.39% of pairs. The fixed reward reached 35.03% variety and 5.05% persistence. We used the earlier fixed weights of 0.5 for food and 1 for safety. We did not retune them. The last two diagnostic rows reuse the integrated policy and either reverse its route memory or supply the true route. Even perfect information could not establish better survival than the baseline. That comparison holds the learned tables fixed.

## 5. Training and reproduction

Training used the [self-contained notebook](../../notebooks/NeuroRL-Routes.ipynb) on a Google Colab CPU with 8 validation and 96 test seeds. There were 138,240 physical transitions per seed, 14,376,960 in total. Each actor and regulator reused the same observations. Across validation, the integrated agent used the ridge for 51.92% of escape attempts and the woods for 48.08%. Both exceeded the 5% usage threshold. No tuning followed.

The simulator samples each physical state and action under three histories, unknown, ridge favored and woods favored. The simulated prior observation has 94% reliability and the training model allows a 20% reversal since that observation. Marginalizing those possibilities yields a 73.23% chance of escape on the favored route. The learned empirical means were 73.02% for a favored ridge and 73.26% for favored woods. Evaluation uses the actual history of each path, with memory starting unknown.

The actor fits the [adaptive reward](../../docs/rewards.md) with alarm and stress costs. We freeze it and fit a second decision to retain or clear stress using survival reward. Both stages use 100 fitted Q updates and discount 0.97. A blind stage averages across the equally sampled evidence categories before choosing. Clearing stress still lets new injury or continuing danger raise it. The two-route environment changes encounter rates and food access, so compare these scores within this experiment.

The main evaluation used 8,650,752 episodes across 11 methods and three settings. The exploratory replay added 4,718,592 across six methods. We used 512 paths per physical start in the main setting and 256 in each secondary setting. Both the schedule and the random draws for the four physical outcomes were shared across methods within each replay. The [frozen policies](policies.csv) and [runtime record](runtime.json) came directly from Colab. Evaluation and bootstrap calculations ran locally without further fitting.

From the repository root, run the following with Python 3.11 or later.

```powershell
python -m pip install -r requirements-rl.txt
python -B -m unittest discover -s tests
python -B -m neurorl.forage.routes
python -B tools/plot_routes.py
```

For a new training run, upload the notebook to Colab and run all cells. Unpack the two files from `neurorl_routes_15200.zip` into a separate results directory and pass that directory as a Path to `neurorl.forage.routes.replay`. To regenerate the notebook from source, run `python -B tools/build_routes_notebook.py`.

[Training code](../../neurorl/forage/routes_train.py) · [Replay and analysis](../../neurorl/forage/routes.py) · [Validation](validation.csv) · [Seed scores](scores.csv) · [Means](means.csv) · [Intervals](contrasts.csv) · [Reversal events](reversals.csv) · [Matched results](matched.csv) · [Restricted replay](restricted_scores.csv) · [Restricted means](restricted_means.csv) · [Restricted intervals](restricted_contrasts.csv)
