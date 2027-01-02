# NeuroRL progress report

[Home](../README.md) · [Reward equations](rewards.md) · [Signal guide](signals.md) · [Next experiments](roadmap.md)

The [latest study](../results/history-match/) compares the variety of successful strategies under route history and simple context at comparable survival. The long-term goal is a developmental Minecraft agent that can explore, learn from a caregiver and eventually connect language to experience. The first test is smaller. **Does changing what the agent values as its needs change help it discover several successful ways to live?**

| Question | Best evidence so far |
| --- | --- |
| Does the adaptive reward improve survival? | A simple survival objective remains the strongest benchmark in the earlier head-to-head reward comparison. |
| At similar survival, does the same agent succeed in more varied ways? | Adaptive rewards beat fixed weights on this measure, mostly through food choices. The comparison with survival alone is inconclusive. |
| Do the different strategies last? | Fewer successful pairs kept distinct patterns across both halves under adaptive rewards than under tuned fixed weights. |
| Does stress matter? | Yes. Immediate alarm changed defense. Remembered danger changed feeding, sometimes at a cost to survival. |
| Can we reduce that cost? | Faster recovery gave a small repeatable gain while preserving measured diversity. A selective rule for good feeding opportunities helped more. |
| Can the agent learn to regulate stress? | Yes. It outperformed automatic recovery. Estimating escape effectiveness gave no additional survival advantage over pooled learning. |
| Should route confidence decide when to flee? | Accepting proposed cancellations saved 2.50 lives per 10,000 over using forecasts for route choice alone. Ignoring route history still gave better survival. |
| Did learning the cost of a missed meal help? | It preserved measured diversity but cost 3.49 lives per 10,000 relative to learning directly from the same paired survival outcomes. |
| Does stronger evidence help? | A one-point cutoff saved 6.23 lives per 10,000 over accepting any positive estimate but lost 1.33 against cancellation alone. The diversity limits passed. |
| Can the agent adjust its trust in history? | Yes, with mixed benefits. It survived more often than both fixed trust rules. Only the comparison with ignoring history also passed both diversity limits. |
| Does access to more route history increase variety at matched survival? | No clear overall gain. The 512-seed replication found more variety in feeding, less in defense and a small decrease in lasting differences. |

## 1. What the agent learns

In the foraging experiments, reinforcement learning estimates the future value of gathering, hunting, sheltering and moving. The designer specifies how the outcomes of a turn combine into one reward. The agent learns which action to take. **It receives no reward for diversity.**

Food matters more when energy is low. Injury and healing matter more when health is low. Exposure to a predator costs more under stress, especially when the agent can afford to wait. Consider a gather that yields two food units without injury near a predator, at health two.

| Reward for the same outcome | Hungry, energy 2 | Well fed, energy 5 |
| --- | ---: | ---: |
| Balanced fixed weights | +0.131 | +0.131 |
| Adaptive weights | +0.160 | +0.100 |
| Adaptive with alarm and maximum recent stress | +0.115 | +0.010 |

The [worked example](rewards.md) shows the arithmetic. The [reference implementation](../neurorl/chemistry.py) also describes a broader design with separate contributions from bodily needs, liking, social feedback, threat, pain, curiosity and prolonged stress.

### Why these six signals?

Each tests a different job that might help the learner. The names are biological analogies. Cortisol is a hormone. None of the experiments measured chemistry or human emotion.

| Proposed signal | Inspiration | Behavioral prediction | Status |
| --- | --- | --- | --- |
| Alarm | Noradrenaline | Respond immediately to danger | Tested a cost for exposed actions |
| Stress | Cortisol | Stay cautious after harm, then recover | Tested memory, timing, recovery and learned resets |
| Patience | Serotonin | Give more weight to delayed outcomes | Proposed learning experiment |
| Attention | Acetylcholine | Learn more from informative observations | Proposed learning experiment |
| Bond | Oxytocin | Give more weight to trusted feedback and demonstrations | Proposed social experiment |
| Liking | Endogenous opioids | Reinforce particularly pleasant outcomes | Tested a simplified food bonus |

The dopamine analogy is the prediction error used to update learned values when outcomes differ from expectations. Today's agents learn from one combined reward. The proposed system would also learn to interpret events and estimate future value separately for each reward component. The [signal guide](signals.md) explains the differences between the reference equations and the experiments.

## 2. Checking the blueprint and existing models

**Pilot replay.** All 108 printed values and 13 checks across 12 examples matched the blueprint. One previous-threat input for event E11 was inferred from the printed result. That row checks internal consistency. Reproducing the arithmetic cannot validate the behavioral hypotheses. [Pilot viewer](../results/pilot.html) · [Assumptions](protocol.md)

**Local language models.** SmolLM2 1.7B, Granite 3.3 2B and Qwen2.5 3B ran locally on the RTX 5070. The [small study](screen.md) covered 30 scenes, two phrasings, 360 ratings and 405 one-step action choices. Only teaching met the exploratory agreement threshold of 0.67 across nine dimensions. Agreement was 0.708 for teaching, 0.414 for threat and 0.115 for control. Raising one internal signal changed 0, 4 and 0 of 45 paired decisions respectively.

We kept these ratings out of the RL rewards. The separate [300-event study](protocol.md) is prepared and unscored. Its primary criterion requires seven of nine dimensions to reach 0.67.

## 3. Testing a standard RL task

On slippery 4×4 FrozenLake, the agent tries to reach the goal within 100 turns. We tested Q-learning, SARSA and learned action values on top of the three models' frozen representations. The language models' weights stayed unchanged. Across the original experiment and fresh-seed follow-up, 900 training runs used 18 million transitions.

| Follow-up goal probability | Original | Fall penalty only | Fixed | Adaptive |
| --- | ---: | ---: | ---: | ---: |
| Q-learning | 65.0% | 71.9% | 70.8% | 70.9% |
| SARSA | 63.3% | 70.6% | 68.4% | 70.4% |
| SmolLM2 features | 32.5% | 43.3% | 30.5% | 37.6% |
| Granite features | 26.9% | 41.7% | 32.9% | 32.1% |
| Qwen features | 39.4% | 64.1% | 42.7% | 44.3% |

A simple fall penalty explained much of the improvement. Adding progress gave slightly higher tabular means. We found no consistent advantage from adapting the risk weight. The next environment deliberately created competing needs. [Full results](../results/lake/comparison.md) · [Design](benchmark.md)

## 4. Making survival and diversity compete

The [foraging world](forage.md) has 144 physical states. The agent manages energy and health across two patches with changing food availability and predator proximity. It must survive 60 turns. We also test drought and increased injury risk.

In the first 24 paired Q-learning seeds, changing one aspect of the situation produced a **viable switch** when the agent changed its choice and both actions came within two percentage points of the best 30-turn survival probability under optimal continuation.

| Q-learning | Tuned fixed | Adaptive |
| --- | ---: | ---: |
| Viable switches | 41.84% | 46.12% |
| Effective number of actions used | 2.73 | 3.11 |
| Turns spent hunting | 2.08% | 10.47% |
| Survival | 88.28% | 83.21% |

Starvation explained 4.69 of the 5.07 percentage points lost. Changing food and health weights alone gave a similar result. The original instantaneous stress term added little. The three frozen model variants showed no clear switching gain over tuned fixed weights.

We then tried five adaptation strengths. All three tabular learners selected zero adaptation on validation. Across 48 fresh Q-learning seeds, full adaptation again increased switching by 3.26 points and reduced survival by 5.27. [Results and intervals](../results/forage/comparison.md) · [Offline policy explorer](../results/forage/explorer.html)

## 5. Do successful strategies differ at comparable survival?

We trained 640 policies across 160 seeds and simulated 2,621,440 episodes. For each policy, compare two successful runs from the same starting conditions. Classify each run by its mix of hunting versus gathering and sheltering versus moving. For **persistence**, both runs must keep their own category in turns 1–30 and 31–60, and the two categories must differ. The denominator remains all successful pairs.

We matched policies with at least 80% survival in shared half-percentage-point bands. Before matching, survival averaged 87.59% with tuned fixed rewards and 82.99% with adaptive rewards.

| After matching | Tuned fixed | Adaptive | Difference in percentage points, 95% interval |
| --- | ---: | ---: | ---: |
| Survival | 85.58% | 85.56% | −0.02 [−0.06, +0.02] |
| Different overall patterns | 50.58% | 55.11% | **+4.53 [+1.53, +7.30]** |
| Different food patterns | 15.12% | 25.78% | +10.66 [+6.18, +14.46] |
| Distinct patterns that persisted | 6.74% | 5.22% | **−1.52 [−2.10, −0.87]** |

The increase in overall variety held under different cutoffs and a continuous comparison against tuned fixed rewards. Against survival alone, the estimated difference was −1.80 points [−4.65, +1.07] and depended on the metric.

**Interpretation.** There is evidence for more varied food choices among comparably successful policies. Matching selects a subset of policies. It cannot remove the original survival cost. Random food and predator events can lead one policy down different paths, so these results leave open whether the agent learned several durable plans. [Matched study and sensitivity checks](../results/strategies/)

## 6. Separating immediate alarm from remembered danger

We introduced an immediate alarm, a four-level memory that rises after injury or continuing danger, and recovery in quiet conditions. Hunger can reduce the extra cost of exposure when waiting is dangerous. This series used fitted Q-learning. Compare results within each experiment because the training procedure and seed samples changed.

In the [first 32 paired seeds](../results/strategies/), the agent sheltered or moved near a predator on 41.39% of turns with the original adaptive reward, 67.12% with alarm and 68.76% with alarm plus memory. Most immediate defense came from alarm. Changing only the remembered stress from minimum to maximum changed 23.63% of decisions in quiet states with at least three energy units.

The [timing study](../results/timing/) then separated training with memory from consulting it during play. We calibrated a constant caution penalty on 16 separate seeds and evaluated 64 fresh paired seeds.

| Training and play | Survival |
| --- | ---: |
| Alarm alone | 88.05% |
| Alarm with calibrated constant caution | 88.34% |
| Train with memory, show the agent its true recent stress | 87.95% |
| Same training, reassign recent stress randomly within each turn | 87.11% |
| Same training, show zero recent stress | **89.10%** |

The zero setting leaves the current predator visible. Training with memory and then showing zero beat alarm alone by 1.05 points. Reading real history beat shuffled history by 0.84 points, yet cost 1.15 points versus zero. Injury deaths fell from 0.62% to 0.54% while starvation rose from 10.28% to 11.51%. The timing of stress matters, and its value during learning can differ from its value during action selection.

## 7. Which meals did stress cost?

We replayed the same 64 policies, keeping the physical state fixed. A **skipped attempt** means the agent sheltered or moved where it would have tried to gather or hunt with zero recent stress. Even an attempted meal can fail.

- 55.90% of episodes included a skip. The first occurred on turn 24 on average among those episodes.
- 95.10% of skips occurred where food was plentiful. In 82.01% the agent still had four of six energy units.
- **51.56% of all skips** occurred with full health, four energy, plentiful food and a nearby predator.
- Restoring only the first skipped attempt and resuming the normal policy raised survival by 0.51 percentage points [0.47, 0.56]. A separate calculation attributed about 88% of the total survival gap to skipped food attempts under a specified continuation rule.

The agent often missed a chance to build reserves well before it ran out of energy. [Replay method and breakdown](../results/recovery/)

## 8. Can recovery preserve diversity?

The [planned experiment](recovery.md) kept the learned policy fixed in 96 fresh seeds. Ordinary recovery reduces stress gradually. Fast recovery clears it after a turn that ends without injury and without a nearby predator.

| Same learned policies | Ordinary | Fast recovery |
| --- | ---: | ---: |
| Episodes with a skipped attempt | 56.33% | 49.52% |
| Survival | 87.80% | 87.98% |
| Different successful patterns | 50.28% | 50.40% |
| Distinct persistent patterns | 5.62% | 5.64% |

The survival gain was **+0.177 percentage points** [0.163, 0.191], roughly two extra successes per thousand episodes. Both diversity measures passed the planned preservation thresholds. The gain was 0.43 points in drought. Retraining with the faster rule gave a less certain survival benefit.

**The strongest control matters.** In this same experiment, training with memory and showing zero stress during play reached 88.98% survival. A survival-only reward reached **97.11% survival, 44.94% overall variety and 7.80% persistent variety**. It also survived drought 78.77% of the time versus 53.72% for fast recovery. These comparisons include every seed without matching on survival.

### Feeding while a predator is still present

On a [separate 96 seeds](meal-window.md), fast recovery again improved survival by 0.17 points. We also tried ignoring recent stress for a single decision in a rich patch with energy at most four, health at least two and a predator nearby. The agent still saw the predator and kept its stress history.

This changed 1.05% of live choices. Survival rose from 88.38% to 88.98%, a gain of **0.59 points** [0.53, 0.66] using unrounded values. Overall variety went from 48.94% to 48.81% and persistence from 5.78% to 5.96%. Always showing zero stress reached 89.28% survival. The selective rule is hand-designed and exploratory. The two seed samples have separate baselines. [All recovery results](../results/recovery/)

## 9. Four additional emotion-inspired experiments

Each rule was tested separately against agents **retrained** with fast recovery. This explains why the reference row differs from the fixed-policy experiment above.

| Signal | What changed | Survival | Different patterns | Distinct and persistent |
| --- | --- | ---: | ---: | ---: |
| No extra signal | Fast recovery during training and play | 87.94% | 50.83% | 5.52% |
| Relief | Reward escaping danger without injury | 86.59% | 49.30% | 5.42% |
| Frustration | Penalize immediately repeating a failed food action | 86.30% | 57.47% | 4.84% |
| Curiosity | Reward the first safe move to the other patch when energy permits | 87.38% | 55.50% | 5.42% |
| Liking | Reward retained food more when hungry | 87.36% | 46.96% | 6.72% |

- **Relief** increased defensive choices, yet time near predators rose from 9.98 to 13.86 turns per episode. This raises a question about whether the agent finds opportunities to earn relief repeatedly.
- **Frustration** cut retries from 75.02% to 44.60%. **Curiosity** increased early moves from 84.95% to 96.02%. Their apparent diversity gains disappeared or reversed under alternative category boundaries.
- **Liking** increased persistence by 1.20 points and narrowed overall variety. It is worth comparing with an equally sized energy bonus.

All four reduced survival at the strengths tested. [Paired effects chart](../results/recovery/effects.svg) · [Exact rules and predictions](recovery.md) · [Results](../results/recovery/)

## 10. Learning when to clear stress

We trained a second learner on Google Colab to keep or clear stress before the frozen forager acts. The agent could estimate how much moving changed the chance of escaping a predator from separate trial outcomes. We tested 96 fresh seeds in two held-out conditions and simulated 7,077,888 paths. These environments have weaker shelter than the previous studies.

| Stress policy | Survival | Different patterns | Distinct persistent patterns |
| --- | ---: | ---: | ---: |
| Automatic fast recovery | 87.548% | 49.98% | 6.79% |
| Learned reset without an escape estimate | 89.563% | 49.81% | 7.23% |
| Learned reset with an escape estimate | 89.560% | 49.80% | 7.24% |

Learning improved survival over automatic recovery by 2.01 points and met the planned diversity tolerances. Alternative category boundaries showed a 2.61-point variety loss. The primary comparison against the learner without the estimate failed. Exchanging the control estimates changed the immediate physical action on only 0.012% of visited turns. Survival alone remained the strongest benchmark at 96.80%. [Full report and uncertainty](../results/control/) · [Colab training notebook](../notebooks/NeuroRL-Control.ipynb)

## 11. Testing two escape routes that change without warning

We trained 96 new test seeds and eight validation seeds in Google Colab. The last escape outcome could inform stress regulation, action choice, both or neither. The better crossing changed twice at unannounced times. Every attempt used energy and a turn.

| Where route evidence enters | Survival | Different patterns | Distinct persistent patterns |
| --- | ---: | ---: | ---: |
| Neither | 85.46% | 39.40% | 4.35% |
| Stress only | 85.44% | 39.56% | 4.36% |
| Action only | 84.41% | 47.43% | 4.57% |
| Both | 84.43% | 47.25% | 4.52% |

All three candidates preserved the planned diversity metrics. None improved survival. The action-informed agent took the better crossing 68.27% of the time versus 50.89%, but tried 1.39 more crossings per episode. Starvation accounted for most of its 1.05-point survival loss. Survival alone reached 94.66%.

Among policies matched on independently estimated survival, action selection increased overall variety by 5.04 points under the original categories. Alternative measures were inconclusive and the fraction of pairs with different dominant routes fell. In a separate exploratory replay, using a learned route choice only once the agent decided to flee gave a smaller +0.84-point variety gain with an uncertain −0.08-point survival difference. [Full report](../results/routes/) · [Training notebook](../notebooks/NeuroRL-Routes.ipynb)

## 12. Longer memory and confidence after failed escapes

In [96 new Colab fits](../results/confidence/), each agent learned how often a favored crossing changes and how reliable its outcomes are. It could use this estimate in a joint choice among five actions, or only to select a route after deciding to flee. We compared 11 policies across four environments in 12,976,128 simulated lives. The main comparison averaged two levels of noise with two unexpected reversals each.

- **Decision structure mattered most.** Splitting raised survival from 83.71% to 85.42% with full history, mainly through fewer starvation deaths. Variety fell from 43.46% to 37.74% and persistent differences fell from 4.59% to 4.19%. Both diversity tests failed.
- **Longer memory made a small difference.** Compared with remembering only the last outcome and its age, full history improved split survival by 0.022 points and passed both diversity tolerances. The agent without route history still survived slightly more often at 85.51%. Survival reward alone reached 94.75%.
- **Elapsed time was informative.** On failures following a success on a truly favorable crossing, ranking real reversals versus unlucky failures improved from 0.500 AUC for the failure alone to 0.672 for full history. The previous success, elapsed time and failure reached 0.785. At the 50% cutoff this simpler estimate still classified every selected failure as a change. Its effect on actual behavior remains open.

[Full comparison and diagnostics](../results/confidence/) · [Study plan](confidence.md) · [Training notebook](../notebooks/NeuroRL-Confidence.ipynb)

## 13. Learning when to trust an escape forecast

We trained 96 sets of policies on Google Colab. The timing rule learned from 1,792,961 paired decisions in which the simulator tried accepting and rejecting the forecast's recommendation. The rule used hunger, recent danger, time since escape and forecast confidence. We tested it on the two unannounced reversal settings plus stable and frequent changes.

- **The main test failed.** Learned timing preserved diversity relative to always deciding when to flee separately, with survival 85.139% versus 85.186%. Compared with using the forecast for both timing and route, survival rose by 1.72 points and variety fell by 3.57 points.
- **The inputs affected behavior.** Omitting hunger, recent danger or elapsed time changed 4.10%, 3.05% and 4.12% of decisions where the two proposals disagreed. None of the three gave a clear survival advantage.
- **Cancelling and starting an escape had different consequences.** First differences that started a crossing accounted for 464 fewer survivors across paired primary episodes. Cancellations accounted for 96 more. An exploratory test on new episodes letting confidence cancel escapes only improved survival by 0.019 points over split and preserved diversity. Accepting every proposed cancellation did at least as well. These policies shared the original 96 fits.

[Results and uncertainty](../results/trust/) · [Main plan](trust.md) · [Follow-up plan](trust-veto.md) · [Notebook](../notebooks/NeuroRL-Trust.ipynb)

## 14. Replicating cancellation and learning the cost of missed meals

We trained 128 fresh policy sets in Colab and replayed 14 rules across four environments. The [plan](meals.md) specified ten comparisons. All three cancellation rules passed against using a forecast only to select a route. The simple veto saved 2.50 lives per 10,000 (99.5% interval +0.44 to +5.08). Variety rose 0.093 percentage points while persistent differences fell 0.014 points, within the planned limits.

At 2.72 million disputed training decisions the simulator compared crossing, staying and staying without food on that turn. One learner estimated the value of food separately. Another fit the survival difference directly using the same features. The food estimate was close on average in separate probes, with a predicted benefit of 1.31 points and an observed 1.35. The agent undervalued food when very hungry.

With freedom to start and cancel escapes, the meal learner passed up roughly 302 more feeding attempts per 10,000 lives. It lost 3.49 survivors per 10,000 against direct learning (−6.24 to −1.05) while staying inside both diversity limits. With cancellations only the estimate was −0.36 (−1.37 to +0.30). The adaptive agent without route evidence survived 85.749% of lives, ahead of simple cancellation at 85.653%. Survival reward alone reached 94.678%.

[Results and analysis](../results/meals/) · [Training notebook](../notebooks/NeuroRL-Meals.ipynb)

## 15. How strong should the evidence be before fleeing?

We trained 32 validation and 128 test policy sets in Colab. Validation selected a predicted survival gain above 1 percentage point before a forecast could initiate a crossing. We kept the simple cancellation mechanism and tested 13 policies across four environments. The [threshold study](../results/threshold/) covers 20,447,232 scored agent episodes.

- **Better than accepting every positive prediction.** Survival improved from 85.295% to 85.357%, up 6.23 lives per 10,000 [3.71, 8.87]. Skipped feeding attempts fell 93.5%. Variety fell 0.218 points and persistent differences fell 0.031 points. Both stayed within tolerance.
- **Cancellation alone still led.** It saved another 1.33 lives per 10,000 [0.28, 2.51]. Of the 139 net losses on matched episodes, 100 came from lives where the first difference replaced shelter. A [fresh exploratory replay](../results/threshold/#exploratory-replay-on-fresh-episodes) recovered part of the loss by protecting shelter. Neither restriction beat cancellation alone.
- **The estimate was optimistic.** In 7,660 separate probes above the cutoff the agent predicted an average gain of 1.64 points. The measured gain was 0.026 points. Relative to ignoring route evidence, the selected rule lost 7.49 lives per 10,000 overall. The direction differed between the clearer and noisier two-change settings.

[Full analysis](../results/threshold/) · [Plan](threshold.md) · [Training notebook](../notebooks/NeuroRL-Threshold.ipynb)

## 16. Learning when to follow route history

We trained 160 sets of policies on Google Colab. The first 32 selected regularization strengths before 128 held-out fits were evaluated in eight settings. In half of them both reliability and the chance of a route reversal changed without warning. The main test covered 16,777,216 agent episodes.

- **Survival increased over fixed trust rules.** The full learner gained 17.48 survivors per 10,000 over ignoring history and 17.92 over always accepting the forecast. It passed both diversity limits against ignoring history. Against always following, the lower bound for variety was −1.030 percentage points, just outside the −1 limit.
- **A simpler learner survived more often.** The context learner sees the recommended and base actions but no extra history features. Adding those features cost 4.04 lives per 10,000 and raised successful variety by 0.160 points. Persistent differences barely changed.
- **The agent adjusted gradually.** On independent probes, acceptance rose from 53.25% to 54.45% when conditions became clearer and slower to reverse. In the opposite transition it fell from 55.64% to 52.34%. The full learner was more responsive than the context control later in the episode. It overestimated the impact of its decisions.

[Results and probes](../results/history/) · [Plan](history.md) · [Colab notebook](../notebooks/NeuroRL-History.ipynb)

## 17. Comparing successful strategies at matched survival

The context learner can use the recommendation without seeing the forecast's confidence, reliability, sample count, recency or recent consistency. Both policies have the same adaptive reward. We selected the simplest survival match using only the survival counts from 96 fresh validation fits. The context learner needed to predict a survival gain above 0.40 percentage points to follow advice, while full history kept the original zero threshold. We published that choice before the independent replay.

In the first 192 test fits, history saved 1.33 lives per 10,000 [−0.50, +3.17]. That interval missed the prespecified ±3 margin, and the variety difference remained uncertain. A randomized policy followed advice at nearly the same rate as history and showed similar variety but worse survival.

We then ran a separate replication with another 512 trained policy sets and no changes to the thresholds. All 800 policy sets were trained in Google Colab. The replication gave **+1.72 survivors per 10,000** [+0.58, +2.88], inside the margin. Successful variety changed by **+0.011 percentage points** [−0.074, +0.095] and persistent differences by **−0.029 points** [−0.043, −0.015]. On the 7,112,428 lives both agents survived, the same pattern held. History gave more variation in food choices and less in defense and dominant routes. Different category boundaries and a continuous measure showed small gains. There is no clear overall advantage on the primary definition.

The original unadjusted context rule survived more often than history. Within the matched comparison, reliable routes with rare reversals favored history, while unreliable routes with frequent reversals favored context in the replication. Matching survival on average leaves these setting-specific differences open.

[Results and controls](../results/history-match/) · [Initial plan](history-match.md) · [Replication plan](history-repeat.md) · [First notebook](../notebooks/NeuroRL-Match.ipynb) · [Replication](../notebooks/NeuroRL-Repeat.ipynb)

## 18. What is ready and what comes next?

The repository contains study plans, training code, saved policies, aggregate results, offline replays, an interactive policy explorer and [automated checks](../.github/workflows/tests.yml) on Python 3.11 and 3.12. The saved representations allow CPU reproduction of the RL comparisons. Local model weights, raw replies and the original blueprint stay outside Git. [Reproduction commands](earlier-studies.md) · [Latest replay](../README.md#run-the-latest-experiment)

The earlier foraging studies evaluated survival from transition probabilities. The two-route studies use paired simulations with hidden reversal times. Successful behavior patterns come from simulated paths. Uncertainty intervals for paired differences use training seeds as the units of replication. Millions of simulated episodes in one small world give precise measurements there. They leave generalization to other worlds open.

The [roadmap](roadmap.md) puts the following questions first.

1. **When is history worth using?** Test whether recent forecast errors can tell the agent when to rely on context. Measure gains in predictable settings and losses in noisy ones. Trace which feeding and route differences persist.
2. **Can distinct strategies last on unseen maps?** Add multiple viable routes, cover and hazards. Compare against survival alone, tuned fixed weights and matched exploration. Measure routes, responses to disruption and continuous differences as well as categories.
3. **Are the new incentives helping?** Check for repeated danger seeking, test gentler frustration and curiosity, and separate liking from the value of restoring energy.
4. **Which signals can be learned reliably?** Complete the 300-event agreement study before using model labels, then test separate learned values for each reward component and the remaining internal signals.
5. **When should Minecraft begin?** Look for a reproducible advantage under those controls first. Start with nonverbal survival and exploration, then add imitation and grounded language after validating their prerequisites.
