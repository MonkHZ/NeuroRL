# Stress recovery, missed meals and additional emotions

This plan precedes the new runs. The [earlier timing experiment](../results/timing/) found that reading recent stress cost survival. We now ask which decisions caused the gap, whether faster recovery helps, and how four additional signals affect the outcome. These are engineering hypotheses about the simulator.

## Diagnose the earlier policies

Use the 64 saved memory policies on the standard world. Compare the actual action with the same policy reading load zero at the very same physical state. Call an action a **skipped food attempt** if the actual choice is shelter or move and the alternative is gather or hunt. Food is uncertain, so record expected immediate retained food under the alternative as well. Also track cases where both choices seek food, both defer it or stress prompts feeding.

Compute two interventions by finite-horizon dynamic programming. On the first disagreement of any kind, force the alternative once and then restore the original policy, including its normal memory update. Separately do this at the first skipped food attempt on each path. Estimate event probabilities, timing, and the change in survival, injury deaths and starvation. Report both unconditional changes and changes conditional on reaching the event. The two interventions can overlap.

For the full survival gap, also tally each visited state's probability times the difference in future survival between the two actions **with zero readout thereafter**. Sum over states and turns. This telescopes to the exact difference between always reading zero and always reading the true load. Check the identity for each seed. Group by action pair, energy, health, food abundance, patch, predator and load. These contributions depend on which policy supplies the subsequent actions.

## Fresh recovery test

Use 96 new paired fitted Q seeds (12100–12195), 192 samples per physical state and action on the standard world, 100 iterations and discount 0.97. Share physical draws across the reward and memory rules. Test greedy decisions on the standard world and two unseen shifts, drought and higher injury risk. Start in each of eight physical settings with no recent stress. Compute exact 60-turn survival and cause of death.

The primary comparison keeps the existing memory-trained action values frozen. Change only the way the four-level load recovers. **Fast recovery** clears residual stress after any turn ending with no nearby predator and no new injury. A hit still raises load even if the predator leaves. The existing rule reduces it by one on an uneventful quiet turn or two after quiet shelter. Danger can return in either case.

Also test retraining with fast recovery, accelerated recovery restricted to quiet destinations with scarce food, and reading zero throughout play after normal memory training. Include immediate alarm, the previously calibrated constant of 0.025 and survival alone. All other reward terms and the physical world stay fixed within the primary comparison.

## Four exploratory signals

Add each term separately to training with fast recovery. A turn has to end alive to earn a bonus. No signal directly rewards diversity. Values are hand-set before training. The agent learns action values from these consequences.

| Signal | Extra reward or cost | Prediction and risk |
| --- | --- | --- |
| Relief | +0.06 when a nearby predator disappears without injury | Faster escape, possibly repeatedly seeking danger to trigger relief |
| Frustration | −0.045 for immediately repeating the same gather or hunt after it yielded no food | More switching after failure, possibly abandoning a good patch too early |
| Curiosity | +0.08 × room for entering the other patch for the first time, from quiet and without injury | Earlier exploration with spare energy, possibly wasting food reserves. A first visit uses the opportunity even if no bonus was paid |
| Liking | +0.04 × (6 − energy)/5 × min(kept food, 2)/2 | Prefer a small reliable meal when hungry, possibly delaying eating until the reward is larger |

Room is min(1, (energy − 1)/2). Frustration tracks the last failed feeding action for one turn. Curiosity remembers whether the agent has already moved during this episode. Include these flags in the state. These names describe simplified functions. No human emotion ratings or neural measurements are involved.

## Decision criteria

Use the [successful strategy measures](strategies.md) on the standard world, with 512 paths per start per policy. Share environmental uniforms within a seed and average each policy's scores equally across starts. Use 4,000 joint training-seed bootstrap resamples (seed 12409). The primary contrast is fast recovery at evaluation versus ordinary memory, using all seeds without survival filtering.

Call this a survival improvement preserving diversity only if the lower bounds of the two-sided 95% intervals exceed zero for survival, −1 percentage point for different overall patterns, and −0.5 points for distinct patterns persisting through both halves. These are practical tolerances chosen for this experiment. Report continuous action-share distance and alternative category cutoffs too. An interval crossing a tolerance is inconclusive. Drought, higher danger, retraining and all emotion comparisons are exploratory. Compare each emotion with retrained fast recovery and treat any promising result as a candidate for fresh replication. No multiplicity correction.
