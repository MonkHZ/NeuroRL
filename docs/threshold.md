# How much evidence should start an extra escape?

[Completed study](../results/threshold/) · [Previous results](../results/meals/) · [Roadmap](roadmap.md)

## Question and decision rule

The adaptive forager can estimate which route is safer. The split policy decides when to flee without that forecast and uses it to select the route. The joint policy also uses it to decide when to flee. A disagreement either starts a new escape or cancels a planned one.

Keep every proposed cancellation, exactly as in the simple veto. For a proposed **extra start** only, predict the change in the chance of survival to turn 60 from crossing instead of gathering, hunting or sheltering. Accept only if the estimate strictly exceeds a positive threshold. Ties and missing training support leave the original split action in place. The agent can still take any escape already agreed on. This threshold concerns survival advantage, distinct from confidence in the identity of the safer route.

Repeat the [direct survival fit](meals.md) on Google Colab. Use the same simulator, reward, stress regulator, observation history, route predictor, features and ridge penalty. Fit each seed on 8,192 training lives with paired continuations at contested decisions. Use the Direct estimate with normal food. The separate food-cost estimate plays no role. No hidden switch times, outcomes of unchosen actions or future meals are available during play.

## Choose once on validation

Use 32 fresh policy seeds 19100–19131 and separate paired events. Compare positive thresholds of **0.25, 0.5, 1, 2 and 4 percentage points** against zero and never starting an extra escape. Use both primary environments, eight physical starts and 512 trials per start, balanced over the initially favored route. Average environments equally within seed, then average seeds.

Select the positive threshold with highest validation survival among those that initiate at least one extra crossing per 100 lives on average and keep variety and persistence within the limits below relative to both zero and cancellation alone. The activity floor prevents choosing a copy of the simple veto. Use point estimates for selection. Break ties in favor of the higher threshold. If none qualifies, use 0.25 points as a declared fallback and report that outcome. Save the choice before scoring test lives. No retuning.

## Fresh test

Use 128 additional Colab fits, seeds 19200–19327. Reuse the [four settings](confidence.md) and paired evaluation method from the [previous study](meals.md). Primary results average the two worlds with two surprise route changes and 94% or 75% favored clearance, each with 512 trials per physical start. Also evaluate stable and four-change worlds with 256 trials per start. Each episode lasts up to 60 turns.

Three planned comparisons use the selected threshold minus each of the following.

1. **Zero threshold** accepts any positive predicted advantage, keeping identical cancellations. This isolates stronger evidence.
2. **Cancellation alone** never initiates an extra escape. This asks whether any remaining starts earn their cost.
3. **No route evidence** uses the same adaptive base without the route forecast. This tests the overall value of the intervention.

For each comparison, require the lower paired interval limits to exceed zero for survival, −1 percentage point for successful variety and −0.5 percentage points for persistent differences. Report all three decisions separately. Require wins on the first two comparisons to recommend adding the threshold to cancellation alone. Use two-sided 98⅓% percentile intervals with 12,000 paired bootstrap samples of training seeds, random seed 19931, adjusting across the three comparisons. Report net survivors per 10,000 lives. Use the same survivor-pair categories, stratification by physical start and initially favored route, and persistence across both halves as before.

## Diagnostics

Report the entire threshold sweep, unrestricted joint choice, split, the original Direct learner with learned cancellations, fixed weights and survival reward alone. Measure skipped gathers and hunts, later meals, cancelled crossings, starvation, injury and alternate and continuous measures of diversity. Attribute paired survival differences against zero and cancellation alone to the first action that differs. Include the rest of each life in that comparison.

Check whether larger predicted gains signal better outcomes on independent split trajectories in both primary environments, 128 paths per start. Group proposed starts by predicted advantage and displaced action. Replay crossing versus staying for one decision and resume split in both copies. This checks predictions on common histories. It does not measure the value of following the entire threshold policy. All diagnostics, other contrasts and secondary environments are descriptive.
