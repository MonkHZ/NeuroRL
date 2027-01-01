# When should the agent trust its escape forecast?

[Results](../results/trust/) · [Earlier evidence](../results/confidence/) · [Roadmap](roadmap.md)

## Planned test

The last experiment found that deciding whether to flee before considering the route forecast reduced starvation and narrowed the range of successful behavior. Here the agent learns when to allow an exception. All new agents use the same adaptive reward, action values, learned stress reset, hidden Markov filter and observations. No agent learns from rewards for diversity.

When a predator is near, **split** first decides whether to cross using the pooled policy, then uses the forecast to choose the route if crossing. **Joint** lets the forecast affect both decisions. They only disagree when confidence would start or cancel an escape. The new gate chooses between those two actions on disagreements. When both would cross, the same forecast chooses the route. This tests trust in the forecast for timing. It leaves the forecast itself unchanged.

## Training fixed before testing

Fit 96 independent sets on Google Colab, seeds 17200–17295. For each, repeat the [previous model training](confidence.md) on fresh samples. Simulate 8,192 additional 60-turn training episodes with the split policy. Balance the physical starts. As in training the filter, sample the initial route and episode reliability (72% or 96%) with equal probabilities and reverse the favored route independently with probability 3.5% between turns.

At each disagreement in these episodes, use a simulator copy to try the joint action once and then resume the split policy with its own updated state and observations. Reuse the same underlying random draws through the episode's original end. Compare survival at turn 60 with the original split trajectory. This is one step of policy improvement using paired Monte Carlo returns. It assumes a simulator that can replay a decision during training. Only differences in final survival and observable features enter the learner. The learner sees neither the hidden route nor the future draws. No copies or free attempts are available during evaluation.

Fit separate additive ridge regressions for starting and cancelling a crossing. Predict the change in survival probability using indicator variables for each level of the following features, with an unpenalized intercept and a fixed penalty of 128 on the sum of squared coefficients in the summed squared-error objective.

| Input | Levels at the time of choice |
| --- | --- |
| Forecast confidence | Higher of the two clearance probabilities, below 60%, 60% to below 70%, or at least 70% |
| Hunger | Current energy, one through six units |
| Recent danger | Predator nearby on zero, one or two, or three or four of the previous four turns, excluding the current turn |
| Time since a successful escape | Never, 1–3 turns, 4–9 turns or at least 10 turns since a nonfatal near-predator crossing ended in quiet |

Accept the joint action only if predicted survival gain is positive. Default to split without training data for a direction. Apply this frozen rule at every disagreement, including later states that the split training policy might rarely visit. No threshold search or test-time refitting.

## Comparisons and decision criteria

Primary comparisons subtract each of four controls from the full learned gate. These are always split, always joint, a gate trained on confidence and proposal direction alone, and the adaptive agent without route history. Secondary controls omit hunger, recent danger, elapsed time or the confidence magnitude individually. Include fixed weights and survival reward alone. All learned gates share training returns. The proposal direction remains visible in every gate, and the underlying policy and forecast can still reflect correlated inputs.

Use the [same four evaluation environments](confidence.md) with new random draws. Balance eight starts and both initially favored routes. Average the two primary worlds equally within seed, each with two unexpected switches and 512 paths per start. One world has 94% versus 6% clearance and one has 75% versus 25%. Check stable noisy routes and four frequent switches separately with 256 paths per start. Share the underlying events across policies. Charge every actual crossing to the agent.

Compare 60-turn survival, the probability that two successful paths use different food and defense patterns, and the probability that they sustain different patterns across both halves. Compare pairs within a policy, start and initially favored route, with both crossings counted as movement. Require each lower interval endpoint above 0, −1 and −0.5 percentage points respectively. Use 6,000 paired seed resamples with seed 17931 and two-sided 98.75% percentile intervals, adjusting across four comparisons. Report each comparison separately. A gain over joint alone cannot establish a gain over split.

Report starvation, injury, escape frequency, better-route selection, changes to feeding decisions, alternate pattern boundaries, action-share distance, dominant route and when the gate accepts a recommendation. Check agreement of the learned gates on the same decisions as well as their effects in separate rollouts. These breakdowns and comparisons outside the four primary tests are descriptive. A feature can change decisions without improving outcomes.
