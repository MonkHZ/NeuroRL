# Replication of escape cancellation and a test of missed meals

[Completed study](../results/meals/) · [Earlier results](../results/trust/) · [Roadmap](roadmap.md)

## Questions fixed before fitting

1. Does letting a forecast cancel an escape improve survival and preserve successful variety on fresh training seeds? Repeat the [earlier exploratory comparison](trust-veto.md) of always accepting a proposed cancellation, a learned veto and a confidence-only veto.
2. Can a forager learn the survival value of a disputed meal? Does accounting for it separately help decide whether to start or cancel a crossing, beyond observing the same situation and learning directly from survival?

## Paired training on Colab

Use 128 fresh seeds 18200–18327. For every seed train a new action policy, stress regulator and route predictor using the [previous method](confidence.md), then repeat the [trust experiment](trust.md) with 8,192 independent split-policy training episodes. The route forecast can guide where to go under split. Under joint it can also change whether to flee. The two proposals disagree only on whether to cross. A veto can accept a proposed cancellation but cannot start an extra crossing. The old rules, shared rewards and stress dynamics remain unchanged.

At every disagreement start from the same history. Compare taking the proposed crossing with the proposed alternative (gather, hunt or shelter). Also run the alternative with food withheld on that turn only. Keep the draws for attack, predator persistence, habitat and all subsequent events identical. After this first choice each branch follows split with its own state and observations until death or turn 60. A shelter action or unsuccessful food draw has zero withheld food effect by construction. All training outcomes below are binary survival to turn 60.

- **Meal cost** equals survival with the normal non-crossing action minus survival with the same action and its food withheld. This estimates the expected value of the opportunity, including the chance of failing to find food. Retain negative values.
- **Crossing gain without food** equals survival after crossing minus survival after the non-crossing action with food withheld.
- The second difference minus the first equals the survival advantage of crossing. This identity holds per training example. Estimating the two quantities separately can generalize differently.

Estimate meal cost by energy, feeding action and local food abundance, pooling across start and cancellation proposals. Shrink the energy-by-action average toward zero with 128 observations, then shrink each abundance cell toward that average with 128 observations. Shelter has zero food cost. Estimate crossing gain without food with separate ridge regressions for starting and cancelling. Include the earlier timing inputs (confidence, energy, recent danger and elapsed time since escape), health, patch, local abundance, the proposed non-crossing action, proposed route and the joint energy/action/abundance cell. Use categorical indicators, an unpenalized intercept and the previous ridge penalty of 128.

**Meal** starts a proposed crossing if its predicted gain exceeds predicted meal cost and cancels if lower. **Direct** fits the net survival advantage of crossing with the exact same regression inputs, penalty and paired episodes. Both keep the split action on ties or missing direction data. Test both unrestricted and cancellation-only versions. Also replay the gain estimate with the meal cost set to zero as a diagnostic. The earlier full gate, split, joint, adaptive agent without evidence, fixed weights and survival reward alone remain controls. No agent sees whether a future meal actually succeeds, hidden routes or potential outcomes at decision time. No reward for diversity, threshold tuning or fitting during evaluation.

## Evaluation and criteria

Use the [same four settings](confidence.md) with new seeds and shared events across agents. Primary results average the two unannounced two-switch worlds equally within each seed (94% or 75% favored clearance, 512 paths per physical start). Also report stable noisy and frequently switching routes (256 per start). Balance eight physical starts and both initially favored routes. An informative crossing consumes a turn and energy.

Use ten planned directional comparisons.

| Question | Candidate minus reference |
| --- | --- |
| Replication | Simple veto, learned veto and confidence-only veto each minus split |
| Value of the earlier rules | Simple veto minus no route evidence, learned veto minus simple veto |
| Value of meal estimates for cancellations | Meal veto minus simple veto and minus direct veto |
| Value of meal estimates for both decisions | Meal minus direct, minus the earlier full gate and minus simple veto |

For each require the lower limits above zero for survival, −1 percentage point for successful variety and −0.5 points for persistent differences. Require all three. Use two-sided 99.5% paired bootstrap percentile intervals, 12,000 draws of training seeds with seed 18931, adjusting across the ten comparisons. Report effects per 10,000 lives as well. A gain over the earlier gate alone cannot establish a benefit from estimating meal costs separately.

Use the same within-policy successful pairs as before, stratified by physical start and initial route. Both routes count as movement. Also report alternate category boundaries, continuous distance, dominant route, starvation, injury, crossings and skipped and restored feeding attempts. Record the delay to a successful nonfatal meal after passing up a feeding opportunity, with a separate count for no meal within five subsequent turns. Use only opportunities with five scheduled turns left, counting death before a meal as a failure. Compare predicted and realized costs on separate paired probes from split trajectories in the primary worlds. These diagnostics, secondary settings and other contrasts are descriptive. The simulated copies are for training and measurement only.
