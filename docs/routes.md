# Escape routes that change without warning

[Results](../results/routes/) · [Exploratory follow-up](route-choice.md) · [Roadmap](roadmap.md) · [Earlier control study](../results/control/)

## Plan before training

**Question.** Can the forager use its own recent experience of escaping to improve 60-turn survival and retain varied successful behavior? The earlier study used separate encounters after an announced change. In this experiment every attempt costs a normal turn and energy, can injure or kill the agent, and can reveal only the chosen route's outcome.

### Two paths and hidden changes

Keep the earlier 144 physical states, four stress levels, eight starting states and 60 turns. Replace movement with a choice between two crossings. Both reach the opposite patch. The exposed ridge gives better food access. The covered woods reduce injury risk. Gathering, hunting and sheltering remain available. Shelter heals but often leaves a predator nearby. Increase encounter rates so escape decisions recur. This is a new environment. Compare methods within the experiment.

When the predator is near, one crossing clears it with probability 0.94 and the other with 0.06, conditional on survival. The better route reverses twice, before random turns drawn uniformly from 14–23 and 35–46 inclusive. Balance the initial route within each starting state. Keep the schedule and the hidden route out of every learned policy. No warning, new observation, memory reset or free probe accompanies a reversal. Reuse random numbers across methods for food, injury, predator and habitat. Secondary settings have no reversals, or the same hidden changes with a smaller 0.75 versus 0.25 difference.

### How the agent estimates control

Begin each episode with no evidence. After taking a crossing near a predator, favor that route if danger clears, otherwise favor the other. Retain this memory until the next such attempt. This one-observation rule is a design choice based on the assumption that one route works better than the other. The learner estimates outcomes and values conditioned on this evidence. It never sees the true route or a change flag. Estimate the probability of clearing danger on each route from training observations. Check whether the estimate actually tracks reversals. This is limited memory, without a separately trained change detector.

Use uniform fitted Q samples, 64 per state, action and evidence category (192 total), 100 updates and discount 0.97. In the training simulator the last informative attempt a priori chose either crossing uniformly, the hidden route was initially balanced and there is a 20% chance the better route has since reversed. Sample the resulting conditional transition distribution. Pool samples for physical outcomes independent of route information. Charge the same costs during evaluation as during training. Train on Colab. Use seeds 15100–15107 for route usage checks, and 15200–15295 for the main paired test. Report both route shares in validation and flag a weak manipulation if either route accounts for less than 5% of all near-predator crossings in the integrated agent. No tuning on test seeds.

### Four matched agents

All four methods use the same training transitions, adaptive reward, immediate alarm and accumulated stress. First fit the action values. Freeze them, then fit the decision to keep or clear stress using the survival reward. A reset affects the current action and the stress that carries forward. Allow or withhold evidence independently at each stage. Withholding it pools across the three evidence categories before choosing. A blind regulator can still learn the average consequences of using an informed forager.

| Arm | Action selection sees route evidence | Stress regulation sees route evidence |
| --- | --- | --- |
| Neither | No | No |
| Stress | No | Yes |
| Action | Yes | No |
| Both | Yes | Yes |

Also report automatic fast recovery with the blind forager, fixed and survival-only rewards with and without evidence, and two diagnostics that pass inverted or perfect route information to the integrated policy. Those last two are evaluation interventions. Perfect information is unavailable to the real agents.

### Scoring and criteria

Use 512 paths per physical start, half per initial route, for each agent and test seed in the main setting. Use 256 paths per physical start for each secondary setting. Estimate survival from paired simulations. Among successes of one policy from the same physical start and initial route, count [different patterns and persistent pairs](strategies.md). Combine both crossings into the original movement category, so adding an action cannot automatically inflate diversity. Also report alternative cutoffs, continuous action-share distance and separate variation in ridge versus woods use. No diversity bonus enters either learner.

For each of stress, action and both versus neither, require simultaneous success on three lower interval endpoints. Survival must increase above zero. Variety must stay above −1 percentage point and persistent variety above −0.5 points. Use paired seed bootstrap percentile intervals (6,000 draws, seed 15841, two-sided 98.33% intervals, Bonferroni across three candidate arms). All three endpoints must pass for a given arm. Report both minus action and both minus stress, and sensitivity to category definitions, as secondary analyses. Never count simulated paths as independent training replicates.

Report route choices, correct crossings, injury and starvation, stress resets, recovery of the route estimate after changes and time to escape and resume feeding. After a switch, among live agents with wrong or missing evidence, measure correction within eight turns including deaths as failures. For agents near danger at the switch, count time to first safety and then a feeding attempt, capping each elapsed time from reversal at eight turns for unsuccessful cases. Include a comparison with a stationary world to separate a general benefit of information from resilience to changes. New layouts and other changes in the payoff structure remain outside this test.
