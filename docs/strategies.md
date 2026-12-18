# Successful strategies at comparable survival

This plan fixes the tests before the new runs. It follows the [first foraging study](forage.md), which found more varied actions alongside lower survival. The world, actions, training budget and state order are unchanged.

## Primary question

Do two successful 60-turn episodes of **the same learned policy, from the same start**, differ in how the agent obtains food and stays safe? This is a test of sustained behavioral patterns in a stochastic world. It cannot establish that the agent consciously plans different strategies. A greedy policy given the same state and random outcomes repeats exactly.

Train online Q-learning with 160 new seeds (8100–8259) shared across the original adaptive reward, the original Q-learning tuned fixed reward (food 0.5, safety 1), balanced fixed and survival alone. Use 120,000 transitions per policy. Fix exploration to zero during testing. No tuning or diversity bonuses. The primary comparison is adaptive against tuned fixed. Survival alone and balanced are checks.

## Equalizing survival

Calculate the exact probability of surviving 60 turns by transition propagation. Keep policies at or above 80% for the matched analysis. Divide survival into half-percentage-point bands starting at 80%. For each pair of rewards weight each band by the smaller of the two policy counts. Each arm uses all its observations within each included band with equal weight. Normalize the band weights to one. Thus the arms have identical survival histograms at that resolution and their mean survival differs by at most 0.5 points. Repeat at 0.25 and 1 point. Report overlap mass, contributing policies, matched survival and all-seed survival. Overlap mass is the sum of the smaller counts, not the number of independent observations.

Compare like-performing policies descriptively. Survival depends on training. Conditioning on it can select unusual runs and cannot identify a causal reward effect at fixed survival. It does not remove any survival cost of training an agent from scratch.

## Measuring strategy

Run 512 independent test paths from each of the eight starts per policy. Reuse the same environment draws across policies within each training seed. Use different draws across seeds. Exclude all paths ending in death from the strategy scores. Report averages across the eight starts with equal weight.

1. **Food**. Count hunts as a fraction of hunting plus gathering decisions. Below 10% is gather-led, from 10% to below 40% is mixed, and at least 40% is hunt-heavy.
2. **Safety**. Count shelter as a fraction of shelter plus movement decisions. Below one third is move-led, above two thirds is shelter-led, and the middle is mixed. Record no safety decisions separately. Moving may also be motivated by food access. These names describe actions.
3. **Primary outcome**. Estimate the probability that two different successful paths have different joint food and safety categories, using all unordered pairs without replacement. Estimate food and safety disagreement separately too. Compute scores inside each policy and start before averaging.
4. **Checks**. Shift the two food cutoffs to 5% and 30% and the safety cutoffs to 25% and 75%. Also measure the mean squared Euclidean distance between successful action-share vectors without bins. For a stricter persistence check, count pairs where each path retains its own joint category across both 30-turn halves and those categories differ between the paths. The denominator stays all pairs of successful paths. Score a half without feeding as a separate food class.

Each start needs at least two surviving paths to compare. Flag insufficient data instead of imputing scores. Resample training seeds jointly across arms 2,000 times with replacement (seed 9801), recomputing overlap each time. Report percentile 95% intervals. Require overlap mass at least 30, matched mean survival within 0.5 points and a positive lower bound for the primary diversity contrast. Check the direction and uncertainty of persistence separately before interpreting a difference as stable strategies. Other comparisons are exploratory.

## Separate test of stress and recovery

The earlier reward only varied the cost of current exposure. Test whether an immediate alarm, limited room for defensive action and a short history of harm affect behavior. Use fitted tabular Q with 32 new seeds (9100–9131), 192 sampled outcomes per physical state and action, discount 0.97 and 100 iterations. Reuse the exact same observations across variants and load levels. All learners see the same four load levels. The agent starts with load zero.

- After a hit add two units of load. Otherwise add one if a nearby predator stays nearby. If danger clears, subtract one, or two following successful shelter in quiet. In other cases hold steady. Clamp to 0–3. These are simulated turns.
- Keep the original adaptive reward in every arm. Test a further cost of 0.12 × room × (alarm + load/3) × exposure, based on the state *before* the action. Room is the smaller of 1 and (energy − 1)/2. Alarm equals predator proximity × (4 − health)/3. Exposure is the existing action coefficient. No reward pays directly for raising or lowering load.
- Compare original, alarm alone, alarm plus a constant 0.5 in place of load/3, alarm plus current load, and alarm plus current load without the room gate. The constant matches the mean coefficient over the uniform load grid. Actual occupancy may differ.
- Score exact survival and cause of death in standard, drought and danger worlds. On matched quiet states with at least three energy, force load from zero to three and measure changes in actions and exposure. Repeat at one energy unit. Test how often agents shelter or move when threatened, and how often they seek food at one energy. The primary mechanism check compares the high-minus-low exposure contrast under memory with that under alarm alone. Negative indicates extra caution after recent adversity. Use paired seed bootstrap intervals. This mechanism test is exploratory and separate from the matched strategy comparison.
