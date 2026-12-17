# Foraging with competing needs

## Decision rule fixed before training

Can a single learned policy switch among useful behaviors more often when needs change? This is a survival task with no reference action labels. No agent receives a reward for diversity, switching or matching an evaluator.

The primary comparison is adaptive weighting versus a validation-selected fixed weight in online tabular Q-learning. Compare 24 paired training seeds. Call it a win for useful diversity only if the lower endpoint of the two-sided 95% paired interval for viable switching is above zero **and** the corresponding lower endpoint for survival exceeds −3 percentage points. This margin is an experimental choice. Also report survival as an outcome in its own right. SARSA, fitted Q learners, channel controls, threshold sensitivity and shifted environments are secondary. No multiplicity correction or claim of generality beyond this task.

## World

The agent lives in a grove or a meadow. Its observation includes location, energy (1–6), health (1–3), whether local food is plentiful and whether a predator is nearby. These five quantities give 144 live states. The other patch has the opposite food condition. Actions take one turn. Eating may rescue the agent on its last unit of energy. An injury removes one health point. Reaching zero health or energy ends the episode. Count simultaneous failures as injury deaths.

| Action | Food if successful | Success chance | Chance of injury, quiet / nearby | Other effect |
| --- | ---: | --- | --- | --- |
| Gather | 2 | 88% rich, 24% lean | 4% / 28% | Stay |
| Hunt | 4 | 64% meadow, 49% grove | 17% / 55% | Stay |
| Shelter | 0 | — | 0% / 0% | Recover one health up to the cap |
| Move | 0 | — | 4% / 14% | Enter the other patch |

Each turn costs one energy. Apply the cost before crediting food and cap energy at six. The grove multiplies injury probabilities by 0.8 and the meadow by 1.2. Predators persist with probability 0.65 after gathering, 0.80 after hunting, 0.15 after sheltering, and 0.20 after moving. From quiet these probabilities are 0.16, 0.35, 0.06 and 0.12. Independently, food richness swaps patches with probability 0.13 after any action. Food and injury draws are independent conditional on state and action.

Train on the standard world. Test on that world and two unseen changes without further learning. Drought cuts all food success probabilities by 12 percentage points. Dangerous weather multiplies injury probabilities by 1.25. Start evaluation uniformly across the eight external settings at energy four and full health.

## Rewards and controls

The common survival reward is +0.04 per surviving transition or −1 on death. The injury control also subtracts 0.20 for each hit. Richer arms add these terms to survival.

- Food contributes +0.05 per retained unit. Overflow yields nothing.
- Repair contributes +0.15 per recovered health point. Each hit costs 0.20.
- Exposure costs 0.04 times unhandled threat divided by three times activity exposure (gather 0.45, hunt 1, shelter 0, move 0.25). Current danger is 3 when the predator is near and 0.6 otherwise. Control equals current health. Use the existing appraisal equations for unhandled threat and the instantaneous stress target.

Balanced fixed weights multiply all terms by one. In the adaptive arm, multiply food by 0.5 + (6 − energy)/5, and repair and injury by 0.5 + (3 − health)/2. Multiply exposure by (0.5 + stress) divided by its uniform mean over the six health and predator combinations. Each multiplier has mean one on the balanced state space. Body-only and stress-only variants vary just the corresponding weights. These are experimental extensions of the existing equations. Only stress uses a neuromodulator target. There is no hidden chemical memory.

For the tuned fixed comparison, sweep the food weight and the shared repair, injury and exposure weight over {0.5, 1, 1.5} independently. For each learner use eight validation seeds (4100–4107) on the standard world. Among settings within three percentage points of the highest mean validation survival, choose the highest mean viable switch rate. Break ties by survival, then grid order. Freeze the selection across all 24 fresh seeds (5100–5123) and all evaluation worlds. Always include the balanced comparator as well.

## Diversity and performance

Primary diversity is a counterfactual test of one frozen policy at a time. Compare energy 1 versus 5, health 1 versus 3, and nearby versus quiet, holding every other observation fixed. There are 24, 48 and 72 matched pairs respectively. Weight the three factors equally. A viable switch requires different chosen actions and both actions within 2 percentage points of the best possible 30-turn survival from their respective states. Use dynamic programming with optimal continuation after the first action as an independent local viability check. The policy never trains on that solution. Repeat at 1 and 5 points. Also report switches without this filter. Neither an arbitrary switch nor a uniformly random policy provides evidence of useful adaptation.

Secondary diversity is the effective number of actions, exp(Shannon entropy), using the distribution over all live decisions in 60 turns. It ranges from 1 (only one action used) to 4 (equal usage). It can be inflated by aimless behavior. Report the four shares, 60-turn survival, starvation, deaths from injuries, average live turns, food retained and hits. Compute these exactly by propagating state probabilities. Evaluate greedy policies with exploration disabled and deterministic first-maximum tie breaking. Score each seed separately before averaging. Report paired differences and t intervals using 23 degrees of freedom.

## Learners

Use the same states and four actions for every reward. Primary online learners take 120,000 transitions each with uniform exploring starts after death or every 60 turns, discount 0.97, learning rate 0.10 and exploration probability decaying linearly from 0.35 to 0.03. Time limits reset the rollout with bootstrapping. Terminal transitions never bootstrap. Use independent seed-matched streams for exploration, starts and environment noise.

Secondary fitted Q iteration uses a common batch of 192 independent samples per state and action, 100 Bellman updates and discount 0.97. Include a one-hot table and three frozen text encoders with linear action heads. For the latter, use centered unit features, a bias and ridge regularization 0.05. Data and random draws are shared across reward variants. Compare rewards within learner. The offline and online training budgets and data distributions differ.
