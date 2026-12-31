# How a need changes a reward

[Project home](../README.md) · [Emotions and signals](signals.md) · [Strategy results](../results/strategies/) · [Next experiments](roadmap.md)

The agent can gather, hunt, move or shelter. At every step the world tells it how much food it kept, whether it was hit, whether it healed and whether it survived. A reward rule assigns a value to those consequences. **Training learns what to do with that feedback.** The score used to evaluate strategies is calculated afterward and never paid to the agent.

## One meal, three different values

Imagine a predator nearby. The agent has two health points out of three. It gathers, keeps two units of food, avoids injury and survives. Compare the same outcome when energy is scarce (2 of 6) or plentiful (5 of 6). The last row adds a recent history of danger.

| Training rule | Energy 2 | Energy 5 | What changed |
| --- | ---: | ---: | --- |
| Survival alone | +0.040 | +0.040 | The agent lived through the turn |
| Tuned fixed | +0.081 | +0.081 | The same food and risk weights apply each time |
| Balanced fixed | +0.131 | +0.131 | Each component has weight one |
| Adaptive | +0.160 | +0.100 | The food multiplier falls from 1.3 to 0.7 |
| Adaptive plus alarm and maximum stress memory | +0.115 | +0.010 | Extra exposure cost rises from 0.045 to 0.090 because the fed agent can afford to wait |

These are **immediate rewards**, rounded to three decimals. A different action can still have a higher expected return. Hunting, for example, sometimes yields four food units but also makes injury more likely. The agent must learn the tradeoff through experience. [Tests reproduce the numbers.](../tests/test_strategies.py)

## The foraging formula in the code

All multipliers use the state **before** the action. Food and health changes are measured **after** the action. Let E be energy (1–6), H be health (1–3), F be food kept after the cap, R be health restored and I be the hit indicator. The common survival term B is +0.04 when alive after the turn and −1 on death.

```text
reward = B
       + food_weight   × 0.05 × F
       + care_weight   × (0.15 × R − 0.20 × I)
       − threat_weight × 0.04 × (unhandled_threat / 3) × exposure
```

| Rule | Food weight | Care weight | Threat weight |
| --- | ---: | ---: | ---: |
| Balanced | 1 | 1 | 1 |
| Tuned fixed for Q-learning | 0.5 | 1 | 1 |
| Adaptive | 0.5 + (6 − E)/5 | 0.5 + (3 − H)/2 | (0.5 + instantaneous stress)/0.835 |

The separate survival-only baseline uses B. The injury baseline uses B − 0.20 × I. A fixed-weight agent still observes its needs and can learn a context-dependent policy. Its reward coefficients stay fixed.

- **Food** becomes more valuable as energy falls. Overflow earns nothing. A turn costs one energy, so sheltering or moving at energy one ends the episode.
- **Care** makes both injury and recovery more consequential at low health. At health one the multiplier is 1.5. At full health it is 0.5.
- **Threat** uses danger 3 near a predator and 0.6 otherwise. Unhandled threat equals danger × (1 − H/4). The instantaneous stress target is 0.2 + 0.15 × unhandled threat here. The denominator 0.835 gives the multiplier mean one across the six equally weighted health and predator combinations. Actual visits need not be uniform.
- **Exposure** is 0.45 for gathering, 1 for hunting, 0 for shelter and 0.25 for moving. It is a chosen cost coefficient, separate from the world's injury probability.

For the meal above, unhandled threat is 1.5 and the threat multiplier is 0.925/0.835. At energy two the calculation is 0.04 + 1.3 × 0.10 − (0.925/0.835) × 0.009 ≈ 0.160. With balanced weights it is 0.04 + 0.10 − 0.009 = 0.131.

The [original study](forage.md) chose tuned weights on independent seeds. Its body-only variant varies food and care while leaving the threat multiplier at one. Its stress-only variant varies the threat multiplier while leaving food and care at one. The [strength study](strength.md) interpolates between balanced and adaptive rewards.

## Why test memory separately?

The first stress-only variant has no history. Its threat multiplier changes a small cost, and two identical physical states always receive the same multiplier. A weak effect there says little about stress that outlasts the event.

The [new stress experiment](strategies.md) asks whether a recent attack still changes decisions after the predator leaves. It retains the adaptive formula above and subtracts a second, experimental cost.

```text
alarm      = predator_near × (4 − H)/3
room       = min(1, (E − 1)/2)
extra_cost = 0.12 × room × (alarm + load/3) × exposure
```

**Alarm** reacts to current danger. **Load** is a memory with four levels from zero to three. **Room** describes whether waiting is an option. It is zero at energy one, half at energy two and one at energy three or above. The base threat and injury costs still apply at energy one.

The agent sees the current load before choosing. Once it acts, update load using the first applicable rule and clamp to 0–3.

| Outcome | Load change |
| --- | ---: |
| Injury | +2 |
| A nearby predator stays nearby without injury | +1 |
| Shelter ends with no predator nearby | −2 |
| Another action ends in quiet without injury | −1 |
| A predator newly appears without injury | 0 |

For example, a hit can raise load from zero to two. Two quiet turns reduce it to one and then zero. Sheltering successfully can clear it in a single turn. There is no bonus for generating stress and relieving it. A possible failure is unnecessary sheltering after danger has passed.

The alarm-only control drops load from the formula. The constant control replaces load/3 by 0.5. The ungated variant sets room to one. The original control has no extra cost. All use the same four-level state and the same dataset. This isolates reward differences from the extra state capacity. The four-level implementation is a simplified experimental model with simulated turns. The [six-signal prototype](signals.md) has a different time model.

The [timing study](../results/timing/) separates the reward used during training from the information available during play. Forcing a memory-trained policy to read zero selects the actions it learned for calm states. It still sees current danger and physical needs. This intervention improved survival on fresh seeds, while shuffling the signal made it worse.

## Faster recovery and the four new signals

Faster recovery changes the load update, leaving the other reward terms alone. Whenever the turn ends without injury or a nearby predator, the new load is zero. An injury still takes precedence. In a separate follow-up, the agent can read its calm action values in a food-rich patch when energy is at most four and health is at least two. It retains current danger information. Its actual stress history continues to update.

In the [emotion experiment](recovery.md), each agent learns with fast recovery plus one extra term. These hand-set terms are separate hypotheses.

| Signal | Learning feedback | Why the effect might help or hurt |
| --- | --- | --- |
| Relief | +0.06 if a nearby predator leaves and the agent survives unharmed | Encourages escape but may make repeated danger profitable |
| Frustration | −0.045 for repeating a feeding action immediately after it failed | Encourages alternatives but a good food source can fail by chance |
| Curiosity | +0.08 × room on the first move from quiet that reaches the other patch alive and unhurt. Any first crossing uses up the opportunity | Encourages early exploration but consumes one energy |
| Liking | +0.04 × (6 − E)/5 × min(F, 2)/2 for a surviving transition | Makes small meals more rewarding when hungry. A larger meal earns no extra liking beyond two units |

The agent receives no emotion labels. Frustration tracks the last failed action. Curiosity needs one flag for whether a move already occurred. Relief and liking depend on the current transition. The [results](../results/recovery/) show how the agents responded.

## What is learned?

1. **The simulator supplies facts.** It observes energy, health, patch, food availability and danger. The new experiment also tracks load. We chose the scales, formulas, sensitivities and update rules.
2. **The agent learns a value for each action.** For online Q-learning, a sample produces the prediction error below. A terminal outcome has no future value. The learning rate is 0.10 and the discount is 0.97.

   ```text
   error = reward + 0.97 × max Q(next_state, action) − Q(state, chosen_action)
   Q(state, chosen_action) += 0.10 × error
   ```

3. **The stress study uses fitted Q-learning.** It samples 192 outcomes for each physical state and action. All five variants reuse these outcomes at all load levels. Each of 100 updates averages the discounted targets for an action. The learner can discover that shelter is useful at higher load without a prescribed action label.
4. **Evaluation freezes the policy.** The agent chooses the highest-valued action with exploration off. Different outcomes can lead it down different paths. Survival, strategy categories, persistence and exposure are measurements. They are never labels telling it which action to take.

### Learning when to reset stress

The [control study](../results/control/) keeps the forager fixed and learns one additional decision. At the start of a turn, the agent can retain its stress or clear it to zero. It still sees the predator. If it clears stress, it uses the forager's zero-stress action and carries zero into the stress update. A new injury can immediately raise stress again.

The regulator estimates the survival return for both options using +0.04 per live transition and −1 for death. For each state and load, its reset advantage is the estimated return from clearing minus that from keeping. The blind regulator learns this difference from pooled experience. The informed version learns two differences, one per training setting. It estimates how much moving helps by comparing quiet outcomes after moving and gathering. It linearly interpolates the two differences according to that estimate and clears stress only for a positive advantage. Neither regulator earns a bonus for variation.

### Separating route choice from stress regulation

In the [two-route study](../results/routes/), an escape uses the original movement calculation with different exposure costs. The ridge uses exposure 0.32 and the woods use 0.16. Gathering, hunting and shelter keep their earlier exposure values. The forager can remember which crossing the last outcome favored. A crossing near danger that clears the predator favors repeating that route. Failure favors trying the alternative. The outcome of an unchosen route is never supplied.

The agent learns action and reset values in three memory states, unknown, ridge favored and woods favored. A stage that ignores route information averages its estimated values across these states before choosing. The base reward still has no points for choosing the right route or for diverse behavior.

The existing experiments learn values under a scalar reward. The wider proposal would learn an event appraiser, retain separate value estimates for different needs and tune how signals affect learning. Those stages remain open. The language models used in earlier experiments supplied frozen state representations.

[World and rewards](../neurorl/forage/world.py) · [Q-learning](../neurorl/forage/train.py) · [Stress and recovery](../neurorl/forage/stress.py) · [Strategy scoring](../neurorl/forage/strategies.py)
