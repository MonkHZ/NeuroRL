# NeuroRL roadmap

[Home](../README.md) · [Latest evidence](../results/strategies/) · [Reward design](rewards.md) · [Signal hypotheses](signals.md)

The next priority is to find out why the agent missed meals after recent danger. Detailed plans and decision criteria will be recorded before new training runs.

## Completed

- [x] [Test simple and adaptive rewards on FrozenLake](../results/lake/comparison.md). The fall penalty was a strong baseline. Reward complexity alone offered no consistent gain.
- [x] [Introduce hunger, health and predators](../results/forage/comparison.md). Adaptive Q-learning used a wider range of actions but lost survival. The three frozen model heads showed no clear switching advantage over tuned fixed weights.
- [x] [Match survival before comparing successful paths](../results/strategies/). Overall strategy categories varied more than under fixed weights. Persistence and survival-only comparisons qualified that result.
- [x] [Separate alarm, recent stress, recovery and urgency](strategies.md). History changed decisions. Allowing the trained agent to read that history during play did not consistently help.
- [x] [Separate stress during training from reading stress during play](../results/timing/). A fresh 64-seed run confirmed the cost of reading the memory. The agent trained with memory and shown zero load outperformed alarm alone. We also tested shuffled timing and calibrated a constant penalty against average exposure.

## 1. Locate missed meals and test recovery

**Why first?** Reading real load at decision time cut survival by 1.15 percentage points versus reading zero after the same training. The difference was larger during drought. Average delay after danger and shelter use at full health do not explain the loss.

- [ ] Hold action values fixed and trace matched episodes until the first choice changed by load. Group those choices by energy, health, scarcity, available food and predator proximity.
- [ ] Force the alternative action once, then restore the policy. Compare future starvation, injury and survival. This will separate a harmful choice from a state that was already dangerous.
- [ ] Compare fast recovery after reaching safety, a training-only memory and a shorter penalty when food is scarce. Include the calibrated constant, alarm-only and survival-only controls.
- [ ] Check whether gains survive new seeds and unseen layouts. Report successful strategy variation and persistence alongside survival.

## 2. Can the agent learn when danger is controllable?

**Why?** Health currently stands in for control. An uninjured agent can still be trapped.

- [ ] Build paired scenarios with identical hunger, health and initial predator proximity. In one, moving opens an escape route. In the other, movement does little to reduce danger.
- [ ] Compare a fixed recovery rate with a predictor trained to estimate how much an action reduces future threat. Constrain the predictor to observations and outcomes available to the agent.
- [ ] Measure escape latency, delay before returning to food, injury and starvation after the threat passes. Change the escape rule on held-out trials to test updating.
- [ ] Retain a control-dependent response only if the agent changes behavior in the right setting and recovers when danger is genuinely over.

## 3. Look for strategies that last

**Why?** A lucky food draw can make two paths look different. Current categories also depend on where we put the cutoffs.

- [ ] Add maps with multiple viable food routes, cover and hazards. Hold out entire layouts during training.
- [ ] Compare fixed, adaptive, survival-only and exploration-matched baselines. Calibrate survival on validation maps first and report both all-policy and survival-matched outcomes.
- [ ] Replay identical environmental events where possible. Record routes, repeatability after a disruption, food sources and survival. Separate different strategies learned by different seeds from flexibility of one policy.
- [ ] Require a repeatable advantage over survival alone and tuned fixed weights on unseen maps, including continuous measures that do not use category boundaries. Keep the survival cost visible.

## 4. Learn the appraisals and test the remaining signals

- [ ] Run the [300-event agreement protocol](protocol.md). Check agreement, paraphrase stability and monotonicity. Only teaching reached the proposed threshold in the [small screen](screen.md).
- [ ] Train a supervised appraisal model only for defensible dimensions. Reserve unseen events and inspect the highest predicted rewards for mistakes.
- [ ] Compare a single learned value with separate values for drive, liking, approval, threat, pain, curiosity and sustained stress. Add patience, attention, bond and liking individually with their [predicted effects](signals.md).
- [ ] Check for self-created danger, unnecessary shelter, repeated approval seeking and shortcuts that restore needs without doing the task.

## When to start Minecraft

The developmental learner stays on hold until a smaller setting shows a reproducible benefit under the controls above. Start with nonverbal survival and exploration. Add caregiver imitation and grounded language only after the corresponding signals and appraisal checks work independently. These are proposed research milestones, not completed capabilities.
