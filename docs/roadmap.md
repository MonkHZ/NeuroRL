# NeuroRL roadmap

[Home](../README.md) · [Latest evidence](../results/control/) · [Reward design](rewards.md) · [Signal hypotheses](signals.md)

The next priority is to find out whether information about escape routes helps more when the agent uses it to select an action directly. We will record the comparison and decision criteria before training.

## Completed

- [x] [Test simple and adaptive rewards on FrozenLake](../results/lake/comparison.md). The fall penalty was a strong baseline. Reward complexity alone offered no consistent gain.
- [x] [Introduce hunger, health and predators](../results/forage/comparison.md). Adaptive Q-learning used a wider range of actions but lost survival. The three frozen model heads showed no clear switching advantage over tuned fixed weights.
- [x] [Match survival before comparing successful paths](../results/strategies/). Overall strategy categories varied more than under fixed weights. Persistence and survival-only comparisons qualified that result.
- [x] [Separate alarm, recent stress, recovery and urgency](strategies.md). History changed decisions. Allowing the trained agent to read that history during play did not consistently help.
- [x] [Separate stress during training from reading stress during play](../results/timing/). A fresh 64-seed run confirmed the cost of reading the memory. The agent trained with memory and shown zero load outperformed alarm alone. We also tested shuffled timing and calibrated a constant penalty against average exposure.
- [x] [Trace missed food opportunities](../results/recovery/). A single forced attempt at the first skip improved survival by 0.51 percentage points in the earlier 64 policies.
- [x] [Test faster recovery and four additional signals](recovery.md). Faster recovery improved survival without a meaningful loss of diversity on 96 fresh seeds. None of the individual emotion bonuses improved survival.
- [x] [Keep immediate alarm while ignoring past stress during good feeding opportunities](meal-window.md). A further 96 seeds supported a selective readout rule. It remains a hand-designed intervention.
- [x] [Train a stress regulator on Google Colab](../results/control/). It improved on automatic recovery. A learner without an escape estimate did just as well. The planned diversity criteria passed against automatic recovery, while a different category definition showed a loss.

## 1. When can a better estimate of control change the action?

**Why?** The agent learned to reset stress and estimated escape success reasonably well. The estimate rarely changed a physical action. Even supplying the true escape advantage to the same learned tables barely changed survival.

- [x] Vary escape effectiveness separately from health, energy and predator proximity. Learn to retain or clear stress. Test two unseen levels of escape effectiveness and replace a stale estimate after a signaled change. Measure clearance, feeding delay, starvation, injury, survival and diversity.
- [ ] Provide multiple escape routes with different costs, cover and food access. Check on validation maps that several routes are viable and that a meaningful fraction of decisions involves a genuine choice between routes.
- [ ] Compare four agents with equal data and training budgets. Give the estimate to the action learner only, the stress regulator only, both or neither. Include a pooled learned regulator, automatic recovery, fixed and survival-only rewards as controls.
- [ ] Change escape effectiveness without announcing it. Count all exploration and probe costs toward survival. Track the turns needed to notice a change, time to escape and time to resume feeding.
- [ ] Require repeatable survival improvement over an equally trained learner without the estimate. Check successful variety and persistence against the original thresholds and report alternative categories and continuous action-share distances before claiming preservation.

## 2. Look for strategies that last

**Why?** A lucky food draw can make two paths look different. Current categories also depend on where we put the cutoffs.

- [ ] Add maps with multiple viable food routes, cover and hazards. Hold out entire layouts during training.
- [ ] Compare fixed, adaptive, survival-only and exploration-matched baselines. Calibrate survival on validation maps first and report both all-policy and survival-matched outcomes.
- [ ] Replay identical environmental events where possible. Record routes, repeatability after a disruption, food sources and survival. Separate different strategies learned by different seeds from flexibility of one policy.
- [ ] Require a repeatable advantage over survival alone and tuned fixed weights on unseen maps, including continuous measures that do not use category boundaries. Keep the survival cost visible.

## 3. Separate useful signals from reward shortcuts

- [ ] Compare the relief bonus against an unshaped agent and a one-time reward for reaching safety. Log whether agents repeatedly bring predators close enough to earn another bonus.
- [ ] Test milder frustration and curiosity terms on separate validation seeds. Measure failed retries, early moves, starvation and persistent strategy variation. Check whether any improvement survives different category boundaries.
- [ ] Compare liking tied to food with equally sized bonuses for restoring energy. Separate nutrition, reward magnitude and novelty.
- [ ] Keep survival alone, trained memory with zero readout, fast recovery and the food-opportunity rule as controls. Compare control policies with similar survival before making claims about diversity.

## 4. Learn the appraisals and test the remaining signals

- [ ] Run the [300-event agreement protocol](protocol.md). Check agreement, paraphrase stability and monotonicity. Only teaching reached the proposed threshold in the [small screen](screen.md).
- [ ] Train a supervised appraisal model only for defensible dimensions. Reserve unseen events and inspect the highest predicted rewards for mistakes.
- [ ] Compare a single learned value with separate values for drive, liking, approval, threat, pain, curiosity and sustained stress. Add patience, attention, bond and the full time-dependent liking signal individually with their [predicted effects](signals.md).
- [ ] Check for self-created danger, unnecessary shelter, repeated approval seeking and shortcuts that restore needs without doing the task.

## When to start Minecraft

The developmental learner stays on hold until a smaller setting shows a reproducible benefit under the controls above. Start with nonverbal survival and exploration. Add caregiver imitation and grounded language only after the corresponding signals and appraisal checks work independently. These are proposed research milestones, not completed capabilities.
