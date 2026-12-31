# NeuroRL roadmap

[Home](../README.md) · [Latest evidence](../results/routes/) · [Reward design](rewards.md) · [Signal hypotheses](signals.md)

The next test separates the decision to flee from the choice of route. In the [unannounced reversal study](../results/routes/), giving the action learner route information helped it choose a better crossing, but the agent crossed more often and starved more often. A restricted use of that information deserves a fresh test.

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
- [x] [Reverse two escape routes without warning](../results/routes/). The four-way comparison found more varied successful paths with action information. No candidate improved survival. Both routes exceeded 5% use in validation.
- [x] [Restrict the recommendation to selecting between crossings](route-choice.md). In independent rollouts of the same trained policies, this reduced the survival cost and retained a smaller variety gain. The matched-survival analysis also showed no clear increase in persistence.

## 1. Can the agent separate when to flee from where to go?

- [ ] Repeat the restricted recommendation and unrestricted agent on fresh training seeds. Compare with neither input, fixed rewards and survival alone. Retain the original survival and diversity criteria.
- [ ] Vary reversal frequency, make route reliability asymmetric, and include periods when both or neither route works. Test whether the learner can detect changes from its own observations without an announcement.
- [ ] Compare the one-outcome memory with a learned estimate of reliability and how recently the agent tried each route. Charge every exploratory move to survival.
- [ ] Separate hunger-driven and danger-driven crossings. Measure time to the next feeding attempt and changes in starvation, injury and route variety after each kind of crossing.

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
