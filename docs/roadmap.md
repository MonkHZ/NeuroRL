# NeuroRL roadmap

[Home](../README.md) · [Latest evidence](../results/history-match/) · [Reward design](rewards.md) · [Signal hypotheses](signals.md)

The [matched-survival replication](../results/history-match/) found no clear overall variety gain with history. Food choices varied more, defense and route choices varied less, and persistent differences declined slightly. The largest survival gain occurred with reliable routes and rare reversals.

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
- [x] [Test longer memory and learned confidence](../results/confidence/). Across 96 new training seeds, separating when to flee from where to go improved survival by 1.71 points relative to joint choice, with a 5.72-point loss of variety. Full history added 0.022 points of survival over the latest outcome and its age under the split rule. Both diversity measures stayed within tolerance in this second comparison.
- [x] [Check whether failures signal changes](../results/confidence/#can-the-agent-tell-bad-luck-from-a-change). Tested a failure alone, the gap from a previous success and the entire history. Included stable and frequently changing routes during play. The full filter still flagged about 80% of unlucky failures as reversals.
- [x] [Learn when to trust an escape forecast](../results/trust/). Compared hunger, recent danger, time since escape and confidence alone. The full rule changed decisions but failed the joint survival and diversity test.
- [x] [Trace the first differing decision and test cancellation alone](../results/trust/#exploratory-replay-with-cancellations-only). The learned veto gained 0.019 survival points over separate decisions. A simple veto gained 0.026 points in the same exploratory replay.
- [x] [Repeat the cancellation test on fresh Colab seeds](../results/meals/#ten-planned-comparisons). All three vetoes improved survival relative to using forecasts only for route choice and passed both diversity limits. Learning which cancellations to accept gave no clear extra gain.
- [x] [Estimate the cost of passing up a meal](../results/meals/#where-were-lives-lost). The separate estimate lost 3.49 lives per 10,000 against direct learning. Restricting both learners to cancellations showed no clear advantage. We tracked later meals, injuries, starvation and the first decision that differed.
- [x] [Test stronger evidence before initiating an escape](../results/threshold/). We selected a one-point threshold with 32 validation fits before testing 128 more. Both diversity limits passed, but the survival criterion passed only against the zero threshold.
- [x] [Check the costs of replacing shelter or feeding](../results/threshold/#exploratory-replay-on-fresh-episodes). Protecting shelter recovered some survival on new episodes from the same fits. Neither restriction clearly beat simple cancellation.
- [x] [Train a rule for when to trust history](../results/history/#three-planned-comparisons). Across eight uncertainty settings the learned rule saved about 17–18 lives per 10,000 over the fixed trust rules. Only the comparison against ignoring history passed the survival and diversity criteria together.
- [x] [Check behavior after unannounced changes](../results/history/#does-trust-change-when-uncertainty-changes). Acceptance shifted in opposite directions when both changes helped or both hurt predictability. The extra response beyond the context control was clearer later than in the first ten turns.
- [x] [Compare successful strategies at matched survival](../results/history-match/). The first 192-seed test missed the survival margin. A 512-seed replication at frozen cutoffs met it. Overall variety changed by +0.011 percentage points and persistence by −0.029. We checked common survivors, a randomized control, alternative boundaries, continuous distance and dominant routes.

## 1. Can the agent act on uncertainty without sacrificing variety?

- [ ] **Learn when to fall back to context.** History gained 13.37 lives per 10,000 in the steady, clear, slow setting and lost 5.31 in the steady, noisy, fast setting in the replication. Test whether recent forecast errors can predict when context is safer. Hide the true regime. Compare with both original and matched context rules, full history and a randomized fallback. Check survival by setting on new seeds. Include a test where the mix of predictable and noisy settings changes.
- [ ] **Separate food variety from lasting strategy differences.** Replay the first disagreement with only the feeding decision changed or only the route changed. Test whether early differences last after danger subsides. Keep the primary food and defense categories fixed and report continuous distances alongside them.
- [ ] **Check the estimated survival gain on the decisions that actually get made.** Fit calibration on independent policies and score fresh examples by predicted gain and displaced action. Compare split continuations with following the deployed policy. Retest shelter protection on new training seeds if it improves on cancellation during validation.
- [ ] **Check where the food estimate fails.** Collect more low-energy examples during training and vary abundance independently of the proposed action. Measure prediction error where a policy actually recommends crossing. Compare one-change replays with following the learned policy for the rest of the episode.
- [ ] **Start with a simple timing control.** Compare the last outcome, a success–failure pair with its time gap, a three-attempt vote and the full filter on common observations. Test the pair in play, defining a fallback when no preceding success exists. It has only been tested on selected failures so far.
- [ ] **Learn when to trust the estimate.** Use independent training and validation runs for calibration. Include all observed failures alongside the selected subset. Check short and long gaps separately, then freeze thresholds before testing. Compare false alarms at matched rates of missed changes. Keep hidden route labels out of the playing agent.
- [ ] **Relax the environment assumptions.** Let the two routes have independent, unequal reliabilities, including periods when both or neither works. Vary the timing of changes outside the original windows. Charge every exploratory crossing to survival.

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
