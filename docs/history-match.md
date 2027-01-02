# Does route history increase successful variety at matched survival?

[Results](../results/history-match/) · [Replication](history-repeat.md) · [Previous study](../results/history/) · [Roadmap](roadmap.md)

## Question and controls

The [previous history study](history.md) found a small variety gain against the context learner alongside a survival loss of 4.04 lives per 10,000. Test the same policies with independent training and a much tighter survival target than the [earlier broad-band matching](strategies.md). Freeze all choices before inspecting test outcomes.

The full learner sees the proposed action pair, physical state, stress and life stage plus a summary of route outcomes. The simpler context learner sees the action pair and context. Both have the same forecast proposal. This tests the contribution of extra history features to deciding whether to use that proposal. Neither can initiate an additional crossing. Reuse the previous ridge penalties (512 for history and context, 32 for context plus confidence). Train fresh policies on a Google Colab CPU with 8,192 paired training lives per seed. No change to reward, stress dynamics, action values, proposal generation, training law or successful-path definitions.

## Choose by survival alone

Use 96 independent validation fits, seeds 21100–21195. Keep the history rule fixed at its original threshold of zero. This tests the existing history behavior against a simpler agent at the same survival level. Evaluate context and confidence on a grid of minimum predicted survival gains of −100, −75, −50, −40, −30, −20, −10, 0, 10, 20, 30, 40, 50, 75 and 100 basis points. One basis point is 0.01 percentage points. Follow advice only for estimates strictly above the cutoff. Negative cutoffs accept some mildly unfavorable forecasts. Positive ones demand stronger evidence.

Select the context cutoff minimizing the absolute difference in mean survival from history, then smaller absolute cutoff, then higher signed cutoff. Prespecify a sensitivity comparison with the closest cutoff on the opposite side of zero (if zero wins, closest nonzero cutoff). Apply the same primary selection to confidence. Record the original unadjusted rules too. Validation uses 128 lives per physical start per setting. Do not use diversity metrics to choose thresholds. Report the entire validation survival curve. Publish the selection before scoring the independent test fits.

## Fresh matched test

Use 192 fresh training seeds, 21200–21391. Replay each arm on shared events from the eight [route environments](history.md), with 256 trials for each of eight physical starts per setting. Balance the initially favored route within each start. Four settings keep reliability and reversal risk constant. Four switch both conditions during the life. Give settings equal weight within each seed, then seeds equal weight. Retain all seeds and episodes. The primary estimand is a comparison of policies matched on population survival. It does not require identical mortality on every seed or in each environment.

One planned primary comparison is fixed history minus validation-matched context. Use 12,000 paired percentile bootstrap draws of whole training seeds (seed 21931) with two-sided 95% intervals. Require **both** of the following before claiming greater successful variety at matched survival.

1. The entire survival-difference interval lies strictly between −3 and +3 survivors per 10,000 lives (±0.03 percentage points). This margin is narrower than the previous observed gap. Also show survival differences for each setting.
2. The lower interval bound for successful variety is above zero. This is the probability that two surviving paths of the same policy differ in food or defense category, within physical start and initial route, with both routes counted as movement.

Separately require a positive lower bound for persistent differences to claim a gain in lasting strategies. Each member of the pair must retain its own distinct category across both halves of the episode. Report alternative boundaries, continuous distance between action shares, food and defense components and dominant route. Repeat the measures on the subset of paired episodes where both agents survived, a check for changes in who lives. This diagnostic conditions on both outcomes and does not replace the primary test.

## Descriptive checks

Compare the opposite context cutoff, original context and confidence rules and matched confidence. Include a randomized control with the same target probability of following advice for each ordered action pair. For each test seed estimate the full agent's acceptance rates on separate calibration trajectories (64 lives per physical start and setting, schedule seed offset 9,000,000). Pool all settings within each action pair and use the seed-wide average for unseen pairs. Use independent random draws at play time, with no access to hidden reliability, outcomes or history features beyond the proposal. Report achieved rates and any survival mismatch. Also show always following and ignoring the forecast as references. No retuning if the primary match fails. The sensitivity comparisons are descriptive and cannot rescue a failed primary test.
