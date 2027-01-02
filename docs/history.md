# When should the forager follow its route history?

[Completed study](../results/history/) · [Previous result](../results/threshold/) · [Roadmap](roadmap.md)

## Question fixed before fitting

Can a learned decision about when to use route history improve survival without a meaningful loss of successful variety or persistent differences? The earlier study found that relying on forecasts had different effects under clear and noisy escape outcomes. Here reliability and the pace of change vary independently. In half the settings both also change midlife without a warning.

## What the agent can learn

Keep the adaptive reward, stress regulator, action values and [route filter](confidence.md). Compare two actions from the same state. **Ignore history** takes the base action. **Always use history** uses the forecast to pick the route and accepts every proposed cancellation, as in the [simple veto](meals.md). The forecast cannot start an extra crossing. When the two actions disagree, the new agent follows the history proposal only if it predicts better survival. Otherwise it takes the base action. It keeps observing outcomes even when it rejects advice.

Train a ridge regression on the difference in survival to turn 60. On 8,192 base-policy lives per seed, branch once at each disagreement to try the alternative. Pair all subsequent random events and resume the base policy in both copies. This target includes the cost of a different destination, injury or missed meal. It measures a single decision with base continuation. Whole-policy performance is tested separately.

Compare the full learner to one that sees the same action pair and context (energy, health, abundance, patch, stress and stage of life) but lacks the additional history features. Those features are forecast confidence, the filter's probability of high reliability, number and age of previous observations and whether the two latest signals agree. Include interactions with the action proposal. The context control still sees the proposal itself. Also check confidence alone added to context, following the latest signal for route choice, fixed rewards and survival reward alone. The simulator's reliability, hazard, change times and true favored route are hidden during play. No reward for diversity or training during test.

## Unknown conditions

Cross two levels of favored-route clearance (70%, 94%) with two probabilities of route reversal per turn (0.5%, 14%). The other route has complementary clearance. The four steady settings keep their parameters fixed while the favored route can reverse. In four more settings start with each combination and switch both parameters to the opposite combination on an unannounced turn sampled uniformly from turns 21–40 inclusive. Keep both directions of the transition. The change in parameters does not force a reversal.

For training the new decision rule, draw the two starting parameters independently from 68% or 96% clearance and 1% or 12% reversal risk, with a 50% chance of switching both between turns 16 and 45. Retain the earlier route filter's original training distribution. Use separate streams for training, validation, testing and diagnostic probes. All model fits run on Google Colab.

## Selection and testing

Use 32 independent validation fits (20100–20131) to choose a ridge penalty from 32, 128 and 512 separately for the full, context and confidence models. Maximize average validation survival. Break ties toward the larger penalty. Use an unpenalized intercept and a strict positive predicted gain cutoff. Publish choices before scoring 128 fresh fits (20200–20327). Use 128 validation or 256 test episodes per physical start and setting, balancing initial routes within each of eight starts. Pair events across agents and average the eight settings equally within each seed.

Three planned contrasts compare the full learner against always using history, ignoring history and the context control. For each, require a lower bound above zero for survival, −1 percentage point for successful variety and −0.5 percentage points for persistent differences across both halves. Use two-sided 98⅓% paired percentile intervals, 12,000 resamples of training seeds with seed 20931, correcting for three contrasts. Report effects per 10,000 lives. Require both fixed history comparisons to recommend the learner over those rules. Require the context comparison as well to attribute a benefit specifically to extra history inputs. Use the same [successful pair measures](threshold.md), stratified by physical start and initial route, plus alternative category boundaries, continuous distance and dominant-route differences.

## Descriptive checks

Show each environment, the four changing environments together and the four steady ones together. Report injury, starvation, crossing frequency, successful meals, opportunities to use history and the fraction accepted. On independent base-policy probes (64 lives per physical start and setting) compare decisions on the same histories, including early and later turns after a change. Compare predicted and realized gains for accepted and rejected advice by setting. These additional checks and controls are descriptive.
