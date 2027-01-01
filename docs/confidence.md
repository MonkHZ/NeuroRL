# Longer memory and learned confidence under surprise route changes

[Results](../results/confidence/) · [Earlier experiment](../results/routes/) · [Roadmap](roadmap.md)

## Questions and decisions fixed before training

The last experiment produced more varied successful behavior at a survival cost. This time the same learned action values support two decisions. In **joint** mode, escape predictions can change whether the agent flees and which crossing it takes. In **split** mode, a forager without route evidence first decides whether to flee. A second choice uses the predictions only to choose between crossings near a predator. Both modes use the same pooled stress reset decision. Neither can see true routes, reliability, changes or future observations.

1. Does splitting improve survival over joint decisions while preserving successful varieties and persistent patterns, using the full history?
2. Does the split agent with full history improve on a split agent using only the latest outcome, and on the original agent with no route memory?
3. Does longer memory distinguish a reversal from an unlucky failure better on the same observations?

## Training

Train 96 fresh paired seeds, 16200–16295, on Google Colab. Use the [existing route environment](routes.md) with the same 138,240 shared fitted Q samples per seed, 100 updates and 0.97 discount. Also refit the previous action-informed and restricted policies, fixed weights and survival-only baselines. No retuning after test results.

For each seed supply a separate training set of 512 synthetic sequences of 60 turns. Attempt an informative crossing on an independently selected 20% of turns. Simulate equiprobable reliability types (0.72 or 0.96 chance the favored route clears danger), a random initial route and an independent 0.035 chance of reversal per turn. Convert each observed outcome to the direction it supports. A clear crossing supports that route, continued danger supports the other one. Leave unobserved turns blank. The model receives no latent labels. Fit a two-state hidden Markov model with a mixture of two episode-level reliabilities by 16 expectation-maximization iterations. Learn the reversal probability, both reliabilities and the mixture fraction. The symmetric, complementary route structure is a model assumption.

During play, keep a probability for each combination of route and reliability. Repeated consistent evidence can build confidence, contradictory outcomes can reduce it and elapsed time lets predictions decay. Compare full filtering with only the most recent observation, including its age and the same learned parameters. Also try a fixed three-attempt window using the mean signed vote with the same age discount. These agents predict the chance of reaching quiet on each route, not just which route to favor.

Use the pooled fitted values as a common starting point. Adjust the value of each near-predator crossing by its predicted change in clearance probability relative to 0.5, multiplied by discounted survival-weighted continuation value difference between a safe and a threatened destination. Keep all other values unchanged. This one-step adjustment deliberately holds later continuation values fixed. All primary agents use the same data, reward weights, stress dynamics, and opportunities for feedback. Each crossing costs a turn, energy and possible injury. Update only from a chosen, nonfatal crossing made near an existing predator. No free probes during play.

## Evaluation

Use paired rollouts for 60 turns. Balance the eight physical starts and both initially favorable routes. Primary results average two settings equally per seed. Both have unannounced changes before turns drawn uniformly from 14–23 and 35–46. Favorable versus unfavorable clearance is either 94% versus 6%, or 75% versus 25%. Use 512 paths per physical start in each primary setting. Secondary settings use 256 paths per start with stable routes at 75% reliability and four changes at 94% reliability in turns 9–13, 21–25, 33–37 and 45–49. Reuse physical random draws and switch schedules across methods within each setting.

Measure survival, starvation, injury, attempted escapes, correct route choice, probability forecast error on observed escapes, and the earlier successful-pair metrics. Keep ridge and woods combined as movement for the primary variety and persistence measures. Report alternate thresholds, continuous differences, and variation in dominant route separately. The two diversity endpoints compare pairs within one policy, physical start and initial favorable route. The agent earns no diversity bonus.

Require a positive survival difference and preservation of both diversity endpoints. For each of the three primary comparisons (full split minus full joint, short split, and neither), require the lower limits above zero, −1 and −0.5 percentage points respectively. Use paired seed percentile intervals, 6,000 draws with seed 16931, two-sided 98.33% intervals adjusted across the three comparisons. All endpoints must pass. Additional contrasts are descriptive. Show results for each environment, including failures.

## Failure diagnostic

Independently of scored lives, generate 2,048 common observation sequences per seed in each primary setting. At random 20% observation times, monitor a fixed crossing that starts equally often favorable or unfavorable. Select a failure following an observed success on the same crossing when the crossing was truly favorable at that preceding observation. A net reversal means it is now unfavorable. An unlucky failure means it is still favorable. This definition counts an even number of reversals as unchanged. Hidden labels are used for scoring only. The diagnostic never supplies data to the playing agents.

Score the probability assigned after the failure to the crossing now being unfavorable. Compare full history, last outcome and a filter using just the previous success, elapsed gap and current failure. Report Brier error (lower is better), ranking by area under the ROC curve (higher is better), and the rate of incorrect decisions at a 0.5 threshold separately for real changes and unlucky failures. Measure predictive accuracy on subsequent actual escape attempts during play as a separate check. Performance on selected failures alone cannot establish better survival.
