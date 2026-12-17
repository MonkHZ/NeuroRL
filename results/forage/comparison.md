# Foraging under hunger and danger

**Adaptive weighting did not meet the joint criterion in Q-learning.** Compared with tuned fixed rewards, the change in viable switching was +4.28 [+2.59, +5.97] percentage points. The survival change was -5.07 [-7.42, -2.73] points.

A **viable switch** means a policy changes actions when one need changes and each action is within two percentage points of optimal 30-turn survival if followed by optimal play. We weight the hunger, health and danger tests equally. A useful local choice can still lead to trouble if the agent plays poorly afterward. **Survival** follows the learned policy for all 60 turns. **Effective actions** measure how evenly actions are used, from one to four. Each policy is greedy and deterministic.

The [original protocol](../../docs/forage.md) requires a positive lower interval endpoint for viable switching and a survival lower endpoint above −3 points. Intervals are paired, two-sided 95% t intervals over training seeds. Only the standard Q-learning contrast against tuned fixed weights was primary. Other comparisons are exploratory and unadjusted for multiplicity.

## Q-learning across 24 paired seeds

Each row averages 24 separately scored policies. The survivors column counts effective actions using only paths that finish all 60 turns, a supplementary analysis added after the first run.

| Reward | Viable switches | All switches | Effective actions | Survivors only | Survive | Starve | Die of injury |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Survival alone | 44.37% | 59.10% | 2.77 | 2.75 | 87.10% | 11.93% | 0.96% |
| Injury penalty | 45.24% | 59.31% | 2.78 | 2.75 | 81.40% | 18.33% | 0.27% |
| Balanced fixed | 43.01% | 57.92% | 2.64 | 2.61 | 88.96% | 10.73% | 0.31% |
| Tuned fixed | 41.84% | 57.55% | 2.73 | 2.71 | 88.28% | 11.53% | 0.19% |
| Body only | 46.50% | 60.67% | 3.18 | 3.16 | 82.78% | 16.63% | 0.59% |
| Stress only | 43.41% | 58.49% | 2.76 | 2.73 | 88.59% | 11.09% | 0.32% |
| Adaptive | 46.12% | 60.31% | 3.11 | 3.09 | 83.21% | 16.22% | 0.56% |

### What the agent did

Action shares count all decisions before death or the time limit. Food and hits are expected totals per episode. Longer survival allows more food and more exposure.

| Reward | Gather | Hunt | Shelter | Move | Retained food | Hits | Live turns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Survival alone | 61.64% | 6.37% | 19.53% | 12.46% | 56.15 | 4.65 | 55.94 |
| Injury penalty | 54.63% | 1.92% | 30.69% | 12.76% | 53.54 | 2.25 | 54.32 |
| Balanced fixed | 62.05% | 2.30% | 22.62% | 13.03% | 56.75 | 3.04 | 56.38 |
| Tuned fixed | 58.55% | 2.08% | 26.13% | 13.24% | 56.45 | 2.81 | 56.22 |
| Body only | 47.61% | 12.09% | 27.92% | 12.38% | 54.26 | 4.58 | 54.70 |
| Stress only | 60.83% | 4.15% | 22.06% | 12.96% | 56.60 | 3.17 | 56.28 |
| Adaptive | 48.53% | 10.47% | 27.01% | 13.99% | 54.43 | 4.41 | 54.85 |

### Where the switching changed

| Test | Tuned fixed | Adaptive | Change (pp) |
| --- | ---: | ---: | ---: |
| Hunger | 63.89% | 71.87% | +7.99 [+3.26, +12.71] |
| Health | 45.49% | 48.78% | +3.30 [+0.74, +5.85] |
| Predator | 16.15% | 17.71% | +1.56 [-0.27, +3.40] |
| All factors, 1 point | 38.89% | 42.19% | +3.30 [+1.27, +5.32] |
| All factors, 2 points | 41.84% | 46.12% | +4.28 [+2.59, +5.97] |
| All factors, 5 points | 46.41% | 51.18% | +4.76 [+3.08, +6.45] |
| All factors, no viability check | 57.55% | 60.31% | +2.76 [+1.34, +4.18] |

### Adaptive minus each control

| Control | Viable switches (pp) | Survival (pp) | Effective actions | Passes both |
| --- | ---: | ---: | ---: | ---: |
| Survival alone | +1.76 [-0.08, +3.59] | -3.89 [-6.18, -1.60] | +0.34 [+0.18, +0.51] | No |
| Injury penalty | +0.88 [-1.09, +2.85] | +1.81 [-1.76, +5.38] | +0.33 [+0.19, +0.47] | No |
| Balanced fixed | +3.12 [+1.13, +5.10] | -5.75 [-7.42, -4.07] | +0.48 [+0.34, +0.62] | No |
| Tuned fixed | +4.28 [+2.59, +5.97] | -5.07 [-7.42, -2.73] | +0.38 [+0.23, +0.53] | No |
| Body only | -0.38 [-1.76, +1.01] | +0.43 [-1.79, +2.65] | -0.07 [-0.22, +0.09] | No |
| Stress only | +2.71 [+0.72, +4.70] | -5.37 [-6.91, -3.83] | +0.36 [+0.19, +0.52] | No |

## Other learners and changed conditions

Every row compares adaptive with tuned fixed weights. The first two learners update online. The fitted table and three linear heads use identical offline batches. Each language model supplies a frozen representation. Only the heads learn. Compare rewards within each row.

| Learner | Viable switches (pp) | Survival (pp) | Effective actions | Passes both |
| --- | ---: | ---: | ---: | ---: |
| Q-learning | +4.28 [+2.59, +5.97] | -5.07 [-7.42, -2.73] | +0.38 [+0.23, +0.53] | No |
| SARSA | +1.16 [-0.48, +2.79] | -7.76 [-10.04, -5.47] | +0.09 [-0.06, +0.24] | No |
| Fitted table | +5.30 [+4.78, +5.83] | -6.54 [-7.21, -5.86] | +1.13 [+1.02, +1.25] | No |
| SmolLM2 | -0.26 [-0.51, -0.01] | +0.04 [-0.20, +0.28] | -0.01 [-0.02, +0.01] | No |
| Granite | -0.72 [-1.11, -0.34] | +0.12 [-0.20, +0.44] | -0.00 [-0.02, +0.01] | No |
| Qwen | -0.48 [-0.79, -0.17] | -0.15 [-0.29, -0.00] | +0.03 [-0.01, +0.06] | No |

### Transfer without retraining

The same policies face poorer food yields or more dangerous encounters. The viability calculation uses that world's survival probabilities.

| Q-learning | Viable switches (pp) | Survival (pp) | Effective actions | Passes both |
| --- | ---: | ---: | ---: | ---: |
| Standard | +4.28 [+2.59, +5.97] | -5.07 [-7.42, -2.73] | +0.38 [+0.23, +0.53] | No |
| Drought | +3.57 [+1.10, +6.04] | -8.33 [-12.06, -4.60] | +0.38 [+0.24, +0.51] | No |
| Danger | +3.94 [+2.13, +5.76] | -5.61 [-8.09, -3.13] | +0.38 [+0.23, +0.53] | No |

### Fixed weights chosen on separate validation seeds

| Learner | Food | Safety |
| --- | ---: | ---: |
| Q-learning | 0.5 | 1 |
| SARSA | 0.5 | 1 |
| Fitted table | 0.5 | 1.5 |
| SmolLM2 | 0.5 | 1.5 |
| Granite | 0.5 | 1.5 |
| Qwen | 0.5 | 1.5 |

## Follow-up with 48 fresh training seeds

The [strength protocol](../../docs/strength.md) mixes balanced fixed and fully adaptive rewards. Each learner selects a strength on 16 separate validation seeds. The test scores below never affect selection. A selected zero means the policy uses balanced fixed weights.

| Learner | Strength or control | Validation | Viable switches | Survival | Effective actions | Survivors only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q-learning | 0% | Selected | 41.81% | 88.68% | 2.72 | 2.69 |
| Q-learning | 25% | — | 43.17% | 87.63% | 2.77 | 2.75 |
| Q-learning | 50% | — | 43.46% | 86.67% | 2.90 | 2.88 |
| Q-learning | 75% | — | 45.29% | 85.77% | 2.96 | 2.93 |
| Q-learning | 100% | — | 46.58% | 82.30% | 3.18 | 3.15 |
| Q-learning | Tuned fixed | — | 43.32% | 87.58% | 2.75 | 2.73 |
| Q-learning | Survival alone | — | 45.42% | 86.87% | 2.82 | 2.80 |
| Q-learning | Injury penalty | — | 44.71% | 82.87% | 2.72 | 2.69 |
| SARSA | 0% | Selected | 43.21% | 89.24% | 2.91 | 2.89 |
| SARSA | 25% | — | 43.45% | 88.03% | 2.94 | 2.91 |
| SARSA | 50% | — | 44.63% | 84.83% | 2.97 | 2.94 |
| SARSA | 75% | — | 44.78% | 84.22% | 3.00 | 2.97 |
| SARSA | 100% | — | 45.90% | 83.24% | 3.03 | 3.00 |
| SARSA | Tuned fixed | — | 44.85% | 89.71% | 2.87 | 2.85 |
| SARSA | Survival alone | — | 47.18% | 90.54% | 2.96 | 2.95 |
| SARSA | Injury penalty | — | 46.95% | 89.72% | 2.77 | 2.74 |
| Fitted table | 0% | Selected | 54.03% | 96.53% | 2.30 | 2.29 |
| Fitted table | 25% | — | 53.44% | 95.52% | 2.69 | 2.67 |
| Fitted table | 50% | — | 54.60% | 94.13% | 2.73 | 2.71 |
| Fitted table | 75% | — | 55.34% | 90.88% | 2.88 | 2.86 |
| Fitted table | 100% | — | 60.81% | 88.28% | 3.75 | 3.75 |
| Fitted table | Tuned fixed | — | 55.35% | 95.60% | 2.47 | 2.46 |
| Fitted table | Survival alone | — | 49.32% | 97.11% | 2.02 | 2.01 |
| Fitted table | Injury penalty | — | 53.25% | 93.31% | 2.62 | 2.60 |

### Selected strength minus each control

Comparing a selected zero with balanced fixed is an identity check.

| Learner and control | Viable switches (pp) | Survival (pp) | Effective actions | Passes both |
| --- | ---: | ---: | ---: | ---: |
| Q-learning vs Balanced fixed | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | No |
| Q-learning vs Tuned fixed | -1.50 [-3.08, +0.07] | +1.10 [+0.16, +2.04] | -0.04 [-0.12, +0.04] | No |
| Q-learning vs Survival alone | -3.61 [-4.94, -2.28] | +1.81 [+0.60, +3.01] | -0.11 [-0.21, -0.01] | No |
| Q-learning vs Injury penalty | -2.90 [-4.19, -1.61] | +5.81 [+4.22, +7.40] | -0.01 [-0.08, +0.06] | No |
| SARSA vs Balanced fixed | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | No |
| SARSA vs Tuned fixed | -1.64 [-2.75, -0.54] | -0.47 [-1.67, +0.73] | +0.04 [-0.04, +0.11] | No |
| SARSA vs Survival alone | -3.97 [-5.28, -2.67] | -1.31 [-2.98, +0.37] | -0.05 [-0.14, +0.03] | No |
| SARSA vs Injury penalty | -3.74 [-4.73, -2.76] | -0.48 [-1.77, +0.81] | +0.14 [+0.08, +0.20] | No |
| Fitted table vs Balanced fixed | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | No |
| Fitted table vs Tuned fixed | -1.32 [-1.85, -0.79] | +0.92 [+0.82, +1.03] | -0.17 [-0.21, -0.13] | No |
| Fitted table vs Survival alone | +4.71 [+4.22, +5.19] | -0.58 [-0.67, -0.49] | +0.28 [+0.25, +0.32] | Yes |
| Fitted table vs Injury penalty | +0.78 [+0.37, +1.19] | +3.22 [+3.02, +3.42] | -0.32 [-0.36, -0.28] | Yes |

### Full strength minus each control in the fresh Q-learning data

These endpoints describe the strength sweep. They do not replace the setting chosen on validation.

| Control | Viable switches (pp) | Survival (pp) | Effective actions | Passes both |
| --- | ---: | ---: | ---: | ---: |
| Balanced fixed | +4.76 [+3.47, +6.06] | -6.37 [-7.79, -4.96] | +0.46 [+0.34, +0.58] | No |
| Tuned fixed | +3.26 [+1.61, +4.91] | -5.27 [-6.54, -4.00] | +0.42 [+0.31, +0.53] | No |
| Survival alone | +1.15 [-0.31, +2.62] | -4.57 [-6.20, -2.93] | +0.35 [+0.23, +0.48] | No |
| Injury penalty | +1.87 [+0.65, +3.09] | -0.56 [-2.37, +1.24] | +0.45 [+0.35, +0.55] | Yes |

## Audit trail

The standard and shifted tests share training seeds and are correlated. The intervals measure training variation in this world, conditional on the fixed validation choices. Counterfactual probes give rare and common states equal weight within each factor. Action counts depend on the states the agent visits. Neither measure establishes spontaneous variation given the same observation or long-term strategic diversity.

The files below contain all learners, seeds, comparisons and conditions. Scores use fractions for rates. Contrasts use percentage points for rates and original units for counts. The survivor diagnostic is available for the standard world only.

- Original study — [validation](validation.csv), [decisions](policies.csv), [scores](scores.csv), [means](means.csv), [contrasts](contrasts.csv)
- Strength sweep — [validation](strength_validation.csv), [decisions](strength_policies.csv), [scores](strength_scores.csv), [means](strength_means.csv), [contrasts](strength_contrasts.csv)
