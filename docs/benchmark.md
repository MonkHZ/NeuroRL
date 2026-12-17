# First reward comparison

## Decision before Minecraft

Does a context-dependent training reward improve an externally scored task at a fixed training budget? Test this first with established RL algorithms, then with frozen language model features and a learned action-value head. The later caregiver and language environment depends on evidence that the reward is useful.

This protocol fixes the comparisons before the first training run. It is a screening experiment on one map. The original three-family agreement criterion addresses a separate question.

## Environment and score

Use [Gymnasium FrozenLake-v1](https://gymnasium.farama.org/environments/toy_text/frozen_lake/) with its standard 4×4 map and slippery movements. Draw outcomes from Gymnasium's transition table. At training time the agent observes only the current state representation and receives one reward per sampled transition. End the episode at a goal, hole or 100 steps. Bootstrap at a time limit and never bootstrap at a terminal tile.

The primary metric is the probability of reaching the goal within 100 steps after 20,000 training transitions. Evaluate each frozen greedy policy by propagating probability through all possible transitions from the start, splitting ties uniformly. This gives expected performance over fresh slips without test rollouts or additional training. Report holes and timeouts separately. Repeat evaluation with 50% intended motion as a transfer check. The map stays fixed.

## Arms

- **Native** gives +1 for reaching the goal and zero otherwise.
- **Progress** adds 0.15 × (D(current) − 0.97 × D(next)). D is Manhattan distance to the goal divided by six, with zero potential at either terminal. This controls for the extra map information in the two richer rewards.
- **Fixed** adds 0.20 × pain and 0.01 × 0.70 × threat to Progress.
- **Adaptive** replaces the fixed 0.70 with 0.50 + the current tile's stress target. The rest is identical to Fixed.

Pain is −1 on entering a hole. Threat is negative unhandled danger at the destination. On safe tiles, danger is the count of neighboring holes and control is three minus that count. A hole has danger three and control zero. A goal has danger zero. Use the six-signal model’s instantaneous stress target to keep the state Markov. A terminal transition has no future return. These choices isolate the impact of the state-dependent risk weight. They exercise a subset of the blueprint and leave discount, policy inputs and exploration fixed across reward arms.

## Training and interpretation

Pair 20 seeds (731–750) across all arms, each with independent streams for action selection and slip outcomes. Use a constant learning rate of 0.10, discount of 0.97 and linear exploration decay from 0.30 to 0.05. Checkpoints are 2,000, 10,000 and 20,000 transitions. Compare tabular Q-learning and on-policy SARSA first. The second stage uses Q-learning with a linear head over normalized, centered frozen text representations for the same eleven nonterminal states.

Report percentage-point differences within each seed. The primary contrasts are Adaptive minus Native and Adaptive minus Fixed. Use two-sided 95% paired t intervals over the 20 seeds. An improvement over Native alone may come from extra information or static penalties. Look for positive intervals against both controls and consistency across algorithms before attributing a benefit to modulation. Differences at earlier checkpoints and under changed slip probability are exploratory. These intervals quantify training variation on one map, with no adjustment for multiple comparisons.

## Exploratory follow-up

After observing the first four arms, we added a second comparison to test a simpler explanation. A penalty for falling in a hole could account for the gains. Use 20 fresh training seeds (7310–7329) and the same five learners. Keep Native, Fixed and Adaptive. Add Pain (native reward minus 0.20 on a fall) and Progress + pain (the progress arm minus 0.20 on a fall). Compare Fixed with each of these controls. Reuse the same frozen representations, map and training schedule. This follow-up cannot test generalization to new maps.

## Frozen feature implementation

The three language models are [SmolLM2 1.7B Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF), [Granite 3.3 2B Instruct](https://huggingface.co/ibm-granite/granite-3.3-2b-instruct-GGUF) and [Qwen2.5 3B Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF). Each model encoded a description of the map and coordinates of each safe state, without a reward, action recommendation or demonstration. We used mean pooling, centered each dimension over the eleven observed states, and normalized each vector to unit length.

For a feature vector x, a linear action head evaluates Q(s,a) = wₐ · x(s). The update adds the learning rate times the TD error times x(s) to wₐ. The resulting change at every other state is the same scalar times the dot product of its features with x(s). The [saved matrices](../data/lake/) contain those dot products, which are sufficient to reproduce every head update. This approach imposes no change on the pretrained weights. A linear head on a single small map cannot establish what fine-tuning the entire model would do.

With a local server executable and verified models as described in the [screening notes](screen.md), run the following to re-extract the features. Use a separate checkout or preserve the tracked CSVs when comparing different devices.

```powershell
python -B -m neurorl benchmark --stage heads --runtime $Server --models $ModelDirectory --device Vulkan0
```

Fresh matrices are saved under `results/lake/features/` and used for that run only. The default benchmark uses the original tracked matrices. Hardware or runtime differences can change individual greedy policies. The reference runs used Python 3.12.10 and Gymnasium 1.4.0. All 900 training runs comprise 18 million sampled transitions across the two experiments. The 5,400 evaluations cover three checkpoints and two slip probabilities per policy.

## Interpretation

The initial fixed-reward advantage over native reward does not establish that adaptive weighting caused an improvement. The follow-up simple fall penalty matched or exceeded both risk-weighting methods in mean goal probability for all five learners. Progress plus a fall penalty produced the highest tabular means. On frozen model features, the progress term sometimes sharply reduced success. Because the model features share information between tiles, updating one tile also changes values elsewhere. Testing that explanation would require a separate experiment.
