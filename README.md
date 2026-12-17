# NeuroRL

Can a reward that changes with an agent's needs produce a wider range of useful behavior? We test this on standard reinforcement learning algorithms and small pretrained language models before building a developmental Minecraft agent.

## Foraging under hunger and danger

**Adaptive rewards broadened the behaviors learned by tabular Q-learning, at a cost to survival.** An agent can gather, hunt, shelter or move between two patches. Hunting yields more food on success and risks injury. Sheltering restores health and consumes energy. The agent sees its energy, health, food availability, location and predator proximity. No reward pays for variety.

We change one need at a time and count **viable switches**. The agent must choose a different action and both actions must be within two percentage points of the best 30-turn survival probability with optimal continuation. We also measure how evenly it uses the four actions during play. An effective count of three means the same diversity as using three actions equally often. Each policy is evaluated separately with exploration off.

| Q-learning reward | Viable switches | Effective actions | 60-turn survival |
| --- | ---: | ---: | ---: |
| Survival alone | 44.37% | 2.77 | 87.10% |
| Injury penalty | 45.24% | 2.78 | 81.40% |
| Balanced fixed weights | 43.01% | 2.64 | 88.96% |
| Tuned fixed weights | 41.84% | 2.73 | 88.28% |
| Adaptive weights | 46.12% | 3.11 | 83.21% |

Across 24 paired training seeds, adaptive weighting increased viable switching by **4.28 percentage points** versus tuned fixed weights (95% interval +2.59 to +5.97). Survival fell **5.07 points** (−7.42 to −2.73). The comparison failed our [predefined survival criterion](docs/forage.md). Against survival alone the switching interval included zero. The three frozen language model heads showed no switching gain over tuned fixed weights.

- **What changed?** Hunger had the largest effect. Agents trained with adaptive weights hunted on 10.47% of turns, compared with 2.08% for tuned fixed weights. Starvation accounted for 4.69 points of the 5.07-point survival loss. Even among surviving paths the effective action count rose from 2.71 to 3.09. Varying just the food and health weights produced a similar pattern. We found little additional benefit from varying stress.
- **Would a smaller change help?** The [follow-up](docs/strength.md) tested five strengths. All three tabular learners selected zero adaptation on validation. In 48 fresh Q-learning seeds, full adaptation again increased viable switching over tuned fixed weights (+3.26 points) and reduced survival (−5.27 points). Against survival alone the switching interval again included zero. We saw a gain against the injury penalty in this second test. That was an exploratory comparison.
- **What does diversity mean here?** One agent reacts differently to different situations. We have yet to test whether it develops distinct long-term strategies for the same problem. These results cover one simulated environment. Drought and higher danger test the same policies under changed transition probabilities.

[Full results and paired intervals](results/forage/comparison.md) · [Interactive policy explorer](results/forage/explorer.html) · [Training and evaluation rules](docs/forage.md)

Open the downloaded explorer locally to inspect the actions for a matched pair of agents. It runs offline and shows all 144 states across the eight location, food and predator settings. It covers the original study. The report also includes the strength sweep.

### Reproduce the foraging study

Run from the repository root on Python 3.11 or later. The [saved state representations](data/forage/) allow CPU-only reproduction without model downloads. The first command after installation verifies all 2,160 test policies against 4,176 recorded evaluations and rebuilds the reports. The last command retrains both studies and replaces the foraging results.

```powershell
python -m pip install -r requirements-rl.txt
python -B -m neurorl forage --report-only
python -B -m unittest discover -s tests -v
$env:OPENBLAS_NUM_THREADS = "1"
python -B -m neurorl forage
```

For optional feature extraction with the [local models](docs/screen.md), add `--runtime $Server --models $ModelDirectory --device Vulkan0` to the last command. This writes new matrices under `results/forage/features/` and uses them for that run. The reference run used Python 3.12.10 and NumPy 2.5.5. The frozen heads use the same model families and pooling method as [FrozenLake](docs/benchmark.md), with new descriptions for the foraging states. The action codes in the decisions column are 0 for gather, 1 for hunt, 2 for shelter and 3 for move in [observation order](data/forage/observations.json). Read that column as text to preserve leading zeros.

## Earlier experiment on slippery FrozenLake

Penalizing falls improved mean goal-reaching performance. Making the risk weight adaptive showed no consistent benefit.

The table shows the probability of reaching the goal within 100 steps, averaged over 20 training seeds in the **fresh-seed follow-up**. Higher is better. All learners had the same 20,000 training steps per seed. The simple penalty subtracts 0.20 for falling through the ice. The two richer rewards add progress and hazard information. Only the adaptive version varies the risk weight with the current state.

| Learner | Original reward | Fall penalty only | Fixed weights | Adaptive weights |
| --- | ---: | ---: | ---: | ---: |
| Tabular Q-learning | 65.0% | **71.9%** | 70.8% | 70.9% |
| Tabular SARSA | 63.3% | **70.6%** | 68.4% | 70.4% |
| SmolLM2 features | 32.5% | **43.3%** | 30.5% | 37.6% |
| Granite features | 26.9% | **41.7%** | 32.9% | 32.1% |
| Qwen features | 39.4% | **64.1%** | 42.7% | 44.3% |

Bold marks the highest mean among the four columns shown. Adding progress to the fall penalty gave slightly higher tabular means of 72.3% and 71.1%. The [complete comparison](results/lake/comparison.md) includes progress controls, the original 20 seeds, 95% paired intervals and transfer to different slip probabilities. On Qwen, adaptive weighting trailed the simple fall penalty by 19.81 percentage points (95% interval −34.28 to −5.33). On the other four learners that contrast included zero.

Three cautions matter here.

1. This tests one 4×4 map. The goal is to identify useful reward components before expanding the environment.
2. The pretrained models remain frozen. A separate linear Q-learning head learns from each model's representation of the board. The agent never receives an answer from a chat model during RL.
3. The adaptive reward uses the blueprint's instantaneous stress target and unhandled threat. The full six-signal dynamics, learned appraisals and caregiver are separate experiments.

### Reproduce FrozenLake

Python 3.11 or later is required. With the [saved feature similarities](data/lake/), training the five learners needs no model download or GPU. Run from the repository root in a Python environment of your choice.

```powershell
python -m pip install -r requirements-rl.txt
python -B -m unittest discover -s tests -v
python -B -m neurorl benchmark
python -B -m neurorl benchmark --followup
python -B -m neurorl compare
```

Use `--stage tabular` or `--stage heads` on either benchmark command to run a single stage. The [benchmark design](docs/benchmark.md) describes the training rules, the held-out seeds and the frozen representations. Each run replaces the corresponding CSV files under [results/lake](results/lake/). The policy files record the greedy action for every safe tile, learner, seed, reward and checkpoint.

## Other experiments

- [Local model study](docs/screen.md) covers 360 new ratings and 405 action decisions across three model families. On 30 matched events, only teaching reached the proposed agreement threshold. These labels are excluded from the RL rewards.
- [Pilot replay](results/pilot.html) compares two events at a time. Download or open the local HTML in a browser. Run `python -B -m neurorl pilot` to match the 108 printed values and 13 checks using the standard library.
- [Agreement protocol](docs/protocol.md) and [collection guide](docs/collection.md) describe the separate 300-event study. Run `python -B -m neurorl prepare` to regenerate those inputs. The original PDF, model weights and raw model responses stay local.

## Next decision

Keep the Minecraft learner on hold. The next comparison should give each reward the same survival budget and test whether it supports multiple successful ways of meeting the same needs. A useful first control is a survival-only agent with a matched level of exploration. Separate stable strategies across episodes from short-term changes caused by random food and injury outcomes.
