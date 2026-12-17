# NeuroRL

Can an agent learn a better policy when the importance of a reward changes with context? We test this on established reinforcement learning algorithms and small pretrained language models before building a developmental Minecraft agent.

**First finding** — Penalizing falls improved mean performance on slippery FrozenLake. We found no consistent benefit from making risk weights adaptive. Minecraft and caregiver training are on hold while we test where extra complexity helps.

## Results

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

## Reproduce the comparison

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

Test adaptive weighting in tasks where the same hazard can be worth facing or avoiding depending on hunger, time or remaining resources. Compare against a tuned fixed weight and a simple fall penalty on held-out maps. Start the more ambitious Minecraft learner only if the metric shows a repeatable advantage.
