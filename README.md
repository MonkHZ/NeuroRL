# NeuroRL

**Can an agent learn several good ways to survive when the value of food and safety changes with its needs?**

A hungry forager may risk hunting near a predator. A well-fed one can wait in shelter. After an injury, it might stay cautious even when the predator leaves. NeuroRL tests whether giving these situations different rewards helps an agent learn useful behavior.

[How rewards change](docs/rewards.md) · [Emotions and neurotransmitters](docs/signals.md) · [Results](results/strategies/) · [Next steps](docs/roadmap.md)

## What the agent learns

Each turn the agent chooses **gather, hunt, shelter or move**. The environment tracks food, health, injury and danger. We choose how much each outcome matters. Reinforcement learning estimates the future value of each choice from experience. The agent gets no points for being diverse.

| Same successful gathering action near a predator | Hungry | Well fed |
| --- | ---: | ---: |
| Balanced fixed reward | +0.131 | +0.131 |
| Adaptive reward | +0.160 | +0.100 |
| Adaptive with alarm and high recent stress | +0.115 | +0.010 |

In this [worked example](docs/rewards.md), the agent gains two food units without injury. A hungry agent values food more and can afford less delay. The extra penalty for taking a risk is strongest when the agent has both recent experience of danger and enough energy to wait.

The broader design proposes **alarm, stress, patience, attention, bond and liking**. Each has a different job. The [signal guide](docs/signals.md) explains why we chose them, their biological inspirations, how we would learn them and which predictions remain untested. The current agents learn action values. The internal rules are hand-designed.

## What we found

### Adaptive rewards varied food choices more than fixed weights did

We trained 640 Q-learning agents and compared successful 60-turn episodes of the same agent from identical starts. We matched the survival rates of the two reward groups before comparing behavior.

| Measure | Tuned fixed | Adaptive |
| --- | ---: | ---: |
| Survival after matching | 85.58% | 85.56% |
| Two successes use different food or safety patterns | 50.58% | **55.11%** |
| Both keep their distinct patterns through both halves | **6.74%** | 5.22% |

Adaptive rewards increased variety by **4.53 percentage points** (95% interval +1.53 to +7.30), largely through different mixes of gathering and hunting. Fixed rewards produced more pairs of distinct, persistent strategies. Adaptive rewards had no clear advantage over rewarding survival alone. Before matching, adaptive agents also survived less often than tuned fixed agents, 82.99% versus 87.59%.

### Stress mattered differently during training and play

In a separate experiment we gave agents a short memory of injury and danger. In a quiet grove with food available, 18 of 32 agents gathered at zero stress load. With the same energy and health after recent adversity, all 32 sheltered. Across actual play, recent stress changed 2.06% of decisions relative to reading zero load at the same state.

A [follow-up on 64 fresh seeds](results/timing/) separated training from acting. Agents trained with memory survived **89.10%** of episodes when shown zero recent stress, **87.95%** when shown their own stress history and **87.11%** when shown shuffled stress levels. Agents trained with immediate alarm alone survived **88.05%**. All still saw present danger. Reading recent stress reduced injury deaths slightly but increased starvation.

[Strategy results and uncertainty](results/strategies/) · [Stress timing results](results/timing/) · [Earlier studies and interactive explorer](docs/earlier-studies.md)

## Next steps

1. Identify which feeding decisions lead to extra starvation and test faster recovery from stress.
2. Vary actual escape options and test whether agents recover faster when they can control danger.
3. Test persistent strategies on new maps with comparable survival and a survival-only baseline.
4. Validate learned event ratings before adding more signals or starting the developmental Minecraft learner.

The [roadmap](docs/roadmap.md) lists the controls, outcomes and decisions for each step.

## Run the latest experiment

Use Python 3.11 or later from the repository root. The saved policies run offline on a CPU.

```powershell
python -m pip install -r requirements-rl.txt
python -B -m unittest discover -s tests
python -B -m neurorl strategies --replay
python -B -m neurorl timing --replay
```

Omit `--replay` on either command to repeat its training runs and replace its CSVs. See [earlier experiments](docs/earlier-studies.md) for FrozenLake, the three frozen language models, the original foraging study and the appraisal pilot.
