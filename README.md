# NeuroRL

**Can an agent learn several good ways to survive when the value of food and safety changes with its needs?**

A hungry forager may risk hunting near a predator. A well-fed one can wait in shelter. After an injury, it might stay cautious even when the predator leaves. NeuroRL tests whether giving these situations different rewards helps an agent learn useful behavior.

[Full project summary](docs/progress.md) · [How rewards change](docs/rewards.md) · [Emotions and neurotransmitters](docs/signals.md) · [Latest results](results/routes/) · [Next steps](docs/roadmap.md)

## What the agent learns

Each turn the agent chooses **gather, hunt, shelter or move** (via the ridge or the woods in the newest experiment). The environment tracks food, health, injury and danger. We choose how much each outcome matters. Reinforcement learning estimates the future value of each choice from experience. The agent gets no points for being diverse.

| Same successful gathering action near a predator | Hungry | Well fed |
| --- | ---: | ---: |
| Balanced fixed reward | +0.131 | +0.131 |
| Adaptive reward | +0.160 | +0.100 |
| Adaptive with alarm and high recent stress | +0.115 | +0.010 |

In this [worked example](docs/rewards.md), the agent gains two food units without injury. A hungry agent values food more and can afford less delay. The extra penalty for taking a risk is strongest when the agent has both recent experience of danger and enough energy to wait.

The broader design proposes **alarm, stress, patience, attention, bond and liking**. Each has a different job. The [signal guide](docs/signals.md) explains why we chose them, their biological inspirations, how we would learn them and which predictions remain untested. The forager learns its action values. A second learner now decides whether to keep or clear accumulated stress. The underlying stress dynamics are hand-designed.

## Which decisions should use escape information?

The forager can take a food-rich ridge or a more sheltered path through the woods. The route more likely to shake off a predator changes twice without warning. The agent remembers the outcome of its last attempted escape. Every crossing costs a turn and energy.

**None of the three uses of route information improved survival.** Using it for action selection increased variety among successful episodes by 8.03 percentage points and reduced survival by 1.05 points. Adding the same information to stress regulation changed survival by just 0.01 points.

| Decisions using the information | Survival | Different successful patterns | Distinct patterns lasting both halves |
| --- | ---: | ---: | ---: |
| Neither | 85.46% | 39.40% | 4.35% |
| Stress regulation | 85.44% | 39.56% | 4.36% |
| Action selection | 84.41% | 47.43% | 4.57% |
| Both | 84.43% | 47.25% | 4.52% |

![Effect of escape information on survival, variety and persistence](results/routes/comparison.svg)

**Why did choosing better routes cost lives?** The action-informed agent attempted 1.39 more escapes per episode and starved more often. In an exploratory replay, we let the agent use its learned recommendation only after deciding to cross. Survival was within 0.08 points of the baseline and variety rose 0.84 points. The next test will repeat this comparison on new training seeds.

[Full results and uncertainty](results/routes/) · [Plan before training](docs/routes.md) · [Training notebook](notebooks/NeuroRL-Routes.ipynb)

## Earlier experiment with a single escape route

**Learning when to clear stress improved survival. Estimating how much the agent could control danger added no practical benefit.** We trained 96 paired seeds in Google Colab. In two new settings, moving away from a predator improved the chance of escape by either 15 or 45 percentage points. The agent estimated those effects from its own trial outcomes.

| Method | Survival | Different successful patterns | Distinct patterns lasting both halves |
| --- | ---: | ---: | ---: |
| Automatically clear after safety | 87.55% | 49.98% | 6.79% |
| Learn when to clear, without an escape estimate | 89.56% | 49.81% | 7.23% |
| Learn when to clear, using the estimate | 89.56% | 49.80% | 7.24% |
| Train directly on survival alone | 96.80% | 43.14% | 7.43% |

The agent with an escape estimate survived **2.01 percentage points** more often than the one with automatic recovery. Both planned diversity measures stayed within tolerance. An alternative definition showed a 2.61-point loss in variety. Against the learner without an estimate, the survival difference was **−0.0035 points**. The primary test failed.

Why so little difference? The regulator can keep or clear stress before consulting a frozen policy. On only 0.74% of visited turns could this change a decision involving a move away from a predator. This motivated the two-route experiment above.

[Results, intervals and example decision](results/control/) · [Study plan](docs/control.md) · [Training notebook](notebooks/NeuroRL-Control.ipynb)

## When stress costs a meal

**The agent often passed up food with energy to spare.** A skipped attempt means it chose shelter or movement where its own decision with recent stress set to zero would have been to gather or hunt. Just one situation accounted for **51.6% of all skips**. Food was plentiful, the agent had full health and four of six energy units, and a predator was nearby.

We tested what happens if stress clears after a turn ending in quiet without injury. We held each learned policy fixed and changed only its recovery rule.

| 96 fresh training seeds | Ordinary recovery | Faster recovery |
| --- | ---: | ---: |
| Episodes with at least one skipped food attempt | 56.33% | **49.52%** |
| Survival through 60 turns | 87.80% | **87.98%** |
| Successful pairs using different patterns | 50.28% | 50.40% |
| Pairs keeping distinct patterns in both halves | 5.62% | 5.64% |

The survival gain was small, **+0.18 percentage points**, and both diversity measures stayed within the planned tolerances. In a second set of 96 seeds, the agent gained another **0.59 points** over fast recovery alone when it could set aside past stress for a good feeding opportunity while still responding to the predator. A simple survival-only reward remains the strongest survival benchmark.

### What happens with other emotions?

We added each signal separately. Frustration discouraged retrying a failed meal. Curiosity encouraged visiting the other patch earlier. Liking made strategies more persistent. Rewarding relief led to more time near predators. At these strengths, all four reduced survival.

![Effects of the four signals compared with fast recovery trained without each added signal](results/recovery/effects.svg)

[Full results and uncertainty](results/recovery/) · [How we tested skipped meals](docs/recovery.md) · [When to ignore past stress](docs/meal-window.md)

## Earlier findings

- [Different ways to survive](results/strategies/) — When survival rates were matched, adaptive Q-learning varied its successful patterns more than tuned fixed rewards did. Fewer of those patterns persisted. Survival alone remained a strong control.
- [When stress helps](results/timing/) — Agents trained with memory survived more often when they could ignore recent stress during play. Reading their own stress history still beat receiving randomly reassigned stress levels.
- [Earlier studies](docs/earlier-studies.md) — FrozenLake, the interactive foraging explorer, three frozen language models and the original appraisal pilot.

## Next steps

1. Retest choosing a route only after deciding to escape, using fresh training seeds and unseen reversal schedules.
2. Compare recent outcomes with longer memory and test whether persistent strategies generalize to unfamiliar maps.
3. Check whether rewarding relief encourages agents to seek danger. Test gentler frustration and curiosity signals against the strongest simple rewards.
4. Validate learned event ratings before starting the developmental Minecraft learner.

The [roadmap](docs/roadmap.md) lists the controls and decisions for each step.

## Run the latest experiment

Use Python 3.11 or later from the repository root. The saved policies run offline on a CPU.

```powershell
python -m pip install -r requirements-rl.txt
python -B -m unittest discover -s tests
python -B -m neurorl.forage.routes
```

The last command evaluates the saved Google Colab policies. See the [training and replay instructions](results/routes/#5-training-and-reproduction) to repeat the experiment. The [earlier stress study](results/recovery/) has its own replay instructions.
