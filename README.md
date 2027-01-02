# NeuroRL

**Can an agent learn several good ways to survive when the value of food and safety changes with its needs?**

A hungry forager may risk hunting near a predator. A well-fed one can wait in shelter. After an injury, it might stay cautious even when the predator leaves. NeuroRL tests whether giving these situations different rewards helps an agent learn useful behavior.

[Full project summary](docs/progress.md) · [How rewards change](docs/rewards.md) · [Emotions and neurotransmitters](docs/signals.md) · [Latest results](results/history-match/) · [Next steps](docs/roadmap.md)

## What the agent learns

Each turn the agent chooses **gather, hunt, shelter or move** (via the ridge or the woods in the two-route experiments). The environment tracks food, health, injury and danger. We choose how much each outcome matters. Reinforcement learning estimates the future value of each choice from experience. The agent gets no points for being diverse.

| Same successful gathering action near a predator | Hungry | Well fed |
| --- | ---: | ---: |
| Balanced fixed reward | +0.131 | +0.131 |
| Adaptive reward | +0.160 | +0.100 |
| Adaptive with alarm and high recent stress | +0.115 | +0.010 |

In this [worked example](docs/rewards.md), the agent gains two food units without injury. A hungry agent values food more and can afford less delay. The extra penalty for taking a risk is strongest when the agent has both recent experience of danger and enough energy to wait.

The broader design proposes **alarm, stress, patience, attention, bond and liking**. Each has a different job. The [signal guide](docs/signals.md) explains why we chose them, their biological inspirations, how we would learn them and which predictions remain untested. The forager learns its action values. A second learner now decides whether to keep or clear accumulated stress. The underlying stress dynamics are hand-designed.

## Does route history add variety at matched survival?

**We found no clear gain in overall variety.** With extra route history, survivors varied their food choices more, but their defenses and dominant escape routes varied less. Slightly fewer pairs sustained distinct strategies across both halves of life.

Both learners can switch routes or cancel an escape. The simpler one sees the recommendation and its current situation. The other also sees how reliable, recent and consistent the route evidence has been. They share the same adaptive reward.

| Independent replication | Survival | Successful variety | Persistent differences |
| --- | ---: | ---: | ---: |
| Context and route history | 85.5996% | 40.1170% | 4.3344% |
| Context at the selected cutoff | 85.5823% | 40.1064% | 4.3633% |

We chose the context cutoff by survival alone on 96 validation fits. The first 192 test fits narrowly missed our survival criterion. We kept the cutoff and ran a separate 512-fit replication on Google Colab. History gained **1.72 survivors per 10,000** [95% interval +0.58 to +2.88], within our ±3 margin across settings. The original, unadjusted context rule still had higher survival than either policy.

Variety is the chance that two survivors from the same policy and start differ in their food or defense pattern. It changed by **+0.011 percentage points** [−0.074 to +0.095]. Requiring each survivor to keep its distinct pattern across both halves gave **−0.029 points** [−0.043 to −0.015]. Some alternative measures of variety rose slightly. The [full results](results/history-match/) show why the definition matters.

![Survival and strategy differences across 512 independently trained policy sets](results/history-match/repeat/comparison.svg)

[Initial plan](docs/history-match.md) · [Replication plan](docs/history-repeat.md) · [Run the first study in Colab](https://colab.research.google.com/github/MonkHZ/NeuroRL/blob/main/notebooks/NeuroRL-Match.ipynb) · [Run the replication](https://colab.research.google.com/github/MonkHZ/NeuroRL/blob/main/notebooks/NeuroRL-Repeat.ipynb)

## Earlier experiments

<details>
<summary>When should the agent trust route history?</summary>

## Can the agent learn when to trust route history?

**It adjusted to changing conditions and survived more often than agents that always followed or always ignored the forecast.** The survival and diversity criteria passed together only against ignoring history. A simpler learner that saw the recommendation and the agent's immediate situation had the highest survival among the adaptive policies.

We trained 32 validation and 128 test policy sets on Google Colab. Eight environments varied how reliable the two escape routes were and how often the safer route reversed. Four changed both conditions midlife without warning. The agent could use its forecast to choose a route or cancel an escape. It never saw the true change times or reliability.

| How the agent responds to a recommendation | Survival | Successful variety | Persistent differences |
| --- | ---: | ---: | ---: |
| **Learn from context and route history** | **85.773%** | **38.529%** | **3.974%** |
| Learn from context and the proposed actions | 85.813% | 38.370% | 3.974% |
| Always follow | 85.594% | 39.258% | 3.973% |
| Ignore route history | 85.598% | 38.887% | 4.031% |
| Fixed reward weights | 93.233% | 35.181% | 5.011% |
| Survival reward alone | 94.751% | 29.481% | 3.999% |

Against ignoring history, the full learner saved **17.48 lives per 10,000**. Both diversity measures declined slightly, within the allowed losses of 1 percentage point for variety and 0.5 points for persistence. Against always following, it saved **17.92 lives per 10,000**, but the uncertainty interval allowed a variety loss of 1.03 points.

The comparison with the context learner isolates the extra history inputs. They increased successful variety by 0.160 percentage points and cost 4.04 lives per 10,000. Variety compares food and defense patterns among survivors of one policy from the same starting conditions. Persistent differences must last through both halves of each life.

![How often route advice was accepted and whether each comparison passed](results/history/comparison.svg)

[Results and uncertainty](results/history/) · [Plan](docs/history.md) · [Run in Colab](https://colab.research.google.com/github/MonkHZ/NeuroRL/blob/main/notebooks/NeuroRL-History.ipynb)

</details>

<details>
<summary>How much evidence should it take to start an extra escape?</summary>

## Should a forecast be allowed to start an extra escape?

**Requiring stronger evidence helped. Cancellation alone still did better.** A forager that would normally stay sometimes sees a promising escape route. We tested whether it should flee only when it predicts a large enough improvement in its chance of surviving to turn 60. Every rule in the first three rows accepts all proposed cancellations.

We trained 160 new policy sets on Google Colab. The first 32 selected a cutoff of **more than 1 percentage point** of predicted survival gain. We published that choice before testing the other 128.

| Rule for using the forecast | Survival | Different successful patterns | Persistent differences |
| --- | ---: | ---: | ---: |
| Start an extra crossing for any positive gain | 85.295% | 40.095% | 4.220% |
| Start one only above the 1-point cutoff | 85.357% | 39.876% | 4.189% |
| **Allow cancellations only** | **85.371%** | **39.901%** | **4.186%** |
| Ignore route evidence | 85.432% | 39.141% | 4.228% |
| Fixed reward weights | 93.236% | 36.644% | 5.274% |
| Survival reward alone | 94.748% | 28.994% | 3.960% |

The cutoff saved **6.23 lives per 10,000** compared with accepting any positive estimate. The agent passed up 93.5% fewer feeding attempts. Compared with cancellation alone, it lost **1.33 lives per 10,000**. Many remaining extra crossings replaced shelter.

Both diversity measures stayed within the preset limits. Variety fell 0.218 percentage points against the zero cutoff and persistent differences fell 0.031 points. We allow losses below 1 and 0.5 points respectively. Variety compares food and defense patterns between survivors from the same policy and starting conditions. Persistent differences must last across both halves of each life.

![Survival and behavior as the threshold for starting an escape rises](results/threshold/comparison.svg)

[Results and uncertainty](results/threshold/) · [Study plan](docs/threshold.md) · [Colab training notebook](notebooks/NeuroRL-Threshold.ipynb)

</details>

<details>
<summary>Escape cancellation and the cost of a missed meal</summary>

## Should the agent cancel an escape to eat?

**Sometimes.** Across 128 fresh Google Colab training seeds, letting the forecast cancel an escape saved about **2.5 lives per 10,000 episodes** relative to using it only to choose a route. The 99.5% interval was +0.44 to +5.08. A learned cancellation rule gave no clear advantage over accepting every proposed cancellation.

| Rule in two environments with surprise route changes | Survival | Different successful patterns | Persistent differences |
| --- | ---: | ---: | ---: |
| Choose a route after deciding to flee | 85.629% | 39.073% | 4.084% |
| **Also accept every proposed cancellation** | **85.653%** | **39.166%** | **4.070%** |
| Learn which cancellations to accept | 85.650% | 39.112% | 4.074% |
| Learn whether crossing improves survival directly | 85.570% | 39.044% | 4.070% |
| Learn the value of a missed meal separately | 85.535% | 39.156% | 4.079% |
| Ignore route history | 85.749% | 38.323% | 4.116% |
| Fixed reward weights | 93.281% | 35.541% | 5.351% |
| Survival reward alone | 94.678% | 28.818% | 3.949% |

**What does a missed meal cost?** We replayed a feeding attempt with the food withheld, keeping the same attack and danger draws. A learner estimated how much the opportunity mattered for survival. A second learner used the same information to predict whether crossing was better than staying. Both could start or cancel an escape.

The separate estimate cost **3.49 lives per 10,000** compared with learning directly. The agent passed up more gathering attempts and died of starvation more often. Restricting both learners to cancellations left no clear difference in survival. Both comparisons met the diversity limits.

We compare pairs of survivors from the same policy and starting conditions. They differ if they use different food or defense patterns. Persistent differences must last through both halves of each life. We allowed a loss below one percentage point in overall variety and half a point in persistent differences. **The small survival gain from cancellation still left the agent behind one that ignored route history.**

![Escape cancellation and the cost of missed meals across ten comparisons](results/meals/comparison.svg)

[Results and uncertainty](results/meals/) · [Study plan](docs/meals.md) · [Colab training notebook](notebooks/NeuroRL-Meals.ipynb)

</details>

<details>
<summary>Learning when to trust an escape forecast</summary>

## Can the agent learn when to trust an escape forecast?

**The agent learned when to change its mind. The added context brought no survival advantage over keeping escape timing separate.** In Google Colab we trained 96 independent sets of policies. At 1.79 million disputed decisions we tried both choices in a simulator and recorded which agent lived. The new rule used confidence, hunger, recent danger and time since the last successful escape to decide whether to follow the forecast.

| How the agent uses the forecast | Survival | Different successful patterns | Persistent differences |
| --- | ---: | ---: | ---: |
| Only to choose a route after deciding to flee | 85.19% | 42.54% | 4.61% |
| To choose both when and where to flee | 83.42% | 46.23% | 4.78% |
| **Learn when it should change escape timing** | **85.14%** | **42.65%** | **4.59%** |
| Ignore route evidence altogether | 85.28% | 42.19% | 4.70% |

Against the first rule, the learned agent preserved both measures of diversity and lost 0.047 percentage points of survival. Against the second, it gained 1.72 points of survival and lost 3.57 points of variety. We compare food and defense patterns among survivors from the same starting conditions. Persistent differences must last across both halves of each episode.

**A narrower use looks promising.** In a follow-up on fresh episodes we let the forecast cancel an escape but never start one. The learned veto preserved diversity and gained about two survivors per 10,000 episodes over using the forecast for route choice alone. A simpler rule accepting every proposed cancellation performed at least as well. The [fresh-seed replication](results/meals/) above confirmed this small effect.

![Forecast timing and cancellation effects on survival and variety](results/trust/comparison.svg)

[Results and uncertainty](results/trust/) · [Study plan](docs/trust.md) · [Colab training notebook](notebooks/NeuroRL-Trust.ipynb)

</details>

<details>
<summary>Longer memory and how to tell bad luck from a route reversal</summary>

## Should route confidence decide when to flee?

**Separating when to flee from where to go improved survival but reduced diversity.** The agent can escape over a food-rich ridge or through safer woods. The better escape route changes twice without warning. We trained 96 new sets of policies and confidence models in Google Colab. The models learned from observed outcomes, with no labels telling them when a route changed.

| How the agent uses escape history | Survival | Different successful patterns | Distinct patterns lasting both halves |
| --- | ---: | ---: | ---: |
| Ignores route history | 85.51% | 37.05% | 4.19% |
| Full history helps decide when and where to flee | 83.71% | 43.46% | 4.59% |
| Full history chooses the route after deciding to flee | 85.42% | 37.74% | 4.19% |
| Only the latest outcome and its age choose the route | 85.40% | 37.86% | 4.19% |
| Fixed reward weights | 93.25% | 35.63% | 5.18% |
| Survival reward alone | 94.75% | 29.10% | 3.92% |

The split agent made **1.22 fewer escape attempts** per episode and starved less often. This accounted for most of its 1.71-point survival gain over the joint decision. Variety fell 5.72 points. We measure variation in food and defense patterns among survivors from the same starting conditions. Simply switching between ridge and woods earns no diversity credit.

**Was a failure just bad luck?** In a separate test on noisy routes, a failure within two turns of a success on a genuinely favorable crossing meant the route had changed only 13% of the time. After eleven or more turns that rose to 82%. The full model frequently overestimated the risk after short gaps. In play, longer memory added only **0.022 percentage points** of survival over the last outcome and its age when both agents used split decisions.

![Survival and diversity tradeoff, and predicted versus observed changes by time since success](results/confidence/comparison.svg)

[Results and uncertainty](results/confidence/) · [Study plan](docs/confidence.md) · [Colab training notebook](notebooks/NeuroRL-Confidence.ipynb)

</details>

<details>
<summary>Which decisions should use escape information?</summary>


The forager can take a food-rich ridge or a more sheltered path through the woods. The route more likely to shake off a predator changes twice without warning. The agent remembers the outcome of its last attempted escape. Every crossing costs a turn and energy.

**None of the three uses of route information improved survival.** Using it for action selection increased variety among successful episodes by 8.03 percentage points and reduced survival by 1.05 points. Adding the same information to stress regulation changed survival by just 0.01 points.

| Decisions using the information | Survival | Different successful patterns | Distinct patterns lasting both halves |
| --- | ---: | ---: | ---: |
| Neither | 85.46% | 39.40% | 4.35% |
| Stress regulation | 85.44% | 39.56% | 4.36% |
| Action selection | 84.41% | 47.43% | 4.57% |
| Both | 84.43% | 47.25% | 4.52% |

![Effect of escape information on survival, variety and persistence](results/routes/comparison.svg)

**Why did choosing better routes cost lives?** The action-informed agent attempted 1.39 more escapes per episode and starved more often. In an exploratory replay, we let the agent use its learned recommendation only after deciding to cross. Survival was within 0.08 points of the baseline and variety rose 0.84 points. The [new study](results/confidence/) repeated the comparison on fresh seeds.

[Full results and uncertainty](results/routes/) · [Plan before training](docs/routes.md) · [Training notebook](notebooks/NeuroRL-Routes.ipynb)

</details>

<details>
<summary>Learning to regulate stress with a single escape route</summary>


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

</details>

<details>
<summary>When stress costs a meal and what happens with other emotions</summary>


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

</details>


- [Different ways to survive](results/strategies/) — When survival rates were matched, adaptive Q-learning varied its successful patterns more than tuned fixed rewards did. Fewer of those patterns persisted. Survival alone remained a strong control.
- [When stress helps](results/timing/) — Agents trained with memory survived more often when they could ignore recent stress during play. Reading their own stress history still beat receiving randomly reassigned stress levels.
- [Earlier studies](docs/earlier-studies.md) — FrozenLake, the interactive foraging explorer, three frozen language models and the original appraisal pilot.

## Next steps

1. Test whether the agent can rely on history in predictable conditions and fall back to simple context when routes are noisy and reverse often. Track survival separately in both conditions.
2. Compare persistent strategies on unfamiliar maps after matching survival on separate validation maps.
3. Check whether rewarding relief encourages agents to seek danger. Test gentler frustration and curiosity signals against the strongest simple rewards.
4. Validate learned event ratings before starting the developmental Minecraft learner.

The [roadmap](docs/roadmap.md) lists the controls and decisions for each step.

## Run the latest experiment

Use Python 3.11 or later from the repository root. The saved policies run offline on a CPU.

```powershell
python -m pip install -r requirements-rl.txt
python -B -m unittest discover -s tests
python -B -m neurorl.forage.history_match --workers 3
python -B tools/plot_history_match.py
```

The last two commands select cutoffs on the validation policies, replay both independent tests from saved fits and redraw the figures. See the [reproduction guide](results/history-match/#reproduction-and-data), [route-history study](results/history/) and [stress study](results/recovery/).
