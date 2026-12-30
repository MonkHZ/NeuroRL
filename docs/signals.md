# From events to emotion-like behavior

[Project home](../README.md) · [Reward equations](rewards.md) · [Current results](../results/control/) · [Next steps](roadmap.md)

NeuroRL asks which internal signals help an agent decide what matters now, what to remember, and what to do next. **A neuroscience name is a design analogy.** We measure simulated decisions. We have no measurements of human feelings or chemical concentrations. Cortisol is a steroid hormone. Oxytocin and endorphins are peptides. The project uses “signals” to cover these and neurotransmitter-inspired variables.

## Why these signals?

Imagine the same rustle in a bush when an agent is hungry, when it has just been hurt and when a trusted caregiver is demonstrating a task. Three questions can have different answers. Should the agent move immediately? Should it stay cautious after the noise stops? Should it remember what it just saw?

We chose six internal variables because each offers a different, testable way to change behavior. Alarm and stress separate **immediate defense from recovery**. Patience and attention separate **how far ahead to plan from what to learn**. Bond and liking separate **whose feedback to value from how rewarding an outcome feels**. Hunger, fatigue and health are measured needs. Surprise about a prediction is computed separately. The set is a starting hypothesis. A simpler controller that predicts behavior just as well would be preferable.

The labels fear, frustration, curiosity or relief describe combinations of signals and events. We do not assign “fear points” or posit one chemical per emotion.

| Emotion-like pattern | What the agent can observe | Expected behavior | How to test it |
| --- | --- | --- | --- |
| Alarm or fear | A threat appears while health is low | Seek cover or leave quickly | Compare defense frequency and first response time with a quiet control |
| Lingering stress | Injury or a threat that persists | Remain cautious in a now-quiet place | Hold the place and needs fixed, change recent history and measure recovery time |
| Frustration | Goal progress turns negative and control is low | Raise stress and reduce willingness to wait | Block a previously reliable route and track switches and retries |
| Curiosity | A novel object in a safe setting | Inspect it if hunger and stress are low | Compare first visits and information gained at different need levels |
| Relief | A threat falls after an escape | Relax caution and briefly increase liking | Compare the first safe turns after escape with an always-safe visit |
| Affiliation | Consistent warmth or approval from a caregiver | Give demonstrations and social feedback more weight | Hold the task fixed, vary the caregiver and test imitation on new examples |

The [latest foraging study](../results/recovery/) tests simplified versions of frustration, curiosity, relief and liking alongside alarm and stress. Its [implementation rules](recovery.md) make narrower predictions than the table above. Frustration, for example, penalizes repeating an immediately unsuccessful feeding action. It does not yet predict goal progress or run the full patience dynamics. Affiliation still awaits a social environment.

## The six proposed levels

The [reference module](../neurorl/chemistry.py) computes each target from event ratings, clips it to 0–1 and moves the current level partway toward the target. The time constants below are designer choices in the prototype's simulated seconds. The foraging memory test uses discrete turns instead. None of these constants were estimated from people.

| Level and inspiration | What raises it | Proposed role | Specific prediction |
| --- | --- | --- | --- |
| Alarm · noradrenaline, NE · 2 s | Novelty, threat, rebuke, unpleasant events | Add an early escape bias and reduce random action selection | Faster defense, possibly more false alarms |
| Stress · cortisol, CORT · 240 s | Threat under low control, setbacks, unpleasantness | Amplify exposure costs, curb curiosity and give worse outcomes more weight | Greater caution after harm, with a risk of missed meals |
| Patience · serotonin, 5-HT · 600 s | Control, positive feedback, warmth | Raise the discount factor so later rewards count more | More waiting for delayed food when safe, potentially too much waiting in a crisis |
| Attention · acetylcholine, ACh · 10 s | Teaching cues and safe novelty | Increase the training weight of an observation | Fewer examples needed to learn a cue, with a risk of overweighting distractions |
| Bond · oxytocin, OT · 90 s | Warmth and positive feedback | Increase the weight of social feedback and demonstrations | More imitation, potentially including unreliable demonstrations |
| Liking · endogenous opioids, END · 8 s | Pleasant events, relief, praise, progress | Add a short-lived positive outcome signal | Prefer pleasant or relieving outcomes, with a risk of repetitive reward seeking |

The six targets are implemented as math and tested in the pilot. Full control of discount, exploration, risk, imitation and attention remains experimental. Foraging uses the instantaneous stress target, plus separate alarm and memory rules in its latest experiment. It does not run all six dynamics.

**Dopamine has a different role.** A phasic, or brief, signal is modeled by the difference between the outcome and its prediction. The same meal can cause a large update when unexpected and a small update when routine. This follows the [reward prediction error account](https://pubmed.ncbi.nlm.nih.gov/9054347/). Current Q-learning has one such error. A proposed multi-channel critic would compute an error per reward component. A separate tonic, or slower, idea links average reward to action vigor through the opportunity cost of time. [Niv and colleagues proposed that model](https://pubmed.ncbi.nlm.nih.gov/17031711/). We have not implemented that mechanism.

## What would the full reward measure?

The reference calculation returns raw components and weights separately. The agent could combine them by summing each component multiplied by its current weight. This table describes the proposed design. [The foraging study uses its own smaller formula](rewards.md).

| Component | Quantity measured | Current weight in the reference formula | Intended effect |
| --- | --- | --- | --- |
| Drive reduction | Drop in combined hunger, fatigue and health deficit | 1 | Restore the most pressing needs |
| Liking | Liking level minus 0.2 | 1 | Make pleasant outcomes matter independently of nutrition |
| Social feedback | Signed approval | 0.5 + bond | Learn more from a familiar, supportive source |
| Threat | Negative unhandled danger | 0.5 + stress | Penalize exposure more under stress |
| Pain | Negative health loss | 1 | Discourage injury even if the danger estimate was wrong |
| Curiosity | Novelty × (1 − danger/3) | 1 − max(stress, hunger) | Prefer exploration when safe and fed |
| Sustained stress cost | Negative excess of stress above 0.6 | 1 | Avoid prolonged overload, while checking for avoidance of productive challenges |

For the default drive calculation, the combined deficit is the square root of the sum of the fourth powers of hunger, fatigue and missing health, each scaled to 0–1. Danger is the larger of direct threat and 0.8 times warning. Control reduces unhandled danger. A drop in danger supplies relief.

The same level can influence more than reward. The prototype exposes a potential observation to the policy, a multiplier on a reward, a learning setting, or an initial action bias. For example, attention changes which examples get more training, while patience changes how much a future outcome counts. Testing one pathway at a time lets us tell which helped.

## Which parts could be learned?

| Stage | Current evidence | Proposed learning process |
| --- | --- | --- |
| Body needs | Read directly from the simulator | Keep observable physical quantities explicit |
| Event appraisals | The pilot and a small labeling study are complete | Have independent raters score novelty, threat, control, pleasantness, goal progress, approval, warning, warmth and teaching. Validate agreement on held-out events before fitting a small supervised predictor |
| Signal dynamics | Hand-set targets and rates plus a learned decision to clear or retain stress | For each level update by (target − current level) × elapsed time / time constant. Compare fixed, removed and tuned coefficients on separate validation tasks |
| Action values | Learned by Q-learning, SARSA or fitted Q in the experiments | Train separate value estimates for each reward component and compare them with the current single estimate |
| Choice of signals | Proposed by the designer | Retain a signal only if its removal causes a repeatable, interpretable loss against simpler alternatives on new tasks |

The [30-event screen](screen.md) found that only teaching reached the proposed agreement threshold of 0.67. Control scored 0.115. These results give us little confidence in learning control directly from those ratings. Current foraging experiments use hand-coded state information. Future training should evaluate a learned appraiser on unseen situations and audit high-reward mistakes before letting an agent optimize its predictions.

## What the research suggests, and where the analogy ends

- **Time matters.** A [review of human and animal stress responses](https://pubmed.ncbi.nlm.nih.gov/24766931/) describes shifts in which brain networks dominate during acute stress and recovery. A [decision-making review](https://pmc.ncbi.nlm.nih.gov/articles/PMC11061251/) discusses overlapping rapid and delayed effects. This motivated separate alarm and carryover variables. Neither source sets our four load levels or the 0.12 coefficient.
- **Control and recent experience may matter.** A [human fear-learning experiment](https://pmc.ncbi.nlm.nih.gov/articles/PMC4053478/) linked control over a stressor to later fear expression, with important task and group-selection limitations. Our original model used health as a crude proxy for coping ability. The [learned stress study](../results/control/) varied actual escape opportunities while holding health fixed. The agent estimated the benefit of moving, but using the estimate did not improve survival over a pooled reset rule.
- **Stress need not produce one universal response.** [One human experiment](https://pubmed.ncbi.nlm.nih.gov/19494141/) found more habitual behavior under stress. [Another study](https://pubmed.ncbi.nlm.nih.gov/40920670/) found no general increase in habit strength. We measure flexible switching and persistence separately. Repeating a strategy in our simulation is insufficient evidence for a human habit.
- **Competing needs matter.** [Korn and Bach's human virtual foraging experiment](https://pubmed.ncbi.nlm.nih.gov/26024504/) studied choices under energy loss and uncertain food. Here hunger reduces the extra cost of risky food seeking. Whether that particular rule improves behavior remains open.
- **Roles are hypotheses.** [Doya's computational proposal](https://pubmed.ncbi.nlm.nih.gov/12371507/) connects neuromodulation to different learning settings. [Work on oxytocin and social salience](https://pubmed.ncbi.nlm.nih.gov/26321019/) emphasizes context. [Animal research on opioid reward circuits](https://pubmed.ncbi.nlm.nih.gov/17301168/) helps distinguish liking from motivation. These are reasons to test separable mechanisms. They do not validate a one-to-one biological mapping.
