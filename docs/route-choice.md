# Which route to take once the agent has decided to flee?

Exploratory replay plan recorded after observing the primary [route experiment](routes.md). The action-informed forager chose the favorable crossing more often, yet attempted about 1.39 extra crossings per episode. Starvation rose by 0.92 percentage points. Test whether the decision to flee and the choice of route have different consequences.

Use the same 96 frozen Colab policy sets. Do no new fitting. Use fresh simulation streams, adding 1,000,000 to the original replay seeds. Compare the original four agents with two restricted interventions on the agent that normally ignores route information.

- Keep its stress decision. If it chooses to cross while a predator is near, substitute the action-informed forager's choice at the same post-reset stress and physical state **only if** that choice is also a crossing. Otherwise leave the decision alone.
- Alternatively, if the same baseline chooses to cross while a predator is near and evidence exists, simply take the route favored by the last informative outcome. This is a hand-written comparator.

These interventions preserve the immediate decision to attempt an escape at a fixed state. Changed outcomes may alter subsequent actions. Measure survival, diversity, crossings, injuries and starvation with the same definitions and interval widths. Repeat under weaker feedback and fixed routes. The simulations are independent of the original test paths. The policies, environment design and research hypothesis are shared. Treat all findings here as exploratory.

Also use the independent survival estimates to match the original four agents before comparing diversity on the **original** paths. Reuse the earlier 80% floor and 0.5-point bands, rematching in 2,000 paired bootstrap draws for 95% intervals. Report survival in the scoring sample too. Matching on simulated survival is approximate and cannot establish a causal effect.
