# When does remembering stress help?

In the [first stress study](../results/strategies/), forcing the agent to read zero load after training increased survival. That comparison was added after seeing the data. This plan tests it on fresh seeds. It also checks whether the timing of a penalty matters after accounting for its average size.

## Training and calibration

Keep the original foraging task, 60-turn horizon, three evaluation worlds and [four-level load rule](rewards.md). Use the same fitted Q algorithm, 192 sampled outcomes per physical state and action, 100 updates and a discount of 0.97. The 576 state and load combinations all use the same underlying physical samples within a seed. Only the extra cost changes.

- **Alarm** trains with the immediate alarm term and no memory cost.
- **Memory** adds the cost of current load. At any live decision the additional cost beyond alarm is 0.12 × room × exposure × load/3.
- **Calibrated constant** substitutes one fixed coefficient for load/3. Compare 0 through 0.5 at steps of 0.025 plus 0.75 and 1 on 16 calibration seeds (10100–10115). For each policy, divide its expected total extra cost beyond alarm by its expected number of live decisions. Minimize the absolute difference between mean cost in that arm and mean cost in the memory arm on the standard world. Prefer the smaller coefficient on ties. Freeze that choice. Report the achieved cost difference on test. This matches an average incentive as closely as the grid permits, without optimizing survival.

## Fresh comparisons

Use 64 independent test seeds (11100–11163), sharing physical samples between arms. Evaluate standard, drought and increased danger by exact probability propagation. No retraining after a shift.

For each policy compare three ways of reading the load.

1. **True** uses the agent's actual recent history.
2. **Zero** presents the policy with load zero at every step. The physical world stays unchanged.
3. **Shuffled** draws a load independently of the current physical state. At each turn use the exact distribution of load among living paths of this same policy with a true readout at that turn. This preserves the time profile of load in expectation but breaks its link to the agent's own experience and introduces action randomness. Integrate over the draws exactly.

The alarm and constant controls should make identical choices at all load levels. In those arms all three readouts should therefore give identical metrics up to rounding. Flag violations.

**Primary contrast** is standard-world survival with true versus zero readout after memory training. A negative 95% interval replicates the earlier cost. A positive interval indicates a gain. Other comparisons are exploratory. In particular, compare true with shuffled to test the value of correct timing, memory training at zero readout with alarm alone to compare learned behavior absent the signal, and memory with the calibrated constant. Report paired percentile 95% intervals from 4,000 joint seed resamples (seed 10431). No adjustment for secondary tests.

Also record deaths by starvation and injury, shelter use when quiet and at full health, and turns before food seeking resumes after danger clears. Shelter may still protect against a future predator, so quiet shelter is a proxy for caution. For recovery, mark each transition from predator nearby to quiet. Count the following live non-feeding decisions up to the next hunt or gather, a new threat, death or the horizon. Divide total such turns by the number of clearances with at least one subsequent decision. This is a restricted delay, with interruption and end-of-episode censoring. It does not measure an internal feeling.

These tests are about **when** to apply a signal. They do not establish the existence of human emotions, a biological time constant, or generalization to a different task.
