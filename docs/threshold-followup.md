# Exploratory check of the action replaced by an escape

[Original plan](threshold.md) · [Main results](../results/threshold/)

After the main analysis we found that 100 of the 139 net losses relative to simple cancellation came from episodes where the first different action replaced shelter. This is a hypothesis generated from test outcomes. The following extra replay is descriptive.

Keep all 128 fitted test policies and the [frozen validation threshold](https://github.com/MonkHZ/NeuroRL/blob/50e2bc00a1f3a8cf2f06ce9ccdde175d0345d541/results/threshold/selection.csv) of one percentage point. Keep all proposed cancellations. Change only whether the threshold can override the indicated action.

- **Protect shelter** forbids additional crossings in place of shelter.
- **Protect feeding** forbids additional crossings in place of gathering or hunting.
- Compare each with the selected threshold and cancellation alone. Repeat the selected threshold against cancellation alone.

Use new events for both primary settings by adding 3,000,000 to the schedule seed only. Keep 512 episodes per start, common events within seed, the same scoring rules and 12,000 paired bootstrap draws with seed 19932. Report descriptive 95% intervals. Reusing training seeds and choosing this test after seeing outcomes limit what it can establish. No threshold changes or model updates.
