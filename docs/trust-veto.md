# Exploratory test of a veto on escape attempts

[Results](../results/trust/#exploratory-replay-with-cancellations-only) · [Primary plan](trust.md) · [Previous study](../results/confidence/)

This extension was prompted by the first differences between paired test paths in the main trust experiment. When the learned rule first started a crossing, the paired survival balance was −464 episodes. When the rule first cancelled one, it was +96. Subsequent decisions also contribute to these totals. This observation motivates a new check with independent random draws.

Keep all 96 Google Colab fits fixed. Test the same two primary worlds with 512 paths per start and a new schedule and physics stream offset by 2,000,000. Keep all previous primary results unchanged. There is no new training or parameter selection.

The new restriction allows a forecast to cancel a crossing proposed by the split policy. It can never initiate an extra crossing. When both policies agree, take their shared action. Compare three versions on the same new episodes.

- **Learned veto** allows a cancellation only if the full learned gate accepts it.
- **Confidence veto** uses the gate trained on forecast magnitude and direction.
- **Always veto** accepts every proposed cancellation. The forecast still needs to favor a non-crossing action for a cancellation to be proposed.

Replay always split, always joint, the original full gate and the agent without route history alongside them. Compare the learned veto with the simpler veto rules and with each earlier policy. Also compare each simpler veto with split. Report the same paired 98.75% intervals and diversity tolerances as descriptive checks. The idea was selected after the main experiment and uses the same trained policies. Even a favorable result needs independent replication with fresh training seeds.
