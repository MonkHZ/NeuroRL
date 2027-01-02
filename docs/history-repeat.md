# Independent replication at frozen survival cutoffs

[Replication results](../results/history-match/#independent-replication-with-512-fresh-fits) · [Roadmap](roadmap.md)

The [initial test](../results/history-match/#initial-test-with-192-independent-fits) did not establish a survival match. The upper 95% bound was +3.17 lives per 10,000 against a +3 limit. The estimated successful variety difference was +0.076 percentage points [−0.041, +0.196]. That result stands.

## Decision before replication

Run one fresh, fixed-size replication with **512 independent training seeds 22000–22511**. At the first test's estimated variability, the larger sample should reduce the survival interval half-width from about 1.83 to 1.12 lives per 10,000. This estimate concerns precision only. Stop after all 512 fits regardless of direction. No pooling with the original test to decide the result.

Keep the [original plan](history-match.md) and [published cutoffs](https://github.com/MonkHZ/NeuroRL/blob/23e32521e04c5da3676814688071c4fa41a386a6/results/history-match/selection.csv). Train in Google Colab with the same 8,192 paired lives per seed. Replicate just the main contrast and the two context sensitivity checks. Use the same paired environments, eight physical starts and 256 lives per start in each of eight settings. The history cutoff stays zero. Context must exceed **+40 basis points** for the primary comparison. Context at −40 and zero remain descriptive. Keep the same penalty of 512 in both models.

Compare all successful paths and separately those where both primary agents survive. Average equally over the eight settings within each training seed and resample whole seeds 12,000 times (bootstrap seed 22931). For the primary, all-survivor comparison require a two-sided 95% percentile interval strictly within ±3 lives per 10,000 for survival and a positive lower 95% bound for successful variety. Require a separate positive lower bound for persistence to claim a lasting advantage. Report all settings, alternative category boundaries, continuous distance and food, defense and route components. The additional analyses cannot override the primary comparison. This replication was motivated by the initial results. It cannot turn them into a successful first test.
