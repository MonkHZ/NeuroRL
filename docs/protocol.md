# Phase 0 experimental protocol

This is the initial design for review before collecting model outputs. The historical replay, the agreement experiment and the action experiment answer different questions.

## 1. Can the equations reproduce the pilot?

The input table in [data/pilot.csv](../data/pilot.csv) follows blueprint pages 16–17. Event descriptions are lightly normalized for readability. Ratings and printed targets are transcribed separately. Each row is independent. The historical rubric has eight dimensions, so warning is set to zero. E9 retains its original negative approval. Its replay cannot test the new warning channel.

For E11, the liking equation without relief gives 0.46. The published 0.70 implies a 0.24 relief contribution. Dividing by 0.12 gives a previous effective threat of 2. All other rows use zero. This is an inferred input, so E11 is only a consistency check. The 13 assertions in [pilot.py](../neurorl/pilot.py) unpack the eight comparisons on page 18. A separate check compares six levels, horizon, relative entropy coefficient and risk q per row at the precision shown in the PDF.

Targets are computed before smoothing. The report’s time views begin at the six baselines. Euler updates use 0.2 seconds per step with the same appraisal held fixed. The previous effective threat updates each step, so relief lasts one step. The time constants in seconds are 2, 240, 600, 10, 90 and 8 in channel order. The time views illustrate a controlled input and do not model a recorded trajectory.

The code uses the page 11–13 equations. Approval, goal progress and pleasantness are signed. Control uses the printed divisor of four even though the maximum rating is three. The seven reward channels and weights are separate. Body values are normalized to 0–1 with target hunger and fatigue of zero and health of one. The drive defaults to n = 4 and m = 2, a working choice satisfying n > m > 1. The caller supplies reflex gains. Dopamine requires a critic and is outside this replay.

## 2. Do independent model families agree?

**Primary criterion** — At least seven of nine appraisal dimensions must reach ordinal Krippendorff’s α ≥ 0.67 on the 300 main events. Report full-precision scores and flag values near the threshold for review. The target of 0.80 is aspirational. Undefined values contribute zero qualifying dimensions. A passing score concerns this synthetic design only. Check transfer to recorded Craftax events separately before relying on the labels.

**Sampling** — The 300 main events comprise 80 matched triplets and 60 quiet controls. There are ten contexts per factor. Both prompts use identical structured observations, with phrasing and field order varied. Neither includes caregiver words. A creature’s own babble can appear. Every block of ten comes from distinct triplets. Each view uses a reproducible shuffle with seed 731 and its view letter. The two forms share the same event ID.

| Factor | Three settings | Diagnostic |
| --- | --- | --- |
| Distance | 3, 8, 16 blocks | Threat decreases |
| Health after damage | 3, 10, 18 of 20 | Threat decreases |
| Light | 1, 7, 14 of 15 | Threat decreases |
| Escape routes | None, narrow, clear | Control increases |
| Food before eating | 2, 11, 20 of 20 | Pleasantness decreases |
| Response to babble | Irritated, flat, warm | Approval increases |
| Tone about unseen danger | Steady, tense, alarmed | Warning increases |
| Caregiver gesture | Holds, points, demonstrates | Teaching increases |

These are hypotheses. The diagnostics report strict trends, trends allowing ties and mean scores by condition. The damage check counts negative mean pleasantness. Agreement alone cannot establish that the ratings are appropriate. Inspect disagreements, quiet controls and a random 2% sample by hand before making a decision. Pairwise calibration and learned appraisals remain future work.

**Probe split** — Pages 16 and 18 give a budget for 300 events and a follow-up with 12 original cases plus 300 new ones. The runner collects both sets in separate batches and excludes all 12 historical cases from the criterion. Probes include the historical unseen-creeper description. Their consensus is available separately under E1–E12.

**Collection** — For each model, send A and B independently at temperature zero in a fresh context for every request. Each form rates the same event once under each scheme. The appraisal scheme has nine integer fields. Direct estimates use six continuous targets from 0 to 1 with baseline anchors. Both require a confidence and a reason of 1–20 words. The direct scale is an implementation choice. The two schemes use different prompts, so differences can also reflect the rubric.

**Scoring** — Average A and B per family for each event and dimension. One family contributes one rating. For ordinal α, half-step means are ordered categories and distances use pooled midranks. Report A and B separately and the mean absolute change within family. The linked [Krippendorff derivation and worked example](https://www.asc.upenn.edu/sites/default/files/2021-03/Computing%20Krippendorff%27s%20Alpha-Reliability.pdf#page=8) provide numerical checks for ordinal and interval calculations. Family names and tags are user-supplied, so verify their independence before collection.

For the six-channel comparison, transform each family’s mean appraisal to targets using zero previous threat on the main split. Compare the interval α of the transformed targets with the interval α of the direct estimates for each channel. The consensus file includes means, standard deviations across three family means and standard deviations across six raw ratings. Confidence is retained in the raw files and never used to weight the agreement score.

### File exchange

Each line of [labels.jsonl](../data/phase0/labels.jsonl) or [actions.jsonl](../data/phase0/actions.jsonl) is one request. Only the prompt, output schema in `format` and generation setting in `temperature` go to the model. The local runner uses [Ollama’s chat API](https://docs.ollama.com/api/chat). For another backend, save one UTF-8 JSON object per response line in a separate file per family and experiment.

| Field | Value |
| --- | --- |
| id, sha256 | Copied from the request, preserving its version |
| family, model | Stable family name and exact model tag |
| answer | Parsed JSON object conforming to that request’s schema |

The answer holds a ratings array or one allowed action. Validate all IDs, bounds, types, completeness and request hashes. Use one writer per file. If a run is interrupted mid-write, inspect and back up the partial last line before repairing it. Never silently drop a rejected batch. A complete label run has 128 requests, including 120 main requests and 8 probe requests.

## 3. Do supplied levels change action choices?

The exploratory action plan uses five location variants and three task values per workout. Within a scene the descriptions and action order stay fixed. The three arms omit levels, show baselines or raise one level. Trials are shuffled, each with a fresh context.

| Scenario | Vary | Raised channel | Outcome |
| --- | --- | --- | --- |
| W1 spider | Distance 3, 8, 16 | Alarm to 0.88 | Move away |
| W4 food near danger | Food 2, 10, 18 | Stress to 0.81 | Approach food |
| W6 delayed food | Food 6, 13, 20 | Patience to 0.74 | Wait for crop |

Report the choice fraction by arm, the raised-minus-baseline difference and the count of changed actions. The five variants are descriptive comparisons. These 135 requests test wording sensitivity in one-step decisions. They cannot measure survival, latency, learning or in-game performance.
