# Small local model study

The goal was to check whether small instruction models rate the same events consistently and whether showing internal levels shifts their choices. This experiment runs independently of FrozenLake training.

## Design and outcome

We selected one complete triplet per experimental factor and two quiet triplets with seed 731. The 30 scenes each appear in two phrasings. Each model rated each phrasing twice, once on nine appraisals and once on six direct targets. We collected 360 ratings and 405 action decisions. The [aggregate output](../results/screen.json) includes event IDs, per-view agreement, direct and derived targets, ordered sweeps and paired choices. Raw replies remain in the local results folder.

| Appraisal | Ordinal α |
| --- | ---: |
| Teaching | 0.708 |
| Warmth | 0.520 |
| Threat | 0.414 |
| Control | 0.115 |
| Approval | −0.042 |
| Goal progress | −0.132 |
| Warning | −0.201 |
| Novelty | −0.204 |
| Pleasantness | −0.298 |

Only teaching reached 0.67 in this subset. With just one triplet per factor, these estimates are exploratory. The [300-card study](protocol.md) remains unscored.

| Family | Distinct appraisal vectors out of 60 | Negative pleasantness on 12 quiet presentations | Changed action when one level rose, out of 45 |
| --- | ---: | ---: | ---: |
| SmolLM2 | 12 | 12 | 0 |
| Granite | 23 | 0 | 4 |
| Qwen | 35 | 12 | 0 |

The quiet scenes provide a useful check. SmolLM2 rated all of them −3 and Qwen rated all of them −1. Granite gave seven neutral and five positive ratings. This discrepancy warrants review before using these models as reward labelers. The sharpest behavior change came from Granite with three changes in the spider scenario and one in the delayed-food scenario. These are one-step choices in text.

For this small run we requested one event per call, used a 0.05 grid for continuous values, and constrained JSON decoding. Each response includes a short justification. In 135 of 360 ratings the text reached the 70-character cap. Some explanations repeat the input or end mid-sentence. Only numeric ratings entered the scores. We did not repair, replace or drop low-quality numeric ratings.

## Reproduction

We used the [Windows Vulkan build of llama.cpp b13435](https://github.com/ggml-org/llama.cpp/releases/tag/b13435), one model at a time, four parallel slots, temperature zero and an RTX 5070. The [model manifest](../data/screen-models.json) gives original download URLs, file names and SHA-256 digests for the quantized models from [Hugging Face](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF), [IBM](https://huggingface.co/ibm-granite/granite-3.3-2b-instruct-GGUF) and [Qwen](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF). Keep the GGUF files in a local cache. This project distributes no weights.

With the local paths set, these commands collect or resume the study and build the aggregate file.

```powershell
python -B -m neurorl screen --runtime $Server --models $ModelDirectory --device Vulkan0
python -B -m neurorl score-screen
```

The raw runs are in `results/runs/screen/`. Each validated line records the request hash, model filename and reply. Model loading verifies the file hash. Only the temporary loopback server is contacted. The server exits after each model. A partial file can be resumed with the same configuration. Exact responses can vary across runtime builds and hardware.
