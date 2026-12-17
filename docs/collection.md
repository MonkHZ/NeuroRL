## Optional full agreement study

Choose three distinct model families. Record their exact versions and review the [protocol](protocol.md) before collecting responses. The main study has 300 synthetic cards with two phrasings and two rating schemes. The original 12 are separate probes. This gives 3,744 card ratings over 384 requests across three families.

The optional runner uses [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs) at the local chat endpoint. It requires a running Ollama service and installed local models. It does not install software or download models. Replace the example tags with installed local model tags. Confirm the service is using local inference. Start with a single batch.

```powershell
python -B -m neurorl run labels --family A --model "local-tag-a" --limit 1
```

Inspect `results/runs/labels-A.jsonl`. If the output looks reasonable, use the same family and model tag to resume. Each accepted response is saved before moving on. The family letters are placeholders for three different model lineages.

```powershell
python -B -m neurorl run labels --family A --model "local-tag-a"
python -B -m neurorl run labels --family B --model "local-tag-b"
python -B -m neurorl run labels --family C --model "local-tag-c"
python -B -m neurorl score results/runs/labels-A.jsonl results/runs/labels-B.jsonl results/runs/labels-C.jsonl
```

Scoring writes `results/agreement.json` and `results/consensus.json`. Other providers can supply the same response format described in the protocol. A failed request leaves earlier validated records intact. A malformed response needs investigation before the same request can succeed.

The separate action experiment compares choices in matched scenarios. It needs one model per run.

```powershell
python -B -m neurorl run actions --family A --model "local-tag-a"
python -B -m neurorl score-actions results/runs/actions-A.jsonl
```

Full agreement is separate from the reinforcement learning comparison. The small feasibility run cannot substitute for the full study.
