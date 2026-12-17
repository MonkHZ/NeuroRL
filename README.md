# NeuroRL

NeuroRL studies how a simulated agent's appraisal of an event can change its internal signals, learning settings and action choices.

**Phase 0 · Pilot reproduced. Independent labeling pending.**

Open [the pilot report](results/pilot.html) in a browser. Select two events and switch between their target levels and simulated responses over time. Everything in the report is computed locally from the historical ratings.

In the open field and the pit, the spider produces the same alarm target of 0.88. Confinement raises the stress target from 0.555 to 0.810 and shortens the implied planning horizon from 25.6 to 20.9 steps. The two cards also differ in goal progress, so the replay alone cannot isolate the effect of control. The new study holds the rest of the scene fixed when changing escape routes.

## Run the offline checks

Use Python 3.11 or later in this folder. The replay and tests need only the standard library. Tested on Windows with Python 3.12.10.

```powershell
python -B -m neurorl pilot
python -B -m unittest discover -s tests -v
```

The replay compares all 108 printed table entries within rounding and checks 13 relationships. It writes [computed results](results/pilot.csv) and the HTML report. The tests use temporary fixtures to exercise the labeling pipeline. They produce no research labels.

## Project map

| Location | Contents |
| --- | --- |
| Local blueprint PDF | Original project design, kept out of version control |
| [Protocol](docs/protocol.md) | Study design, assumptions, scoring rules and limitations |
| [Historical data](data/pilot.csv) | Eight original ratings, confidence, previous threat and published targets |
| [Study inputs](data/phase0/) | Events, blinded label requests and one-step action prompts |
| [Code](neurorl/) | Signal dynamics, reward components, prompts, collection and analysis |
| [Tests](tests/) | Numerical regression, data quality, agreement and runner checks |
| [Results](results/) | Reproducible pilot and future model outputs |

The three study files are already generated. To rebuild them after changing the code, run `python -B -m neurorl prepare`. This replaces the generated inputs. Keep a copy of the exact inputs for any study in progress. Old responses with changed request hashes cannot be resumed against a new plan.

## Next experiment

Choose three distinct model families. Record their exact versions and review the [protocol](docs/protocol.md) before collecting responses. The main study has 300 synthetic cards with two phrasings and two rating schemes. The original 12 are separate probes. This gives 3,744 card ratings over 384 requests across three families.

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

This first version has no Minecraft connection, Craftax trajectories, learned appraisal network or trained policy. The next research decision depends on agreement across real model families.
