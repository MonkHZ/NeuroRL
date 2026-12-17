"""Extract frozen features locally. Save only the small observation Gram matrices."""

from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from .. import DATA, RESULTS
from ..local import call, serve
from .world import N, STATES

FAMILIES = ("SmolLM2", "Granite", "Qwen")


def describe(s):
    return (f"Energy reserve {s.energy} of 6. Health {s.health} of 3. "
            f"Predator {'nearby' if s.near else 'absent'}. "
            f"Location: {'open meadow' if s.patch else 'sheltered grove'}. "
            f"Food here is {'plentiful' if s.rich else 'scarce'}. "
            "The other patch has the opposite food supply. "
            "A turn costs one energy. Zero health or energy ends the episode. "
            "Available actions: gather, hunt, shelter, move.")


def extract(runtime, models, device, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    logs = RESULTS / "runs" / "forage"
    logs.mkdir(parents=True, exist_ok=True)
    texts = [describe(s) for s in STATES]
    roster = json.loads((DATA / "screen-models.json").read_text(encoding="utf8"))
    for entry in roster:
        name = entry["family"]
        weights = Path(models) / entry["file"]
        with weights.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError(f"Unexpected weights for {name}")
        print(f"Encoding {N} states with {name}", flush=True)
        rows = []
        with serve(runtime, weights, device, 1, logs / f"{name}.log", embeddings=True) as server:
            for i in range(0, N, 12):
                batch = texts[i:i+12]
                data = call(server, "/v1/embeddings", {"input": batch, "encoding_format": "float"})["data"]
                data.sort(key=lambda row: row["index"])
                if [r["index"] for r in data] != list(range(len(batch))):
                    raise ValueError("Unaligned embedding batch")
                rows.extend(r["embedding"] for r in data)
        x = np.asarray(rows, dtype=float)
        x -= x.mean(axis=0)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        gram = x @ x.T
        if not np.isfinite(gram).all():
            raise ValueError("Degenerate embeddings")
        np.save(output / (name + ".npy"), gram, allow_pickle=False)
        print(f"{name} encoded {x.shape}", flush=True)
    (output / "observations.json").write_text(json.dumps(texts, indent=2) + "\n", encoding="utf8", newline="\n")


def load_kernel(name, folder=DATA / "forage"):
    if name not in FAMILIES:
        raise ValueError("Unknown model")
    recorded = json.loads((folder / "observations.json").read_text(encoding="utf8"))
    if recorded != [describe(s) for s in STATES]:
        raise ValueError("Feature and observation versions do not match")
    k = np.load(folder / (name + ".npy"), allow_pickle=False)
    if (k.shape != (N, N) or not np.allclose(k.T, k) or not np.allclose(np.diag(k), 1.)
            or np.linalg.eigvalsh(k).min() < -1e-8):
        raise ValueError("Invalid feature matrix")
    return k
