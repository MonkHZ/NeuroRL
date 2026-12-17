"""Language model features for the same FrozenLake states as the tabular agents."""

from hashlib import file_digest
import json
from math import fsum, sqrt
from statistics import fmean

from . import DATA, RESULTS
from .lake import MAP, STATES
from .local import call, serve


def describe(s):
    if s not in STATES:
        raise ValueError("Expected a nonterminal observation")
    row, col = divmod(s, 4)
    return (f"Frozen lake. The player is at row {row+1}, column {col+1} (one-based). "
            "Rows run north to south. Columns run west to east. "
            "S is the start, F is ice, H is a hole and G is the goal. Map rows: "
            + " / ".join(MAP) + f". Current position: ({row+1}, {col+1}).")


def gram(vectors):
    """Center on the eleven unlabeled observations, then normalize each to length one."""
    if len(vectors) != len(STATES) or not vectors[0]:
        raise ValueError("Missing embeddings")
    center = [fmean(column) for column in zip(*vectors, strict=True)]
    unit = []
    for vector in vectors:
        values = [v-c for v, c in zip(vector, center)]
        norm = sqrt(fsum(v*v for v in values))
        if not 1e-9 < norm < float("inf"):
            raise ValueError("Degenerate embeddings")
        unit.append([v/norm for v in values])
    return {s: [fsum(x*y for x, y in zip(row, other)) for other in unit]
            for s, row in zip(STATES, unit)}


def extract(runtime, models, device):
    folder = RESULTS / "lake" / "features"
    folder.mkdir(exist_ok=True, parents=True)
    texts = [describe(s) for s in STATES]
    kernels = {}
    for entry in json.loads((DATA / "screen-models.json").read_text(encoding="utf8")):
        name = entry["family"]
        weights = models / entry["file"]
        with weights.open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError("Unexpected weight hash for " + name)
        print(f"Encoding {len(texts)} observations with {name}", flush=True)
        with serve(runtime, weights, device, 1, folder / f"{name}.log", embeddings=True) as server:
            data = call(server, "/v1/embeddings", {"input": texts, "encoding_format": "float"})["data"]
        rows = sorted(data, key=lambda item: item["index"])
        if [r["index"] for r in rows] != list(range(len(STATES))):
            raise ValueError("Unexpected embedding indices")
        vectors = [r["embedding"] for r in rows]
        kernel = gram(vectors)
        record = dict(family=name, sha256=entry["sha256"], states=STATES, prompts=texts,
                      pooling="mean", dimensions=len(vectors[0]), kernel=kernel)
        (folder / f"{name}.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8", newline="\n")
        kernels[name] = kernel
        print(f"{name} — {len(vectors[0])} features", flush=True)
    return kernels


def cached_kernels(folder=DATA / "lake"):
    """Rebuild the heads without downloading the models or recomputing embeddings."""
    kernels = {}
    for entry in json.loads((DATA / "screen-models.json").read_text(encoding="utf8")):
        name = entry["family"]
        record = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
        kernel = {int(s): row for s, row in record["kernel"].items()}
        if (record["family"] != name or record["sha256"] != entry["sha256"]
                or record["states"] != list(STATES) or record["pooling"] != "mean"
                or record["prompts"] != [describe(s) for s in STATES]
                or set(kernel) != set(STATES)):
            raise ValueError(f"Unexpected observation or model for {name}")
        for i, s in enumerate(STATES):
            if len(kernel[s]) != len(STATES) or abs(kernel[s][i]-1) > 1e-8:
                raise ValueError("Expected a normalized Gram matrix")
            for j, x in enumerate(kernel[s]):
                if not -1.00000001 <= x <= 1.00000001 or abs(x-kernel[STATES[j]][i]) > 1e-8:
                    raise ValueError("Invalid observation similarities")
        kernels[name] = kernel
    return kernels
