"""Fresh independent Colab fits for validation and held-out escape initiation."""

import csv
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .meals_train import fit_meals
from .trust_train import PENALTY, TRAIN_PATHS

VALIDATION_SEEDS = range(19100, 19132)
TEST_THRESHOLD = range(19200, 19328)
THRESHOLD_NAME = "neurorl_threshold_19100"


def run_threshold_colab(source_id):
    import zipfile
    from google.colab import files

    start = datetime.now(timezone.utc)
    folder = Path("/content")/THRESHOLD_NAME
    folder.mkdir(exist_ok=True)
    splits = (("validation.csv", VALIDATION_SEEDS), ("policies.csv", TEST_THRESHOLD))
    for filename, seeds in splits:
        with (folder/filename).open("w", encoding="utf8", newline="") as f:
            for i, seed in enumerate(seeds, 1):
                row = fit_meals(seed)
                if i == 1:
                    writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                if i % 8 == 0:
                    print(f"{filename} fitted {i}/{len(seeds)}", flush=True)
    receipt = dict(runtime="Google Colab", python=platform.python_version(), numpy=np.__version__,
                   source_sha256=source_id, started_utc=start.isoformat(),
                   ended_utc=datetime.now(timezone.utc).isoformat(),
                   validation_seeds=len(VALIDATION_SEEDS), test_seeds=len(TEST_THRESHOLD),
                   training_paths_per_seed=TRAIN_PATHS, penalty=PENALTY)
    (folder/"runtime.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf8")
    output = folder.with_suffix(".zip")
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ("validation.csv", "policies.csv", "runtime.json"):
            archive.write(folder/name, arcname=name)
    print(receipt, flush=True)
    print(output.name, output.stat().st_size, "bytes", flush=True)
    files.download(str(output))
