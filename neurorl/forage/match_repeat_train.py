"""Independent precision replication with no new cutoff or penalty selection."""

from .history_train import PENALTIES, history_fit
from .trust_train import TRAIN_PATHS

REPEAT_TEST = range(22000, 22512)
REPEAT_EXPORT = "neurorl_repeat_22000"


def run_repeat_colab(source_id):
    import csv
    import json
    import multiprocessing
    import platform
    import zipfile
    from datetime import datetime, timezone
    from pathlib import Path

    import numpy as np
    from google.colab import files
    from threadpoolctl import threadpool_limits

    start = datetime.now(timezone.utc)
    folder = Path("/content")/REPEAT_EXPORT
    folder.mkdir(exist_ok=True)
    # The two Colab CPU workers use independent seeds and preserve their order.
    with (folder/"policies.csv").open("w", encoding="utf8", newline="") as f:
        with threadpool_limits(1), multiprocessing.get_context("fork").Pool(2) as pool:
            for i, row in enumerate(pool.imap(history_fit, REPEAT_TEST), 1):
                if i == 1:
                    writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                if i % 16 == 0:
                    print(f"policies.csv fitted {i}/{len(REPEAT_TEST)}", flush=True)
    receipt = dict(runtime="Google Colab", python=platform.python_version(), numpy=np.__version__,
                   source_sha256=source_id, started_utc=start.isoformat(),
                   ended_utc=datetime.now(timezone.utc).isoformat(), workers=2,
                   validation_seeds=0, test_seeds=len(REPEAT_TEST),
                   training_paths_per_seed=TRAIN_PATHS, penalties=PENALTIES)
    (folder/"runtime.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf8")
    output = folder.with_suffix(".zip")
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ("policies.csv", "runtime.json"):
            archive.write(folder/name, arcname=name)
    print(receipt, flush=True)
    print(output.name, output.stat().st_size, "bytes", flush=True)
    files.download(str(output))
