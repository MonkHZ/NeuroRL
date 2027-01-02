"""Generate the portable Colab notebook from the project training modules."""

import hashlib
import json
from pathlib import Path

if __package__:
    from . import build_meals_notebook as previous
else:
    import build_meals_notebook as previous

NOTEBOOK = previous.NOTEBOOK.with_name("NeuroRL-Threshold.ipynb")


def training_source():
    base = previous.training_source().split("def run_meals_colab(")[0]
    path = Path(__file__).resolve().parents[1]/"neurorl/forage/threshold_train.py"
    extra = path.read_text(encoding="utf8")
    source = base.rstrip()+"\n\n"+extra[extra.index("VALIDATION_SEEDS ="):]
    compile(source, "train_threshold.py", "exec")
    return source


def build():
    source = training_source()
    digest = hashlib.sha256(source.encode()).hexdigest()
    code = source + f'\nrun_threshold_colab("{digest}")\n'
    intro = """# NeuroRL · Stronger evidence before initiating an escape

Run all on a Google Colab CPU. Each of 32 validation and 128 independent test
seeds trains a fresh forager, stress regulator, forecast and timing rules.
Each timing fit uses 8,192 training lives. The threshold study uses the direct
survival estimate from the previous method. All candidate thresholds share
the same fit. Every proposed cancellation remains available.

The cell downloads **neurorl_threshold_19100.zip** with two sets of frozen
policies and a runtime receipt. No Drive mount or credentials are required.
Selection on validation episodes and replay on disjoint test episodes run
separately in the repository. This cell never scores the test environments.
"""
    result = previous.build()
    result["metadata"]["colab"]["name"] = NOTEBOOK.name
    result["cells"][0]["source"] = intro.splitlines(keepends=True)
    result["cells"][1]["source"] = code.splitlines(keepends=True)
    return result


if __name__ == "__main__":
    NOTEBOOK.write_text(json.dumps(build(), ensure_ascii=False, indent=1)+"\n",
                        encoding="utf8", newline="\n")
