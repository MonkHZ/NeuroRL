"""Generate the portable Colab notebook from the project training modules."""

import hashlib
import json
from pathlib import Path

if __package__:
    from . import build_trust_notebook as previous
else:
    import build_trust_notebook as previous

NOTEBOOK = previous.NOTEBOOK.with_name("NeuroRL-History.ipynb")


def training_source():
    base = previous.training_source().split("def training_world(")[0]
    path = Path(__file__).resolve().parents[1]/"neurorl/forage/history_train.py"
    extra = path.read_text(encoding="utf8")
    source = base.rstrip()+"\n\n"+extra[extra.index("HISTORY_VALID ="):]
    compile(source, "train_history.py", "exec")
    return source


def build():
    source = training_source()
    digest = hashlib.sha256(source.encode()).hexdigest()
    code = source + f'\nrun_history_colab("{digest}")\n'
    intro = """# NeuroRL · Learning when to follow route history

Run all on a Colab CPU. For 32 validation and 128 test seeds, this notebook
learns fresh action values, stress recovery and a route filter. At contested
decisions on 8,192 training lives per seed, it measures whether acting on the
forecast helps survival under changing conditions. Three models receive
different observable information. The simulation keeps true uncertainty hidden
from the policy.

The cell downloads **neurorl_history_20100.zip** with fitted policy files and a
runtime receipt. No external installations, credentials or Drive mount are
required. Validation and testing are separate from training.
"""
    result = previous.build()
    result["metadata"]["colab"]["name"] = NOTEBOOK.name
    result["cells"][0]["source"] = intro.splitlines(keepends=True)
    result["cells"][1]["source"] = code.splitlines(keepends=True)
    return result


if __name__ == "__main__":
    NOTEBOOK.write_text(json.dumps(build(), ensure_ascii=False, indent=1)+"\n",
                        encoding="utf8", newline="\n")
