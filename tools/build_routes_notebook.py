"""Create a readable, self-contained Google Colab training notebook from checked-in code."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "neurorl"
NOTEBOOK = ROOT / "notebooks" / "NeuroRL-Routes.ipynb"


def training_source():
    def read(name):
        return (SOURCE / (name + ".py")).read_text(encoding="utf8")

    chemistry = read("chemistry").split("@dataclass(frozen=True)\nclass State:")[0]
    world = read("forage/world").replace("from ..chemistry import Appraisal, targets", "")
    stress = read("forage/stress")
    stress = stress[stress.index("LEVELS ="):stress.index("@lru_cache")]
    train = read("forage/routes_train")
    train = "\n".join(line for line in train.splitlines() if not line.startswith("from ."))
    source = "\n\n".join(x.strip() for x in (chemistry, world, stress, train)) + "\n"
    compile(source, "training.py", "exec")
    return source


def build():
    source = training_source()
    digest = hashlib.sha256(source.encode()).hexdigest()
    code = source + f'\nrun_colab("{digest}")\n'
    intro = """# NeuroRL · Escape routes that change without warning

Run the cell below on a standard Colab CPU. It fits 8 validation and 96 test policy sets
from shared samples. Only the outcomes of attempted escapes enter route memory.
The four primary agents can use this evidence for neither decision, stress regulation,
action selection or both. The test schedules stay outside the training notebook.

All source is bundled. No private repository access, Drive mount, GPU or installation
is needed. The notebook downloads **neurorl_routes_15200.zip** with the learned policies
and runtime record. The repository evaluator replays the frozen tables on hidden changes
and stationary controls. Rerunning the cell trains a fresh copy with the same seeds.
"""
    return dict(nbformat=4, nbformat_minor=5,
                metadata={"kernelspec": {"display_name": "Python 3", "name": "python3"},
                          "colab": {"name": NOTEBOOK.name}},
                cells=[dict(cell_type="markdown", id="study", metadata={"id": "study"},
                            source=intro.splitlines(keepends=True)),
                       dict(cell_type="code", id="train", metadata={"id": "train"},
                            source=code.splitlines(keepends=True), execution_count=None, outputs=[])])


if __name__ == "__main__":
    NOTEBOOK.parent.mkdir(exist_ok=True)
    NOTEBOOK.write_text(json.dumps(build(), ensure_ascii=False, indent=1)+"\n",
                        encoding="utf8", newline="\n")
