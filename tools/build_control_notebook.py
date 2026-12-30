"""Create a readable, self-contained Google Colab training notebook from checked-in code."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "neurorl"
NOTEBOOK = ROOT / "notebooks" / "NeuroRL-Control.ipynb"


def training_source():
    def read(name):
        return (SOURCE / (name + ".py")).read_text(encoding="utf8")

    chemistry = read("chemistry").split("@dataclass(frozen=True)\nclass State:")[0]
    world = read("forage/world").replace("from ..chemistry import Appraisal, targets", "")
    stress = read("forage/stress")
    stress = stress[stress.index("LEVELS ="):stress.index("@lru_cache")]
    train = read("forage/control_train")
    train = "\n".join(line for line in train.splitlines() if not line.startswith("from ."))
    source = "\n\n".join(x.strip() for x in (chemistry, world, stress, train)) + "\n"
    compile(source, "training.py", "exec")
    return source


def build():
    source = training_source()
    digest = hashlib.sha256(source.encode()).hexdigest()
    code = source + f'\nrun_colab("{digest}")\n'
    intro = """# NeuroRL · Learning when to reset stress

Run the code cell on a standard Google Colab CPU. There are 96 paired seeds.
The forager learns its actions first. A second learner estimates whether clearing
remembered stress is better than retaining it. Escape opportunities vary independently
of hunger, health and current danger.

All training source is below. No keys, Drive mounts, external downloads or GPU are needed.
The notebook downloads **neurorl_control_14100.zip** containing the learned policies,
probe outcomes and runtime record. Use the repository's control evaluation module to
score them against held-out hazards. The initial estimates use independent encounters
before the scored episodes.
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
