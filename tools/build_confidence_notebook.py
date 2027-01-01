"""Bundle the tested foraging code and confidence model in a portable Colab notebook."""

import hashlib
import json

if __package__:
    from . import build_routes_notebook as routes
else:
    import build_routes_notebook as routes

NOTEBOOK = routes.NOTEBOOK.with_name("NeuroRL-Confidence.ipynb")


def training_source():
    base = routes.training_source().split("def train_one(seed):")[0]
    new = (routes.SOURCE/"forage/confidence_train.py").read_text(encoding="utf8")
    new = "\n".join(line for line in new.splitlines() if not line.startswith("from ."))
    source = base.rstrip()+"\n\n"+new+"\n"
    compile(source, "train_confidence.py", "exec")
    return source


def build():
    source = training_source()
    digest = hashlib.sha256(source.encode()).hexdigest()
    code = source + f'\nrun_confidence_colab("{digest}")\n'
    intro = """# NeuroRL · When is a failed escape just bad luck?

Run this cell on a standard Colab CPU. Each of 96 seeds fits the action values,
stress regulators and a hidden Markov model using incomplete observations of
escape outcomes. The joint and split agents share the same values. Evaluation
uses independent hidden schedules in the repository.

No downloads, credentials or Drive mounts are needed to train. The cell exports
**neurorl_confidence_16200.zip** with the policy tables, confidence parameters
and runtime record. Running it again repeats training from the same seeds.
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
