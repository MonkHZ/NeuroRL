"""Generate the portable Colab notebook from the project training modules."""

import hashlib
import json
from pathlib import Path

if __package__:
    from . import build_trust_notebook as previous
else:
    import build_trust_notebook as previous

NOTEBOOK = previous.NOTEBOOK.with_name("NeuroRL-Meals.ipynb")


def training_source():
    base = previous.training_source().split("def train_trust(")[0]
    # The previous paired replay is superseded by a three-outcome replay.
    base = base[:base.index("def paired_outcomes(")] + base[base.index("def design_matrix(features)"):]
    extra = (Path(__file__).resolve().parents[1]/"neurorl/forage/meals_train.py").read_text(encoding="utf8")
    extra = extra[extra.index("MEAL_SEEDS ="):]
    source = base.rstrip()+"\n\n"+extra
    compile(source, "train_meals.py", "exec")
    return source


def build():
    source = training_source()
    digest = hashlib.sha256(source.encode()).hexdigest()
    code = source + f'\nrun_meals_colab("{digest}")\n'
    intro = """# NeuroRL · Escape cancellation and the cost of missing a meal

Run all on a CPU in Google Colab. Each of 128 independent seeds trains all
policies from scratch. In 8,192 training lives, each disputed escape is compared
with staying and, for a feeding attempt, staying without receiving food that turn.
Every alternative uses the same future random events. Test worlds stay outside
the notebook. No Drive mount, credentials or external libraries are required
beyond the standard Colab NumPy installation.

The cell downloads **neurorl_meals_18200.zip** with fitted models, training
counts and a runtime receipt. Use the repository for separate held-out replay.
"""
    result = previous.build()
    result["metadata"]["colab"]["name"] = NOTEBOOK.name
    result["cells"][0]["source"] = intro.splitlines(keepends=True)
    result["cells"][1]["source"] = code.splitlines(keepends=True)
    return result


if __name__ == "__main__":
    NOTEBOOK.write_text(json.dumps(build(), ensure_ascii=False, indent=1)+"\n",
                        encoding="utf8", newline="\n")
