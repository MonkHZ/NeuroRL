"""Build the frozen-cutoff replication using the existing route-history trainer."""

import hashlib
import json
from pathlib import Path

if __package__:
    from . import build_history_notebook as previous
else:
    import build_history_notebook as previous

NOTEBOOK = previous.NOTEBOOK.with_name("NeuroRL-Repeat.ipynb")


def training_source():
    path = Path(__file__).resolve().parents[1]/"neurorl/forage/match_repeat_train.py"
    extra = path.read_text(encoding="utf8")
    source = (previous.training_source().split("def run_history_colab(")[0].rstrip()+"\n\n"
              + extra[extra.index("REPEAT_TEST ="):])
    compile(source, "train_repeat.py", "exec")
    return source


def build():
    source = training_source()
    digest = hashlib.sha256(source.encode()).hexdigest()
    code = source + f'\nrun_repeat_colab("{digest}")\n'
    intro = """# NeuroRL · Independent replication at frozen survival cutoffs

Train 512 fresh sets of policy coefficients on a Colab CPU. Each worker
fits the original models using 8,192 paired training lives per seed.
The context rule and history rule keep the first study's thresholds.
No reselection or scoring takes place here.

Run all to download **neurorl_repeat_22000.zip** with policies and a
runtime receipt. No Drive mount or credentials are needed.
"""
    result = previous.build()
    result["metadata"]["colab"]["name"] = NOTEBOOK.name
    result["cells"][0]["source"] = intro.splitlines(keepends=True)
    result["cells"][1]["source"] = code.splitlines(keepends=True)
    return result


if __name__ == "__main__":
    NOTEBOOK.write_text(json.dumps(build(), ensure_ascii=False, indent=1)+"\n",
                        encoding="utf8", newline="\n")
