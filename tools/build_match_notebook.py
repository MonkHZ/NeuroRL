"""Bundle the identical history trainer with disjoint seeds for survival matching."""

import hashlib
import json
from pathlib import Path

if __package__:
    from . import build_history_notebook as previous
else:
    import build_history_notebook as previous

NOTEBOOK = previous.NOTEBOOK.with_name("NeuroRL-Match.ipynb")


def training_source():
    root = Path(__file__).resolve().parents[1]
    params = (root/"neurorl/forage/match_config.py").read_text(encoding="utf8")
    # Override just the seed ranges and export name. Keep the prior notebook unchanged.
    source = previous.training_source().rstrip()+"\n\n"+params
    source += ("\nHISTORY_VALID = MATCH_VALID\nHISTORY_TEST = MATCH_TEST\n"
               "HISTORY_EXPORT = MATCH_EXPORT\n")
    compile(source, "train_match.py", "exec")
    return source


def build():
    source = training_source()
    digest = hashlib.sha256(source.encode()).hexdigest()
    code = source + f'\nrun_history_colab("{digest}")\n'
    intro = """# NeuroRL · Route history at matched survival

Run all on a Colab CPU. Train 96 fresh validation and 192 independent test
policy sets. Each uses 8,192 training lives for the timing and route models.
The full, context and confidence learners see the same simulated decisions.
The cell never selects cutoffs or scores diversity on test episodes.

The notebook exports **neurorl_match_21100.zip** with validation and test
policies and a training receipt. No Drive mount or credentials are needed.
Use the repository to select thresholds on validation lives and replay the
frozen policies on separate test lives.
"""
    result = previous.build()
    result["metadata"]["colab"]["name"] = NOTEBOOK.name
    result["cells"][0]["source"] = intro.splitlines(keepends=True)
    result["cells"][1]["source"] = code.splitlines(keepends=True)
    return result


if __name__ == "__main__":
    NOTEBOOK.write_text(json.dumps(build(), ensure_ascii=False, indent=1)+"\n",
                        encoding="utf8", newline="\n")
