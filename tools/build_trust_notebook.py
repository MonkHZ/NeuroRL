"""Bundle the existing confidence learner and the trust intervention on a Colab CPU."""

import hashlib
import json

if __package__:
    from . import build_confidence_notebook as previous
else:
    import build_confidence_notebook as previous

NOTEBOOK = previous.NOTEBOOK.with_name("NeuroRL-Trust.ipynb")


def training_source():
    folder = previous.routes.SOURCE/"forage"
    base = previous.training_source().split("def run_confidence_colab(")[0]
    replay = (folder/"routes.py").read_text(encoding="utf8")
    lookup = replay[replay.index("@lru_cache(maxsize=1)"):replay.index("def schedule(")]
    old = (folder/"confidence.py").read_text(encoding="utf8")
    filter_code = old[old.index("@dataclass(frozen=True)"):old.index("def schedule(")]
    trust = (folder/"trust_train.py").read_text(encoding="utf8")
    trust = "\n".join(line for line in trust.splitlines() if not line.startswith("from ."))
    source = "\n\n".join(part.strip() for part in (
        base, "RIDGE, WOODS = 3, 4", lookup, filter_code, trust))+"\n"
    compile(source, "train_trust.py", "exec")
    return source


def build():
    source = training_source()
    digest = hashlib.sha256(source.encode()).hexdigest()
    code = source + f'\nrun_trust_colab("{digest}")\n'
    intro = """# NeuroRL · Learning when to trust an escape prediction

Run all on a Colab CPU. For each of 96 fresh seeds, the agent learns action
values, stress recovery and a route forecast. In 8,192 training episodes it
tries both actions at every disputed decision and compares survival. Six
learned rules use different combinations of confidence, energy, recent danger
and time since a successful escape. No test environments are used here.

The cell needs no installation, repository credentials or Drive mount.
It downloads **neurorl_trust_17200.zip** with the policy tables, paired
training counts and runtime record. Replay is separate in the repository.
"""
    result = previous.build()
    result["metadata"]["colab"]["name"] = NOTEBOOK.name
    result["cells"][0]["source"] = intro.splitlines(keepends=True)
    result["cells"][1]["source"] = code.splitlines(keepends=True)
    return result


if __name__ == "__main__":
    NOTEBOOK.write_text(json.dumps(build(), ensure_ascii=False, indent=1)+"\n",
                        encoding="utf8", newline="\n")
