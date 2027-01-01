"""Train an observation-only route filter and matched action values on Colab."""

import csv
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .routes_train import A, ALL, SIZE, UPDATES, actor, empirical, pool, regulator
from .world import GAMMA, N

TEST_SEEDS = range(16200, 16296)
EXPORT_NAME = "neurorl_confidence_16200"


def make_sequences(seed, count=512):
    """Only observed signs leave the simulator. Zero denotes an unobserved turn."""
    rng = np.random.default_rng(seed+400000)
    reliability = rng.choice([.72, .96], size=count)
    direction = rng.choice([-1, 1], size=count)
    obs = np.zeros((60, count), dtype=np.int8)
    for t in range(60):
        if t:
            direction *= np.where(rng.random(count) < .035, -1, 1)
        attempt = rng.random(count) < .20
        # The coded sign is invariant to the identity of the attempted crossing.
        noisy = np.where(rng.random(count) < reliability, direction, -direction)
        obs[t] = np.where(attempt, noisy, 0)
    return obs


def step_prior(p, hazard):
    return p*(1-hazard) + p[..., ::-1]*hazard


def expectations(obs, hazard, rates, mix):
    """Forward/backward EM over episode, reliability type and current favored route."""
    likelihood = np.where(obs[..., None, None] == np.array([1, -1]),
                          rates[:, None], 1-rates[:, None])
    likelihood[obs == 0] = 1.
    f = np.empty_like(likelihood)
    f[0] = likelihood[0] * mix[:, None] * .5
    for t in range(1, len(obs)):
        f[t] = step_prior(f[t-1], hazard) * likelihood[t]
    evidence = f[-1].sum(axis=(1, 2))
    if np.any(evidence <= 0):
        raise ArithmeticError("Invalid sequence likelihood")
    # Normalize once per sequence. At most 60 observations, all rates inside (0, 1).
    b = np.empty_like(f)
    b[-1] = 1/evidence[:, None, None]
    changes = 0.
    for t in range(len(obs)-1, 0, -1):
        future = likelihood[t] * b[t]
        changes += hazard*(f[t-1]*future[..., ::-1]).sum()
        b[t-1] = step_prior(future, hazard)
    posterior = f*b
    disclosure = obs[..., None]
    agrees = ((disclosure == 1)*posterior[..., 0] +
              (disclosure == -1)*posterior[..., 1]).sum(axis=(0, 1))
    observed = (posterior.sum(axis=-1)*(disclosure != 0)).sum(axis=(0, 1))
    updated = np.clip(agrees/observed, .501, .999)
    fraction = posterior[0].sum(axis=2).mean(axis=0)
    return (float(np.clip(changes/((len(obs)-1)*obs.shape[1]), .001, .499)),
            updated, fraction, float(np.log(evidence).sum()))


def fit_filter(obs):
    if obs.ndim != 2 or len(obs) < 2 or not np.isin(obs, (-1, 0, 1)).all() or not obs.any():
        raise ValueError("Expected an observed sequence matrix")
    params = (.07, np.array([.65, .90]), np.array([.5, .5]))
    for _ in range(16):
        params = expectations(obs, *params)[:3]
    h, rates, mix = params
    order = np.argsort(rates)
    return dict(hazard=h, low=float(rates[order[0]]), high=float(rates[order[1]]),
                high_fraction=float(mix[order[1]]), observations=int(np.count_nonzero(obs)))


def pooled_values(batch):
    """Pooled Q and the slope of the expected return with respect to clearance."""
    src, dst, mass, pay, _ = batch
    v = np.zeros(ALL)
    for _ in range(UPDATES):
        discounted = GAMMA*v[dst]
        future = np.bincount(src, mass*discounted, minlength=ALL*A)
        q = pool((pay[:, 0]+future).reshape(3, SIZE, A))
        v = q.max(axis=2).ravel()
    # Same immediate reward for otherwise identical quiet and threatened destinations.
    # Condition only the nonterminal continuation. State order has near as the low bit.
    bucket = 2*(src % (SIZE*A)) + dst % 2
    totals = np.bincount(bucket, mass, minlength=2*SIZE*A).reshape(-1, 2)
    summed = np.bincount(bucket, mass*discounted, minlength=2*SIZE*A).reshape(-1, 2)
    means = np.divide(summed, totals, out=np.zeros_like(summed), where=totals > 0)
    slope = (means[:, 0]-means[:, 1])*totals.sum(axis=1)/3
    slope[totals.min(axis=1) == 0] = 0.
    return q[0], slope.reshape(SIZE, A)[:, 3:]


def pack(numbers):
    return " ".join(format(float(x), ".14g") for x in numbers.ravel())


def confidence_row(seed):
    batch = empirical(seed)
    values, slopes = pooled_values(batch)
    base = np.tile(values.argmax(axis=1), 3)
    aware = actor(batch, 0, True)
    row = dict(seed=seed, **fit_filter(make_sequences(seed)))
    for label, values_ in (("base", base[:SIZE]), ("gate", regulator(batch, base, False)[:SIZE]),
                           ("aware", aware), ("aware_gate", regulator(batch, aware, False)[:SIZE]),
                           ("fixed", actor(batch, 1, False)[:N]),
                           ("survival", actor(batch, 2, False)[:N])):
        row[label] = "".join(map(str, values_.astype(int)))
    # Store advantages over the best non-crossing action. The common offset cancels.
    row["stay"] = "".join(map(str, values[:, :3].argmax(axis=1)))
    row["advantages"] = pack(values[:, 3:] - values[:, :3].max(axis=1, keepdims=True))
    row["slopes"] = pack(slopes)
    return row


def run_confidence_colab(source_id):
    import zipfile
    from google.colab import files

    start = datetime.now(timezone.utc)
    rows = []
    for seed in TEST_SEEDS:
        rows.append(confidence_row(seed))
        if len(rows) % 8 == 0:
            print(f"Fitted {len(rows)} of {len(TEST_SEEDS)} seed sets", flush=True)
    receipt = dict(runtime="Google Colab", python=platform.python_version(), numpy=np.__version__,
                   source_sha256=source_id, started_utc=start.isoformat(),
                   ended_utc=datetime.now(timezone.utc).isoformat(), seeds=len(rows))
    folder = Path("/content")/EXPORT_NAME
    folder.mkdir(exist_ok=True)
    with (folder/"policies.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (folder/"runtime.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf8")
    output = folder.with_suffix(".zip")
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ("policies.csv", "runtime.json"):
            archive.write(folder/name, arcname=name)
    print(receipt, flush=True)
    print(output.name, output.stat().st_size, "bytes", flush=True)
    files.download(str(output))
