"""Resumable local execution and strict validation for imported JSONL runs."""

from http.client import HTTPConnection
import json
from pathlib import Path

from .chemistry import APPRAISALS, require_range
from .experiments import DIRECT, STUDY, request


def unique_keys(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"Repeated JSON field {key}")
        out[key] = value
    return out


def read_lines(path):
    with Path(path).open(encoding="utf-8-sig") as file:
        for n, line in enumerate(file, 1):
            try:
                row = json.loads(line, object_pairs_hook=unique_keys)
                if not isinstance(row, dict):
                    raise ValueError("Expected a JSON object")
            except ValueError as error:
                raise ValueError(f"{path} line {n} - {error}") from error
            yield row


def load_plan(task, folder=STUDY):
    plan = {}
    for row in read_lines(folder / f"{task}.jsonl"):
        key = row["id"]
        meta = {k: v for k, v in row.items()
                if k not in {"id", "task", "prompt", "format", "temperature", "sha256"}}
        if key in plan or row != request(key, row["task"], row["prompt"], row["format"], **meta):
            raise ValueError(f"Duplicate or changed request {key}. Regenerate the plan.")
        plan[key] = row
    if not plan:
        raise ValueError("Empty request file")
    return plan


def validate(req, answer):
    if not isinstance(answer, dict):
        raise ValueError("Expected a JSON object")
    if req["task"] == "action":
        choices = req["format"]["properties"]["action"]["enum"]
        if set(answer) != {"action"} or answer["action"] not in choices:
            raise ValueError(f"Action must be one of {choices}")
        return
    if set(answer) != {"ratings"} or not isinstance(answer["ratings"], list):
        raise ValueError("Expected one ratings array")
    expected = set(req["card_ids"])
    dimensions = APPRAISALS if req["task"] == "appraisal" else DIRECT
    for item in answer["ratings"]:
        if not isinstance(item, dict) or set(item) != {*dimensions, "id", "why", "confidence"}:
            raise ValueError("Missing or extra rating fields")
        key = item["id"]
        if not isinstance(key, str) or key not in expected:
            raise ValueError(f"Unexpected or duplicate id {key}")
        expected.remove(key)
        for field, bounds in dimensions.items():
            if req["task"] == "appraisal" and type(item[field]) is not int:
                raise ValueError(f"{key} {field} must be an integer")
            require_range(f"{key} {field}", item[field], *bounds)
        require_range("confidence", item["confidence"], 0, 1)
        if req.get("split") == "screen":
            fields = req["format"]["properties"]["ratings"]["items"]["properties"]
            for k in (*dimensions, "confidence"):
                if item[k] not in fields[k]["enum"]:
                    raise ValueError(f"{key} {k} violates the screening grid")
            if isinstance(item["why"], str) and len(item["why"]) > fields["why"]["maxLength"]:
                raise ValueError(f"{key} reason exceeds screening limit")
        why = item["why"]
        if not isinstance(why, str) or len(why.splitlines()) != 1 or not 1 <= len(why.split()) <= 20:
            raise ValueError(f"{key} why must be one line of 1 to 20 words")
    if expected:
        raise ValueError(f"Missing ratings for {sorted(expected)}")


def read_run(path, plan, identity=None):
    completed = {}
    for row in read_lines(path):
        key = row.get("id")
        if not isinstance(key, str) or key not in plan or key in completed:
            raise ValueError(f"{path} - unexpected or duplicate request {key}")
        if row.get("sha256") != plan[key]["sha256"]:
            raise ValueError(f"{path} - different request version for {key}")
        if any(not isinstance(row.get(k), str) or not row[k].strip() for k in ("family", "model")):
            raise ValueError(f"{path} - family and model must be specified")
        current = row["family"], row["model"]
        if identity is not None and identity != current:
            raise ValueError(f"{path} - cannot mix model identities")
        identity = current
        try:
            validate(plan[key], row.get("answer"))
        except ValueError as error:
            raise ValueError(f"{path} - {key} - {error}") from error
        completed[key] = row["answer"]
    return identity, completed


def ask_local(req, model):
    """Use the local Ollama chat endpoint only, without proxying or following redirects."""
    payload = dict(model=model, stream=False, format=req["format"],
                   messages=[{"role": "user", "content": req["prompt"]}],
                   options={"temperature": req["temperature"]})
    conn = HTTPConnection("127.0.0.1", 11434, timeout=300)
    try:
        conn.request("POST", "/api/chat", body=json.dumps(payload).encode(),
                     headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        body = response.read()
        if response.status != 200:
            raise ValueError(f"Ollama returned {response.status} - {body[:200]!r}")
        data = json.loads(body)
        if not data.get("done") or data.get("done_reason") == "length":
            raise ValueError("Incomplete generation")
        return json.loads(data["message"]["content"], object_pairs_hook=unique_keys)
    finally:
        conn.close()


def collect(plan, path, family, model, limit=None, ask=ask_local):
    if limit is not None and limit < 1:
        raise ValueError("Limit must be positive")
    family, model = family.strip(), model.strip()
    if not family or not model or "cloud" in model.casefold():
        raise ValueError("Specify a family and a local model tag")
    done = read_run(path, plan, (family, model))[1] if path.exists() else {}
    pending = [req for key, req in plan.items() if key not in done]
    path.parent.mkdir(parents=True, exist_ok=True)
    if done and pending:
        with path.open("rb") as file:
            file.seek(-1, 2)
            if file.read() != b"\n":
                raise ValueError("Add a final newline to the imported JSONL before resuming")
    for n, req in enumerate(pending[:limit], 1):
        key = req["id"]
        print(f"[{len(done)+n}/{len(plan)}] {key}", flush=True)
        answer = ask(req, model)
        validate(req, answer)
        row = dict(id=key, sha256=req["sha256"], family=family, model=model, answer=answer)
        with path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(row, allow_nan=False) + "\n")
    print(f"Completed {len(done)+len(pending[:limit])}/{len(plan)} requests.")
