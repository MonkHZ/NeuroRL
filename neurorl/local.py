"""Loopback-only llama.cpp adapter. No dependency on an online inference service."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
from time import monotonic, sleep

from .cards import SEED
from .runner import read_run, unique_keys, validate


def call(server, route, body=None, timeout=180):
    port, key = server
    headers = {'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'}
    connection = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        if body is None:
            connection.request("GET", route, headers=headers)
        else:
            connection.request("POST", route, json.dumps(body).encode(), headers=headers)
        response = connection.getresponse()
        raw = response.read()
        if response.status != 200:
            raise ValueError(f"Local server returned {response.status} on {route}: {raw[:240]!r}")
        return json.loads(raw)
    finally:
        connection.close()


@contextmanager
def serve(executable, weights, device, slots, log_path, *, embeddings=False):
    """Launch a temporary server and release its GPU memory on every exit path."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_hex(32)
    args = [str(Path(executable).resolve()), "--model", str(Path(weights).resolve()),
            "--host", "127.0.0.1", "--port", str(port), "--offline", "--no-ui", "--no-agent",
            "--cors-origins", f"http://127.0.0.1:{port}",
            "--device", device, "--gpu-layers", "0" if device == "none" else "99",
            "--parallel", str(slots), "--ctx-size", str(slots * 2048)]
    if embeddings:
        args.extend(['--embedding', '--pooling', 'mean'])
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with log_path.open("ab") as log:
        proc = subprocess.Popen(args, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, creationflags=flags,
                                env={**os.environ, "LLAMA_API_KEY": key})
        try:
            deadline = monotonic() + 120
            while monotonic() < deadline:
                if proc.poll() is not None:
                    raise ValueError(f"Server exited during load. Check {log_path}")
                try:
                    if call((port, key), "/health", timeout=2).get("status") == "ok":
                        break
                except (OSError, HTTPException, ValueError):
                    pass
                sleep(.25)
            else:
                raise ValueError(f"Model load timed out. Check {log_path}")
            yield (port, key)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def ask(server, req):
    payload = {
        "messages": [{"role": "user", "content": req["prompt"]}],
        "temperature": req["temperature"], "seed": SEED, "max_tokens": 256,
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "answer", "strict": True, "schema": req["format"]}},
    }
    reply = call(server, "/v1/chat/completions", payload)
    choice = reply["choices"][0]
    if choice["finish_reason"] != "stop":
        raise ValueError(f"Incomplete response for {req['id']}")
    answer = json.loads(choice["message"]["content"], object_pairs_hook=unique_keys)
    validate(req, answer)
    return answer, reply.get("usage", {})


def collect_local(plan, path, family, model, server, slots, limit=None):
    """Write completed requests in plan order. Limit pending work on interruption."""
    done = read_run(path, plan, (family, model))[1] if path.exists() else {}
    pending = [v for k, v in plan.items() if k not in done][:limit]
    if not pending:
        print(f"{path.name} already complete", flush=True)
        return
    if done:
        with path.open("rb") as stream:
            stream.seek(-1, 2)
            if stream.read() != b"\n":
                raise ValueError("Missing final newline in response file")
    with ThreadPoolExecutor(slots) as pool, path.open("a", encoding="utf-8", newline="\n") as out:
        for start in range(0, len(pending), slots):
            chunk = pending[start:start+slots]
            batch = [pool.submit(ask, server, req) for req in chunk]
            for req, job in zip(chunk, batch):
                try:
                    answer, usage = job.result()
                except (ValueError, KeyError, HTTPException, OSError) as error:
                    raise ValueError(f"{family} {req['id']} failed. {error}") from error
                record = dict(id=req["id"], sha256=req["sha256"], family=family, model=model,
                              answer=answer, usage=usage)
                out.write(json.dumps(record, allow_nan=False) + "\n")
                out.flush()
                done[req["id"]] = answer
            if len(done) % 20 == 0 or start + slots >= len(pending):
                print(f"{path.name}  {len(done)}/{len(plan)}", flush=True)
