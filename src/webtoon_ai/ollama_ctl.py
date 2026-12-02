"""Start / stop the local Ollama server on the right GPU (used by the app)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Callable

OLLAMA_URL = "http://127.0.0.1:11434"
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def find_ollama() -> str | None:
    found = shutil.which("ollama")
    if found:
        return found
    local = os.environ.get("LOCALAPPDATA", "")
    cand = os.path.join(local, "Programs", "Ollama", "ollama.exe")
    return cand if local and os.path.isfile(cand) else None


def _get(path: str, timeout: float = 3):
    with urllib.request.urlopen(OLLAMA_URL + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def is_up() -> bool:
    try:
        _get("/api/version", 2)
        return True
    except Exception:
        return False


def wait_up(timeout: float = 40) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if is_up():
            return True
        time.sleep(0.5)
    return False


def has_model(model: str) -> bool:
    try:
        names = [m.get("name", "") for m in _get("/api/tags").get("models", [])]
    except Exception:
        return False
    want = model if ":" in model else model + ":latest"
    return want in names or model in names


def stop_all() -> None:
    """Close the Ollama tray app and any server (otherwise it uses every GPU)."""
    if sys.platform == "win32":
        for image in ("ollama app.exe", "ollama.exe"):
            subprocess.run(["taskkill", "/F", "/IM", image], capture_output=True,
                           creationflags=_NO_WINDOW)
    else:
        subprocess.run(["pkill", "-f", "ollama serve"], capture_output=True)
    for _ in range(20):
        if not is_up():
            return
        time.sleep(0.25)


def start(gpu_uuid: str | None, log_path: Path | None = None) -> subprocess.Popen:
    exe = find_ollama()
    if not exe:
        raise FileNotFoundError("Ollama is not installed (run Install.bat again)")
    env = os.environ.copy()
    if gpu_uuid:
        env["CUDA_VISIBLE_DEVICES"] = gpu_uuid   # only this server process sees that GPU
    out = open(log_path, "ab") if log_path else subprocess.DEVNULL
    return subprocess.Popen([exe, "serve"], env=env, stdout=out, stderr=subprocess.STDOUT,
                            creationflags=_NO_WINDOW)


def stop(proc: subprocess.Popen | None) -> None:
    if not proc or proc.poll() is not None:
        return
    if sys.platform == "win32":   # also ends the model runner child processes
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True,
                       creationflags=_NO_WINDOW)
    else:
        proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


def ensure_server(cfg: dict, log: Callable[[str], None] = print,
                  log_path: Path | None = None) -> subprocess.Popen | None:
    """Make sure a server is running. Two-GPU mode: restart it pinned to the
    LLM GPU. Returns the process if we started it (so we can stop it later)."""
    uuid = (cfg.get("llm_gpu") or {}).get("uuid") if cfg.get("separate_gpus") else None
    if not uuid and is_up():
        log("Ollama: already running")
        return None
    if uuid:
        log(f"Ollama: starting on {cfg['llm_gpu']['name']} ...")
        stop_all()
    else:
        log("Ollama: starting ...")
    proc = start(uuid, log_path)
    if not wait_up():
        stop(proc)
        raise RuntimeError("Ollama did not start (see outputs/ollama.log)")
    log("Ollama: ready")
    return proc


def pull(model: str, log: Callable[[str], None] = print) -> bool:
    """Download a model through the server API, logging progress every 10%."""
    req = urllib.request.Request(OLLAMA_URL + "/api/pull",
                                 data=json.dumps({"model": model, "stream": True}).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    last_status, last_step = "", -1
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            for raw in r:
                if not raw.strip():
                    continue
                msg = json.loads(raw.decode("utf-8"))
                if msg.get("error"):
                    log(f"pull error: {msg['error']}")
                    return False
                status = msg.get("status", "")
                total, done = msg.get("total"), msg.get("completed")
                if total and done is not None:
                    step = int(done * 10 / total)
                    if step != last_step:
                        log(f"{status}: {step * 10}% of {total / 1e9:.1f} GB")
                        last_step = step
                elif status != last_status:
                    log(status)
                    last_step = -1
                last_status = status
    except Exception as e:
        log(f"pull failed: {e}")
        return False
    return last_status == "success"


def unload_all() -> bool:
    """Free the VRAM of every model the server has loaded (single-GPU setups
    do this before drawing). Returns True if something was unloaded."""
    try:
        loaded = [m.get("name") or m.get("model") for m in _get("/api/ps").get("models", [])]
    except Exception:
        return False
    done = False
    for name in filter(None, loaded):
        req = urllib.request.Request(OLLAMA_URL + "/api/generate",
                                     data=json.dumps({"model": name, "keep_alive": 0}).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=30).read()
            done = True
        except Exception:
            pass
    return done
