"""GPU detection and the project's GPU config (webtoon-config.json).

Two-GPU setup: the LLM (Gemma) runs on the RTX 5060 Ti and the image models
on the RTX 5080. With one GPU everything shares it and the LLM is unloaded
before image generation.

    python -m webtoon_ai.gpu                 # show what was detected
    python -m webtoon_ai.gpu --write-config  # save it (the installer does this)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "webtoon-config.json"
PREFERRED_LLM_GPU = "5060 Ti"

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def find_nvidia_smi() -> str | None:
    """nvidia-smi is in PATH on most drivers; older installs keep it elsewhere."""
    found = shutil.which("nvidia-smi")
    if found:
        return found
    root = os.environ.get("SystemRoot", r"C:\Windows")
    pf = os.environ.get("ProgramFiles", r"C:\Program Files")
    candidates = [
        os.path.join(root, "System32", "nvidia-smi.exe"),
        os.path.join(pf, "NVIDIA Corporation", "NVSMI", "nvidia-smi.exe"),
    ]
    candidates += sorted(glob.glob(os.path.join(
        root, "System32", "DriverStore", "FileRepository", "nv*", "nvidia-smi.exe")))
    return next((c for c in candidates if os.path.isfile(c)), None)


def parse_gpus(csv_text: str) -> list[dict]:
    """Parse `nvidia-smi --query-gpu=index,name,uuid,memory.total
    --format=csv,noheader,nounits` output."""
    gpus = []
    for line in csv_text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4 or not parts[0].isdigit():
            continue
        try:
            mem = int(float(parts[3]))
        except ValueError:
            mem = 0
        gpus.append({"index": int(parts[0]), "name": parts[1], "uuid": parts[2], "memory_mb": mem})
    return gpus


def list_gpus(smi: str | None = None) -> list[dict]:
    smi = smi or find_nvidia_smi()
    if not smi:
        return []
    try:
        out = subprocess.run(
            [smi, "--query-gpu=index,name,uuid,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20, creationflags=_NO_WINDOW)
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_gpus(out.stdout) if out.returncode == 0 else []


def pick_llm_gpu(gpus: list[dict], prefer: str = PREFERRED_LLM_GPU) -> dict | None:
    """The GPU for the LLM in a two-GPU setup, or None for single-GPU mode.
    Prefers the named card (5060 Ti); otherwise the card with less VRAM,
    so the stronger one is left for image generation."""
    if len(gpus) < 2:
        return None
    named = [g for g in gpus if prefer.lower() in g["name"].lower()]
    if named:
        return named[0]
    return min(gpus, key=lambda g: (g["memory_mb"], -g["index"]))


def detect() -> dict:
    gpus = list_gpus()
    llm = pick_llm_gpu(gpus)
    image = None
    if gpus:
        others = [g for g in gpus if not llm or g["uuid"] != llm["uuid"]]
        image = max(others, key=lambda g: g["memory_mb"]) if others else None
    return {
        "separate_gpus": llm is not None,
        "llm_gpu": llm,
        "image_gpu": image,
        "gpus": gpus,
    }


def load_config(path: Path = CONFIG_PATH) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}


def save_config(cfg: dict, path: Path = CONFIG_PATH) -> None:
    path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def set_image_gpu(cfg: dict, name: str) -> dict:
    """Choose the image GPU by (part of) its name, e.g. "5060" or "5080"."""
    match = next((g for g in cfg.get("gpus", []) if name.lower() in g["name"].lower()), None)
    if not match:
        raise ValueError(f"no GPU matching {name!r}")
    cfg["image_gpu"] = match
    return cfg


def image_shares_llm_gpu(cfg: dict) -> bool:
    """True when the LLM and the image model use the same card (the LLM must
    then leave the VRAM before drawing)."""
    if not cfg.get("separate_gpus"):
        return True
    return (cfg.get("image_gpu") or {}).get("uuid") == (cfg.get("llm_gpu") or {}).get("uuid")


def describe(cfg: dict) -> str:
    if not cfg.get("gpus"):
        return "NVIDIA GPU not found (check the driver)"
    if cfg.get("separate_gpus"):
        img = cfg.get("image_gpu") or {}
        same = "  (same card: LLM is unloaded before drawing)" if image_shares_llm_gpu(cfg) else ""
        return f"LLM -> {cfg['llm_gpu']['name']}  |  images -> {img.get('name', '?')}{same}"
    return f"single GPU: {cfg['gpus'][0]['name']}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="webtoon-gpu")
    ap.add_argument("--write-config", action="store_true")
    ap.add_argument("--image-gpu", default=None, help='draw on this card, e.g. "5060" or "5080" (saved)')
    args = ap.parse_args(argv)
    if args.image_gpu:
        cfg = load_config() or detect()
        try:
            save_config(set_image_gpu(cfg, args.image_gpu))
        except ValueError as e:
            print(e)
            return 2
        print(describe(cfg))
        return 0
    old = load_config()
    cfg = detect()
    if old.get("image_gpu") and any(g["uuid"] == old["image_gpu"].get("uuid") for g in cfg["gpus"]):
        cfg["image_gpu"] = old["image_gpu"]          # keep the user's choice when re-detecting
    print(describe(cfg))
    for g in cfg["gpus"]:
        print(f"  [{g['index']}] {g['name']}  {g['memory_mb']} MB  {g['uuid']}")
    if args.write_config:
        save_config(cfg)
        print(f"saved: {CONFIG_PATH}")
    return 0 if cfg["gpus"] else 1


if __name__ == "__main__":
    sys.exit(main())
