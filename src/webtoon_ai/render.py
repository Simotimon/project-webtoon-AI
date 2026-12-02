"""[2] character reference sheets + [3] panel images, with FLUX.2 [klein].

Runs on the image GPU (the RTX 5080 in the two-GPU setup) and never sends
anything off the PC. Model weights download once from Hugging Face.

  [2] characters/refs/<id>.png  one portrait per character, made once per series.
      Don't like one? Delete it (or drop in your own picture with the same
      name) and render again.
  [3] outputs/<episode>/images/0001.png ...  one image per panel. Each panel
      gets its characters' portraits as reference images (max 4), so faces and
      outfits stay the same from panel to panel.

Already-drawn images are skipped, so a stopped run continues where it left off.

    webtoon-render outputs/ep01/panels.json                 # everything missing
    webtoon-render outputs/ep01/panels.json --panels 3,7-9 --redo
    webtoon-render outputs/ep01/panels.json --characters-only
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import zlib
from pathlib import Path
from typing import Callable

from . import gpu
from .story import MAX_REFS, final_prompt, load_json, rebuild_prompts, save_json

MODELS = {
    # name: (Hugging Face repo, steps, guidance, license)
    "klein-4b": ("black-forest-labs/FLUX.2-klein-4B", 4, 1.0, "Apache 2.0 (commercial use OK)"),
    "klein-9b": ("black-forest-labs/FLUX.2-klein-9B", 4, 1.0, "FLUX Non-Commercial"),
}
DEFAULT_MODEL = "klein-4b"

# (width, height) per shot type - multiples of 16, ~0.5-0.8 MP for speed
SHOT_SIZE = {
    "establishing": (1024, 576), "wide": (1024, 640), "medium": (1024, 768),
    "full body": (768, 1024), "close-up": (1024, 768), "extreme close-up": (1024, 512),
}
REF_SIZE = (768, 1024)

CHAR_SHEET = ("{style}. Character reference portrait of {name}: {look}. Half-body, facing the viewer, "
              "neutral expression, arms relaxed, plain light grey background, soft even studio light, "
              "sharp focus on the face and outfit. No text.")


# ------------------------------------------------------------------ planning

def parse_selection(spec: str | None) -> set[int] | None:
    """'3,7-9' -> {3, 7, 8, 9}; empty -> None (all)."""
    if not spec or not spec.strip():
        return None
    out: set[int] = set()
    for part in re.split(r"[,\s]+", spec.strip()):
        if not part:
            continue
        m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", part)
        if m:
            a, b = sorted((int(m.group(1)), int(m.group(2))))
            out.update(range(a, b + 1))
        elif part.isdigit():
            out.add(int(part))
        else:
            raise ValueError(f"bad panel number: {part!r}")
    return out


def ref_dir(root: Path) -> Path:
    return root / "characters" / "refs"


def find_ref(root: Path, cid: str) -> Path | None:
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        p = ref_dir(root) / f"{cid}{ext}"
        if p.exists():
            return p
    return None


def image_path(ep_dir: Path, panel_id: int) -> Path:
    return ep_dir / "images" / f"{int(panel_id):04d}.png"


def base_seed(episode: str, panel_id: int) -> int:
    return zlib.crc32(f"{episode}:{panel_id}".encode("utf-8")) & 0x7FFFFFFF


def plan(data: dict, ep_dir: Path, root: Path, selection: set[int] | None = None,
         redo: bool = False, seeds: dict | None = None) -> tuple[list[dict], list[dict]]:
    """What to draw. Returns (character jobs, panel jobs)."""
    seeds = seeds if seeds is not None else {}
    by_id = {c["id"]: c for c in data["characters"]}
    panels = [p for p in data["panels"] if selection is None or p["id"] in selection]
    used = []
    for p in panels:
        for cid in p.get("characters", [])[:MAX_REFS]:
            if cid in by_id and cid not in used:
                used.append(cid)
    char_jobs = [{"id": cid, "name": by_id[cid].get("name", cid),
                  "prompt": CHAR_SHEET.format(style=data.get("style", "").rstrip(". "),
                                              name=by_id[cid].get("name", cid),
                                              look=(by_id[cid].get("appearance") or "a person").rstrip(". ")),
                  "out": ref_dir(root) / f"{cid}.png",
                  "seed": zlib.crc32(f"ref:{cid}".encode()) & 0x7FFFFFFF}
                 for cid in used if not find_ref(root, cid)]
    panel_jobs = []
    for p in panels:
        out = image_path(ep_dir, p["id"])
        if out.exists() and not redo:
            continue
        key = str(p["id"])
        seed = seeds.get(key, base_seed(ep_dir.name, p["id"]))
        if redo and out.exists():
            seed = (seed + 1_000_003) & 0x7FFFFFFF      # a new variation
        w, h = SHOT_SIZE.get(p.get("shot", "medium"), SHOT_SIZE["medium"])
        panel_jobs.append({"id": p["id"], "prompt": final_prompt(p), "out": out, "seed": seed,
                           "width": w, "height": h,
                           "refs": [cid for cid in p.get("characters", [])[:MAX_REFS] if cid in by_id]})
    return char_jobs, panel_jobs


# ------------------------------------------------------------------ drawing

class Renderer:
    """Loads FLUX.2 [klein] lazily on first use."""

    def __init__(self, model: str = DEFAULT_MODEL, offload: bool = True, steps: int | None = None,
                 log: Callable[[str], None] = print):
        self.repo, self.steps, self.guidance, self.license = MODELS[model]
        if steps:
            self.steps = steps
        self.offload, self.log, self.pipe = offload, log, None

    def load(self):
        if self.pipe is not None:
            return
        import torch
        from diffusers import Flux2KleinPipeline
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU not available - check the NVIDIA driver / PyTorch CUDA install")
        self.log(f"loading {self.repo} on {torch.cuda.get_device_name(0)} "
                 f"(first time downloads ~16 GB) ...")
        t = time.time()
        pipe = Flux2KleinPipeline.from_pretrained(self.repo, torch_dtype=torch.bfloat16)
        if self.offload:
            pipe.enable_model_cpu_offload()      # text encoder and transformer take turns on the GPU
        else:
            pipe.to("cuda")
        pipe.set_progress_bar_config(disable=True)
        self.pipe, self.torch = pipe, torch
        self.log(f"model ready ({time.time() - t:.0f}s)")

    def draw(self, prompt: str, refs: list, width: int, height: int, seed: int):
        self.load()
        gen = self.torch.Generator(device="cpu").manual_seed(int(seed))
        kwargs = dict(prompt=prompt, width=width, height=height, num_inference_steps=self.steps,
                      guidance_scale=self.guidance, generator=gen)
        if refs:
            kwargs["image"] = refs if len(refs) > 1 else refs[0]
        return self.pipe(**kwargs).images[0]


def prepare_ref(img):
    """Make any picture acceptable as a reference: RGB, aspect <= 4:1,
    short side >= 256 px, at most ~1 MP."""
    img = img.convert("RGB")
    w, h = img.size
    if max(w, h) > 4 * min(w, h):                      # crop extreme panoramas / strips
        if w > h:
            nw = 4 * h
            img = img.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
        else:
            nh = 4 * w
            img = img.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
        w, h = img.size
    scale = 1.0
    if min(w, h) < 256:
        scale = 256 / min(w, h)
    if w * h * scale * scale > 1024 * 1024:
        scale = (1024 * 1024 / (w * h)) ** 0.5
    if abs(scale - 1.0) > 1e-3:
        img = img.resize((max(64, round(w * scale)), max(64, round(h * scale))))
    return img


def _save(img, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.png")
    img.save(tmp)
    os.replace(tmp, out)


def run(panels_path: Path, renderer, root: Path, selection: set[int] | None = None,
        redo: bool = False, characters_only: bool = False, log: Callable[[str], None] = print) -> dict:
    from PIL import Image
    data = load_json(panels_path)
    series = load_json(root / "characters" / "characters.json")
    if series:                                    # edited series sheet wins
        merged = {c["id"]: c for c in data["characters"]}
        merged.update({c["id"]: c for c in series})
        data["characters"] = list(merged.values())
    rebuild_prompts(data)                         # latest sheets + prompt rules (overrides kept)
    ep_dir = panels_path.parent
    seeds_path = ep_dir / "images" / "seeds.json"
    seeds = load_json(seeds_path, {})
    char_jobs, panel_jobs = plan(data, ep_dir, root, selection, redo, seeds)
    if characters_only:
        panel_jobs = []
    stats = {"characters": 0, "panels": 0, "seconds": 0.0}
    t0 = time.time()

    if char_jobs:
        log(f"[2] character portraits: {len(char_jobs)}")
    for i, j in enumerate(char_jobs, 1):
        t = time.time()
        img = renderer.draw(j["prompt"], [], *REF_SIZE, j["seed"])
        _save(img, j["out"])
        stats["characters"] += 1
        log(f"  {i}/{len(char_jobs)} {j['name']} -> {j['out'].name} ({time.time() - t:.1f}s)")

    if panel_jobs:
        log(f"[3] panels: {len(panel_jobs)}")
    for i, j in enumerate(panel_jobs, 1):
        t = time.time()
        refs = []
        for cid in j["refs"]:
            rp = find_ref(root, cid)
            if rp:
                with Image.open(rp) as im:
                    refs.append(prepare_ref(im))
        img = renderer.draw(j["prompt"], refs, j["width"], j["height"], j["seed"])
        _save(img, j["out"])
        seeds[str(j["id"])] = j["seed"]
        save_json(seeds_path, seeds)
        stats["panels"] += 1
        log(f"  {i}/{len(panel_jobs)} panel #{j['id']} ({time.time() - t:.1f}s)")

    stats["seconds"] = round(time.time() - t0, 1)
    if not char_jobs and not panel_jobs:
        log("nothing to draw - all images exist (use --redo to draw again)")
    return stats


# ------------------------------------------------------------------ cli

def missing_packages() -> list[str]:
    """Image-engine packages that are not installed in this Python."""
    import importlib.util
    need = {"torch": "torch", "diffusers": "diffusers", "transformers": "transformers",
            "accelerate": "accelerate", "PIL": "Pillow"}
    return [pkg for mod, pkg in need.items() if importlib.util.find_spec(mod) is None]


def main(argv=None) -> int:
    missing = missing_packages()
    if missing:
        print("그림 엔진이 아직 설치되지 않았어요 (없음: " + ", ".join(missing) + ").")
        print("-> 프로젝트 폴더의 Install.bat을 다시 실행하세요. 그림 엔진(약 3GB)과 그림 모델(약 16GB)을 받아요.")
        print("   다 끝나면 앱을 껐다 켜고 다시 '그림 그리기'를 누르세요.")
        return 3
    ap = argparse.ArgumentParser(prog="webtoon-render", description="Draw character portraits and panels")
    ap.add_argument("panels", help="outputs/<episode>/panels.json")
    ap.add_argument("--panels", dest="selection", default=None, help="only these panels, e.g. 3,7-9")
    ap.add_argument("--redo", action="store_true", help="draw selected panels again (new variation)")
    ap.add_argument("--characters-only", action="store_true", help="only make missing character portraits")
    ap.add_argument("--model", choices=list(MODELS), default=DEFAULT_MODEL)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--no-offload", action="store_true", help="keep the whole model on the GPU (needs more VRAM)")
    ap.add_argument("--root", default=str(gpu.PROJECT_ROOT))
    args = ap.parse_args(argv)

    cfg = gpu.load_config()
    img_gpu = (cfg.get("image_gpu") or {}).get("uuid")
    if img_gpu and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = img_gpu        # must happen before torch loads
        print(f"GPU: {cfg['image_gpu']['name']}")
    if not cfg.get("separate_gpus"):
        from . import ollama_ctl
        if ollama_ctl.unload_all():                         # one GPU: free the LLM's VRAM first
            print("unloaded the LLM from the GPU")

    try:
        selection = parse_selection(args.selection)
    except ValueError as e:
        print(e)
        return 2
    panels_path = Path(args.panels)
    root = Path(args.root)
    renderer = Renderer(args.model, offload=not args.no_offload, steps=args.steps)
    print(f"model: {args.model} ({MODELS[args.model][3]})")
    try:
        stats = run(panels_path, renderer, root, selection, args.redo, args.characters_only)
    except KeyboardInterrupt:
        print("\nstopped - run again to continue")
        return 1
    except Exception as e:
        msg = str(e)
        if "out of memory" in msg.lower():
            msg += "\n-> GPU memory is full. Close other GPU apps (games, other AI tools) and try again."
        elif "401" in msg or "gated" in msg.lower():
            msg += "\n-> Hugging Face refused the download. Check the internet connection."
        print(f"\nerror: {msg}")
        return 1
    print(f"done: {stats['characters']} portraits, {stats['panels']} panels in {stats['seconds']}s")
    try:
        from .storyboard import write_storyboard
        print(f"storyboard -> {write_storyboard(panels_path)}")
    except Exception as e:
        print(f"storyboard not updated: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
