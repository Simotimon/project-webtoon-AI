"""[2] character portraits + [3] panel images, with SDXL.

Runs on the image GPU and never sends anything off the PC. Model weights
download once from Hugging Face.

  Styles = SDXL checkpoints (images may be sold, CreativeML Open RAIL++-M):
      sdxl_anime        Animagine XL 4.0     anime / webtoon (default)
      sdxl_illustrious  Illustrious XL 2.0   trial
      anima             Anima Base 1.0       trial, own engine (no face references)
  Faces: IP-Adapter Plus Face (Apache 2.0) - each character's portrait is
  used as their face, one face per left-to-right strip of the panel.

  [2] characters/refs/<style>/<id>.png  one portrait per character and style.
      Put your own picture in characters/refs/custom/<id>.png to use it instead.
  [3] outputs/<episode>/images/<style>/0001.png ...  one image per panel.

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
from .story import (DEFAULT_STYLE_KEY, MAX_REFS, STYLE_LABELS, STYLE_PRESETS, final_prompt, load_json,
                    on_screen, rebuild_prompts, resolve_style, save_json, style_key, visual_text,
                    is_violent, VIOLENCE_MODES)

# One SDXL checkpoint per style; IP-Adapter (Apache 2.0) keeps faces.
SDXL_MODELS = {
    # tags=True: the checkpoint is trained on Danbooru-style tags (subject tags first, quality tags last)
    "sdxl_anime": {"repo": "cagliostrolab/animagine-xl-4.0", "scheduler": "euler_a", "steps": 28, "cfg": 5.0,
                   "tags": True, "ip_scale": 0.45, "ip_end": 0.5,
                   "negative": "worst quality, low quality, low score, bad score, average score, username, "
                               "error, extra digits, fewer digits",
                   "license": "CreativeML Open RAIL++-M (commercial OK)"},
    # trial styles (v0.10.0). quality_first: these were trained with quality tags at the front.
    # single_file: the repo ships one .safetensors checkpoint, not diffusers folders.
    "sdxl_illustrious": {"repo": "OnomaAIResearch/Illustrious-XL-v2.0", "single_file": True, "trial": True,
                         "scheduler": "euler_a", "steps": 28, "cfg": 5.5, "tags": True, "quality_first": True,
                         "ip_scale": 0.4, "ip_end": 0.5,
                         "negative": "worst quality, low quality, lowres, bad quality, displeasing, very displeasing, "
                                     "username, watermark",
                         # very wide frames are its weak spot: keep them to 1216x832
                         "sizes": {"establishing": (1216, 832), "extreme close-up": (1216, 832)},
                         "license": "CreativeML Open RAIL-M (commercial OK)"},
}
# Anima (CircleStone Labs + Comfy Org): 2B, its own diffusers pipeline. No face
# adapter exists for it, so characters are kept by their written look only.
ANIMA = {"repo": "circlestone-labs/Anima-Base-v1.0-Diffusers", "steps": 30, "cfg": 4.5, "tags": True,
         "quality_first": True,
         "negative": "worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, "
                     "chromatic aberration, "
                     # one picture, not a comic page or a film frame (v0.10.6: many 2-person panels
                     # came out as two side-by-side pictures, some with black bars)
                     "split screen, multiple views, collage, comic, 2koma, 4koma, panel border, border, "
                     "letterboxed, pillarboxed, black bars, "
                     # keep one look (Base drifted into western-comic and retro looks)
                     "western comics (style), american cartoon, retro artstyle, 1990s (style), 1980s (style), "
                     "realistic, 3d, "
                     "english text, subtitles, nsfw",
         "license": "CircleStone Labs Non-Commercial v1.2: images may be used commercially, but using the model "
                    "itself for revenue-generating work needs their commercial license"}
ALL_MODELS = {**SDXL_MODELS, "anima": ANIMA}
# SDXL was trained on these ~1 MP sizes; other sizes look worse
SDXL_SIZE = {
    "establishing": (1344, 768), "wide": (1216, 832), "medium": (1152, 896),
    "full body": (832, 1216), "close-up": (1152, 896), "extreme close-up": (1536, 640),
}
SDXL_REF_SIZE = (896, 1152)
IP_ADAPTER = ("h94/IP-Adapter", "sdxl_models", "ip-adapter-plus-face_sdxl_vit-h.safetensors", "models/image_encoder")
SDXL_NEGATIVE = ("text, letters, words, speech bubble, caption, watermark, signature, logo, lowres, "
                 "bad anatomy, bad hands, extra fingers, missing fingers, deformed, blurry, jpeg artifacts, "
                 "duplicate, clone, cropped")
SDXL_TOKENS = 75
# SDXL's text encoders read 75 tokens at a time. Longer prompts are split at commas
# into 75-token pieces, each encoded on its own and joined, so the place, props
# and light of a scene are not cut off. Prompts are fitted to about this many tokens.
SDXL_LONG_TOKENS = 200


def checkpoint_for(key: str) -> str:
    """Which model draws a style: its own, or the default one for your own style tags."""
    return key if key in ALL_MODELS else DEFAULT_STYLE_KEY


def model_info(model: str) -> dict:
    return ALL_MODELS[model]


def engine_of(model: str) -> str:
    return "anima" if model == "anima" else "sdxl"


def shot_size(model: str, shot: str) -> tuple[int, int]:
    sizes = {**SDXL_SIZE, **ALL_MODELS.get(model, {}).get("sizes", {})}
    return sizes.get(shot, sizes["medium"])



# ------------------------------------------------------------------ SDXL prompts

def _who(appearance: str) -> str:
    a = (appearance or "").lower()
    if re.search(r"\b(girl|woman|female|lady)\b", a):
        return "the woman"
    if re.search(r"\b(boy|child|kid)\b", a):
        return "the child"
    return "the man"


def _people(text: str, chars: list[dict], pos: list[str]) -> str:
    """"Character 1 grabs Character 2's bag" -> "the man on the left grabs the
    man on the right's bag": the same words the look pieces use, so two men
    don't both become just "the man"."""
    whos = [_who(c.get("appearance", "")) for c in chars]
    for i, w in enumerate(whos):
        label = f"{w} {pos[i]}" if whos.count(w) > 1 and i < len(pos) and pos[i] else w
        text = text.replace(f"Character {i + 1}", label)
    return text


_PHONE = re.compile(r"phone|caller|전화", re.I)
_RADIO = re.compile(r"radio|intercom|무전", re.I)


def _device(heard: list[dict]) -> str:
    """Someone only heard (a phone caller, a radio voice): what the visible
    people are holding instead."""
    text = " ".join(f"{c.get('name', '')} {c['id']} {c.get('appearance', '')}" for c in heard)
    if _PHONE.search(text):
        return "talking on a smartphone held to the ear"
    if _RADIO.search(text):
        return "speaking into a handheld radio"
    return ""


def _short(text: str, words: int) -> str:
    w = (text or "").replace("\n", " ").split()
    return " ".join(w[:words]).rstrip(",.;")


def _gender(appearance: str) -> str:
    a = (appearance or "").lower()
    if re.search(r"\b(girl|woman|female|lady|she)\b", a):
        return "f"
    if re.search(r"\b(boy|child|kid|toddler|teen(?:ager)?)\b", a) or re.search(r"\b(1[0-5]|[1-9])-year-old\b", a):
        return "c"
    return "m"


def _mature(appearance: str) -> bool:
    return bool(re.search(r"\b([3-9]0s|late 20s|middle[- ]aged|(?<!year-)old|elderly|veteran|grizzled|"
                          r"(?:3[0-9]|[4-9][0-9])(?:-year-old)?)\b", (appearance or "").lower()))


def subject_tags(chars: list[dict]) -> str:
    """Danbooru-style subject tags: '1boy, male focus, mature male' / '1boy, 1girl'."""
    g = [_gender(c.get("appearance", "")) for c in chars]
    boys, girls, kids = g.count("m"), g.count("f"), g.count("c")
    if not chars:
        return "no humans, scenery"
    tags = []
    if boys:
        tags.append(f"{boys}boy" + ("s" if boys > 1 else ""))
    if girls:
        tags.append(f"{girls}girl" + ("s" if girls > 1 else ""))
    if kids:
        tags.append("child")
    if len(chars) == 1:
        tags.append("solo")
    if boys and not girls:
        tags.append("male focus")
    if any(_mature(c.get("appearance", "")) and gg == "m" for c, gg in zip(chars, g)):
        tags.append("mature male")
    if any(_mature(c.get("appearance", "")) and gg == "f" for c, gg in zip(chars, g)):
        tags.append("mature female")
    return ", ".join(tags)


def gender_negative(chars: list[dict]) -> str:
    """Keep an all-male panel from turning girlish (and the other way round)."""
    g = {_gender(c.get("appearance", "")) for c in chars}
    if g == {"m"}:
        return "1girl, female, feminine, androgynous, young, child, loli"
    if g == {"f"}:
        return "1boy, male"
    return ""


_SHOT_TAGS = {"establishing": "very wide shot, scenery", "wide": "wide shot", "medium": "cowboy shot",
              "full body": "full body", "close-up": "upper body, close-up", "extreme close-up": "portrait, close-up"}


def sdxl_prompt_parts(panel: dict, by_id: dict, locations: dict, tags: str,
                      violence: str | None = None, tag_style: bool = False,
                      quality_first: bool = False) -> list[tuple[str, int]]:
    """Short prompt pieces for SDXL's 75-token limit, with priorities
    (higher = keep longer). Names never appear; nothing is said aloud.
    tag_style: Danbooru subject tags (anime checkpoints); quality tags go last,
    or first with quality_first (Illustrious, NoobAI, Anima)."""
    chars = on_screen(panel, by_id)[:MAX_REFS]
    others = [c for c in by_id.values() if c not in chars]
    n = len(chars)
    shot = panel.get("shot", "medium")
    if tag_style:
        parts = ([(tags, 100)] if quality_first else []) + [(subject_tags(chars), 99),
                                                           (_SHOT_TAGS.get(shot, "cowboy shot"), 90)]
    else:
        parts = [(tags, 100), ({0: "no humans", 1: "solo"}.get(n, f"{n} people"), 95), (f"{shot} shot", 90)]
    pos = ["on the left", "on the right", "in the middle", "in the back"] if n > 1 else [""]
    action = _people(visual_text(panel.get("action", ""), chars, others), chars, pos)
    if action:
        parts.append((_short(action, 24), 85))
    heard = [by_id[c] for c in panel.get("characters", []) if c in by_id and by_id[c] not in chars]
    if n and heard and not re.search(r"phone|radio|intercom|전화|무전", action, re.I):
        device = _device(heard)                         # talking to a voice: show the device
        if device:
            parts.append((device, 84))
    for i, c in enumerate(chars):
        look = _short(c.get("appearance", ""), 14)
        parts.append(((f"{pos[i]}: " if pos[i] else "") + look, 80 - i))
    emo = _people(visual_text(panel.get("emotion", ""), chars, others), chars, pos)
    if emo:
        parts.append((_short(emo, 6), 60))
    loc = locations.get(panel.get("location", ""), {})
    place = loc.get("name") or _short(loc.get("detail", ""), 6)
    if place:
        parts.append((place, 70))
    if loc.get("detail") and loc.get("name"):
        parts.append((_short(loc["detail"], 10), 40))
    if panel.get("time_light"):
        parts.append((_short(panel["time_light"], 6), 50))
    if violence == "direct" and is_violent(panel):
        parts.append(("realistic injuries, blood", 75))
    if tag_style:
        if shot not in ("close-up", "extreme close-up"):
            parts.append(("detailed background, dynamic angle", 65))
        if not quality_first:
            parts.append((tags, 100))                   # Animagine: quality tags go last
    return parts


def sdxl_negative(violence: str | None, model: str | None = None, chars: list[dict] | None = None) -> str:
    """implied: keep gore out of the picture entirely; plus the checkpoint's own
    negatives and a gender guard."""
    neg = SDXL_NEGATIVE + (", blood, gore, open wounds, corpse" if violence != "direct" else "")
    extra = [ALL_MODELS.get(model, {}).get("negative", ""), gender_negative(chars or [])]
    return ", ".join([neg] + [e for e in extra if e])


def fit_prompt(parts, count_tokens, limit: int = SDXL_TOKENS) -> str:
    """Join parts in order, dropping the lowest-priority ones until it fits."""
    keep = list(parts)
    while True:
        text = ", ".join(p for p, _ in keep if p)
        if count_tokens(text) <= limit or len(keep) <= 1:
            return text
        keep.remove(min(keep, key=lambda x: x[1]))


def pack_chunks(text: str, count_tokens, size: int = SDXL_TOKENS) -> list[str]:
    """Split a prompt at commas into pieces that each fit one 75-token window
    (count_tokens counts the 2 start/end tokens too)."""
    pieces = [s.strip() for s in text.split(",") if s.strip()]
    chunks, cur = [], []
    for piece in pieces:
        if cur and count_tokens(", ".join(cur + [piece])) > size + 2:
            chunks.append(", ".join(cur))
            cur = [piece]
        else:
            cur.append(piece)
    if cur:
        chunks.append(", ".join(cur))
    return chunks or [""]


def face_crop(img):
    """Upper-centre of a half-body portrait: where the face is."""
    w, h = img.size
    return img.crop((int(w * 0.2), int(h * 0.03), int(w * 0.8), int(h * 0.5)))


def side_masks(n: int, width: int, height: int):
    """n vertical strips, left to right, one per character."""
    from PIL import Image, ImageDraw
    masks = []
    for i in range(n):
        m = Image.new("L", (width, height), 0)
        ImageDraw.Draw(m).rectangle([i * width // n, 0, (i + 1) * width // n, height], fill=255)
        masks.append(m)
    return masks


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


IMG_EXT = (".png", ".jpg", ".jpeg", ".webp")


def ref_dir(root: Path, key: str) -> Path:
    """Generated portraits live per art style (a portrait drawn in one style,
    used as a reference, would pull every panel back into that style)."""
    return root / "characters" / "refs" / key


def custom_ref_dir(root: Path) -> Path:
    """Your own pictures: used for every style."""
    return root / "characters" / "refs" / "custom"


def find_ref(root: Path, cid: str, key: str) -> Path | None:
    for d in (custom_ref_dir(root), ref_dir(root, key)):
        for ext in IMG_EXT:
            p = d / f"{cid}{ext}"
            if p.exists():
                return p
    return None


def image_dir(ep_dir: Path, key: str) -> Path:
    return ep_dir / "images" / key


def image_path(ep_dir: Path, panel_id: int, key: str) -> Path:
    return image_dir(ep_dir, key) / f"{int(panel_id):04d}.png"


OLD_ENGINE_KEY = "_klein"    # pictures of the removed FLUX.2 [klein] engine


def migrate_legacy(root: Path, ep_dir: Path, key: str = OLD_ENGINE_KEY,
                   log: Callable[[str], None] = print) -> int:
    """v0.6.x kept images directly in characters/refs/ and <ep>/images/; they
    were drawn by FLUX.2 [klein]. Move them aside into _klein folders so the
    SDXL styles never mistake them for their own (never deletes anything)."""
    moved = 0
    pairs = [(root / "characters" / "refs", ref_dir(root, key)), (ep_dir / "images", image_dir(ep_dir, key))]
    for src, dst in pairs:
        if not src.is_dir():
            continue
        for f in list(src.iterdir()):
            if f.is_file() and (f.suffix.lower() in IMG_EXT or f.name == "seeds.json"):
                target = dst / f.name
                if not target.exists():
                    dst.mkdir(parents=True, exist_ok=True)
                    os.replace(f, target)
                    moved += 1
    if moved:
        log(f"moved {moved} earlier images into the '{key}' style folders")
    return moved


def base_seed(episode: str, panel_id: int) -> int:
    return zlib.crc32(f"{episode}:{panel_id}".encode("utf-8")) & 0x7FFFFFFF


PROMPT_LOG = "_prompts.json"     # per style folder: portrait id -> hash of the prompt it was drawn with


def _phash(text: str) -> str:
    return f"{zlib.crc32(text.encode('utf-8')) & 0xFFFFFFFF:08x}"


def is_empty_panel(p: dict) -> bool:
    """A 콘티 panel with no action, nobody in it and no manual prompt."""
    return not (p.get("action") or "").strip() and not p.get("characters") and not p.get("prompt_override")


def plan(data: dict, ep_dir: Path, root: Path, selection: set[int] | None = None,
         redo: bool = False, seeds: dict | None = None, key: str | None = None,
         out_dir: Path | None = None, redo_characters: bool = False) -> tuple[list[dict], list[dict]]:
    """What to draw. Returns (character jobs, panel jobs). out_dir overrides
    where panel images go (style tests)."""
    seeds = seeds if seeds is not None else {}
    key = key or style_key(data.get("style", ""))
    out_dir = out_dir or image_dir(ep_dir, key)
    by_id = {c["id"]: c for c in data["characters"]}
    panels = [p for p in data["panels"] if selection is None or p["id"] in selection]
    used = []
    for p in panels:
        for c in on_screen(p, by_id)[:MAX_REFS]:        # a voice on the phone gets no portrait
            if c["id"] not in used:
                used.append(c["id"])
    model = checkpoint_for(key)
    info = model_info(model)
    anima = engine_of(model) == "anima"
    style = data.get("style", "").rstrip(". ")
    tag_style = info.get("tags", False)
    quality_first = info.get("quality_first", False)

    def char_prompt(cid):
        look = (by_id[cid].get("appearance") or "a person").rstrip(". ")
        if tag_style:
            body = (f"{subject_tags([by_id[cid]])}, upper body, looking at viewer, three-quarter view, "
                    f"simple background, grey background, {look}")
            return f"{style}, {body}" if quality_first else f"{body}, {style}"
        return (f"{style}, solo, upper body portrait, looking at viewer, three-quarter view, "
                f"neutral expression, plain light grey background, {look}")

    drawn = load_json(ref_dir(root, key) / PROMPT_LOG, {})

    def needs_portrait(cid):
        """No portrait yet, asked to redo, or drawn with a different prompt
        (appearance edited / prompt rules improved). Your own pictures in
        refs/custom are never replaced."""
        own = find_ref(root, cid, key)
        if own is None:
            return True
        if own.parent == custom_ref_dir(root):
            return False
        if redo_characters:
            return True
        old = drawn.get(cid)
        if old is None:                  # portraits from before this check were drawn with weak prompts
            return True
        return old != _phash(char_prompt(cid))

    char_jobs = [{"id": cid, "name": by_id[cid].get("name", cid), "model": model,
                  "prompt": char_prompt(cid), "hash": _phash(char_prompt(cid)),
                  "size": SDXL_REF_SIZE,
                  "negative": sdxl_negative("implied", model, [by_id[cid]]),
                  "out": ref_dir(root, key) / f"{cid}.png",
                  "seed": zlib.crc32(f"ref:{cid}".encode()) & 0x7FFFFFFF}
                 for cid in used if needs_portrait(cid)]
    panel_jobs = []
    for p in panels:
        out = out_dir / f"{int(p['id']):04d}.png"
        if out.exists() and not redo:
            continue
        seed = seeds.get(str(p["id"]), base_seed(ep_dir.name, p["id"]))
        if redo and out.exists():
            seed = (seed + 1_000_003) & 0x7FFFFFFF      # a new variation
        if is_empty_panel(p):                           # nothing to draw (scene breaks the 콘티 left empty)
            continue
        if p.get("prompt_override"):
            prompt = final_prompt(p)
        else:
            prompt = sdxl_prompt_parts(p, by_id, data.get("locations", {}), style, data.get("violence"),
                                       tag_style, quality_first)
            if anima:                                   # no 75-token limit: keep every piece
                n = len(on_screen(p, by_id)[:MAX_REFS])
                if n >= 2:                              # otherwise it likes to draw one picture per person
                    prompt.insert(3, (f"all {n} people together in one shared scene, a single picture", 96))
                prompt = ", ".join(s for s, _ in prompt if s)
        w, h = shot_size(model, p.get("shot", "medium"))
        panel_jobs.append({"id": p["id"], "prompt": prompt, "model": model, "out": out, "seed": seed,
                           "negative": sdxl_negative(data.get("violence"), model, on_screen(p, by_id)),
                           "width": w, "height": h,
                           # Anima has no face adapter: its pictures don't use the portraits
                           "refs": [] if anima else [c["id"] for c in on_screen(p, by_id)[:MAX_REFS]]})
    return char_jobs, panel_jobs


# ------------------------------------------------------------------ drawing

_SKIP_FILES = ("guided", "fp8", "nf4", "int8", "lora", "vae", "pruned", "ema")


def pick_checkpoint(files: list[tuple[str, int]]) -> str | None:
    """The main .safetensors of a one-file repo: top level, not a variant, the largest."""
    cands = [(n, s or 0) for n, s in files
             if n.endswith(".safetensors") and "/" not in n and not any(k in n.lower() for k in _SKIP_FILES)]
    return max(cands, key=lambda x: x[1])[0] if cands else None


def single_file_checkpoint(repo: str) -> str:
    """Download (once) and return the path of a repo's single checkpoint file."""
    from huggingface_hub import HfApi, hf_hub_download
    info = HfApi().model_info(repo, files_metadata=True)
    name = pick_checkpoint([(s.rfilename, getattr(s, "size", 0)) for s in info.siblings])
    if not name:
        raise OSError(f"no checkpoint .safetensors found in {repo}")
    return hf_hub_download(repo, name)


def ip_stop_callback(pipe, cfg: dict, off):
    """The face model was trained on photos: left on for every step it fries the
    colors of anime checkpoints. With cfg['ip_end'] (0-1) it shapes the face in
    the first part of the steps and the checkpoint finishes alone."""
    end = cfg.get("ip_end")
    if off is None or not end or end >= 1:
        return None
    stop_at = max(1, int(cfg["steps"] * end))

    def cb(p, step, timestep, kwargs):
        if step + 1 == stop_at:
            pipe.set_ip_adapter_scale(off)
        return kwargs
    return cb


class SDXLRenderer:
    """SDXL checkpoint + IP-Adapter Plus Face (one face per character,
    each placed in its own vertical strip of the picture)."""

    def __init__(self, key: str, offload: bool = False, log: Callable[[str], None] = print):
        self.cfg = dict(SDXL_MODELS[key])
        self.key, self.offload, self.log, self.pipe = key, offload, log, None

    def load(self):
        if self.pipe is not None:
            return
        import torch
        from diffusers import (DPMSolverMultistepScheduler, EulerAncestralDiscreteScheduler,
                               StableDiffusionXLPipeline)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU not available - check the NVIDIA driver / PyTorch CUDA install")
        repo = self.cfg["repo"]
        self.log(f"loading {repo} + IP-Adapter on {torch.cuda.get_device_name(0)} "
                 f"(first time downloads ~10 GB) ...")
        t = time.time()
        pipe = None
        if not self.cfg.get("single_file"):
            for kw in ({"variant": "fp16"}, {}):
                try:
                    pipe = StableDiffusionXLPipeline.from_pretrained(repo, torch_dtype=torch.float16,
                                                                     use_safetensors=True, **kw)
                    break
                except (OSError, ValueError, EnvironmentError):
                    continue
        if pipe is None:                                # one-file checkpoint (Illustrious) or no diffusers folders
            pipe = StableDiffusionXLPipeline.from_single_file(single_file_checkpoint(repo),
                                                              torch_dtype=torch.float16)
        if self.cfg["scheduler"] == "euler_a":
            pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
        else:
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                pipe.scheduler.config, use_karras_sigmas=True, algorithm_type="sde-dpmsolver++")
        repo_ip, sub, weight, enc = IP_ADAPTER
        pipe.load_ip_adapter(repo_ip, subfolder=sub, weight_name=weight, image_encoder_folder=enc)
        if self.offload:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")
        pipe.set_progress_bar_config(disable=True)
        self.pipe, self.torch = pipe, torch
        self.log(f"model ready ({time.time() - t:.0f}s)")

    def count_tokens(self, text: str) -> int:
        return len(self.pipe.tokenizer(text).input_ids)

    def long_embeds(self, prompt: str, negative: str) -> dict:
        """Prompt embeddings without the 75-token cut: each comma-packed piece is
        encoded by both text encoders and the pieces are joined. Positive and
        negative get the same number of pieces (empty ones pad the shorter)."""
        pos = pack_chunks(prompt, self.count_tokens)
        neg = pack_chunks(negative, self.count_tokens)
        n = max(len(pos), len(neg))
        pos += [""] * (n - len(pos))
        neg += [""] * (n - len(neg))
        device = getattr(self.pipe, "_execution_device", None)

        def enc(texts):
            embeds, pooled = [], None
            for text in texts:
                pe, _, pp, _ = self.pipe.encode_prompt(prompt=text, device=device,
                                                       do_classifier_free_guidance=False)
                embeds.append(pe)
                pooled = pp if pooled is None else pooled       # pooled from the first piece
            return self.torch.cat(embeds, dim=1), pooled

        pe, pp = enc(pos)
        ne, npp = enc(neg)
        return {"prompt_embeds": pe, "pooled_prompt_embeds": pp,
                "negative_prompt_embeds": ne, "negative_pooled_prompt_embeds": npp}

    def draw(self, prompt, refs: list, width: int, height: int, seed: int):
        from PIL import Image
        self.load()
        if not isinstance(prompt, str):
            prompt = fit_prompt(prompt, self.count_tokens, SDXL_LONG_TOKENS)
        gen = self.torch.Generator(device="cpu").manual_seed(int(seed))
        negative = getattr(self, "negative", None) or SDXL_NEGATIVE
        kw = dict(width=width, height=height,
                  num_inference_steps=self.cfg["steps"], guidance_scale=self.cfg["cfg"], generator=gen,
                  **self.long_embeds(prompt, negative))
        faces = [face_crop(r) for r in refs]
        scale = self.cfg.get("ip_scale", 0.6)
        if not faces:                                   # adapter loaded: feed it nothing that matters
            self.pipe.set_ip_adapter_scale(0.0)
            kw["ip_adapter_image"] = Image.new("RGB", (224, 224), (128, 128, 128))
            off = None
        elif len(faces) == 1:
            self.pipe.set_ip_adapter_scale(scale)
            kw["ip_adapter_image"] = faces[0]
            off = 0.0
        else:
            from diffusers.image_processor import IPAdapterMaskProcessor
            masks = IPAdapterMaskProcessor().preprocess(side_masks(len(faces), width, height),
                                                        height=height, width=width)
            masks = [masks.reshape(1, masks.shape[0], masks.shape[2], masks.shape[3])]
            self.pipe.set_ip_adapter_scale([[scale - 0.05] * len(faces)])
            kw["ip_adapter_image"] = [faces]
            kw["cross_attention_kwargs"] = {"ip_adapter_masks": masks}
            off = [[0.0] * len(faces)]
        cb = ip_stop_callback(self.pipe, self.cfg, off)
        if cb:
            kw["callback_on_step_end"] = cb
        return self.pipe(**kw).images[0]

    def close(self):
        self.pipe = None
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass


class AnimaRenderer:
    """Anima through diffusers' modular pipeline (official diffusers repo).
    Text only: no face references; negative prompt + CFG supported."""

    def __init__(self, key: str = "anima", offload: bool = False, log: Callable[[str], None] = print):
        self.cfg = dict(ANIMA)
        self.key, self.offload, self.log, self.pipe = key, offload, log, None
        self.negative = None

    def load(self):
        if self.pipe is not None:
            return
        import torch
        from diffusers import ModularPipeline
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU not available - check the NVIDIA driver / PyTorch CUDA install")
        try:
            import torchvision  # noqa: F401  (Anima's transformer uses it)
        except ImportError:
            raise RuntimeError("Anima에 필요한 torchvision이 없어요 -> Install.bat을 다시 실행하세요")
        repo = self.cfg["repo"]
        self.log(f"loading {repo} on {torch.cuda.get_device_name(0)} (first time downloads ~6 GB) ...")
        t = time.time()
        try:
            pipe = ModularPipeline.from_pretrained(repo)
        except Exception as e:                          # build the blocks locally, specs from the repo
            self.log(f"  ModularPipeline.from_pretrained failed ({e}); trying AnimaAutoBlocks")
            from diffusers.modular_pipelines.anima.modular_blocks_anima import AnimaAutoBlocks
            pipe = AnimaAutoBlocks().init_pipeline(repo)
        pipe.load_components(dtype=torch.bfloat16)
        if self.offload:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")
        self._set_cfg(pipe, self.cfg["cfg"])
        try:
            pipe.set_progress_bar_config(disable=True)
        except Exception:
            pass
        self.pipe, self.torch = pipe, torch
        self.log(f"model ready ({time.time() - t:.0f}s)")

    @staticmethod
    def _set_cfg(pipe, scale: float) -> None:
        guider = getattr(pipe, "guider", None)
        if guider is not None and hasattr(guider, "new"):
            pipe.update_components(guider=guider.new(guidance_scale=scale))

    def draw(self, prompt, refs: list, width: int, height: int, seed: int):
        self.load()
        if not isinstance(prompt, str):
            prompt = ", ".join(s for s, _ in prompt if s)
        out = self.pipe(prompt=prompt, negative_prompt=self.negative or self.cfg["negative"],
                        width=int(width) // 16 * 16, height=int(height) // 16 * 16,
                        num_inference_steps=self.cfg["steps"],
                        generator=self.torch.Generator("cpu").manual_seed(int(seed)), output="images")
        return out[0] if isinstance(out, (list, tuple)) else out

    def close(self):
        self.pipe = None
        try:
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass


class MultiRenderer:
    """Hands out the checkpoint for a style; only one is kept on the GPU at a time."""

    def __init__(self, offload: bool = False, steps: int | None = None, log: Callable[[str], None] = print):
        self.offload, self.steps = offload, steps
        self.log, self.current, self.name = log, None, None

    def for_model(self, model: str):
        if model != self.name:
            if self.current is not None and hasattr(self.current, "close"):
                self.current.close()
            if engine_of(model) == "anima":
                self.current = AnimaRenderer(model, offload=self.offload, log=self.log)
            else:
                self.current = SDXLRenderer(model, offload=self.offload, log=self.log)
            if self.steps:
                self.current.cfg = dict(self.current.cfg, steps=self.steps)
            self.name = model
        return self.current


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


def _load(panels_path: Path, root: Path, style: str | None = None, violence: str | None = None) -> dict:
    data = load_json(panels_path)
    series = load_json(root / "characters" / "characters.json")
    if series:                                    # edited series sheet wins
        merged = {c["id"]: c for c in data["characters"]}
        merged.update({c["id"]: c for c in series})
        data["characters"] = list(merged.values())
    if style:
        data["style"] = resolve_style(style)
    if violence:
        data["violence"] = violence
    rebuild_prompts(data)                         # latest sheets + prompt rules (overrides kept)
    return data


def set_episode_style(panels_path: Path, style: str | None, violence: str | None = None) -> str:
    """Make a style (and violence mode) the episode's own."""
    raw = load_json(panels_path)
    if style:
        raw["style"] = resolve_style(style)
    if violence:
        raw["violence"] = violence
    rebuild_prompts(raw)
    save_json(panels_path, raw)
    return style_key(raw["style"])


def _engine(renderer, job, key):
    if hasattr(renderer, "for_model"):
        return renderer.for_model(job.get("model") or checkpoint_for(key))
    return renderer


def _draw_jobs(char_jobs, panel_jobs, renderer, root, key, log, seeds=None, seeds_path=None) -> dict:
    from PIL import Image
    stats = {"characters": 0, "panels": 0, "seconds": 0.0}
    t0 = time.time()

    if char_jobs:
        log(f"[2] character portraits: {len(char_jobs)}")
    for i, j in enumerate(char_jobs, 1):
        t = time.time()
        eng = _engine(renderer, j, key)
        eng.negative = j.get("negative")
        img = eng.draw(j["prompt"], [], *j["size"], j["seed"])
        _save(img, j["out"])
        if j.get("hash"):
            log_path = j["out"].parent / PROMPT_LOG
            drawn = load_json(log_path, {})
            drawn[j["id"]] = j["hash"]
            save_json(log_path, drawn)
        stats["characters"] += 1
        log(f"  {i}/{len(char_jobs)} {j['name']} -> {j['out'].name} ({time.time() - t:.1f}s)")

    if panel_jobs:
        log(f"[3] panels: {len(panel_jobs)}")
    for i, j in enumerate(panel_jobs, 1):
        t = time.time()
        refs = []
        for cid in j["refs"]:
            rp = find_ref(root, cid, key)
            if rp:
                with Image.open(rp) as im:
                    refs.append(prepare_ref(im))
        eng = _engine(renderer, j, key)
        eng.negative = j.get("negative")
        img = eng.draw(j["prompt"], refs, j["width"], j["height"], j["seed"])
        _save(img, j["out"])
        if seeds_path is not None:
            seeds[str(j["id"])] = j["seed"]
            save_json(seeds_path, seeds)
        stats["panels"] += 1
        log(f"  {i}/{len(panel_jobs)} panel #{j['id']} ({time.time() - t:.1f}s)")
    stats["seconds"] = round(time.time() - t0, 1)
    return stats


def run(panels_path: Path, renderer, root: Path, selection: set[int] | None = None,
        redo: bool = False, characters_only: bool = False, log: Callable[[str], None] = print,
        style: str | None = None, violence: str | None = None, redo_characters: bool = False) -> dict:
    data = _load(panels_path, root, style, violence)
    key = style_key(data["style"])
    ep_dir = panels_path.parent
    migrate_legacy(root, ep_dir, log=log)
    m = model_info(checkpoint_for(key))
    log(f"style: {STYLE_LABELS.get(key, key)} ({key}) - {m['repo']}, {m['license']}")
    seeds_path = image_dir(ep_dir, key) / "seeds.json"
    seeds = load_json(seeds_path, {})
    char_jobs, panel_jobs = plan(data, ep_dir, root, selection, redo, seeds, key,
                                 redo_characters=redo_characters)
    empty = [p["id"] for p in data["panels"] if is_empty_panel(p) and (selection is None or p["id"] in selection)]
    if empty:
        log(f"empty panels skipped (no action, nobody in them): {', '.join(map(str, empty))} - "
            "fix them in 콘티 고치기 or add a prompt_override")
    if char_jobs and not characters_only:
        changed = {j["id"] for j in char_jobs if find_ref(root, j["id"], key)}
        if changed:
            log("portraits redrawn for: " + ", ".join(sorted(changed)) +
                " - panels drawn before with them may look different; redraw those if needed")
    if characters_only:
        panel_jobs = []
    stats = _draw_jobs(char_jobs, panel_jobs, renderer, root, key, log, seeds, seeds_path)
    if not char_jobs and not panel_jobs:
        log("nothing to draw - all images exist (use --redo to draw again)")
    return stats


# ------------------------------------------------------------------ style test

def pick_test_panels(data: dict, n: int = 3) -> list[int]:
    """A fair sample: a close-up with one person, a panel with two people, a wide shot."""
    P = data["panels"]
    picks = []
    def first(cond):
        for p in P:
            if p["id"] not in picks and cond(p):
                picks.append(p["id"])
                return
    first(lambda p: p.get("shot") in ("close-up", "extreme close-up") and len(p.get("characters", [])) == 1)
    first(lambda p: len(p.get("characters", [])) == 2)
    first(lambda p: p.get("shot") in ("wide", "establishing"))
    for p in P:
        if len(picks) >= n:
            break
        if p["id"] not in picks and p.get("characters"):
            picks.append(p["id"])
    return picks[:n]


def style_test(panels_path: Path, renderer, root: Path, ids: list[int] | None = None,
               styles: list[str] | None = None, log: Callable[[str], None] = print) -> Path:
    """Draw the same panels in several styles and write a comparison page."""
    base = _load(panels_path, root)
    ep_dir = panels_path.parent
    migrate_legacy(root, ep_dir, log=log)
    ids = ids or pick_test_panels(base)
    styles = styles or list(STYLE_PRESETS)
    log(f"style test: panels {ids} in {len(styles)} styles")
    seeds = load_json(image_dir(ep_dir, style_key(base["style"])) / "seeds.json", {})
    for si, st in enumerate(styles, 1):
        data = _load(panels_path, root, st)
        key = style_key(data["style"])
        log(f"[{si}/{len(styles)}] {STYLE_LABELS.get(key, key)}")
        out_dir = ep_dir / "images" / "_styletest" / key
        for i in ids:                                   # a comparison is always drawn fresh
            (out_dir / f"{i:04d}.png").unlink(missing_ok=True)
        try:
            char_jobs, panel_jobs = plan(data, ep_dir, root, set(ids), False, dict(seeds), key, out_dir)
            _draw_jobs(char_jobs, panel_jobs, renderer, root, key, log)
        except Exception as e:
            import traceback
            log(f"  skipped {key}: {e}")
            log(traceback.format_exc())
    page = write_style_page(ep_dir, root, ids, styles)
    log(f"comparison -> {page}")
    return page


def write_style_page(ep_dir: Path, root: Path, ids: list[int], styles: list[str]) -> Path:
    import html
    rows = []
    for st in styles:
        key = style_key(resolve_style(st))
        cells = "".join(
            f'<img src="images/_styletest/{key}/{i:04d}.png?v={int(time.time())}" alt="#{i}">' for i in ids)
        rows.append(f'<section><h2>{html.escape(STYLE_LABELS.get(key, key))} <code>{key}</code></h2>'
                    f'<div class="row">{cells}</div></section>')
    page = ep_dir / "style-test.html"
    page.write_text(f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>그림체 비교</title>
<style>
body {{ margin:0; background:#16181c; color:#e6e3dd; font:15px/1.5 "Malgun Gothic",system-ui,sans-serif; }}
main {{ max-width:1400px; margin:0 auto; padding:20px 16px 60px; }}
h1 {{ font-size:20px; }} h2 {{ font-size:16px; margin:22px 0 8px; color:#c9a46a; }}
code {{ color:#9a968e; font-size:12px; }}
.row {{ display:grid; grid-template-columns:repeat({len(ids)}, 1fr); gap:8px; }}
.row img {{ width:100%; height:auto; border:1px solid #3a3f48; background:#2a2e35; }}
p {{ color:#9a968e; }}
</style></head><body><main>
<h1>그림체 비교 — 컷 {", ".join(f"#{i}" for i in ids)}</h1>
<p>마음에 드는 그림체를 앱의 '그림체'에서 고르고 그림 그리기를 누르면, 그 그림체로 인물 초상화부터 다시 그려요.</p>
{"".join(rows)}
</main></body></html>""", encoding="utf-8")
    return page


# ------------------------------------------------------------------ models on disk

OLD_REPOS = ("black-forest-labs/FLUX.2-klein-4B", "black-forest-labs/FLUX.2-klein-9B",   # removed engines
             "black-forest-labs/flux-3-image-klein", "black-forest-labs/flux-3-image-klein-pup",
             "Laxhar/noobai-XL-1.1", "SG161222/RealVisXL_V5.0")


def remove_old_models(log: Callable[[str], None] = print) -> float:
    """Delete the FLUX.2 [klein] weights from the Hugging Face cache.
    Returns the GB freed."""
    import shutil
    from huggingface_hub import scan_cache_dir
    try:
        cache = scan_cache_dir()
    except Exception:                    # no cache folder yet
        return 0.0
    freed = 0.0
    for repo in cache.repos:
        if repo.repo_id in OLD_REPOS:
            shutil.rmtree(repo.repo_path, ignore_errors=True)
            freed += repo.size_on_disk / 1e9
            log(f"deleted {repo.repo_id} ({repo.size_on_disk / 1e9:.1f} GB)")
    return freed


def download_models(log: Callable[[str], None] = print) -> None:
    """Fetch the main SDXL checkpoints (fp16) and the IP-Adapter face model once.
    Trial styles download the first time they draw. One model failing does not
    stop the others (the face model above all)."""
    from diffusers import DiffusionPipeline
    from huggingface_hub import hf_hub_download
    failed = []
    for key, m in SDXL_MODELS.items():
        if m.get("trial") or m.get("single_file"):
            continue
        log(f"{STYLE_LABELS.get(key, key)}: {m['repo']} ...")
        try:
            try:
                DiffusionPipeline.download(m["repo"], variant="fp16", use_safetensors=True)
            except (OSError, ValueError):
                DiffusionPipeline.download(m["repo"], use_safetensors=True)
        except Exception as e:
            log(f"  failed: {e}")
            failed.append(key)
    repo, sub, weight, enc = IP_ADAPTER
    log(f"IP-Adapter: {repo} ...")
    hf_hub_download(repo, weight, subfolder=sub)
    for f in ("config.json", "model.safetensors"):
        hf_hub_download(repo, f, subfolder=enc)
    if failed:
        raise RuntimeError("not downloaded: " + ", ".join(failed))
    log("models ready")


# ------------------------------------------------------------------ cli

def missing_packages() -> list[str]:
    """Image-engine packages that are not installed in this Python."""
    import importlib.util
    need = {"torch": "torch", "diffusers": "diffusers", "transformers": "transformers",
            "accelerate": "accelerate", "PIL": "Pillow"}
    return [pkg for mod, pkg in need.items() if importlib.util.find_spec(mod) is None]


LOG_NAME = "render.log"         # outputs/render.log: the last runs' output, errors with tracebacks


_PROGRESS = re.compile(r"\d+%\|.*\| *\d+/\d+ \[|[\d.]+(?:it/s|s/it)\]")


class _Tee:
    """Write to the console (the app's log box) and to outputs/render.log."""

    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, s):
        try:
            self.stream.write(s)
        except Exception:
            pass
        if not _PROGRESS.search(s):                 # progress bars stay out of the file
            try:
                self.file.write(s)
                self.file.flush()
            except Exception:
                pass
        return len(s)

    def flush(self):
        for f in (self.stream, self.file):
            try:
                f.flush()
            except Exception:
                pass

    def __getattr__(self, name):
        return getattr(self.stream, name)


def open_log(root: Path, argv: list[str]):
    """Start outputs/render.log (kept under ~1 MB) and mirror stdout/stderr into it."""
    try:
        path = root / "outputs" / LOG_NAME
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > 1_000_000:
            path.replace(path.with_suffix(".old.log"))
        f = open(path, "a", encoding="utf-8")
        f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  webtoon-render {' '.join(argv)}\n")
        sys.stdout = _Tee(sys.stdout, f)
        sys.stderr = _Tee(sys.stderr, f)
        return f
    except Exception:
        return None


def main(argv=None) -> int:
    missing = missing_packages()
    if missing:
        print("그림 엔진이 아직 설치되지 않았어요 (없음: " + ", ".join(missing) + ").")
        print("-> 프로젝트 폴더의 Install.bat을 다시 실행하세요. 그림 엔진(약 3GB)과 그림 모델(약 17GB)을 받아요.")
        print("   다 끝나면 앱을 껐다 켜고 다시 '그림 그리기'를 누르세요.")
        return 3
    ap = argparse.ArgumentParser(prog="webtoon-render", description="Draw character portraits and panels")
    ap.add_argument("panels", help="outputs/<episode>/panels.json")
    ap.add_argument("--panels", dest="selection", default=None, help="only these panels, e.g. 3,7-9")
    ap.add_argument("--redo", action="store_true", help="draw selected panels again (new variation)")
    ap.add_argument("--characters-only", action="store_true", help="only make missing character portraits")
    ap.add_argument("--redo-characters", action="store_true",
                    help="draw this style's character portraits again (your own pictures are kept)")
    ap.add_argument("--style", default=None,
                    help="art style preset (" + ", ".join(STYLE_PRESETS) + ") or your own sentence")
    ap.add_argument("--violence", choices=VIOLENCE_MODES, default=None,
                    help="implied: no gore in the picture; direct: realistic injuries")
    ap.add_argument("--set-style", action="store_true",
                    help="also save --style / --violence as the episode's own")
    ap.add_argument("--style-test", nargs="?", const="auto", default=None, metavar="PANELS",
                    help="draw these panels (default: 3 picked automatically) in every style and compare")
    ap.add_argument("--styles", default=None, help="styles for --style-test, comma-separated")
    ap.add_argument("--steps", type=int, default=None, help="sampling steps (default 28)")
    ap.add_argument("--offload", action="store_true",
                    help="move model parts to RAM between uses (slower; for cards under 12 GB)")
    ap.add_argument("--root", default=str(gpu.PROJECT_ROOT))
    if argv is None:
        argv = sys.argv[1:]
    root_arg = argv[argv.index("--root") + 1] if "--root" in argv[:-1] else str(gpu.PROJECT_ROOT)
    log_file = open_log(Path(root_arg), argv)
    try:
        return _main(ap, argv)
    finally:
        if log_file:
            sys.stdout, sys.stderr = sys.stdout.stream, sys.stderr.stream
            log_file.close()


def _main(ap, argv) -> int:
    if "--download" in argv:                 # installer: models only, no episode needed
        try:
            freed = remove_old_models()
            if freed:
                print(f"old FLUX.2 [klein] model removed: {freed:.1f} GB freed")
            download_models()
        except Exception as e:
            print(f"error: {e}")
            return 1
        return 0
    args = ap.parse_args(argv)

    cfg = gpu.load_config()
    img_gpu = (cfg.get("image_gpu") or {}).get("uuid")
    if img_gpu and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = img_gpu        # must happen before torch loads
        print(f"GPU: {cfg['image_gpu']['name']}")
    if gpu.image_shares_llm_gpu(cfg):
        from . import ollama_ctl
        if ollama_ctl.unload_all():                         # same card as the LLM: free its VRAM first
            print("unloaded the LLM from this GPU to make room for drawing")

    try:
        selection = parse_selection(args.selection)
    except ValueError as e:
        print(e)
        return 2
    panels_path = Path(args.panels)
    root = Path(args.root)
    renderer = MultiRenderer(offload=args.offload, steps=args.steps)
    try:
        if args.style_test is not None:
            ids = None if args.style_test == "auto" else sorted(parse_selection(args.style_test) or [])
            styles = [s.strip() for s in args.styles.split(",")] if args.styles else None
            style_test(panels_path, renderer, root, ids, styles)
            return 0
        if (args.style or args.violence) and args.set_style:
            print(f"episode style -> {set_episode_style(panels_path, args.style, args.violence)}")
            args.style = args.violence = None
        stats = run(panels_path, renderer, root, selection, args.redo, args.characters_only,
                    style=args.style, violence=args.violence, redo_characters=args.redo_characters)
    except KeyboardInterrupt:
        print("\nstopped - run again to continue")
        return 1
    except Exception as e:
        import traceback
        traceback.print_exc()                       # full detail for outputs/render.log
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
