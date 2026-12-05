"""[1] Novel text -> panel list (JSON).

Default setup: anti-war webtoon in comic / webtoon art (--style sdxl_anime,
--violence implied).

Feed in raw novel text. A local LLM running on your own PC (Ollama by
default, or LM Studio / llama.cpp via an OpenAI-compatible endpoint) adapts it
into webtoon panels: shot type, characters, location, action, emotion,
narration, dialogue.

Consistency is enforced in code, not left to the LLM:
  * characters/characters.json  - one fixed appearance per character
  * characters/locations.json   - one fixed description per place
Image prompts are composed from those sheets, so a character or a place is
described the same way in every panel. panel["characters"] is also the order
of faces for the image stage (face 1 on the left, face 2 to its right, ...).

The output is saved after every chunk. If the run stops (crash, LLM error,
Ctrl+C), run the same command again and it resumes where it stopped.

Usage:
    webtoon-story novel.txt -o outputs/ep01/panels.json
    webtoon-story outputs/ep01/panels.json --rebuild     # after editing
    webtoon-story novel.txt --backend openai --base-url http://localhost:1234/v1 --model <name>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

DEFAULT_MODEL = "gemma3:12b"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OPENAI_URL = "http://localhost:1234/v1"  # LM Studio
DEFAULT_CTX = 8192          # Ollama context window (its own default is too small)
STYLE_PRESETS = {
    # each style is one image model; the text is its short style tags (the first one is the default)
    "anima": "masterpiece, best quality, score_7, safe, newest, anime screencap, anime coloring",
    "sdxl_anime": "masterpiece, high score, great score, absurdres, manhwa style, clean lineart, cel shading",
}
STYLE_LABELS = {
    "anima": "Anima (기본, 라이선스 확인)",
    "sdxl_anime": "애니/웹툰 (Animagine XL 4.0, 얼굴 고정)",
}
# Styles of the removed FLUX.2 [klein] engine (v0.8.3 and earlier) -> the
# closest SDXL style, so old episodes and commands keep working.
LEGACY_STYLES = {
    # every old style now opens as 애니/웹툰 (photoreal sdxl_real was removed in v0.10.3)
    "realistic": "sdxl_anime", "photo": "sdxl_anime", "noir": "sdxl_anime", "graphic_novel": "sdxl_anime",
    "painterly": "sdxl_anime", "webtoon": "sdxl_anime", "manhwa": "sdxl_anime",
    "real": "sdxl_anime", "anime": "sdxl_anime", "sdxl_real": "sdxl_anime",
    "flux3": "sdxl_anime",                    # FLUX 3 Klein trial style (v0.9.0), removed in v0.9.1
    "sdxl_noobai": "sdxl_anime",              # NoobAI trial style (v0.10.0), removed in v0.10.1
    "sdxl_illustrious": "anima",              # Illustrious trial style (v0.10.0), removed in v0.10.8
}
_LEGACY_TEXT = {      # how episodes saved those styles
    "Cinematic semi-realistic illustration": "sdxl_anime", "Korean webtoon style": "sdxl_anime",
    "Modern Korean action manhwa art": "sdxl_anime", "Black and white ink comic art": "sdxl_anime",
    "Western graphic novel art": "sdxl_anime", "Digital painting with visible brush strokes": "sdxl_anime",
    "Photorealistic cinematic film still": "sdxl_anime",
    "masterpiece, best quality, newest, absurdres, highres, safe": "sdxl_anime",   # v0.10.0 NoobAI
    "cinematic film still, photorealistic": "sdxl_anime",    # v0.8.4-v0.10.2 sdxl_real
    "masterpiece, best quality, score_7, safe, newest, anime coloring": "anima",   # v0.10.0-v0.10.5 anima
    "masterpiece, best quality, amazing quality, very aesthetic": "anima",          # v0.10.0-v0.10.7 Illustrious
}
DEFAULT_STYLE_KEY = "anima"               # anime art; follows the scene best (v0.10.8)
DEFAULT_STYLE = STYLE_PRESETS[DEFAULT_STYLE_KEY]
# Two-GPU setup (Gemma and the image model on different cards): set this
# environment variable to 1 once, and the LLM stays loaded after a run.
SEPARATE_GPUS_ENV = "WEBTOON_SEPARATE_GPUS"
VIOLENCE_MODES = ["implied", "direct"]
DEFAULT_VIOLENCE = "implied"
CHUNK_CHARS = 2500          # novel characters per LLM call
MAX_LINES_PER_PANEL = 2
MAX_REFS = 4               # faces per panel (one IP-Adapter face strip each)

SHOT_TYPES = ["extreme close-up", "close-up", "medium", "full body", "wide", "establishing"]
_SHOT_KEYS = {re.sub(r"[\s_-]", "", s): s for s in SHOT_TYPES}

LLMFn = Callable[[str, str], str]  # (system, user) -> reply text


class LLMError(RuntimeError):
    """The local LLM server could not be reached or returned an error."""


# --------------------------------------------------------------------------- LLM

def _post(url: str, payload: dict, timeout: float = 900) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:300]
        hint = ""
        if e.code == 404 and "not found" in detail:
            hint = f"  -> run: ollama pull {payload.get('model', '')}"
        raise LLMError(f"HTTP {e.code} from {url}: {detail}{hint}") from e
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        reason = getattr(e, "reason", e)
        raise LLMError(f"cannot reach {url} - is Ollama / LM Studio running? ({reason})") from e


def make_ollama_llm(base_url: str, model: str, temperature: float = 0.4,
                    num_ctx: int = DEFAULT_CTX) -> LLMFn:
    """Ollama native API: lets us set the context size and force JSON output."""
    url = base_url.rstrip("/") + "/api/chat"

    def call(system: str, user: str) -> str:
        data = _post(url, {
            "model": model,
            "stream": False,
            "format": "json",
            "options": {"temperature": temperature, "num_ctx": num_ctx},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        })
        return data["message"]["content"]

    return call


def make_openai_llm(base_url: str, model: str, temperature: float = 0.4) -> LLMFn:
    """Any OpenAI-compatible local server (LM Studio, llama.cpp server, ...)."""
    url = base_url.rstrip("/") + "/chat/completions"

    def call(system: str, user: str) -> str:
        data = _post(url, {
            "model": model,
            "temperature": temperature,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        })
        return data["choices"][0]["message"]["content"]

    return call


def unload_ollama(base_url: str, model: str) -> None:
    """Free the LLM's VRAM so the image models get the whole GPU."""
    try:
        _post(base_url.rstrip("/") + "/api/generate", {"model": model, "keep_alive": 0}, timeout=60)
    except LLMError:
        pass


def parse_json(text: str):
    """Pull the JSON value out of an LLM reply (tolerates ``` fences and chatter)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"```(?:json)?", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    starts = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if not starts:
        raise ValueError("no JSON found in LLM reply")
    end = max(text.rfind("}"), text.rfind("]"))
    return json.loads(text[min(starts):end + 1])


def ask_json(llm: LLMFn, system: str, user: str, retries: int = 2):
    last_err = None
    for _ in range(retries + 1):
        try:
            return parse_json(llm(system, user))
        except (ValueError, json.JSONDecodeError) as e:
            last_err = e
            if "previous reply was not valid JSON" not in user:
                user += "\n\nYour previous reply was not valid JSON. Reply with one JSON object only."
    raise RuntimeError(f"LLM did not return valid JSON: {last_err}")


# ------------------------------------------------------------------------- text

def read_text_file(path: str | Path) -> str:
    """Read a novel file: UTF-8 (with or without BOM) or Korean Windows CP949."""
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp949"):
        try:
            return raw.decode(enc).replace("\r\n", "\n").replace("\r", "\n")
        except UnicodeDecodeError:
            continue
    raise ValueError(f"{path}: unknown text encoding (save it as UTF-8)")


_SENTENCE_END = re.compile(r"(?<=[.!?…。\"'”’])\s+")


def _pieces(text: str, size: int):
    """Paragraphs; paragraphs longer than `size` are cut at sentence ends."""
    for para in re.split(r"\n+", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= size:
            yield para
            continue
        for sent in _SENTENCE_END.split(para):
            while len(sent) > size:          # no sentence boundary at all
                yield sent[:size]
                sent = sent[size:]
            if sent.strip():
                yield sent.strip()


def chunk_text(text: str, size: int = CHUNK_CHARS) -> list[str]:
    """Group paragraphs into chunks of at most `size` characters."""
    chunks, cur = [], ""
    for p in _pieces(text, size):
        if cur and len(cur) + 1 + len(p) > size:
            chunks.append(cur)
            cur = ""
        cur = f"{cur}\n{p}" if cur else p
    if cur:
        chunks.append(cur)
    return chunks


# ---------------------------------------------------------------- helpers

def _as_list(v) -> list:
    if v is None or v == "":
        return []
    return v if isinstance(v, list) else [v]


def _s(v) -> str:
    return v.strip() if isinstance(v, str) else ""


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", s.lower()).strip("_")


def _unique(items: list) -> list:
    seen, out = set(), []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


# ------------------------------------------------------------------- characters

_NAME_JUNK = re.compile(r"[\s_\-.'’`·ㆍ]+")
_HANGUL = re.compile(r"[가-힣]")


def norm_name(s) -> str:
    """'Do-yoon', 'do_yoon', 'Do Yoon' -> 'doyoon'."""
    return _NAME_JUNK.sub("", s.lower()) if isinstance(s, str) else ""


def _name_keys(c: dict) -> list[str]:
    """Full keys for a character: id, name, aliases (normalized)."""
    keys = [c["id"], c.get("name", "")] + _as_list(c.get("aliases"))
    return [k for k in (norm_name(x) for x in keys) if k]


def _name_tokens(c: dict) -> list[str]:
    """Partial keys: words of the name and id parts ('마커스 렌' -> '렌',
    'marcus_ren' -> 'ren'). Hangul words of any length, Latin words >= 3."""
    words = []
    for src in [c.get("name", "")] + _as_list(c.get("aliases")):
        if isinstance(src, str):
            words += src.split()
    words += re.split(r"[_\-]+", c["id"])
    out = []
    for w in words:
        k = norm_name(w)
        if k and (_HANGUL.search(k) or len(k) >= 3):
            out.append(k)
    return out


def char_lookup(characters: list[dict]) -> dict[str, str]:
    """Map normalized id / name / alias (and unambiguous name words) -> id."""
    lk: dict[str, str] = {}
    for c in characters:
        for k in _name_keys(c):
            lk.setdefault(k, c["id"])
    token_owner: dict[str, set] = {}
    for c in characters:
        for k in _name_tokens(c):
            token_owner.setdefault(k, set()).add(c["id"])
    for k, owners in token_owner.items():
        if len(owners) == 1 and k not in lk:
            lk[k] = next(iter(owners))
    return lk


def resolve_name(x, lookup: dict[str, str]) -> str | None:
    return lookup.get(norm_name(x)) if isinstance(x, str) else None


def find_mentions(text: str, lookup: dict[str, str]) -> list[str]:
    """Character ids whose name/alias/id appears in a (mostly English) text:
    'Han Do-yoon stands' -> do_yoon, "렌's face" -> marcus_ren."""
    if not text:
        return []
    flat = re.sub(r"[\-_.'’`·]", "", text.lower())     # "do-yoon's" -> "doyoons"
    solid = re.sub(r"\s+", "", flat)                   # "do yoon" -> "doyoon"
    found = []
    for key, cid in sorted(lookup.items(), key=lambda kv: -len(kv[0])):
        if _HANGUL.search(key):
            hit = key in solid
        elif len(key) < 3:
            hit = False
        else:
            hit = re.search(rf"(?<![a-z0-9]){re.escape(key)}s?(?![a-z0-9])", flat) is not None
            hit = hit or (len(key) >= 6 and key in solid)
        if hit and cid not in found:
            found.append(cid)
    return found


HANGUL_NAMES_SYSTEM = (
    "Write each person's name in Korean Hangul exactly as a Korean novel or webtoon would print it. "
    "Transliterate foreign names by sound (Diego Barrella -> 디에고 바렐라, Edmund Keil -> 에드먼드 케일); "
    "for Korean names written in Latin letters use the real Korean name (Han Do-yoon -> 한도윤). "
    "Descriptions instead of names become short Korean descriptions (Unnamed Child -> 이름 없는 아이). "
    'Reply with JSON only: {"names": {"<original>": "<Hangul>"}}')


def _has_hangul(s) -> bool:
    return isinstance(s, str) and bool(_HANGUL.search(s))


def hangulize_names(characters: list[dict], llm: LLMFn | None = None, log=print) -> list[str]:
    """Every character name in Hangul; the old spelling is kept as an alias.
    Uses a Hangul alias when there is one, otherwise asks the LLM (if given).
    Returns the names that were changed."""
    changed = []
    todo = []
    for c in characters:
        name = c.get("name", "")
        if not name or _has_hangul(name):
            continue
        ko = next((a for a in _as_list(c.get("aliases")) if _has_hangul(a)), None)
        if ko:
            _rename(c, ko)
            changed.append(f"{name} -> {ko}")
        else:
            todo.append(c)
    if todo and llm is not None:
        try:
            reply = ask_json(llm, HANGUL_NAMES_SYSTEM, json.dumps([c["name"] for c in todo], ensure_ascii=False))
            names = reply.get("names", reply) if isinstance(reply, dict) else {}
        except Exception as e:                       # names are cosmetic: never stop the run
            log(f"  ! could not convert names to Hangul: {e}")
            names = {}
        for c in todo:
            ko = names.get(c["name"]) if isinstance(names, dict) else None
            if _has_hangul(ko):
                old = c["name"]
                _rename(c, ko.strip())
                changed.append(f"{old} -> {c['name']}")
    for line in changed:
        log(f"  이름 한글로: {line}")
    return changed


def _rename(c: dict, new: str) -> None:
    old = c.get("name", "")
    aliases = [a for a in _as_list(c.get("aliases")) if a != new]
    if old and old not in aliases:
        aliases.append(old)
    c["name"], c["aliases"] = new, aliases


def merge_characters(characters: list[dict], new: list, log=print) -> dict[str, str]:
    """Append genuinely new characters. Returns extra lookups for this reply
    (the LLM's own ids -> final ids), so panels can reference them."""
    extra: dict[str, str] = {}
    for c in new:
        if not isinstance(c, dict):
            continue
        name = _s(c.get("name"))
        raw_id = _s(c.get("id"))
        if not name:
            continue
        full = {k: v for k, v in char_lookup(characters).items()
                if any(k in _name_keys(x) for x in characters if x["id"] == v)}
        aliases = [a.strip() for a in _as_list(c.get("aliases")) if isinstance(a, str) and a.strip()]
        existing = next((full[norm_name(k)] for k in [name] + aliases if norm_name(k) in full), None)
        if existing:                         # already known under another key
            if raw_id:
                extra[norm_name(raw_id)] = existing
            continue
        ids = {x["id"] for x in characters}
        base = _slug(raw_id) or f"char{len(characters) + 1}"
        cid, n = base, 2
        while cid in ids:
            cid, n = f"{base}{n}", n + 1
        appearance = _s(c.get("appearance"))
        characters.append({"id": cid, "name": name, "aliases": aliases, "appearance": appearance})
        if raw_id:
            extra[norm_name(raw_id)] = cid
        log(f"  + new character: {name} ({cid})")
        if not appearance:
            log(f"    ! no appearance for {name} - fill it in characters.json")
    return extra


# -------------------------------------------------------------------- locations

_JUNK_PLACES = {"", "unknown", "none", "n/a", "na", "null", "same", "same location", "unspecified"}


def merge_location(locations: dict[str, dict], name: str, detail: str) -> str:
    name = re.sub(r"[_]+", " ", name).strip()
    key = name.lower()
    if key in _JUNK_PLACES:
        if not detail.strip():
            return ""
        # a real place with a useless name: keep its description under a new key
        for k, v in locations.items():
            if not v.get("name") and v.get("detail") == detail.strip():
                return k
        key = f"place {sum(1 for k in locations if k.startswith('place ')) + 1}"
        locations[key] = {"name": "", "detail": detail.strip()}
        return key
    if key not in locations:
        locations[key] = {"name": name.strip(), "detail": detail.strip()}
    elif not locations[key].get("detail") and detail.strip():
        locations[key]["detail"] = detail.strip()
    return key


# ----------------------------------------------------------------------- panels

PANEL_SYSTEM = """You are a webtoon storyboard artist adapting a novel into vertical-scroll webtoon panels.

Reply with ONE JSON object only, no other text:
{
  "new_characters": [
    {"id": "short lowercase ascii id",
     "name": "name exactly as written in the novel, in its original script (Korean names in Hangul)",
     "aliases": ["every other name, nickname, title or romanization used for this person, e.g. 도윤, Do-yoon, 한 일병"],
     "appearance": "concise English visual description: gender, age, hair, eyes, build, outfit"}
  ],
  "panels": [
    {"shot": one of SHOT_TYPES,
     "characters": ["ids of EVERY character visible in this panel, including the protagonist"],
     "location": "short plain English place name like \"village square\"; reuse known names exactly; never ids, codes or \"unknown\"",
     "location_detail": "English visual description of the place, only for a NEW location, otherwise \\"\\"",
     "time_light": "English: time of day, lighting, weather",
     "action": "English, ONLY what the camera sees: poses, gestures, movement, objects. Never what is said or written (that goes in dialogue/narration) and never verbs like asks/explains/says",
     "emotion": "English: facial expressions and mood",
     "narration": "narration box text in the ORIGINAL language, or \\"\\"",
     "dialogue": [{"speaker": "character id", "text": "line in the ORIGINAL language"}]}
  ]
}

Rules:
- new_characters: every person who appears or speaks in this text and is NOT in the known list - including the protagonist and the point-of-view character, from their very first panel. If the text gives no appearance, invent a specific one.
- Every "characters" entry and every "speaker" must be an id from the known list or from new_characters. Use "narrator" as speaker only for inner monologue.
- One moment per panel. At most 2 dialogue lines per panel; use more panels for longer conversations.
- Keep every story beat and every line of dialogue. You may shorten long lines, but never drop them.
- Shot rhythm like a real webtoon: never more than 2 panels in a row with the same shot type; "medium" for at most about a third of the panels; close-up or extreme close-up for emotion and small details; wide or establishing whenever the place or time changes.
- Descriptions in English. Narration and dialogue in the original language of the novel. Never write Chinese.

Realism (this is a near-photorealistic anti-war webtoon):
- Describe concrete, period-accurate details: uniforms, gear, weapons, vehicles, buildings, weather, dust, smoke, mud, wear and dirt on clothes and faces.
- The story is anti-war: show the human cost and the fear, grief and exhaustion of soldiers and civilians. Never make violence look heroic, cool or glamorous.
- Do not model any character on a real, identifiable person. Real places and historical events are fine.
VIOLENCE_RULE
""".replace("SHOT_TYPES", json.dumps(SHOT_TYPES))

VIOLENCE_RULES = {
    "implied": ("- Violence: imply rather than show. Put deaths and wounds off-panel or in shadow, and show the horror "
                "through aftermath and symbols: an empty boot, a dropped photo, a bloodstained letter, a trembling hand, "
                "a face reacting. Use close-ups on these details."),
    "direct": ("- Violence: show it truthfully. Wounds, blood and casualties may be on-panel and realistic, but every "
               "such panel must serve the story's anti-war message; no lingering, no gore for its own sake."),
}


def panel_system(violence: str = DEFAULT_VIOLENCE) -> str:
    return PANEL_SYSTEM.replace("VIOLENCE_RULE", VIOLENCE_RULES.get(violence, VIOLENCE_RULES[DEFAULT_VIOLENCE]))


def _legacy_key(style: str) -> str | None:
    s = (style or "").strip()
    if s.lower() in LEGACY_STYLES:
        return LEGACY_STYLES[s.lower()]
    for start, key in _LEGACY_TEXT.items():
        if s.startswith(start):
            return key
    return None


def resolve_style(style: str) -> str:
    """A preset name (anima, sdxl_anime, or an old name like realistic)
    or your own style tags."""
    s = (style or "").strip()
    if s.lower() in STYLE_PRESETS:
        return STYLE_PRESETS[s.lower()]
    legacy = _legacy_key(s)
    return STYLE_PRESETS[legacy] if legacy else style


def style_key(style: str) -> str:
    """Folder-safe key for a style: the preset name, or custom-xxxxxx."""
    s = (style or "").strip()
    if s.lower() in STYLE_PRESETS:
        return s.lower()
    for k, v in STYLE_PRESETS.items():
        if s == v:
            return k
    legacy = _legacy_key(s)
    if legacy:
        return legacy
    import zlib
    return f"custom-{zlib.crc32(s.encode('utf-8')) & 0xFFFFFF:06x}"


def _panel_summary(panel: dict, data: dict) -> str:
    by_id = {c["id"]: c for c in data["characters"]}
    loc = data["locations"].get(panel.get("location", ""), {}).get("name", "")
    who = ", ".join(by_id[c]["name"] for c in panel.get("characters", []) if c in by_id)
    last = panel["dialogue"][-1]["text"] if panel.get("dialogue") else ""
    return f"location: {loc}; characters: {who}; action: {panel.get('action', '')}; last line: {last}"


def build_user_message(data: dict, chunk: str) -> str:
    lines = ["Known characters (use these ids):"]
    for c in data["characters"]:
        alias = f" (also: {', '.join(c['aliases'])})" if c.get("aliases") else ""
        lines.append(f"- {c['id']}: {c['name']}{alias}")
    if not data["characters"]:
        lines.append("- (none yet)")
    lines.append("\nKnown locations:")
    lines += [f"- {v['name']}" for v in data["locations"].values()] or ["- (none yet)"]
    if data["panels"]:
        lines.append(f"\nPrevious panel (for continuity): {_panel_summary(data['panels'][-1], data)}")
    lines.append(f"\nNovel text:\n{chunk}")
    return "\n".join(lines)


def _norm_shot(v) -> str:
    return _SHOT_KEYS.get(re.sub(r"[\s_-]", "", _s(v).lower()), "medium")


def make_panels(raw: dict, lookup: dict[str, str], locations: dict[str, dict]) -> list[dict]:
    """Normalize one LLM panel. Long conversations are split into extra
    panels instead of silently dropping lines."""
    def resolve(x):
        return resolve_name(x, lookup)

    chars = _unique([cid for cid in map(resolve, _as_list(raw.get("characters"))) if cid])
    dialogue = []
    for d in _as_list(raw.get("dialogue")):
        if isinstance(d, str):
            d = {"speaker": "", "text": d}
        if isinstance(d, dict) and _s(d.get("text")):
            spk = _s(d.get("speaker"))
            dialogue.append({"speaker": resolve(spk) or spk, "text": _s(d["text"])})

    base = {
        "shot": _norm_shot(raw.get("shot")),
        "characters": chars,
        "location": merge_location(locations, _s(raw.get("location")), _s(raw.get("location_detail"))),
        "time_light": _s(raw.get("time_light")),
        "action": _s(raw.get("action")),
        "emotion": _s(raw.get("emotion")),
        "narration": _s(raw.get("narration")),
        "dialogue": dialogue[:MAX_LINES_PER_PANEL],
        "prompt_override": None,
    }
    panels = [base]
    rest = dialogue[MAX_LINES_PER_PANEL:]
    known_ids = set(lookup.values())
    while rest:
        part, rest = rest[:MAX_LINES_PER_PANEL], rest[MAX_LINES_PER_PANEL:]
        speakers = _unique([d["speaker"] for d in part if d["speaker"] in known_ids])
        panels.append(dict(base, shot="close-up" if speakers else base["shot"],
                           characters=speakers or base["characters"],
                           narration="", dialogue=part))
    return panels


def _article(word: str) -> str:
    return "An" if word[:1].lower() in "aeiou" else "A"


_SPEECH = (r"(?:asks?|ask(?:ed|ing)|questions?|questioned|explains?|explained|says?|said|tells?|told|"
           r"requests?|introduces?(?: (?:himself|herself|themselves))?|reports?|replies|reply|replied|"
           r"answers?|answered|dismisses|dismissed|mentions?|insists?|argues?|informs?|announces?|"
           r"shouts?|yells?|whispers?|mutters?|admits?|suggests?|warns?|jokes?|teases?|comments?|"
           r"remarks?|responds?|confirms?|demands?|orders?|recalls?|describes?|reassures?|promises?|"
           r"agrees?|objects?|protests?|complains?|calls? out|speaks?|speaking|talks?|talking|chats?|chatting|"
           r"discuss(?:es|ed|ing)?|converses?|conversing|negotiates?|briefs?|briefing|lectures?)")
_SPEECH_RE = re.compile(rf"\b{_SPEECH}\b", re.I)


def _name_variants(c: dict) -> list[str]:
    out = [c.get("name", "")] + _as_list(c.get("aliases"))
    out += [c["id"].replace("_", " "), c["id"].replace("_", "-"), c["id"]]
    out += _name_tokens_raw(c)
    if _descriptive_name(c):            # 'Unnamed Phone Caller' is also written 'the phone caller'
        core = [w for w in str(c.get("name", "")).split() if w.lower() not in _GENERIC_WORDS]
        if len(core) >= 2:
            out.append(" ".join(core))
    return sorted({v.strip() for v in out if isinstance(v, str) and v.strip()
                   and (len(v.strip()) >= 2 or _HANGUL.search(v))}, key=len, reverse=True)


_GENERIC_WORDS = {"unnamed", "unknown", "child", "kid", "boy", "girl", "man", "woman", "old", "young",
                  "little", "soldier", "guard", "officer", "doctor", "nurse", "driver", "the", "and",
                  "mr", "mrs", "ms", "sir", "team", "leader", "captain", "chief"}


def _descriptive_name(c: dict) -> bool:
    """'Unnamed Phone Caller', 'Old Soldier': a description, not a name. Its
    words are ordinary nouns ('phone'), so they must not stand for the person."""
    words = re.split(r"[\s_\-]+", f"{c.get('name', '')} {c['id']}".lower())
    return any(w in _GENERIC_WORDS for w in words)


def _name_tokens_raw(c: dict) -> list[str]:
    if _descriptive_name(c):
        return []
    words = []
    for src in [c.get("name", "")] + _as_list(c.get("aliases")):
        if isinstance(src, str):
            words += src.split()
    words += re.split(r"[_\-]+", c["id"])
    return [w for w in words if (_HANGUL.search(w) or len(w) >= 3) and w.lower() not in _GENERIC_WORDS]


_OFFSCREEN_NAME = re.compile(r"\b(phone|caller|voice|radio|narrator|announcer|intercom|off[- ]?screen)\b|전화|목소리|무전",
                             re.I)
_VOICE = re.compile(r"\bvoices?\b|목소리", re.I)
_LOOK = re.compile(r"\b(hair|eyes?|face|build|wear\w*|cloth\w*|skin|beard|uniform|gear|tall|jacket|shirt|suit|"
                   r"glasses|scar\w*|dress\w*|coat)\b|머리|눈|체격|피부|옷|키가", re.I)


def is_offscreen(c: dict) -> bool:
    """Only heard, never seen (a voice on the phone, a radio, a narrator):
    nobody to draw. "offscreen": true/false in the character sheet decides."""
    if c.get("offscreen") is not None:
        return bool(c["offscreen"])
    look = c.get("appearance") or ""
    heard = _OFFSCREEN_NAME.search(f"{c.get('name', '')} {c['id'].replace('_', ' ')}") or _VOICE.search(look)
    return bool(heard) and not _LOOK.search(look)


def on_screen(panel: dict, by_id: dict[str, dict]) -> list[dict]:
    """The panel's characters that are actually in the picture."""
    return [by_id[c] for c in panel.get("characters", []) if c in by_id and not is_offscreen(by_id[c])]


def visual_text(text: str, panel_chars: list[dict], other_chars: list[dict]) -> str:
    """Turn an action description into something purely visual for the image
    model: names -> "Character N", quotes and speech content removed.
    Names and quoted words otherwise get painted as text / speech bubbles."""
    if not text:
        return ""
    text = re.sub(r"[\"“”][^\"“”]*[\"“”]", "", text)            # quoted speech / signs
    text = re.sub(r"(?<![a-z])'[^']{2,}'", "", text)
    for i, c in enumerate(panel_chars, 1):
        for v in _name_variants(c):
            text = re.sub(rf"(?<![\w가-힣]){re.escape(v)}(?![\w가-힣])", f"Character {i}", text, flags=re.I)
    for c in other_chars:
        who = "an unseen voice" if is_offscreen(c) else "another person"
        for v in _name_variants(c):
            text = re.sub(rf"(?<![\w가-힣]){re.escape(v)}(?![\w가-힣])", who, text, flags=re.I)
    text = re.sub(r"(Character \d)(?:\s+Character \d)+", r"\1", text)
    text = re.sub(r"\b(?:the|a|an)\s+(an unseen voice|another person)\b", r"\1", text, flags=re.I)
    # a leftover family name right before a replaced name: "Han Character 1" -> "Character 1"
    text = re.sub(r"\b(?!(?:The|A|An|Then|When|As|While|And|But|With|Behind|Near|Suddenly|Meanwhile)\b)"
                  r"[A-Z][a-z]{1,10}\s+(Character \d)", r"\1", text)
    out = []
    for sent in re.split(r"(?<=[.!?;])\s+", text):
        m = _SPEECH_RE.search(sent)
        if m:
            subj = sent[:m.start()].strip(" ,")
            subj = subj if subj and len(subj.split()) <= 4 else "A character"
            sent = f"{subj} gestures with one hand, lips slightly parted, focused expression"
        sent = sent.strip()
        if sent.endswith(":"):                  # "Text appears:" (its quote was removed)
            continue
        sent = sent.rstrip(".!?;")
        out.append(sent[:1].upper() + sent[1:])
    return ". ".join(s for s in out if s)


_VIOLENT = re.compile(r"\b(blood\w*|bleed\w*|wound\w*|injur\w*|shot|shoots?|shooting|gun\w*|rifle\w*|"
                      r"bullet\w*|explo\w+|blast\w*|bomb\w*|grenade\w*|kill\w*|dead|death|dies|dying|"
                      r"corpse\w*|body bags?|stab\w*|knife|knives|fight\w*|punch\w*|hit|strikes?|attack\w*|"
                      r"burn\w*|fire|flames?|war|battle\w*|combat|torture\w*|execut\w*)\b", re.I)
VIOLENCE_PROMPT = {
    "implied": "Restrained, non-graphic depiction: harm is suggested through aftermath, shadows and reactions",
    "direct": "Unflinching, realistic depiction of the violence and injuries in the scene",
}


def is_violent(panel: dict) -> bool:
    text = " ".join(str(panel.get(k, "")) for k in ("action", "emotion", "time_light"))
    return bool(_VIOLENT.search(text))


def build_prompt(panel: dict, characters: dict[str, dict], locations: dict[str, dict],
                 style: str = DEFAULT_STYLE, violence: str | None = None) -> str:
    """Readable natural-language description of the panel: shown in the 콘티
    and the starting point for a manual prompt_override. (The SDXL drawing
    prompt itself is built from the same data in render.sdxl_prompt_parts.)"""
    shot = panel.get("shot") or "medium"
    parts = [style.rstrip(". ") + ".", f"{_article(shot)} {shot} shot."]
    refs = on_screen(panel, characters)
    for i, c in enumerate(refs, 1):
        look = c.get("appearance") or "a person"
        parts.append(f"Character {i}: {look.rstrip('. ')}.")
    others = [c for c in characters.values() if c not in refs]
    action = visual_text(panel.get("action", ""), refs, others)
    if action:
        parts.append(action.rstrip(". ") + ".")
    emotion = visual_text(panel.get("emotion", ""), refs, others)
    if emotion:
        parts.append(f"Expression and mood: {emotion.rstrip('. ')}.")
    loc = locations.get(panel.get("location", ""))
    setting = []
    if loc:
        place = ", ".join(x.rstrip(". ") for x in (loc.get("name", ""), loc.get("detail", "")) if x)
        if place:
            setting.append(place)
    if panel.get("time_light"):
        setting.append(panel["time_light"].rstrip(". "))
    if setting:
        parts.append(f"Setting: {'; '.join(setting)}.")
    if violence in VIOLENCE_PROMPT and is_violent(panel):
        parts.append(VIOLENCE_PROMPT[violence] + ".")
    parts.append("Silent, wordless illustration.")
    return " ".join(parts)


def final_prompt(panel: dict) -> str:
    """The prompt the image stage should use: manual override wins."""
    return panel.get("prompt_override") or panel["prompt"]


# ------------------------------------------------------------------------ core

def new_state(characters: list[dict] | None = None, locations: dict | None = None,
              style: str = DEFAULT_STYLE, violence: str = DEFAULT_VIOLENCE) -> dict:
    return {"version": 3, "style": resolve_style(style), "violence": violence,
            "characters": [dict(c) for c in characters or []],
            "locations": dict(locations or {}),
            "panels": [],
            "progress": {"chunks_done": 0, "chunks_total": 0}}


def process_chunk(data: dict, chunk: str, llm: LLMFn, log=print) -> int:
    """Adapt one chunk; append its panels to data. Returns panels added."""
    for attempt in range(2):
        reply = ask_json(llm, panel_system(data.get("violence", DEFAULT_VIOLENCE)),
                         build_user_message(data, chunk))
        if isinstance(reply, list):
            reply = {"panels": reply}
        raws = [r for r in _as_list(reply.get("panels")) if isinstance(r, dict)]
        if raws:
            break
        log("  ! LLM returned no panels, retrying")
    else:
        raise RuntimeError("LLM returned no panels for this chunk")

    extra = merge_characters(data["characters"], _as_list(reply.get("new_characters")), log)
    hangulize_names(data["characters"], llm, log)
    lookup = char_lookup(data["characters"])
    lookup.update(extra)
    by_id = {c["id"]: c for c in data["characters"]}
    added = 0
    for raw in raws:
        for p in make_panels(raw, lookup, data["locations"]):
            p = {"id": len(data["panels"]) + 1, **p}
            _fill_characters(p, lookup)
            p["prompt"] = build_prompt(p, by_id, data["locations"], data["style"], data.get("violence"))
            data["panels"].append(p)
            added += 1
    return added


def process_chunks(data: dict, chunks: list[str], llm: LLMFn, log=print,
                   on_chunk_done: Callable[[], None] | None = None) -> dict:
    prog = data["progress"]
    prog["chunks_total"] = len(chunks)
    for i in range(prog.get("chunks_done", 0), len(chunks)):
        added = process_chunk(data, chunks[i], llm, log)
        prog["chunks_done"] = i + 1
        if on_chunk_done:
            on_chunk_done()
        log(f"chunk {i + 1}/{len(chunks)}: +{added} panels ({len(data['panels'])} total)")
    return data


def novel_to_panels(text: str, llm: LLMFn, characters: list[dict] | None = None,
                    locations: dict | None = None, style: str = DEFAULT_STYLE,
                    chunk_chars: int = CHUNK_CHARS, violence: str = DEFAULT_VIOLENCE,
                    log=print) -> dict:
    """One-shot API (no files): novel text -> panel data."""
    data = new_state(characters, locations, style, violence)
    return process_chunks(data, chunk_text(text, chunk_chars), llm, log)


def _fill_characters(p: dict, lookup: dict[str, str]) -> bool:
    """A panel with nobody in it: take the people named in its action, or its speakers."""
    if p.get("characters"):
        return False
    ids = set(lookup.values())
    found = find_mentions(p.get("action", ""), lookup)
    found += [d["speaker"] for d in p.get("dialogue", []) if d.get("speaker") in ids]
    p["characters"] = _unique(found)
    return bool(p["characters"])


def repair(data: dict, llm: LLMFn | None = None) -> dict:
    """Fix a finished panels.json without the LLM: re-link characters and
    speakers by name/alias, fill empty panels from their action text, drop junk
    locations, rebuild prompts. Returns a report."""
    from collections import Counter
    renamed = hangulize_names(data["characters"], llm, log=lambda *a: None)
    lookup = char_lookup(data["characters"])
    ids = {c["id"] for c in data["characters"]}
    rep_ = {"panels": len(data["panels"]), "speakers_fixed": 0, "characters_fixed": 0,
            "panels_filled": 0, "locations_cleared": 0, "locations_renamed": 0, "still_empty": 0}
    unresolved: Counter = Counter()
    locs = data.setdefault("locations", {})
    for p in data["panels"]:
        before = list(p.get("characters", []))
        fixed = []
        for c in before:
            cid = c if c in ids else resolve_name(c, lookup)
            if cid:
                fixed.append(cid)
                if cid != c:
                    rep_["characters_fixed"] += 1
            else:
                unresolved[c] += 1
        p["characters"] = _unique(fixed)
        for d in p.get("dialogue", []):
            spk = d.get("speaker", "")
            if spk in ids or not spk or spk == "narrator":
                continue
            cid = resolve_name(spk, lookup)
            if cid:
                d["speaker"] = cid
                rep_["speakers_fixed"] += 1
            else:
                unresolved[spk] += 1
        if _fill_characters(p, lookup):
            rep_["panels_filled"] += 1
        if not p["characters"]:
            rep_["still_empty"] += 1
        loc = p.get("location", "")
        if loc and loc not in locs:
            p["location"] = ""
            rep_["locations_cleared"] += 1
    for k, v in locs.items():                     # "unknown" / "gyeonggi_do" -> readable
        nm = re.sub(r"_+", " ", v.get("name", "")).strip()
        if nm.lower() in _JUNK_PLACES:
            nm = ""
        if nm != v.get("name", ""):
            v["name"] = nm
            rep_["locations_renamed"] += 1
    rep_["unresolved"] = dict(unresolved.most_common())
    rep_["renamed"] = renamed
    rep_["latin_names"] = [c["name"] for c in data["characters"]
                           if c.get("name") and not _HANGUL.search(c["name"])]
    rebuild_prompts(data)
    return rep_


def format_report(r: dict) -> str:
    lines = [f"컷 {r['panels']}개 검사",
             f"  화자 연결 고침: {r['speakers_fixed']}",
             f"  인물 연결 고침: {r['characters_fixed']}",
             f"  빈 컷에 인물 채움: {r['panels_filled']}",
             f"  장소 이름 정리: {r.get('locations_renamed', 0)}, 없는 장소 비움: {r['locations_cleared']}",
             f"  아직 인물 없는 컷: {r['still_empty']} (풍경/사물 컷이면 정상)"]
    if r.get("unresolved"):
        lines.append("  못 찾은 이름 (characters.json의 aliases에 추가하고 다시 고치기):")
        lines += [f"    {k}  x{v}" for k, v in r["unresolved"].items()]
    if r.get("renamed"):
        lines.append("  이름 한글로 바꿈: " + ", ".join(r["renamed"]))
    if r.get("latin_names"):
        lines.append("  아직 영어인 이름 (characters.json에서 name을 한글로 바꾸고 다시 고치기): "
                     + ", ".join(r["latin_names"]))
    return "\n".join(lines)


def repair_file(path: str | Path, char_path: str | Path | None = None,
                loc_path: str | Path | None = None, llm: LLMFn | None = None) -> dict:
    """Repair panels.json in place (first backup: panels.before-repair.json)."""
    path = Path(path)
    data = load_json(path)
    backup = path.with_name(path.stem + ".before-repair.json")
    if not backup.exists():
        save_json(backup, data)
    _merge_sheets(data, load_json(Path(char_path)) if char_path else None,
                  load_json(Path(loc_path)) if loc_path else None)
    report = repair(data, llm)
    save_json(path, data)
    if char_path and report.get("renamed"):               # keep the Hangul names in the series sheet
        sheet_path = Path(char_path)
        sheet = load_json(sheet_path, [])
        fixed = {c["id"]: c for c in data["characters"]}
        for c in sheet:
            if c.get("id") in fixed:
                c["name"], c["aliases"] = fixed[c["id"]]["name"], fixed[c["id"]].get("aliases", [])
        save_json(sheet_path, sheet)
    return report


def add_mentioned(p: dict, lookup: dict[str, str]) -> list[str]:
    """People named in the action are in the shot: add them to the panel
    (so each gets their own reference image instead of being drawn as a
    clone of someone else). Returns the ids added."""
    have = list(p.get("characters", []))
    added = []
    for cid in find_mentions(p.get("action", ""), lookup):
        if cid not in have and len(have) < MAX_REFS:
            have.append(cid)
            added.append(cid)
    p["characters"] = have
    return added


def rebuild_prompts(data: dict) -> dict:
    """Re-generate prompts after hand-editing (prompt_override is kept)."""
    data.setdefault("locations", {})
    by_id = {c["id"]: c for c in data["characters"]}
    lookup = char_lookup(data["characters"])
    for p in data["panels"]:
        add_mentioned(p, lookup)
        p["prompt"] = build_prompt(p, by_id, data["locations"], data.get("style", DEFAULT_STYLE),
                                   data.get("violence"))
    return data


# ------------------------------------------------------------------------ files

def load_json(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else default


def save_json(path: Path, obj) -> None:
    """Atomic write: a crash mid-save never leaves a broken file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _merge_sheets(data: dict, chars_file: list | None, locs_file: dict | None) -> None:
    """Series sheets on disk win over the copies inside panels.json."""
    if chars_file:
        by_id = {c["id"]: c for c in data["characters"]}
        by_id.update({c["id"]: c for c in chars_file})
        data["characters"] = list(by_id.values())
    if locs_file:
        data.setdefault("locations", {}).update(locs_file)


def _separate_gpus() -> bool:
    """Two-GPU mode: env var override, else the installer's GPU config."""
    env = os.environ.get(SEPARATE_GPUS_ENV, "").strip().lower()
    if env:
        return env in ("1", "true", "yes")
    from .gpu import load_config
    return bool(load_config().get("separate_gpus"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="webtoon-story", description="Novel text -> webtoon panel JSON")
    ap.add_argument("input", help="novel .txt file (or panels.json with --rebuild)")
    ap.add_argument("-o", "--output", default="outputs/panels.json")
    ap.add_argument("--characters", default="characters/characters.json",
                    help="series character sheet (created/extended automatically)")
    ap.add_argument("--locations", default="characters/locations.json",
                    help="series location sheet (created/extended automatically)")
    ap.add_argument("--backend", choices=["ollama", "openai"], default="ollama")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--base-url", default=None,
                    help=f"default: {DEFAULT_OLLAMA_URL} (ollama) / {DEFAULT_OPENAI_URL} (openai)")
    ap.add_argument("--ctx", type=int, default=DEFAULT_CTX, help="Ollama context size")
    ap.add_argument("--chunk-chars", type=int, default=CHUNK_CHARS)
    ap.add_argument("--style", default=DEFAULT_STYLE_KEY,
                    help="preset (" + ", ".join(STYLE_PRESETS) + ") or your own style tags; default: "
                         + DEFAULT_STYLE_KEY)
    ap.add_argument("--violence", choices=VIOLENCE_MODES, default=DEFAULT_VIOLENCE,
                    help="implied: show horror through aftermath/symbols (default); direct: realistic on-panel")
    ap.add_argument("--fresh", action="store_true", help="overwrite an existing output instead of resuming")
    separate = _separate_gpus()
    ap.add_argument("--keep-loaded", dest="keep_loaded", action="store_true", default=separate,
                    help=f"do not unload the Ollama model at the end "
                         f"(default when {SEPARATE_GPUS_ENV}=1, i.e. LLM on its own GPU)")
    ap.add_argument("--unload", dest="keep_loaded", action="store_false",
                    help="unload the Ollama model at the end (default on a single GPU)")
    ap.add_argument("--rebuild", action="store_true",
                    help="only rebuild prompts in an edited panels JSON (input = that JSON)")
    ap.add_argument("--repair", action="store_true",
                    help="fix character/speaker links in a finished panels JSON without the LLM")
    args = ap.parse_args(argv)

    char_path, loc_path = Path(args.characters), Path(args.locations)

    if args.repair:
        print(format_report(repair_file(args.input, char_path, loc_path)))
        return 0

    if args.rebuild:
        path = Path(args.input)
        data = load_json(path)
        if "--style" in (argv if argv is not None else sys.argv):
            data["style"] = resolve_style(args.style)
        _merge_sheets(data, load_json(char_path), load_json(loc_path))
        save_json(path, rebuild_prompts(data))
        print(f"prompts rebuilt: {path}")
        return 0

    text = read_text_file(args.input)
    sha = hashlib.sha1(text.encode("utf-8")).hexdigest()
    chunks = chunk_text(text, args.chunk_chars)
    out = Path(args.output)

    data = None
    if out.exists() and not args.fresh:
        old = load_json(out, {})
        prog = old.get("progress", {})
        same = prog.get("source_sha1") == sha and prog.get("chunk_chars") == args.chunk_chars
        if same and prog.get("chunks_done", 0) < prog.get("chunks_total", 0):
            data = old
            print(f"resuming from chunk {prog['chunks_done'] + 1}/{prog['chunks_total']}")
        else:
            print(f"{out} already exists. Use --fresh to overwrite it, "
                  f"or --rebuild after editing it, or pick another -o.")
            return 1
    if data is None:
        data = new_state(load_json(char_path, []), load_json(loc_path, {}), args.style, args.violence)
        data["progress"].update(source_sha1=sha, chunk_chars=args.chunk_chars)

    base_url = args.base_url or (DEFAULT_OLLAMA_URL if args.backend == "ollama" else DEFAULT_OPENAI_URL)
    if args.backend == "ollama":
        llm = make_ollama_llm(base_url, args.model, num_ctx=args.ctx)
    else:
        llm = make_openai_llm(base_url, args.model)

    def save():
        save_json(out, data)
        save_json(char_path, data["characters"])
        save_json(loc_path, data["locations"])

    print(f"{len(text):,} chars -> {len(chunks)} chunks, model {args.model}")
    try:
        process_chunks(data, chunks, llm, on_chunk_done=save)
    except (LLMError, RuntimeError, KeyboardInterrupt) as e:
        save()
        done = data["progress"]["chunks_done"]
        print(f"\nstopped at chunk {done + 1}/{len(chunks)}: {str(e) or 'interrupted'}")
        print("progress saved - run the same command again to resume.")
        return 1
    finally:
        if args.backend == "ollama" and not args.keep_loaded:
            unload_ollama(base_url, args.model)

    save()
    print(f"{len(data['panels'])} panels -> {out}")
    print(f"characters -> {char_path}   locations -> {loc_path}")
    print("Review/edit them, then run with --rebuild if you changed anything.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
