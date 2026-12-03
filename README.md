# project-webtoon-AI

A local AI pipeline that turns **novel text** into a vertical-scroll **anti-war webtoon** episode in comic / webtoon art — panels, consistent characters, speech bubbles, and a final stitched strip — running fully locally on two consumer GPUs: **RTX 5060 Ti 16 GB** for the LLM and **RTX 5080 16 GB** for image generation (a single 16 GB GPU also works, just slower).

**Local only:** no cloud servers, no paid APIs. Internet is used only once to download model weights; after that everything runs offline on your PC.

> Status: **early development** — stage [1] done. See [PATCH_NOTES.md](PATCH_NOTES.md).

## Look & tone

- **Default style:** comic / webtoon art (`--style sdxl_anime`, Animagine XL 4.0). Photorealistic pictures are the other style (`--style sdxl_real`, RealVisXL 5.0), or pass your own style tags (drawn with Animagine).
- **Anti-war storyboarding rules** for the LLM: period-accurate uniforms, gear, vehicles and environments; show the human cost (fear, grief, exhaustion); never make violence look heroic or glamorous; no characters modeled on real, identifiable people.
- **Violence mode:**
  - `--violence implied` (default) — horror shown through aftermath and symbols (an empty boot, a bloodstained letter, a trembling hand). Strongest emotionally; gore is also blocked in the negative prompt.
  - `--violence direct` — wounds and casualties on-panel, realistic but never gratuitous. Graphic detail may need a LoRA.

## How it works

You paste in a novel chapter. You do **not** write image prompts.

1. An LLM reads the novel chunk by chunk, finds the characters and places, and adapts the text into panels (shot type, action, emotion, narration, dialogue).
2. Characters and places are stored once in **series sheets** (`characters/characters.json`, `characters/locations.json`). Image prompts are built from those sheets in code, so a character or a place is described the same way in every panel — and in every episode.
3. You can review/edit the panel JSON and the sheets before rendering.
4. **Manual prompt mode:** set `prompt_override` on any panel to use your own prompt for just that panel.
5. Progress is saved after every chunk. If a run stops, run the same command again to resume.

## Pipeline

```
novel.txt
   │
   ▼
[1] Novel → Panels      LLM adapts the text into panels       ✅ story.py
   │                    (shot, characters, location, action, narration, dialogue)
   │                    + characters.json / locations.json (series sheets)
   │                    → review / edit here          [GPU: 5060 Ti]
   ▼
[2] Character Sheets    one portrait per character        ✅ render.py
   │                    → characters/refs/<style>/<id>.png [GPU: 5080]
   ▼
[3] Panel Generation    SDXL + IP-Adapter: up to 4 faces    ✅ render.py
   │                    per panel, one left-to-right strip each
   │                    → outputs/<ep>/images/<style>/0001.png [GPU: 5080]
   ▼
[4] Lettering           speech bubbles + text (Pillow, code-only)
   │
   ▼
[5] Vertical Stitch     panels + gutters → one long webtoon image
   │
   ▼
outputs/episode_01.png
```

## Models

| Stage | Model | Why |
|---|---|---|
| Story → Panels | **Gemma 3 12B** (Google, via Ollama `gemma3:12b`) | Good Korean, stays in the input language, reliable JSON, fits 16 GB comfortably |
| Images: 실사 | **RealVisXL V5.0** (`SG161222/RealVisXL_V5.0`, SDXL, fp16) | Photoreal SDXL checkpoint, ~10 GB VRAM, 28 steps; **CreativeML Open RAIL++-M** (images may be sold) |
| Images: 애니/웹툰 (default) | **Animagine XL 4.0** (`cagliostrolab/animagine-xl-4.0`, SDXL, fp16) | Anime / manhwa line art, prompted with Danbooru tags; **CreativeML Open RAIL++-M** |
| Images: trial | **Illustrious XL 2.0** (`OnomaAIResearch/Illustrious-XL-v2.0`, SDXL, one-file checkpoint) | Big anime/illustration ecosystem; **CreativeML Open RAIL-M** on its model card (commercial OK) |
| Images: trial | **NoobAI XL 1.1** (`Laxhar/noobai-XL-1.1`, SDXL) | Strong anime quality, but **non-commercial**: its images may not be sold. For comparison only |
| Images: trial | **Anima Base 1.0** (`circlestone-labs/Anima-Base-v1.0-Diffusers`, 2B, diffusers modular pipeline) | Newest anime model (2026). **CircleStone Non-Commercial v1.2**: generated images may be used commercially, but using the model itself for revenue-generating work needs their commercial license. No face adapter: characters are kept by their written look only. Needs `torchvision` (the installer adds it) |
| Faces | **IP-Adapter Plus Face** (`h94/IP-Adapter`, SDXL ViT-H) | Each character's portrait is used as their face in every panel; **Apache 2.0** |
| Lettering | none (Pillow) | Diffusion models are unreliable at Korean text, so bubbles and text are drawn in code |

Optional: train a per-character **LoRA** (e.g. with ai-toolkit) once a main character is locked in, for the strongest consistency over many episodes.

> GPUs: Gemma 3 and the image model can each have their own card (pick the drawing GPU in the app), so both stay loaded. On one 16 GB GPU the LLM is unloaded before drawing. See *Two-GPU setup*.
>
> FLUX.2 [klein] 4B was the image model up to v0.8.3 and was removed in v0.8.4 (the look was not good enough). FLUX 3 Image Klein was tried in v0.9.0 and removed in v0.9.1 (photoreal-oriented; the project wants comic art). The installer deletes both models' weights if present. Old style names (`realistic`, `webtoon`, …) still work and map to `sdxl_real` / `sdxl_anime`.
>
> License: both SDXL checkpoints are CreativeML Open RAIL++-M and IP-Adapter is Apache 2.0 — commercial use of the images is allowed. Gemma 3 allows commercial use under the Gemma Terms of Use.

## Planned layout

```
project-webtoon-AI/
├── src/webtoon_ai/
│   ├── app.py          # desktop app (tkinter)
│   ├── gpu.py          # GPU detection + webtoon-config.json
│   ├── ollama_ctl.py   # start/stop Ollama on the LLM GPU, model download
│   ├── story.py        # [1] novel → panel JSON
│   ├── storyboard.py   # panels.json → storyboard.html preview
│   ├── render.py       # [2] character portraits + [3] panel images (SDXL)
│   ├── lettering.py    # [4] speech bubbles / text   (planned)
│   └── stitch.py       # [5] vertical strip export   (planned)
├── characters/         # series sheets + reference images
├── outputs/            # generated episodes
├── tests/              # offline tests (fake LLM / fake Ollama)
├── scripts/            # install.ps1, uninstall.ps1, start-ollama-5060ti.ps1
├── assets/             # app icon
├── Install.bat         # one-click installer
├── Webtoon AI.bat      # launch the app
├── Uninstall.bat
├── docs/
├── pyproject.toml
├── requirements.txt
└── PATCH_NOTES.md
```

## Install (one click, Windows)

1. Download the project (green **Code → Download ZIP** on GitHub) and unzip it somewhere permanent, e.g. `C:\AI\project-webtoon-AI`.
2. Double-click **`Install.bat`**. It:
   - installs **Python 3.13** and **Ollama** if they are missing (via `winget`)
   - sets up the app in its own environment (`.venv`)
   - detects your GPUs and saves `webtoon-config.json` (5060 Ti → LLM, 5080 → images; one GPU also works)
   - downloads **Gemma 3 12B** (~8 GB, once)
   - creates a **Webtoon AI** shortcut on the desktop and in the Start menu
3. Open **Webtoon AI** from the desktop → pick a novel `.txt` → choose style / violence → **▶ 시작**.

**콘티 고치기** repairs a finished episode without re-running the LLM: re-links characters and speakers by name/alias (`Do-yoon` → `do_yoon`, `렌` → `marcus_ren`), fills panels that have nobody in them from their action text, tidies place names, rebuilds prompts, and lists names it could not match (add them as `aliases` in `characters/characters.json`, then repair again). The original is kept as `panels.before-repair.json`. CLI: `webtoon-story outputs/ep01/panels.json --repair`.

**콘티 보기** opens the storyboard (`storyboard.html`) in your browser — a vertical, webtoon-style preview of every panel with its narration and dialogue (no images yet). See [docs/sample/storyboard.html](docs/sample/storyboard.html) for an example.

The app starts Ollama on the right GPU by itself (no extra window), downloads a missing model, shows the progress log, and stops Ollama when you close it. **■ 중지** stops a run; pressing Start again with the same settings resumes where it stopped. Results go to `outputs\<episode>\panels.json`.

- Moved the folder? Run `Install.bat` again (it is safe to re-run; it also repairs a broken install).
- `Webtoon AI.bat` in the folder opens the app too.
- `Uninstall.bat` removes the shortcuts, `.venv` and GPU config (optionally the Gemma model). Your `outputs` and `characters` stay.
- Windows SmartScreen may warn about the `.bat` files since they are not signed: **More info → Run anyway**.

## Usage (command line)

### Setup (once)

```powershell
# 1. Install Ollama (https://ollama.com), then:
ollama pull gemma3:12b

# 2. In the project folder:
python -m venv .venv
.venv\Scripts\activate
pip install -e .
```

### Two-GPU setup (5060 Ti + 5080)

Gemma (stage 1) runs on the **5060 Ti**, SDXL (stages 2–3) on the card picked in **그림 GPU**.

```powershell
# once: tell webtoon-story the LLM has its own GPU (keeps Gemma loaded between runs)
setx WEBTOON_SEPARATE_GPUS 1

# every session: start Ollama pinned to the 5060 Ti (keep this window open)
.\scripts\start-ollama-5060ti.ps1
```

- If Windows says the script is "not digitally signed" (downloaded zip): run `Get-ChildItem -Recurse | Unblock-File` once in the project folder.
- If Windows blocks the script: `powershell -ExecutionPolicy Bypass -File .\scripts\start-ollama-5060ti.ps1`
- The script finds the 5060 Ti by name, closes the Ollama tray app, and starts `ollama serve` with `CUDA_VISIBLE_DEVICES` set to that card's UUID — for that window only.
- **Don't** set `CUDA_VISIBLE_DEVICES` system-wide: Python would read it too and lose the other card.
- Check it worked: while a run is going, `nvidia-smi` should show `ollama` on the 5060 Ti only.
- Drawing GPU: pick it in the app's **그림 GPU** box or run `webtoon-gpu --image-gpu 5060` (or `5080`). If it is the same card as the LLM, Gemma is unloaded before drawing.
- Note: anything else using Ollama on the 5060 Ti at the same time shares its 16 GB.
- LM Studio instead of Ollama: pick the 5060 Ti in its GPU settings.

### [1] Novel → panels

```powershell
webtoon-story novel.txt -o outputs/ep01/panels.json
```

- Novel files can be UTF-8 or Korean ANSI (CP949). Any length — it is split into chunks automatically.
- First run creates `characters/characters.json` and `characters/locations.json`. Fix appearances/places there; they are reused for every episode.
- Stopped halfway (error, Ctrl+C)? Run the **same command** again → resumes from the failed chunk.
- An existing finished `panels.json` is never overwritten by accident. Use `--fresh` to regenerate it.
- After editing panels or sheets, rebuild prompts:
  `webtoon-story outputs/ep01/panels.json --rebuild`
- Two-GPU setup: Gemma stays loaded on the 5060 Ti. Single GPU: it is unloaded when the run ends so SDXL gets the VRAM (`--keep-loaded` / `--unload` to override).
- Look: `--style sdxl_real|sdxl_anime|"your own style tags"`, `--violence implied|direct` (see *Look & tone*). Switch the style of an existing episode with `--rebuild --style sdxl_anime`.
- Options: `--model`, `--ctx` (context size, default 8192), `--chunk-chars` (default 2500),
  `--backend openai --base-url http://localhost:1234/v1` for LM Studio.

Panel format:

```json
{
  "id": 3,
  "shot": "close-up",
  "characters": ["minsu"],
  "location": "school rooftop",
  "time_light": "dusk, light rain",
  "action": "turns around quickly",
  "emotion": "shocked",
  "narration": "",
  "dialogue": [{"speaker": "minsu", "text": "뭐라고?"}],
  "prompt": "masterpiece, high score, ... manhwa style, clean lineart, cel shading. A close-up shot. Character 1: 20-year-old man, short black hair, school uniform. Turns around quickly. Expression and mood: shocked. Setting: school rooftop, rusty railings and a water tank; dusk, light rain. Clean artwork without any lettering or speech bubbles.",
  "prompt_override": null
}
```

`characters` is also the order of reference images for the image stage (Character 1 = reference image 1).

### [2]+[3] Draw (app: 🎨 그림 그리기)

```powershell
webtoon-render outputs/ep01/panels.json                  # all missing portraits + panels
webtoon-render outputs/ep01/panels.json --panels 3,7-9 --redo   # new variations of these
webtoon-render outputs/ep01/panels.json --characters-only
```

- First run makes one portrait per character and style in `characters/refs/<style>/`. Portraits are redrawn by themselves when the character's appearance changes; **인물 얼굴 새로** (`--redo-characters`) draws new ones anyway. Your own picture in `characters/refs/custom/<id>.png` is used instead and never replaced.
- Each panel uses its characters' portraits as faces (first 4, one left-to-right strip each), so faces stay the same.
- Images go to `outputs/<ep>/images/<style>/0001.png …`; already-drawn panels are skipped, so Stop / Start continues. Seeds are kept in `seeds.json`; `--redo` makes a new variation.
- Drawn at SDXL's own sizes (1152×896 medium, 1216×832 wide, 1344×768 establishing, 832×1216 full body, 1536×640 extreme close-up).
- Runs on the GPU picked in **그림 GPU** (`webtoon-config.json`); if that card also runs the LLM, Gemma is unloaded first.
- `webtoon-render --download` fetches both checkpoints + IP-Adapter (~17 GB) and deletes the old FLUX.2 [klein] weights (the installer runs it).
- The storyboard shows the drawn images and portraits.

### Art styles

| key | 앱 이름 | model | prompting |
|---|---|---|---|
| `sdxl_anime` (default) | 애니/웹툰 | Animagine XL 4.0 | Danbooru tags: `1boy, male focus, mature male, cowboy shot, …` first, quality tags last; a gender guard in the negatives |
| `sdxl_real` | 실사 | RealVisXL V5.0 | short descriptive phrases; negatives keep it from looking like a cartoon or CGI |
| `sdxl_illustrious` | Illustrious XL 2.0 (시험) | Illustrious XL v2.0 | Danbooru tags with quality tags **first**; very wide frames capped at 1216×832 (its weak spot); faces via IP-Adapter |
| `sdxl_noobai` | NoobAI XL 1.1 (시험, 비상업) | NoobAI XL 1.1 | NoobAI's own prefix/negatives (`masterpiece, best quality, newest, absurdres, highres, safe`); faces via IP-Adapter; **don't sell these images** |
| `anima` | Anima (시험) | Anima Base 1.0 | quality tags + Danbooru tags + full sentences (no 75-token limit), CFG 4.5, 30 steps; no face references |

Your own style text (`--style "oil painting, thick brush strokes"`) is drawn with Animagine. Prompts are compacted to SDXL's 75-token limit (names removed, lowest-priority details dropped first) and the negative prompt blocks text and speech bubbles.

- **그림체 비교** (app) / `webtoon-render panels.json --style-test [3,22,58]` draws the same panels (3 picked automatically if none given) in both styles with the same seeds and opens `style-test.html` side by side.
- Pick one in the app's **그림체** box and press 그림 그리기 (CLI: `--style sdxl_anime --set-style`): it becomes the episode's style.
- Each style keeps its own portraits (`characters/refs/<style>/`) and panels (`outputs/<ep>/images/<style>/`), so switching back and forth never mixes looks or loses images. Pictures from the old FLUX.2 [klein] engine stay in their old folders and are not used.

### Storyboard preview

```powershell
webtoon-board outputs/ep01/panels.json
```

Writes `storyboard.html` next to the JSON and opens it.

### Tests

```powershell
python -m unittest discover tests
```

## Patch notes

Every change is logged in [PATCH_NOTES.md](PATCH_NOTES.md).

## Requirements (target)

- Windows 11, NVIDIA RTX 5060 Ti 16 GB (LLM) + RTX 5080 16 GB (images), CUDA 12.8+
  - single-GPU fallback: any 12–16 GB RTX card
- Python 3.13
- PyTorch (CUDA build), diffusers, transformers, accelerate, Pillow
