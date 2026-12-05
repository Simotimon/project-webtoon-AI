# Patch Notes

All changes are logged here, newest first.

## v0.10.8 — 2026-12-06
Anima becomes the main style; Illustrious is removed.
### Changed
- **Anima is the default style** (first in the 그림체 list, `--style` default for new episodes): of the styles tried it follows the scene best. Its model license (CircleStone Non-Commercial v1.2) lets you sell the pictures, but using the model itself for revenue-generating work needs their commercial license - check before selling
- 애니/웹툰 (Animagine XL 4.0) stays as the second style, labelled "얼굴 고정" (it keeps faces with IP-Adapter; Anima can't yet). Your own style tags are still drawn with Animagine
- The installer now downloads Anima too (on top of Animagine and IP-Adapter); the step text no longer mentions the removed photoreal model
- 그림체 비교 draws the two styles (about 7 minutes on the 5060 Ti)
### Removed
- **Illustrious XL 2.0** (trial since v0.10.0). Drawing the full episode showed a flat, washed-out pastel look, everyone drawn young (the 30s mercenary as a teenage boy), and the character sheets ignored (the Black woman in her 30s drawn pale, the grey-haired 50s man with long purple hair). It is a base model meant for further training. Episodes saved with it open as Anima; the installer deletes its ~7 GB checkpoint. Pictures already drawn in `images/sdxl_illustrious/` are left alone
- 70 tests

## v0.10.7 — 2026-12-05
Checked the 10 redrawn v0.10.6 panels (8, 9, 11, 14, 19, 20, 54, 57, 74, 84): split pictures, film bars, western-comic look, text and Diego's bubblegum are gone. Two prompt bugs were left:
### Fixed
- **"Do Yoon holds his phone" became "Character 1 holds his Character 2 to his ear"** (panel 9 drew him pressing another man's face to his ear): single words of a descriptive name like "Unnamed Phone Caller" ("phone", "caller") were treated as that person's name. Descriptive names (unnamed / unknown / old / soldier ...) now only match as a whole ("phone caller")
- **A voice on the phone was drawn as a second person** (panels 9, 11, 12, 15, 116, 117, 124): characters that are only heard (a phone caller, a radio voice, a narrator - a voice with no look written) are left out of the picture and get no portrait. The person talking to them is shown holding a phone (or a radio) unless the scene already says so. `"offscreen": true/false` in `characters.json` overrides the guess
- **Two men both became "the man"** ("the man grabs the man's duffel bag", panel 19): with two people of the same kind the scene now says "the man on the left / on the right", matching the look pieces. The mood line no longer leaks "Character 2: calm" (74, 84)
- 70 tests

## v0.10.6 — 2026-12-04
First full episode drawn with Anima (124 panels). Problems found and fixed:
### Fixed
- **Two-person panels drawn as two side-by-side pictures** (most of the 82 panels with 2+ people): the prompt now says "all N people together in one shared scene, a single picture" and the negative blocks `split screen, multiple views, collage, comic, 2koma, 4koma, panel border, border`
- **Black film bars / empty margins** (17 panels, e.g. 8, 13, 14, 60, 66): negative `letterboxed, pillarboxed, black bars`
- **The look drifted** between 90s anime, modern anime and western-comic looks (Anima Base has no fixed default style): style tags now include `anime screencap`, and the negative blocks `western comics (style), american cartoon, retro artstyle, 1990s (style), 1980s (style), realistic, 3d`. Episodes saved with the old Anima text keep their folder and pick up the new text
- **Text drawn into pictures** (74 "INSIDE SUV", 121 "Part 1 End"): negative `english text, subtitles`; `nsfw` added too
- **Empty 콘티 panels** (no action, nobody in them - 121, 122) are skipped instead of drawn as black frames; the log lists them
- `outputs/render.log` no longer fills up with progress bars
- 70 tests

## v0.10.5 — 2026-12-03
### Fixed
- **SDXL styles (애니/웹툰, Illustrious) ignored much of the scene**: SDXL's text encoders read only 75 tokens, so a panel's outfit, place and light were cut before drawing (cut 1 lost "worn tactical gear, desert, rocky terrain, pre-dawn" - hence the empty background and the hoodie). Prompts are now fitted to ~200 tokens, split at commas into 75-token pieces, each encoded by both text encoders and joined (positive and negative padded to the same number of pieces; pooled embedding from the first piece). Checked on the real SDXL pipeline: a one-piece prompt gives a pixel-identical picture to before; long prompts and 0/1/2 face references draw fine
- Anima was unaffected (no token limit)
- 68 tests

## v0.10.4 — 2026-12-03
### Fixed
- **▶ 시작 on an episode that already has a storyboard** just failed with "panels.json already exists. Use --fresh ...". The app now asks:
  - 예: start over - the old `panels.json` is kept as `panels.backup-<date>.json` and the old pictures move to `images.backup-<date>/` (new cuts reuse the same numbers, so old pictures would otherwise count as already drawn). Nothing is deleted
  - 아니요: leave it; draw with 🎨 그림 그리기 / 그림체 비교
  - a run of the same novel that stopped part-way still resumes without asking; ticking 처음부터 다시 만들기 also backs up first
- 67 tests

## v0.10.3 — 2026-12-03
### Removed
- **실사 (RealVisXL 5.0, `sdxl_real`)**. Styles left: 애니/웹툰 (default), Illustrious XL 2.0 (trial), Anima (trial). Episodes and old style names that meant photoreal open as 애니/웹툰; `--download` (installer step 8) deletes its weights
### Fixed
- **Illustrious panels came out burnt** (oversaturated, purple/green fringes on edges) while its portraits were clean: the IP-Adapter face model, trained on photos, was applied at every step. On the anime checkpoints it now shapes the face only in the first half of the steps (`ip_end` 0.5) and is weaker (Animagine 0.45, Illustrious 0.4); the checkpoint finishes alone. Checked against the real SDXL + IP-Adapter pipeline: the face strength switches off after step 3 of 6
- **그림체 비교 showed old pictures**: existing comparison images were skipped, so 애니/웹툰 still showed the pictures drawn before v0.8.3 (1024x640, flat backgrounds). A comparison is now always drawn fresh
- 그림체 비교 stopped at the first style that failed; now it logs the error and goes on with the others
- Anima: if `ModularPipeline.from_pretrained` fails, the pipeline is built from diffusers' own Anima blocks with the repo's components
### Added
- **`outputs/render.log`**: everything the drawing step prints, with full error tracebacks (kept under ~1 MB). Anima produced nothing in the last comparison and the error was only in the app window - next time it can be read from this file
- 66 tests

## v0.10.2 — 2026-12-03
### Fixed
- Installer step 8 stopped with `404 ... Illustrious-XL-v2.0 ... model_index.json` and **skipped the IP-Adapter face model**: it tried to pre-download the trial Illustrious style the diffusers-folder way, but that repo is a single checkpoint file. Trial styles now download the first time they draw, and one model failing no longer stops the others (the face model is always fetched)

## v0.10.1 — 2026-12-03
### Removed
- **NoobAI XL 1.1** trial style (its license forbids selling the images). Trial styles left: Illustrious XL 2.0 and Anima
  - an episode saved with it opens as 애니/웹툰; installer step 8 deletes its weights if they were downloaded
- 그림체 비교: 4 styles (about 12 min on the 5060 Ti)

## v0.10.0 — 2026-12-03
### Added
- Three **trial styles** to compare against 애니/웹툰 (Animagine), all comic / anime art:
  - **Illustrious XL 2.0** (`sdxl_illustrious`, SDXL) - one-file checkpoint, loaded with `from_single_file` (the right file is picked from the repo: top level, not GUIDED/fp8/LoRA, the largest). Quality tags first, very wide frames capped at 1216x832. License on its card: CreativeML Open RAIL-M (commercial OK). Faces via IP-Adapter like the other SDXL styles
  - **NoobAI XL 1.1** (`sdxl_noobai`, SDXL) - NoobAI's own prompt prefix and negatives. **Non-commercial: its images may not be sold** (the app label says so). Faces via IP-Adapter
  - **Anima Base 1.0** (`anima`) - new engine through diffusers' modular Anima pipeline (`circlestone-labs/Anima-Base-v1.0-Diffusers`, ~6 GB). Prompt = quality tags + Danbooru tags + sentences with no 75-token cut, its own negatives, CFG 4.5, 30 steps. No face adapter exists for it, so panels don't use the portraits (characters stay the same only through their written look). License: images may be used commercially, but using the model for revenue-generating work needs CircleStone's commercial license
  - all three download on first use (not in the installer)
- Installer step 5 adds `torchvision` (CUDA build) - Anima needs it
### Changed
- SDXL loader falls back to a single-file checkpoint when a repo has no diffusers folders
- 그림체 비교 now runs all 5 styles (about 15 min on the 5060 Ti, plus first-time downloads)
### Fixed
- "19-year-old" counted as `mature male` (the word "old" matched) - young characters no longer get the mature tag
- 64 tests; Anima was run against diffusers' real Anima pipeline with tiny random weights (CFG, negative prompt, sizes, same seed -> same picture). Not yet run with the real weights; the Illustrious single-file load is not tested offline (it needs the SDXL config from Hugging Face)

## v0.9.1 — 2026-12-03
### Removed
- **FLUX 3 Image Klein** (the v0.9.0 trial style) and everything that came with it: the engine, the Gemma caption step, `FLUX3 Login.bat`, the installer hint. Reason: it is photoreal-oriented and the project wants comic / webtoon art
  - `--download` (installer step 8) also deletes its weights if they were downloaded
  - an episode saved with the `flux3` style opens as 애니/웹툰
### Changed
- **Default style is now 애니/웹툰 (Animagine XL 4.0)** - first in the app's 그림체 box and the default for new 콘티. 실사 (RealVisXL 5.0) stays as an option
- Your own style text is drawn with Animagine (subject tags first, your text last)
- `transformers>=4.51` again (the 4.57 bump was only for FLUX 3)
- README: comic art as the default look
- 62 tests

## v0.9.0 — 2026-12-03
### Added
- **FLUX 3 Image Klein** as a third style: **FLUX 3 Klein 실사 (시험용)** (`flux3`)
  - Black Forest Labs, Oct 2026, 5.6B, step-distilled (16 steps). Each character's portrait goes in as a reference image (up to 4 per panel, the model takes 10), so faces and clothes carry over like the old klein did
  - runs through diffusers 0.43's modular pipeline (already installed), bf16 with automatic CPU offload so it fits a 16 GB card
  - **Gemma writes the captions**: Klein needs long scene captions and normally runs its own 18.8 GB upsampler LLM. That model is skipped; Gemma 3 writes them with BFL's own upsampler instructions before drawing starts, then is unloaded if it shares the drawing GPU. Captions are cached (`outputs/_captions/flux3.json`), so redraws skip Gemma. Without Ollama the plain description is used (logged)
  - prompts say "no text or speech bubbles" (the distilled model has no negative prompt)
  - license: **FLUX Kommunity License** - images may be sold while yearly revenue (with affiliates) is under US$5M
- **FLUX3 Login.bat**: Klein is gated on Hugging Face. It opens the model page (log in, Agree), logs this PC in (browser or token) and downloads the model (~20 GB, without the upsampler and the extra quantized copies). `webtoon-render --download --flux3-only` does the download part
- Installer step 8 also fetches Klein when the PC is already logged in, otherwise prints the hint
### Changed
- 그림체 비교 includes FLUX 3; a style that can't run (e.g. Klein before login) is skipped instead of stopping the comparison
- Error messages for gated/401 downloads explain the login steps
- `transformers>=4.57` (Klein's text encoder is Qwen3-VL)
- 6 new tests (68 total); the FLUX 3 drawing path was run against diffusers' real FLUX 3 pipeline with tiny random weights (text-only, 1 and 2 references, same seed -> same picture). Not yet run with the real weights

## v0.8.4 — 2026-12-03
### Removed
- **FLUX.2 [klein] image engine** (4B and 9B): its look wasn't usable. SDXL draws everything now
  - its 7 styles are gone (실사풍 일러스트, 웹툰 만화체, 액션 극화, 흑백 잉크, 그래픽 노블, 디지털 페인팅, 실사 영화 스틸)
  - `webtoon-render --model / --no-offload` are gone (`--steps` now sets SDXL steps, `--offload` is new for small cards)
### Changed
- Two styles: **실사 (RealVisXL 5.0, `sdxl_real`) — the new default** and **애니/웹툰 (Animagine XL 4.0, `sdxl_anime`)**. Your own style text is drawn with RealVisXL
- Old style names and saved episodes keep working: realistic / photo / noir / graphic_novel / painterly → 실사, webtoon / manhwa → 애니/웹툰
- **Installer step 8** downloads RealVisXL + Animagine + IP-Adapter (~17 GB) instead of klein, and **deletes the old FLUX.2 [klein] weights** from the Hugging Face cache (~16 GB freed). Same thing by hand: `webtoon-render --download`
- 그림체 비교 compares the two styles (5060 Ti about 5 min)
- Pictures from the klein engine are never used for SDXL: the very old loose ones (v0.6) move to `_klein` folders, the per-style ones stay where they were. Nothing is deleted
- The 콘티 description prompt no longer says "(reference image N)"
- README: models, styles and GPU notes rewritten for SDXL
- 62 tests (klein tests replaced with SDXL ones; new: old style names, --download)

## v0.8.3 — 2026-12-03
### Fixed — SDXL anime pictures (Animagine XL 4.0) looked wrong
A 30s soldier came out as a young, girlish figure in a stiff front pose on a flat background. Causes and fixes:
- **Prompt written the way Animagine was trained**: Danbooru subject tags first (`1boy, solo, male focus, mature male`, `1girl`, `child`, `no humans, scenery`, from each character's appearance text), quality/style tags **last**
- **Shot tags it understands**: medium → `cowboy shot`, close-up → `upper body, close-up`, establishing → `very wide shot, scenery`, …; plus `detailed background, dynamic angle` for non close-ups
- **Animagine's own negatives** (`worst quality, low quality, low score, bad score, average score, …`) and a **gender guard**: an all-male panel adds `1girl, female, feminine, androgynous, young, child` to the negative (and the other way round)
- **SDXL sizes**: images are drawn at the ~1 MP sizes SDXL was trained on (1152x896 medium, 1216x832 wide, 1344x768 establishing, 832x1216 full body, 1536x640 extreme close-up); portraits 896x1152
- **Portraits**: same subject tags, three-quarter view instead of a rigid front view, the same negatives
- IP-Adapter face strength per model (anime 0.5, real 0.6): a little less copying of the portrait's pose
- RealVisXL: extra negatives `cartoon, anime, illustration, painting, cgi, plastic skin`
### Added
- **Portraits are redrawn automatically when their prompt changes** (appearance edited, or better prompt rules like this update). Each style folder keeps `_prompts.json`. Your own pictures in `characters/refs/custom/` are never replaced
  - SDXL portraits from before this version are redrawn once (they were the girlish ones)
- `webtoon-render --redo-characters` and an **인물 얼굴 새로** checkbox next to 다시 그릴 컷: draw this style's portraits again (new look) before drawing
- Log line after portraits change: panels drawn with the old portraits may look different — redraw them with 다시 그릴 컷
- 3 new tests (61 total)

## v0.8.2 — 2026-12-03
### Added
- **Character names always in Hangul** (`hangulize_names`): English names become Hangul, the old spelling stays as an alias (so "Do-yoon", "Do Yoon" in the text still match)
  - a Hangul alias is used when there is one (`Unnamed Child` + alias `아이` → `아이`)
  - otherwise Gemma transliterates: foreign names by sound (Edmund Keil → 에드먼드 케일), romanized Korean names to the real name (Han Do-yoon → 한도윤), descriptions to short Korean (Unnamed Child → 이름 없는 아이)
  - runs automatically after every chunk of a new 콘티
- 콘티 고치기 does it too (uses Gemma when Ollama is running) and writes the Hangul names back to `characters/characters.json` so they stick for every episode; the report lists renamed and still-English names
- 4 new tests (58 total)

## v0.8.1 — 2026-12-03
### Changed
- App: **one** 그림체 box (all 9 styles) instead of two — the top box only had 2 styles and the drawing box was separate. The same 그림체 / 폭력 표현 are used for making the 콘티 and for drawing
- The boxes follow the episode: typing/choosing an existing episode loads its saved style and violence mode, so drawing never switches them by accident; changing them and pressing 그림 그리기 saves the new choice to the episode
### Fixed
- 폭력 표현 only affected the LLM's 콘티, never the drawing, and could not be changed afterwards. Now:
  - FLUX.2 [klein]: violent panels get "Restrained, non-graphic depiction…" (implied) or "Unflinching, realistic depiction…" (direct)
  - SDXL: implied adds blood/gore/open wounds/corpse to the negative prompt; direct adds "realistic injuries, blood" to violent panels
  - `webtoon-render --violence implied|direct` (+ `--set-style` to save it)
- 1 new test (54 total)

## v0.8.0 — 2026-12-03
Second drawing engine: **SDXL**.
### Added
- Styles `sdxl_anime` (Animagine XL 4.0) and `sdxl_real` (RealVisXL 5.0) — both CreativeML Open RAIL++-M, commercial use of generated images allowed; appear in the app's 그림체 box and in 그림체 비교 next to the [klein] styles
- `SDXLRenderer`: fp16 SDXL + IP-Adapter Plus Face (Apache 2.0)
  - character portraits drawn by the same checkpoint (no names in the prompt)
  - 1 character: face reference; 2–4 characters: one face per character, each masked to its own left→right strip, prompt says who is on the left/right
  - prompt built from the panel fields and fitted to SDXL's 75-token limit (style → people → shot → action → looks → place → mood; lowest priority dropped first)
  - negative prompt blocks text, letters, speech bubbles, watermarks, extra fingers, clones
  - Euler a (anime) / DPM++ 2M SDE Karras (real), 28 steps, CFG 5
- `MultiRenderer`: picks the engine per style and keeps only one model on the GPU (style comparisons across engines free the previous model)
- 5 new tests (53 total); the SDXL path was also run through real diffusers 0.43 code with a tiny random SDXL + tiny IP-Adapter Plus (0, 1, 2 and 3 masked faces)
### Notes
- SDXL face consistency is weaker than FLUX.2 [klein]'s multi-reference; per-character LoRA training would be the next step if SDXL wins the comparison
- First SDXL use downloads ~7 GB per checkpoint + ~3.5 GB IP-Adapter (not part of Install.bat)

## v0.7.1 — 2026-12-03
### Added
- Choose the drawing GPU: app **그림 GPU** box / `webtoon-gpu --image-gpu 5060` (saved in `webtoon-config.json`; re-running the installer keeps the choice)
- Drawing on the same card as the LLM (e.g. both on the 5060 Ti) unloads Gemma first, so FLUX.2 [klein] fits in 16 GB; the GPU line says so
- 1 new test (48 total)
### Changed
- This PC: drawing moved to the **RTX 5060 Ti** (5080 left free)

## v0.7.0 — 2026-12-03
Art styles you can compare, and fixes from the panel 22 redraw.
### Added
- 5 new style presets: `manhwa` (액션 극화), `noir` (흑백 잉크), `graphic_novel` (그래픽 노블), `painterly` (디지털 페인팅), `photo` (실사 영화 스틸) — 7 in total
- **그림체 비교** button / `--style-test [panels]` (+ `--styles`): draws the same panels in every style with identical seeds → `style-test.html` side by side; picks a close-up, a two-person panel and a wide shot automatically
- App **그림체** box for drawing; `--style <key> --set-style` makes it the episode's style
- Per-style folders: portraits `characters/refs/<style>/`, panels `outputs/<ep>/images/<style>/` (+ seeds). Old portraits no longer pull a new style back to the old look; switching styles never overwrites images
- `characters/refs/custom/` for your own character pictures (used in every style)
- Earlier images are moved (not deleted) into the episode style's folders on the first run
- 4 new tests (47 total)
### Fixed
- Panel 22 redraw showed the same man twice: the panel listed only 박정훈 while its action was about 도윤, so 도윤 became "another person" with no portrait. People named in the action are now added to the panel (up to 4), each with their own reference image
- Talking panels still got an empty bubble: speech is now described as "gestures with one hand, lips slightly parted" — no "talk/speak" words in prompts

## v0.6.2 — 2026-12-03
First real drawing run (152 panels, ~6.5 s/panel on the RTX 5080): characters stayed consistent, but 27 panels (~18%) got AI-drawn speech bubbles with fake text.
### Fixed
- Cause: action descriptions about speech ("Do Yoon questions the location of Caldia") plus character names in the prompt — the model painted a bubble and wrote the names into it
- Prompts are now purely visual (`visual_text`):
  - character names / aliases / romanizations → "Character N" (or "another person" if not in the panel); leftover family names dropped ("Han Character 1" → "Character 1")
  - sentences with speech verbs (asks, explains, says, tells, talks, …) → "Character N talks with an expressive face and a natural hand gesture"
  - quoted text and "Text appears:" title-card text removed
  - prompts end with "Silent, wordless illustration." instead of mentioning speech bubbles (naming them made them more likely)
  - generic words (child, soldier, …) are never treated as names
- On the 152-panel episode: prompts containing names 142 → 0, speech verbs 46 → 0
- The drawing step rebuilds prompts from the latest sheets before drawing, so fixes apply to existing episodes without re-running the LLM
- LLM rule: `action` = only what the camera sees, never what is said
- 4 new tests (43 total)

## v0.6.1 — 2026-12-02
### Fixed
- 그림 그리기 before re-running `Install.bat` crashed with `No module named 'PIL'` — it now checks the image engine first and says to run `Install.bat` (lists what is missing)
- 1 new test (39 total)

## v0.6.0 — 2026-12-02
Stages [2] and [3]: drawing.
### Changed — image model
- FLUX.2 [dev] → **FLUX.2 [klein] 4B** (`black-forest-labs/FLUX.2-klein-4B`). [dev] is 32B: even 4-bit it needs ~24 GB and the official consumer setup uses a *remote* text encoder, which breaks the local-only rule. [klein] 4B fits the 5080 (~13 GB), supports multi-reference, needs 4 steps, and is Apache 2.0 (commercial use OK). `--model klein-9b` is available (non-commercial).
### Added
- `webtoon_ai/render.py` / `webtoon-render`:
  - [2] one portrait per character → `characters/refs/<id>.png` (replace with your own picture any time)
  - [3] one image per panel → `outputs/<ep>/images/NNNN.png`, image size by shot type, the panel's characters' portraits as reference images (max 4)
  - skips finished images (resume), `--panels 3,7-9 --redo` for new variations, seeds kept in `images/seeds.json`
  - pins itself to the image GPU (5080) via `webtoon-config.json`; single-GPU: unloads the LLM first
  - reference pictures normalized (RGB, size, aspect) so any user image works
  - clear messages for out-of-memory and download errors
- App: **🎨 그림 그리기** button + "다시 그릴 컷" field; Stop works for drawing too
- Storyboard shows drawn panels and character portraits
- Installer: step 5 installs PyTorch (CUDA 12.8 build for RTX 50xx) + diffusers; step 8 downloads FLUX.2 [klein] 4B (~16 GB); now 9 steps
- `ollama_ctl.unload_all()`
- 7 new tests (38 total); render path also verified against the real diffusers 0.43 `Flux2KleinPipeline` with a tiny random-weight model (text-only, 1 and 2 references, deterministic seeds)
### Changed
- Prompts tag at most 4 characters with "(reference image N)" — the model takes 4 references

## v0.5.2 — 2026-12-02
Fixes found in the first real run (152 panels): 34 panels with no characters, speakers not linked, 70% medium shots, places named `unknown`.
### Added
- **콘티 고치기** (app button) / `webtoon-story panels.json --repair`: repairs a finished episode without the LLM
  - re-links characters and speakers by normalized name / alias / name word (`doyoon`, `Do-yoon` → `do_yoon`; `렌` → `marcus_ren`)
  - fills panels with nobody in them from names in the action text, or from their speakers
  - tidies place names (`gyeonggi_do` → `gyeonggi do`; `unknown` keeps its description, loses the name)
  - rebuilds prompts and the storyboard; reports names it could not match and Latin-only character names
  - backup of the original: `panels.before-repair.json`
- 5 new tests (31 total)
### Changed
- Name matching everywhere is now normalized (case, spaces, `-`, `_`, apostrophes) and also uses unambiguous name words
- New panels with no characters are filled from their action text at generation time
- LLM rules:
  - character names in the novel's original script (Hangul), romanizations/nicknames as aliases
  - every person who appears or speaks — including the protagonist from the first panel — must be registered
  - `characters` must list every visible person; speakers must be known ids
  - shot rhythm: no shot type more than 2 in a row, `medium` at most ~1/3, close-ups for emotion, wide/establishing on scene changes
  - plain English place names, never ids or `unknown`
- A place with a useless name but a real description is kept (`place N`) instead of dropped

## v0.5.1 — 2026-12-02
Storyboard (콘티) preview.
### Added
- `webtoon_ai/storyboard.py`: `panels.json` → `storyboard.html`, a vertical webtoon-style preview that opens in any browser (offline)
  - cast and location sheets at the top (flags characters with no appearance)
  - each panel: number, shot type, characters, narration box, an empty frame sized by shot type with action / emotion / place / light, dialogue bubbles, collapsible image prompt (marks manual overrides)
  - warns when the episode is unfinished (stopped mid-way)
- App: **콘티 보기** button; the storyboard is also written automatically after a successful run
- `webtoon-board` command (`webtoon-board outputs/ep01/panels.json`)
- `docs/sample/`: sample anti-war episode (`panels.json` + `storyboard.html`)
- 2 new tests (26 total)

## v0.5.0 — 2026-12-02
One-click install and a desktop app.
### Added
- **`Install.bat`** (→ `scripts/install.ps1`): installs Python 3.13 and Ollama if missing (winget), unblocks downloaded files, creates `.venv`, installs the app, detects GPUs, downloads Gemma 3 12B, makes desktop + Start-menu shortcuts. Safe to re-run.
- **Desktop app** `webtoon_ai/app.py` (Korean UI): novel file picker, episode name, style / violence / model, fresh-run option, Start / Stop, open results folder, live log
  - starts Ollama itself — pinned to the 5060 Ti in two-GPU mode — and stops it on exit
  - downloads a missing model with progress
  - Stop + Start again resumes from the last finished chunk
- `webtoon_ai/gpu.py`: finds `nvidia-smi` (also outside PATH), lists GPUs, picks the LLM GPU (5060 Ti, else the smaller card), saves `webtoon-config.json`; `webtoon-gpu` command
- `webtoon_ai/ollama_ctl.py`: start/stop/check the Ollama server, model check, pull via API
- `Webtoon AI.bat` launcher, `Uninstall.bat` (keeps outputs/characters), app icon `assets/webtoon-ai.ico`
- `webtoon-ai` GUI entry point in `pyproject.toml`
- 10 new tests (24 total): GPU parsing/picking, config, app command building, fake Ollama server (status, tags, pull progress/errors, pinned restart)
### Changed
- `story.py`: unload default now also follows `webtoon-config.json` (two-GPU mode keeps Gemma loaded); `WEBTOON_SEPARATE_GPUS` still overrides
- `setx WEBTOON_SEPARATE_GPUS 1` is no longer needed — the installer's GPU config covers it
- README: "Install (one click, Windows)" section

## v0.4.2 — 2026-12-02
### Fixed
- `start-ollama-5060ti.ps1`: "nvidia-smi not found" on PCs where `nvidia-smi.exe` is not in PATH — now also searches System32, `Program Files\NVIDIA Corporation\NVSMI` and the driver store; if still missing, lists the GPUs Windows sees
### Docs
- README: unblock downloaded files with `Get-ChildItem -Recurse | Unblock-File` if Windows says the script is "not digitally signed"

## v0.4.1 — 2026-12-02
Two-GPU setup: **RTX 5060 Ti 16 GB → LLM (Gemma 3)**, **RTX 5080 16 GB → images (FLUX.2)**.
### Added
- `scripts/start-ollama-5060ti.ps1` — starts Ollama pinned to the 5060 Ti (found by name, pinned by UUID, set for that window only); `-GpuName` to pick another card
- `WEBTOON_SEPARATE_GPUS=1` environment variable → Gemma stays loaded after a run (no unload/reload between episodes)
- `--unload` flag (opposite of `--keep-loaded`)
- README: "Two-GPU setup" section
- 1 new test (14 total)
### Changed
- Target hardware: single RTX 5080 → RTX 5060 Ti (LLM) + RTX 5080 (images); single 16 GB GPU still supported
- Image stages (not built yet) planned with a `--gpu` option, default 5080

## v0.4.0 — 2026-12-02
Retargeted to a **near-photorealistic anti-war webtoon**.
### Added
- Style presets: `realistic` (new default: cinematic semi-realistic, muted colors, film grain, war-photography atmosphere) and `webtoon` (previous cel-shaded look); `--style` also accepts a custom sentence
- Anti-war storyboarding rules in the LLM prompt: period-accurate uniforms/gear/vehicles/environments, human cost over spectacle, no glorified violence, no characters modeled on real people
- `--violence implied|direct`
  - `implied` (default): horror through aftermath and symbolic close-ups
  - `direct`: realistic on-panel wounds and casualties, never gratuitous
- Style and violence mode saved in `panels.json` (kept on resume)
- `--rebuild --style <preset>` switches the art style of an existing episode without re-running the LLM
- 3 new tests (13 total)
### Changed
- Default style: `Korean webtoon style, clean line art, cel shading` → `realistic` preset
- `panels.json` format version 2 → 3 (adds `violence`; v2 files still load)

## v0.3.0 — 2026-11-27
Code review of `story.py` — bug fixes and robustness.
### Fixed
- Characters who first appear late in the novel were missing — character detection now runs on **every chunk**, not just the first ~6,000 chars
- Novels without blank lines between paragraphs became one giant chunk (context overflow) — now split on single newlines, then at sentence ends, then hard-cut
- Dialogue beyond 2 lines per panel was **silently dropped** — extra lines now go into follow-up panels (close-up on the speaker)
- Panels referring to a character by name or alias (e.g. "김민수") instead of id lost that character — names/aliases now resolve to ids
- Duplicate character ids from the LLM no longer overwrite each other (`minsu`, `minsu2`)
- Windows Notepad files with a BOM or Korean ANSI (CP949) encoding now load correctly
- Ollama's small default context window could truncate chunks silently — context set explicitly (`--ctx`, default 8192)
### Added
- **Resume:** progress saved after every chunk (atomic writes); re-run the same command to continue after a crash / Ctrl+C
- Finished `panels.json` is protected from accidental overwrite (`--fresh` to regenerate)
- **Location sheet** (`characters/locations.json`): each place keeps its first description → consistent backgrounds
- Gemma unloaded from VRAM at the end of the run (frees the GPU for FLUX.2; `--keep-loaded` to skip)
- Native Ollama API with forced JSON output (default); `--backend openai` for LM Studio / llama.cpp
- Clear error messages: Ollama not running, model not pulled (`ollama pull ...` hint)
- `pyproject.toml` → `pip install -e .` and the `webtoon-story` command
- Offline unit tests (`tests/test_story.py`, 10 tests, fake LLM)
### Changed
- Image prompts are now natural-language sentences (FLUX.2 follows them better than tag lists) and number characters by reference image
- One LLM call per chunk (characters + panels together) instead of a separate character pass
- `--rebuild` now also applies edits made to the series sheets
- Chunk size 3,000 → 2,500 chars
- Prompt explicitly forbids Chinese output

## v0.2.0 — 2026-11-27
### Changed
- LLM: Qwen3 14B → **Gemma 3 12B** (`gemma3:12b`, new default in `story.py`) — avoids stray Chinese output
- Image model: Qwen-Image-Edit → **FLUX.2 [dev]** for both character sheets and panels (multi-reference, quantized + CPU offload on 16 GB)
- Removed Qwen-Image-Edit, FLUX.1-dev and FLUX.1 Kontext from the plan
- README: VRAM note (LLM unloaded before image stage) and license note (FLUX.2 [dev] non-commercial)

## v0.1.1 — 2026-11-09
### Changed
- README: project is now explicitly **local only** (no cloud servers / paid APIs); removed the API LLM option
- `localhost` LLM endpoint documented as the user's own machine (Ollama / LM Studio)

## v0.1.0 — 2026-11-09
### Added
- `src/webtoon_ai/story.py` — stage [1] Novel → Panels
  - Paste novel text; no hand-written prompts needed
  - Auto character extraction → `characters/characters.json` (existing entries are kept)
  - Long text split into ~3,000-char chunks; previous panel passed along for continuity
  - Panels: shot type, characters, scene, action, emotion, narration, dialogue (max 2 lines)
  - Image prompts built in code from panel + character sheet (consistent descriptions)
  - Manual prompt mode: `prompt_override` per panel
  - `--rebuild` to regenerate prompts after editing the JSON
  - Works with any OpenAI-compatible local server (Ollama default, LM Studio, llama.cpp, vLLM)
  - Robust JSON parsing (strips `<think>` blocks and code fences, one retry)
### Changed
- README: input is now novel text; added "How it works", usage, and panel format

## v0.0.1 — 2026-11-09
- Repository created
- README with pipeline design and model choices
- Project folder scaffolding
