"""Offline tests for render.py (a fake renderer stands in for SDXL)."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PIL import Image  # noqa: E402

from webtoon_ai import app, render, story, storyboard  # noqa: E402

DATA = {
    "style": story.STYLE_PRESETS["sdxl_illustrious"],
    "violence": "implied",
    "characters": [
        {"id": "junho", "name": "준호", "appearance": "19-year-old soldier"},
        {"id": "sgt", "name": "박 병장", "appearance": "26-year-old sergeant"},
        {"id": "unused", "name": "안 나옴", "appearance": "x"},
    ],
    "locations": {},
    "panels": [
        {"id": 1, "shot": "wide", "characters": [], "prompt": "empty village", "prompt_override": None,
         "dialogue": [], "action": "a"},
        {"id": 2, "shot": "medium", "characters": ["junho", "sgt"], "prompt": "two soldiers",
         "prompt_override": None, "dialogue": [], "action": "b"},
        {"id": 3, "shot": "full body", "characters": ["junho"], "prompt": "P3", "prompt_override": "MINE",
         "dialogue": [], "action": "c"},
    ],
}


class FakeRenderer:
    def __init__(self):
        self.calls = []

    def draw(self, prompt, refs, width, height, seed):
        if not isinstance(prompt, str):                       # SDXL: prompt parts
            prompt = render.fit_prompt(prompt, lambda s: len(s.split()), 200)
        self.calls.append({"prompt": prompt, "refs": len(refs), "size": (width, height), "seed": seed})
        return Image.new("RGB", (width // 16, height // 16), (90, 90, 90))


class RenderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ep = self.root / "outputs" / "ep01"
        self.ep.mkdir(parents=True)
        self.panels = self.ep / "panels.json"
        self.panels.write_text(json.dumps(DATA, ensure_ascii=False), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_parse_selection(self):
        self.assertIsNone(render.parse_selection(""))
        self.assertEqual(render.parse_selection("3, 7-9"), {3, 7, 8, 9})
        self.assertEqual(render.parse_selection("9-7"), {7, 8, 9})
        with self.assertRaises(ValueError):
            render.parse_selection("3,a")

    def test_plan(self):
        (self.root / "characters" / "refs" / "custom").mkdir(parents=True)
        Image.new("RGB", (4, 4)).save(self.root / "characters" / "refs" / "custom" / "sgt.jpg")  # own picture
        chars, panels = render.plan(DATA, self.ep, self.root)
        self.assertEqual([c["id"] for c in chars], ["junho"])          # sgt has a ref, unused not needed
        self.assertEqual([p["id"] for p in panels], [1, 2, 3])
        self.assertEqual(panels[1]["refs"], ["junho", "sgt"])
        self.assertEqual((panels[0]["width"], panels[0]["height"]), render.SDXL_SIZE["wide"])
        self.assertEqual(panels[2]["prompt"], "MINE")                   # manual prompt wins
        self.assertTrue(all(p["width"] % 16 == 0 and p["height"] % 16 == 0 for p in panels))

    def test_run_resume_redo(self):
        fake = FakeRenderer()
        stats = render.run(self.panels, fake, self.root, log=lambda *a: None)
        self.assertEqual(stats["characters"], 2)
        self.assertEqual(stats["panels"], 3)
        self.assertTrue((self.root / "characters" / "refs" / "sdxl_illustrious" / "junho.png").exists())
        self.assertTrue((self.ep / "images" / "sdxl_illustrious" / "0002.png").exists())
        self.assertEqual([c["refs"] for c in fake.calls[2:]], [0, 2, 1])
        seeds = json.loads((self.ep / "images" / "sdxl_illustrious" / "seeds.json").read_text())
        self.assertEqual(set(seeds), {"1", "2", "3"})

        fake2 = FakeRenderer()                                         # nothing left to draw
        self.assertEqual(render.run(self.panels, fake2, self.root, log=lambda *a: None)["panels"], 0)
        self.assertEqual(fake2.calls, [])

        fake3 = FakeRenderer()                                         # redraw #2 -> new seed
        render.run(self.panels, fake3, self.root, selection={2}, redo=True, log=lambda *a: None)
        self.assertEqual(len(fake3.calls), 1)
        self.assertNotEqual(fake3.calls[0]["seed"], seeds["2"])
        self.assertEqual(json.loads((self.ep / "images" / "sdxl_illustrious" / "seeds.json").read_text())["2"],
                         fake3.calls[0]["seed"])

    def test_characters_only(self):
        fake = FakeRenderer()
        stats = render.run(self.panels, fake, self.root, characters_only=True, log=lambda *a: None)
        self.assertEqual((stats["characters"], stats["panels"]), (2, 0))

    def test_storyboard_shows_images_and_portraits(self):
        render.run(self.panels, FakeRenderer(), self.root, log=lambda *a: None)
        data = json.loads(self.panels.read_text(encoding="utf-8"))
        h = storyboard.render_html(data, "t", self.ep, self.root)
        self.assertIn('src="images/sdxl_illustrious/0001.png', h)
        self.assertIn("../../characters/refs/sdxl_illustrious/junho.png", h)
        self.assertNotIn('class="frame"', h)                            # every panel has art now

    def test_prepare_ref(self):
        for size in [(20, 30), (5000, 500), (4000, 3000), (768, 1024)]:
            out = render.prepare_ref(Image.new("RGBA", size))
            w, h = out.size
            self.assertEqual(out.mode, "RGB")
            self.assertGreaterEqual(min(w, h), 64)
            self.assertLessEqual(max(w, h) / min(w, h), 4.01)
            self.assertLessEqual(w * h, 1024 * 1024 + 2048)
        self.assertEqual(render.prepare_ref(Image.new("RGB", (768, 1024))).size, (768, 1024))

    def test_missing_packages_message(self):
        import io, contextlib
        orig = render.missing_packages
        render.missing_packages = lambda: ["torch", "Pillow"]
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(render.main([str(self.panels)]), 3)
        finally:
            render.missing_packages = orig
        self.assertIn("Install.bat", buf.getvalue())
        self.assertIn("torch, Pillow", buf.getvalue())

    def test_old_klein_images_moved_aside_and_styles_stay_separate(self):
        old_refs = self.root / "characters" / "refs"
        old_refs.mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(old_refs / "junho.png")            # v0.6 layout (FLUX.2 [klein])
        (self.ep / "images").mkdir()
        Image.new("RGB", (8, 8)).save(self.ep / "images" / "0001.png")
        data = json.loads(self.panels.read_text(encoding="utf-8"))
        data["style"] = "webtoon"                                       # old klein style name
        self.panels.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        fake = FakeRenderer()
        render.run(self.panels, fake, self.root, log=lambda *a: None)
        self.assertTrue((old_refs / "_klein" / "junho.png").exists())   # kept, but not used
        self.assertTrue((self.ep / "images" / "_klein" / "0001.png").exists())
        self.assertFalse((self.ep / "images" / "0001.png").exists())
        self.assertTrue((self.ep / "images" / "sdxl_anime" / "0001.png").exists())
        self.assertEqual(len(fake.calls), 2 + 3)                         # new portraits + all panels
        fake2 = FakeRenderer()                                           # another style: all new
        render.run(self.panels, fake2, self.root, style="sdxl_illustrious", log=lambda *a: None)
        self.assertEqual(len(fake2.calls), 2 + 3)
        self.assertTrue(all(c["prompt"].startswith("masterpiece, best quality, amazing quality") or c["prompt"] == "MINE"
                            for c in fake2.calls))
        self.assertEqual(json.loads(self.panels.read_text(encoding="utf-8"))["style"], "webtoon")

    def test_style_test_page(self):
        fake = FakeRenderer()
        page = render.style_test(self.panels, fake, self.root, [2, 3], log=lambda *a: None)
        html = page.read_text(encoding="utf-8")
        self.assertIn("images/_styletest/sdxl_anime/0002.png", html)
        self.assertIn("애니/웹툰", html)
        self.assertIn("Anima", html)
        self.assertNotIn("실사", html)                                    # photoreal style removed
        self.assertTrue((self.ep / "images" / "_styletest" / "anima" / "0003.png").exists())
        prompts = [c["prompt"] for c in fake.calls]
        self.assertTrue(any(p.startswith("1boy") and p.endswith("cel shading") for p in prompts))
        self.assertTrue(any(p.startswith("masterpiece, best quality, score_7") for p in prompts))
        seeds = {c["seed"] for c in fake.calls if "upper body" not in c["prompt"]}
        self.assertEqual(len(seeds), 2)                                  # same seed per panel across styles
        # a comparison is drawn fresh every time (old pictures are not reused)
        fake2 = FakeRenderer()
        render.style_test(self.panels, fake2, self.root, [2, 3], styles=["sdxl_anime"], log=lambda *a: None)
        self.assertEqual(len([c for c in fake2.calls if "upper body" not in c["prompt"]]), 2)
        self.assertFalse((self.ep / "images" / "sdxl_illustrious").exists())   # episode images untouched

    def test_pick_and_set_style(self):
        self.assertEqual(render.pick_test_panels(DATA), [2, 1, 3])
        self.assertEqual(render.set_episode_style(self.panels, "sdxl_anime"), "sdxl_anime")
        self.assertIn("cel shading", json.loads(self.panels.read_text(encoding="utf-8"))["style"])
        self.assertEqual(render.set_episode_style(self.panels, "manhwa"), "sdxl_anime")   # old name

    def test_sdxl_prompt_parts(self):
        by_id = {"a": {"id": "a", "name": "Do Yoon", "appearance": "man, 30s, tactical gear"},
                 "b": {"id": "b", "name": "카이아", "appearance": "young woman, blonde hair, medical uniform"}}
        p = {"shot": "medium", "characters": ["a", "b"], "action": "Do Yoon asks 카이아 about the wound.",
             "emotion": "worried", "location": "x", "time_light": "night"}
        parts = render.sdxl_prompt_parts(p, by_id, {"x": {"name": "tent", "detail": "field hospital"}}, "TAGS")
        text = ", ".join(s for s, _ in parts)
        self.assertTrue(text.startswith("TAGS, 2 people, medium shot"))
        self.assertNotIn("Do Yoon", text)
        self.assertNotIn("카이아", text)
        self.assertNotIn("asks", text)
        self.assertIn("the man gestures", text)
        self.assertIn("on the left: man, 30s", text)
        self.assertIn("on the right: young woman", text)
        solo = render.sdxl_prompt_parts({"characters": [], "shot": "wide", "action": "Empty road"}, {}, {}, "T")
        self.assertIn(("no humans", 95), solo)

    def test_fit_prompt_drops_lowest_priority(self):
        parts = [("a b c", 100), ("d e", 50), ("f", 90), ("g h i j", 10)]
        count = lambda s: len(s.replace(",", " ").split())
        self.assertEqual(render.fit_prompt(parts, count, 99), "a b c, d e, f, g h i j")
        self.assertEqual(render.fit_prompt(parts, count, 6), "a b c, d e, f")
        self.assertEqual(render.fit_prompt(parts, count, 4), "a b c, f")
        self.assertEqual(render.fit_prompt(parts, count, 1), "a b c")

    def test_masks_and_face_crop(self):
        m = render.side_masks(2, 64, 32)
        self.assertEqual(m[0].getpixel((5, 5)), 255)
        self.assertEqual(m[0].getpixel((60, 5)), 0)
        self.assertEqual(m[1].getpixel((60, 5)), 255)
        self.assertEqual(render.face_crop(Image.new("RGB", (768, 1024))).size, (461, 482))

    def test_sdxl_plan_and_model_switch(self):
        data = json.loads(self.panels.read_text(encoding="utf-8"))
        chars, panels = render.plan(data, self.ep, self.root)
        self.assertTrue(all(j["model"] == "sdxl_illustrious" for j in chars + panels))
        self.assertNotIn("준호", chars[0]["prompt"])                       # no names in portraits
        self.assertIsInstance(panels[1]["prompt"], list)                    # parts, fitted at draw time
        self.assertEqual(panels[2]["prompt"], "MINE")                       # manual prompt still wins
        self.assertTrue(str(chars[0]["out"]).endswith("refs/sdxl_illustrious/junho.png"))
        data["style"] = "oil painting, thick brush strokes"                 # your own style tags
        chars, panels = render.plan(data, self.ep, self.root)
        self.assertTrue(all(j["model"] == "sdxl_anime" for j in chars + panels))   # drawn with the default
        self.assertTrue(chars[0]["prompt"].startswith("1boy, solo"))
        self.assertTrue(chars[0]["prompt"].endswith("oil painting, thick brush strokes"))
        self.assertIn("/refs/custom-", str(chars[0]["out"]))

        made = []

        class FakeEngine:
            def __init__(self, name):
                made.append(name)
                self.cfg = {"steps": 28}

            def draw(self, *a):
                return Image.new("RGB", (8, 8))

            def close(self):
                made.append("close")

        multi = render.MultiRenderer(steps=20)
        orig = render.SDXLRenderer
        render.SDXLRenderer = lambda key, **k: FakeEngine(key)
        try:
            a = multi.for_model("sdxl_anime")
            self.assertIs(multi.for_model("sdxl_anime"), a)                  # kept loaded
            self.assertEqual(a.cfg["steps"], 20)
            multi.for_model("sdxl_illustrious")
        finally:
            render.SDXLRenderer = orig
        self.assertEqual(made, ["sdxl_anime", "close", "sdxl_illustrious"])
        self.assertFalse(hasattr(render, "Renderer"))                        # FLUX.2 [klein] is gone

    def test_anime_tags_gender_and_sizes(self):
        man = {"id": "dy", "name": "한도윤", "appearance": "man, 30s, short dark hair, plate carrier, 2 pouches"}
        woman = {"id": "k", "name": "카이아", "appearance": "female, 20s, blonde hair"}
        kid = {"id": "c", "name": "아이", "appearance": "child, 10, dusty clothes"}
        self.assertEqual(render.subject_tags([man]), "1boy, solo, male focus, mature male")
        self.assertEqual(render.subject_tags([man, woman]), "1boy, 1girl, mature male")
        self.assertEqual(render.subject_tags([man, kid]), "1boy, child, male focus, mature male")
        self.assertEqual(render.subject_tags([]), "no humans, scenery")
        self.assertIn("feminine", render.gender_negative([man]))
        self.assertEqual(render.gender_negative([man, woman]), "")
        neg = render.sdxl_negative("implied", "sdxl_anime", [man])
        self.assertIn("worst quality", neg)
        self.assertIn("androgynous", neg)
        parts = render.sdxl_prompt_parts({"shot": "medium", "characters": ["dy"], "action": "한도윤 leans on the SUV"},
                                         {"dy": man}, {}, "QUALITY", tag_style=True)
        text = render.fit_prompt(parts, lambda s: len(s.split()), 200)
        self.assertTrue(text.startswith("1boy, solo, male focus, mature male, cowboy shot"))
        self.assertTrue(text.endswith("QUALITY"))
        self.assertIn("detailed background", text)
        for w, h in render.SDXL_SIZE.values():
            self.assertTrue(0.9e6 < w * h < 1.1e6 and w % 64 == 0 and h % 64 == 0)

    def test_portraits_redrawn_when_prompt_changes(self):
        fake = FakeRenderer()
        render.run(self.panels, fake, self.root, characters_only=True, log=lambda *a: None)
        n = len(fake.calls)
        fake2 = FakeRenderer()
        render.run(self.panels, fake2, self.root, characters_only=True, log=lambda *a: None)
        self.assertEqual(fake2.calls, [])                                   # same prompt: kept
        sheet = self.root / "characters" / "characters.json"
        chars = json.loads(self.panels.read_text(encoding="utf-8"))["characters"]
        chars[0]["appearance"] = "19-year-old soldier with a bandaged arm"
        sheet.write_text(json.dumps(chars, ensure_ascii=False), encoding="utf-8")
        fake3 = FakeRenderer()
        render.run(self.panels, fake3, self.root, characters_only=True, log=lambda *a: None)
        self.assertEqual(len(fake3.calls), 1)                               # only the edited one
        fake4 = FakeRenderer()
        render.run(self.panels, fake4, self.root, characters_only=True, redo_characters=True,
                   log=lambda *a: None)
        self.assertEqual(len(fake4.calls), n)
        # portraits from before the prompt check are redrawn once
        old = self.root / "characters" / "refs" / "sdxl_anime"
        old.mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(old / "junho.png")
        fake5 = FakeRenderer()
        render.run(self.panels, fake5, self.root, characters_only=True, style="sdxl_anime", log=lambda *a: None)
        self.assertEqual(len(fake5.calls), 2)
        self.assertEqual(fake5.calls[0]["size"], render.SDXL_REF_SIZE)

    @unittest.skipUnless(importlib.util.find_spec("diffusers") and importlib.util.find_spec("huggingface_hub"),
                         "image packages not installed")
    def test_download_removes_klein_and_fetches_sdxl(self):
        import huggingface_hub, diffusers
        cache = Path(self.tmp.name) / "hub"
        old = cache / "models--black-forest-labs--FLUX.2-klein-4B" / "snapshots" / "abc"
        old.mkdir(parents=True)
        (old / "w.bin").write_bytes(b"x" * 1000)
        keep = cache / "models--h94--IP-Adapter" / "snapshots" / "def"
        keep.mkdir(parents=True)
        (keep / "w.bin").write_bytes(b"y")

        class Repo:
            def __init__(self, rid, path):
                self.repo_id, self.repo_path, self.size_on_disk = rid, path, 1000

        class Cache:
            repos = [Repo("black-forest-labs/FLUX.2-klein-4B", old.parents[1]),
                     Repo("h94/IP-Adapter", keep.parents[1])]

        got = []
        orig = (huggingface_hub.scan_cache_dir, huggingface_hub.hf_hub_download, diffusers.DiffusionPipeline.download)

        def fake_pipe_download(repo, **k):
            if k.get("variant"):
                raise OSError("no fp16 variant")
            got.append(repo)

        huggingface_hub.scan_cache_dir = lambda: Cache()
        huggingface_hub.hf_hub_download = lambda repo, f, subfolder=None: got.append(f"{repo}/{subfolder}/{f}")
        diffusers.DiffusionPipeline.download = staticmethod(fake_pipe_download)
        try:
            import io, contextlib
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(render.main(["--download"]), 0)
        finally:
            (huggingface_hub.scan_cache_dir, huggingface_hub.hf_hub_download,
             diffusers.DiffusionPipeline.download) = orig
        self.assertFalse(old.parents[1].exists())                          # klein deleted
        self.assertTrue(keep.exists())                                      # everything else kept
        self.assertIn("klein", out.getvalue())
        self.assertEqual(got[0], "cagliostrolab/animagine-xl-4.0")
        self.assertNotIn("SG161222/RealVisXL_V5.0", got)                # photoreal style removed
        self.assertIn("SG161222/RealVisXL_V5.0", render.OLD_REPOS)      # its weights get deleted
        self.assertFalse(any("Illustrious" in g for g in got))          # trial styles: on first use
        self.assertIn("h94/IP-Adapter/models/image_encoder/model.safetensors", got)

    def test_trial_styles_illustrious_noobai_anima(self):
        data = json.loads(self.panels.read_text(encoding="utf-8"))
        data["panels"][0]["shot"] = "establishing"
        data["style"] = story.resolve_style("sdxl_illustrious")
        chars, panels = render.plan(data, self.ep, self.root)
        self.assertTrue(all(j["model"] == "sdxl_illustrious" for j in chars + panels))
        text = render.fit_prompt(panels[1]["prompt"], lambda s: len(s.split()), 500)
        self.assertTrue(text.startswith("masterpiece, best quality, amazing quality"))   # quality tags first
        self.assertIn("2boys, male focus, cowboy shot", text)
        self.assertNotIn("mature male", text)                                         # 19 and 26 years old
        self.assertTrue(chars[0]["prompt"].startswith("masterpiece"))
        self.assertEqual((panels[0]["width"], panels[0]["height"]), (1216, 832))      # no very wide frames
        self.assertEqual(panels[1]["refs"], ["junho", "sgt"])                          # faces still used
        self.assertIn("very displeasing", panels[1]["negative"])

        self.assertNotIn("sdxl_noobai", render.ALL_MODELS)                            # removed in v0.10.1
        self.assertIn("Laxhar/noobai-XL-1.1", render.OLD_REPOS)                        # installer deletes it

        data["style"] = story.resolve_style("anima")
        chars, panels = render.plan(data, self.ep, self.root)
        self.assertTrue(all(j["model"] == "anima" for j in chars + panels))
        self.assertIsInstance(panels[1]["prompt"], str)                                # no 75-token cut
        self.assertTrue(panels[1]["prompt"].startswith("masterpiece, best quality, score_7"))
        self.assertIn("on the right", panels[1]["prompt"])
        self.assertEqual(panels[1]["refs"], [])                                        # no face adapter
        self.assertIn("score_1", panels[1]["negative"])
        self.assertTrue(str(panels[1]["out"]).endswith("images/anima/0002.png"))

        multi = render.MultiRenderer()
        self.assertIsInstance(multi.for_model("anima"), render.AnimaRenderer)
        self.assertIsInstance(multi.for_model("sdxl_illustrious"), render.SDXLRenderer)
        fake = FakeRenderer()
        render.run(self.panels, fake, self.root, style="anima", log=lambda *a: None)
        self.assertTrue(all(c["refs"] == 0 for c in fake.calls))

    def test_pick_single_checkpoint(self):
        files = [("README.md", 1), ("Illustrious-XL-v2.0.safetensors", 6_900_000_000),
                 ("Illustrious-XL-v2.0-GUIDED.safetensors", 6_900_000_001), ("vae/x.safetensors", 9e9),
                 ("small-lora.safetensors", 10)]
        self.assertEqual(render.pick_checkpoint(files), "Illustrious-XL-v2.0.safetensors")
        self.assertIsNone(render.pick_checkpoint([("README.md", 1)]))

    def test_face_guidance_stops_partway_on_anime_models(self):
        class Pipe:
            def __init__(self):
                self.scales = []

            def set_ip_adapter_scale(self, s):
                self.scales.append(s)
        pipe = Pipe()
        cfg = render.SDXL_MODELS["sdxl_anime"]
        self.assertLess(cfg["ip_end"], 1)
        cb = render.ip_stop_callback(pipe, cfg, [[0.0, 0.0]])
        stop = int(cfg["steps"] * cfg["ip_end"])
        for step in range(cfg["steps"]):
            self.assertEqual(cb(None, step, 0, {"latents": 1}), {"latents": 1})
        self.assertEqual(pipe.scales, [[[0.0, 0.0]]])                       # switched off exactly once
        self.assertIsNone(render.ip_stop_callback(pipe, cfg, None))          # no faces: nothing to stop
        self.assertIsNone(render.ip_stop_callback(pipe, {"steps": 28}, 0.0))  # model without ip_end
        self.assertGreater(stop, 1)

    def test_render_log_file(self):
        import io
        out, err = sys.stdout, sys.stderr
        sys.stdout = io.StringIO()
        try:
            f = render.open_log(self.root, ["panels.json", "--style-test"])
            print("hello log")
            sys.stdout.write(" 47%|████▋     | 14/30 [00:18<00:21,  1.35s/it]\r")
            sys.stdout.flush()
        finally:
            f.close()
            sys.stdout, sys.stderr = out, err
        text = (self.root / "outputs" / render.LOG_NAME).read_text(encoding="utf-8")
        self.assertIn("webtoon-render panels.json --style-test", text)
        self.assertIn("hello log", text)
        self.assertNotIn("14/30", text)                                  # progress bars not logged

    def test_long_prompts_split_at_commas(self):
        count = lambda s: len(s.split()) + 2                # 1 token per word, plus start/end
        text = ", ".join(f"w{i} x y" for i in range(60))     # 180 words
        chunks = render.pack_chunks(text, count, size=75)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(count(c) <= 77 for c in chunks))
        self.assertEqual(", ".join(chunks), text)            # nothing lost, cut only at commas
        self.assertEqual(render.pack_chunks("", count), [""])
        self.assertGreater(render.SDXL_LONG_TOKENS, render.SDXL_TOKENS)
        parts = [("1boy", 99), ("worn tactical gear", 80), ("desert", 70), ("dawn light", 50)]
        self.assertIn("dawn light", render.fit_prompt(parts, count, render.SDXL_LONG_TOKENS))

    def test_anima_one_picture_one_look_and_empty_panels(self):
        data = json.loads(self.panels.read_text(encoding="utf-8"))
        data["style"] = story.resolve_style("anima")
        data["panels"].append({"id": 9, "shot": "wide", "characters": [], "action": "", "location": "",
                               "time_light": "dark"})
        chars, panels = render.plan(data, self.ep, self.root)
        self.assertNotIn(9, [j["id"] for j in panels])                 # empty scene break: not drawn
        two = panels[1]["prompt"]
        self.assertIn("all 2 people together in one shared scene, a single picture", two)
        self.assertTrue(two.startswith("masterpiece, best quality, score_7, safe, newest, anime screencap"))
        self.assertNotIn("shared scene", panels[2]["prompt"])           # one person: no hint
        neg = panels[1]["negative"]
        for t in ("split screen", "multiple views", "letterboxed", "western comics (style)", "english text"):
            self.assertIn(t, neg)
        # an episode saved with the v0.10.0 Anima style text keeps its folder and gets the new text
        old = "masterpiece, best quality, score_7, safe, newest, anime coloring"
        self.assertEqual(story.style_key(old), "anima")
        self.assertEqual(story.resolve_style(old), story.STYLE_PRESETS["anima"])
        logs = []
        render.run(self.panels, FakeRenderer(), self.root, characters_only=True, log=logs.append)
        self.assertFalse(any("empty panels" in m for m in logs))
        self.panels.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        render.run(self.panels, FakeRenderer(), self.root, log=logs.append)
        self.assertTrue(any("empty panels skipped" in m and "9" in m for m in logs))

    def test_voice_only_characters_are_not_drawn(self):
        caller = {"id": "unnamed_phone_caller", "name": "Unnamed Phone Caller",
                  "appearance": "Unknown, male voice, sounds amused and slightly pitying."}
        guy = {"id": "do_yoon", "name": "Do Yoon", "appearance": "man, 30s, short dark hair, lean build"}
        diego = {"id": "diego", "name": "Diego Barrella", "appearance": "male, 30s, tanned skin, muscular build"}
        self.assertTrue(story.is_offscreen(caller))
        self.assertFalse(story.is_offscreen(guy))
        self.assertFalse(story.is_offscreen({**caller, "offscreen": False}))     # the sheet decides
        data = {"title": "t", "style": story.resolve_style("anima"), "characters": [caller, guy, diego],
                "locations": {}, "panels": [
                    {"id": 1, "shot": "medium", "characters": ["do_yoon", "unnamed_phone_caller"],
                     "action": "Do Yoon holds his phone to his ear.", "location": "", "time_light": ""},
                    {"id": 2, "shot": "medium", "characters": ["do_yoon", "unnamed_phone_caller"],
                     "action": "Do Yoon replies to the phone caller.", "location": "", "time_light": ""},
                    {"id": 3, "shot": "medium", "characters": ["diego", "do_yoon"],
                     "action": "Diego Barrella grabs Do Yoon's duffel bag.", "emotion": "Diego Barrella: smug",
                     "location": "", "time_light": ""}]}
        story.rebuild_prompts(data)
        self.assertIn("holds his phone to his ear", data["panels"][0]["prompt"])  # 'phone' is not a name
        self.assertNotIn("Character 2", data["panels"][0]["prompt"])
        chars, panels = render.plan(data, self.ep, self.root)
        self.assertEqual(sorted(c["id"] for c in chars), ["diego", "do_yoon"])  # no portrait of a voice
        one = panels[0]["prompt"]
        self.assertIn("1boy, solo", one)
        self.assertNotIn("shared scene", one)
        self.assertIn("talking on a smartphone", panels[1]["prompt"])
        self.assertNotIn("talking on a smartphone", one)                       # already says phone
        three = panels[2]["prompt"]
        self.assertIn("the man on the left grabs the man on the right's duffel bag", three)
        self.assertIn("the man on the left: smug", three)

    def test_render_command(self):
        cmd = app.build_render_command("ep01")
        self.assertEqual(cmd[1:4], ["-u", "-m", "webtoon_ai.render"])
        self.assertNotIn("--redo", cmd)
        cmd = app.build_render_command("ep01", " 3,7-9 ")
        self.assertEqual(cmd[-3:], ["--panels", "3,7-9", "--redo"])
        cmd = app.build_render_command("ep01", "", "noir", "direct")
        self.assertEqual(cmd[-5:], ["--style", "noir", "--violence", "direct", "--set-style"])
        self.assertEqual(app.build_style_test_command("ep01")[-1], "--style-test")
        self.assertEqual(len(app.STYLES), len(story.STYLE_PRESETS))
        self.assertEqual(app.label_for(app.STYLES, "sdxl_anime"), "애니/웹툰 (Animagine XL 4.0) (sdxl_anime)")

    def test_episode_settings_and_violence_prompts(self):
        orig = app.OUTPUTS
        app.OUTPUTS = self.root / "outputs"
        try:
            self.assertEqual(app.episode_settings("ep01"), ("sdxl_illustrious", "implied"))
            self.assertEqual(app.episode_settings("nope"), (None, None))
        finally:
            app.OUTPUTS = orig
        p = {"shot": "wide", "characters": [], "action": "A soldier is shot near the burning truck"}
        calm = {"shot": "wide", "characters": [], "action": "Two friends share coffee"}
        self.assertIn("Restrained, non-graphic", story.build_prompt(p, {}, {}, "S", "implied"))
        self.assertIn("Unflinching", story.build_prompt(p, {}, {}, "S", "direct"))
        self.assertNotIn("Restrained", story.build_prompt(calm, {}, {}, "S", "implied"))
        self.assertIn("gore", render.sdxl_negative("implied"))
        self.assertNotIn("gore", render.sdxl_negative("direct"))
        parts = render.sdxl_prompt_parts(p, {}, {}, "T", "direct")
        self.assertIn(("realistic injuries, blood", 75), parts)
        render.set_episode_style(self.panels, None, "direct")
        self.assertEqual(json.loads(self.panels.read_text(encoding="utf-8"))["violence"], "direct")


if __name__ == "__main__":
    unittest.main()
