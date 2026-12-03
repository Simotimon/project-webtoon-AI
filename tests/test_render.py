"""Offline tests for render.py (a fake renderer stands in for FLUX.2)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PIL import Image  # noqa: E402

from webtoon_ai import app, render, story, storyboard  # noqa: E402

DATA = {
    "style": story.STYLE_PRESETS["realistic"],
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
        self.assertEqual((panels[0]["width"], panels[0]["height"]), render.SHOT_SIZE["wide"])
        self.assertEqual(panels[2]["prompt"], "MINE")                   # manual prompt wins
        self.assertTrue(all(p["width"] % 16 == 0 and p["height"] % 16 == 0 for p in panels))

    def test_run_resume_redo(self):
        fake = FakeRenderer()
        stats = render.run(self.panels, fake, self.root, log=lambda *a: None)
        self.assertEqual(stats["characters"], 2)
        self.assertEqual(stats["panels"], 3)
        self.assertTrue((self.root / "characters" / "refs" / "realistic" / "junho.png").exists())
        self.assertTrue((self.ep / "images" / "realistic" / "0002.png").exists())
        self.assertEqual([c["refs"] for c in fake.calls[2:]], [0, 2, 1])
        seeds = json.loads((self.ep / "images" / "realistic" / "seeds.json").read_text())
        self.assertEqual(set(seeds), {"1", "2", "3"})

        fake2 = FakeRenderer()                                         # nothing left to draw
        self.assertEqual(render.run(self.panels, fake2, self.root, log=lambda *a: None)["panels"], 0)
        self.assertEqual(fake2.calls, [])

        fake3 = FakeRenderer()                                         # redraw #2 -> new seed
        render.run(self.panels, fake3, self.root, selection={2}, redo=True, log=lambda *a: None)
        self.assertEqual(len(fake3.calls), 1)
        self.assertNotEqual(fake3.calls[0]["seed"], seeds["2"])
        self.assertEqual(json.loads((self.ep / "images" / "realistic" / "seeds.json").read_text())["2"],
                         fake3.calls[0]["seed"])

    def test_characters_only(self):
        fake = FakeRenderer()
        stats = render.run(self.panels, fake, self.root, characters_only=True, log=lambda *a: None)
        self.assertEqual((stats["characters"], stats["panels"]), (2, 0))

    def test_storyboard_shows_images_and_portraits(self):
        render.run(self.panels, FakeRenderer(), self.root, log=lambda *a: None)
        data = json.loads(self.panels.read_text(encoding="utf-8"))
        h = storyboard.render_html(data, "t", self.ep, self.root)
        self.assertIn('src="images/realistic/0001.png', h)
        self.assertIn("../../characters/refs/realistic/junho.png", h)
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

    def test_migrates_old_layout_and_styles_stay_separate(self):
        old_refs = self.root / "characters" / "refs"
        old_refs.mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(old_refs / "junho.png")            # v0.6 layout
        (self.ep / "images").mkdir()
        Image.new("RGB", (8, 8)).save(self.ep / "images" / "0001.png")
        data = json.loads(self.panels.read_text(encoding="utf-8"))
        data["style"] = "webtoon"
        self.panels.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        fake = FakeRenderer()
        render.run(self.panels, fake, self.root, log=lambda *a: None)
        self.assertTrue((old_refs / "webtoon" / "junho.png").exists())
        self.assertTrue((self.ep / "images" / "webtoon" / "0001.png").exists())
        self.assertFalse((self.ep / "images" / "0001.png").exists())
        self.assertEqual(len(fake.calls), 1 + 2)                         # sgt portrait + panels 2, 3
        fake2 = FakeRenderer()                                           # another style: all new
        render.run(self.panels, fake2, self.root, style="noir", log=lambda *a: None)
        self.assertEqual(len(fake2.calls), 2 + 3)
        self.assertTrue(all(c["prompt"].startswith("Black and white ink") or c["prompt"] == "MINE"
                            for c in fake2.calls))
        self.assertEqual(json.loads(self.panels.read_text(encoding="utf-8"))["style"], "webtoon")

    def test_style_test_page(self):
        fake = FakeRenderer()
        page = render.style_test(self.panels, fake, self.root, [2, 3], ["webtoon", "noir"],
                                 log=lambda *a: None)
        html = page.read_text(encoding="utf-8")
        self.assertIn("images/_styletest/noir/0002.png", html)
        self.assertIn("흑백 잉크", html)
        self.assertTrue((self.ep / "images" / "_styletest" / "webtoon" / "0003.png").exists())
        seeds = {c["seed"] for c in fake.calls if "reference portrait" not in c["prompt"]}
        self.assertEqual(len(seeds), 2)                                  # same seed per panel across styles
        self.assertFalse((self.ep / "images" / "webtoon").exists())     # episode images untouched

    def test_pick_and_set_style(self):
        self.assertEqual(render.pick_test_panels(DATA), [2, 1, 3])
        self.assertEqual(render.set_episode_style(self.panels, "manhwa"), "manhwa")
        self.assertIn("action manhwa", json.loads(self.panels.read_text(encoding="utf-8"))["style"])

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

    def test_sdxl_style_plan_and_engine_switch(self):
        data = json.loads(self.panels.read_text(encoding="utf-8"))
        data["style"] = story.resolve_style("sdxl_real")
        chars, panels = render.plan(data, self.ep, self.root)
        self.assertTrue(all(j["engine"] == "sdxl" for j in chars + panels))
        self.assertNotIn("준호", chars[0]["prompt"])                       # no names in portraits
        self.assertIsInstance(panels[1]["prompt"], list)                    # parts, fitted at draw time
        self.assertEqual(panels[2]["prompt"], "MINE")                       # manual prompt still wins
        self.assertTrue(str(chars[0]["out"]).endswith("refs/sdxl_real/junho.png"))

        made = []

        class FakeEngine:
            def __init__(self, name):
                made.append(name)

            def draw(self, *a):
                return Image.new("RGB", (8, 8))

            def close(self):
                made.append("close")

        multi = render.MultiRenderer()
        render.Renderer, render.SDXLRenderer, orig = (lambda *a, **k: FakeEngine("klein"),
                                                      lambda key, **k: FakeEngine(key),
                                                      (render.Renderer, render.SDXLRenderer))
        try:
            a = multi.for_engine("klein", "webtoon")
            self.assertIs(multi.for_engine("klein", "noir"), a)              # same model for klein styles
            multi.for_engine("sdxl", "sdxl_anime")
            multi.for_engine("sdxl", "sdxl_real")
        finally:
            render.Renderer, render.SDXLRenderer = orig
        self.assertEqual(made, ["klein", "close", "sdxl_anime", "close", "sdxl_real"])

    def test_style_test_mixes_engines(self):
        fake = FakeRenderer()
        render.style_test(self.panels, fake, self.root, [2], ["webtoon", "sdxl_anime"], log=lambda *a: None)
        prompts = [c["prompt"] for c in fake.calls]
        self.assertTrue(any(p.startswith("1boy") and p.endswith("cel shading") for p in prompts))
        self.assertTrue(any(p.startswith("Korean webtoon style") for p in prompts))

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
        # SDXL portraits from before the check are redrawn once; klein ones are kept
        old = self.root / "characters" / "refs" / "sdxl_anime"
        old.mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(old / "junho.png")
        fake5 = FakeRenderer()
        render.run(self.panels, fake5, self.root, characters_only=True, style="sdxl_anime", log=lambda *a: None)
        self.assertEqual(len(fake5.calls), 2)
        self.assertEqual(fake5.calls[0]["size"], render.SDXL_REF_SIZE)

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
        self.assertEqual(app.label_for(app.STYLES, "sdxl_real"), "SDXL 실사 (RealVisXL 5.0) (sdxl_real)")

    def test_episode_settings_and_violence_prompts(self):
        orig = app.OUTPUTS
        app.OUTPUTS = self.root / "outputs"
        try:
            self.assertEqual(app.episode_settings("ep01"), ("realistic", "implied"))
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
