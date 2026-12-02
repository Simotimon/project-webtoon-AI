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

    def test_render_command(self):
        cmd = app.build_render_command("ep01")
        self.assertEqual(cmd[1:4], ["-u", "-m", "webtoon_ai.render"])
        self.assertNotIn("--redo", cmd)
        cmd = app.build_render_command("ep01", " 3,7-9 ")
        self.assertEqual(cmd[-3:], ["--panels", "3,7-9", "--redo"])
        cmd = app.build_render_command("ep01", "", "noir")
        self.assertEqual(cmd[-3:], ["--style", "noir", "--set-style"])
        self.assertEqual(app.build_style_test_command("ep01")[-1], "--style-test")
        choices = app.draw_style_choices()
        self.assertIsNone(choices[app.KEEP_STYLE])
        self.assertEqual(len(choices), 1 + len(story.STYLE_PRESETS))


if __name__ == "__main__":
    unittest.main()
