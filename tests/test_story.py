"""Offline tests for story.py - a fake LLM stands in for Ollama.

Run:  python -m unittest discover tests
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from webtoon_ai import story  # noqa: E402


def reply(new_characters=(), panels=()):
    return json.dumps({"new_characters": list(new_characters), "panels": list(panels)},
                      ensure_ascii=False)


MINSU = {"id": "minsu", "name": "민수", "aliases": ["김민수"],
         "appearance": "20-year-old man, short black hair, school uniform"}
JIWOO = {"id": "jiwoo", "name": "지우", "appearance": "20-year-old woman, long brown hair"}


class ChunkTests(unittest.TestCase):
    def test_no_blank_lines_and_long_paragraph(self):
        text = "\n".join(["민수는 걸었다. " * 50] * 10)          # single newlines only
        text += "\n" + "가" * 6000                              # no sentence end at all
        chunks = story.chunk_text(text, 1000)
        self.assertTrue(all(len(c) <= 1000 for c in chunks))
        self.assertEqual(sum(c.count("가") for c in chunks), 6000)

    def test_dialogue_quote_sentence_split(self):
        text = '"뭐라고?" 민수가 물었다. ' * 200
        self.assertTrue(all(len(c) <= 500 for c in story.chunk_text(text, 500)))


class EncodingTests(unittest.TestCase):
    def test_utf8_bom_and_cp949(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d, "a.txt"), Path(d, "b.txt")
            a.write_bytes("﻿비가 내렸다.\r\n".encode("utf-8"))
            b.write_bytes("비가 내렸다.".encode("cp949"))
            self.assertEqual(story.read_text_file(a), "비가 내렸다.\n")
            self.assertEqual(story.read_text_file(b), "비가 내렸다.")


class PanelTests(unittest.TestCase):
    def run_novel(self, replies, **kw):
        it = iter(replies)
        return story.novel_to_panels("x" * 10, lambda s, u: next(it), log=lambda *a: None, **kw)

    def test_characters_names_aliases_locations(self):
        data = self.run_novel([reply(
            new_characters=[MINSU, JIWOO],
            panels=[
                {"shot": "Close Up", "characters": ["김민수", "ghost"],      # alias + unknown
                 "location": "School Rooftop", "location_detail": "rusty railings, water tank",
                 "time_light": "dusk, light rain", "action": "turns around", "emotion": "shocked",
                 "narration": "비가 내렸다.", "dialogue": [{"speaker": "민수", "text": "뭐라고?"}]},
                {"shot": "wide", "characters": ["jiwoo", "minsu"],
                 "location": "school rooftop", "location_detail": "a DIFFERENT description",
                 "time_light": "night", "action": "they face each other", "dialogue": []},
            ])])
        p1, p2 = data["panels"]
        self.assertEqual(p1["shot"], "close-up")
        self.assertEqual(p1["characters"], ["minsu"])
        self.assertEqual(p1["dialogue"][0]["speaker"], "minsu")
        self.assertEqual(p1["location"], p2["location"])
        self.assertIn("rusty railings", p2["prompt"])            # first description is kept
        self.assertNotIn("DIFFERENT", p2["prompt"])
        self.assertIn("Character 1: 20-year-old woman", p2["prompt"])
        self.assertIn("Character 2: 20-year-old man", p2["prompt"])

    def test_new_character_in_later_chunk(self):
        text = "가. " * 400
        replies = iter([
            reply([MINSU], [{"characters": ["minsu"], "action": "walks"}]),
            reply([JIWOO], [{"characters": ["jiwoo", "minsu"], "action": "meet"}]),
            reply([], [{"characters": ["jiwoo"], "action": "leaves"}]),
        ])
        data = story.novel_to_panels(text, lambda s, u: next(replies), chunk_chars=500,
                                     log=lambda *a: None)
        self.assertEqual([c["id"] for c in data["characters"]], ["minsu", "jiwoo"])
        self.assertEqual(data["panels"][1]["characters"], ["jiwoo", "minsu"])

    def test_known_character_not_duplicated_and_id_collision(self):
        data = self.run_novel([reply(
            new_characters=[{"id": "m", "name": "김민수", "appearance": "x"},          # alias of known
                            {"id": "minsu", "name": "박민수", "appearance": "other man"}],  # id clash
            panels=[{"characters": ["m"], "action": "a"}])],
            characters=[MINSU])
        ids = [c["id"] for c in data["characters"]]
        self.assertEqual(ids, ["minsu", "minsu2"])
        self.assertEqual(data["panels"][0]["characters"], ["minsu"])

    def test_long_dialogue_is_split_not_dropped(self):
        lines = [{"speaker": "minsu" if i % 2 else "jiwoo", "text": f"line {i}"} for i in range(5)]
        data = self.run_novel([reply([MINSU, JIWOO], [{"characters": ["minsu", "jiwoo"],
                                                        "narration": "N", "dialogue": lines}])])
        got = [d["text"] for p in data["panels"] for d in p["dialogue"]]
        self.assertEqual(got, [f"line {i}" for i in range(5)])
        self.assertEqual(len(data["panels"]), 3)
        self.assertEqual(data["panels"][1]["narration"], "")
        self.assertEqual([p["id"] for p in data["panels"]], [1, 2, 3])

    def test_bad_json_retry_and_override(self):
        data = self.run_novel(["sorry, here you go: {broken", "```json\n" + reply(
            [MINSU], [{"characters": ["minsu"], "action": "sits"}]) + "\n```"])
        p = data["panels"][0]
        self.assertEqual(story.final_prompt(p), p["prompt"])
        p["prompt_override"] = "my own prompt"
        self.assertEqual(story.final_prompt(p), "my own prompt")


class StyleViolenceTests(unittest.TestCase):
    def test_presets_and_custom_style(self):
        self.assertEqual(story.resolve_style("SDXL_Anime"), story.STYLE_PRESETS["sdxl_anime"])
        self.assertEqual(story.resolve_style("oil painting"), "oil painting")
        self.assertIn("anime screencap", story.DEFAULT_STYLE)                              # Anima (v0.10.8)
        self.assertEqual(story.resolve_style("flux3"), story.STYLE_PRESETS["sdxl_anime"])   # removed trial style
        self.assertEqual(list(story.STYLE_PRESETS), ["anima", "sdxl_anime"])           # first = default
        self.assertEqual(story.resolve_style("sdxl_illustrious"), story.STYLE_PRESETS["anima"])  # removed
        old = "masterpiece, best quality, amazing quality, very aesthetic, absurdres, newest, anime coloring"
        self.assertEqual(story.style_key(old), "anima")                 # episodes saved with Illustrious
        self.assertEqual(story.resolve_style("sdxl_real"), story.STYLE_PRESETS["sdxl_anime"])     # removed
        self.assertEqual(story.resolve_style("sdxl_noobai"), story.STYLE_PRESETS["sdxl_anime"])   # removed

    def test_old_klein_styles_map_to_sdxl(self):
        # names and saved texts of the removed FLUX.2 [klein] styles
        self.assertEqual(story.resolve_style("realistic"), story.STYLE_PRESETS["sdxl_anime"])
        self.assertEqual(story.resolve_style("webtoon"), story.STYLE_PRESETS["sdxl_anime"])
        old = ("Cinematic semi-realistic illustration, realistic proportions and anatomy, muted desaturated "
               "colors, film grain, dramatic natural lighting, war photography atmosphere")
        self.assertEqual(story.style_key(old), "sdxl_anime")
        self.assertEqual(story.resolve_style(old), story.STYLE_PRESETS["sdxl_anime"])
        self.assertEqual(story.style_key("cinematic film still, photorealistic, highly detailed"), "sdxl_anime")
        self.assertEqual(story.style_key("Modern Korean action manhwa art, sharp"), "sdxl_anime")
        self.assertTrue(story.style_key("oil painting").startswith("custom-"))

    def test_violence_rule_reaches_llm(self):
        seen = []

        def llm(system, user):
            seen.append(system)
            return reply([MINSU], [{"characters": ["minsu"], "action": "a"}])

        story.novel_to_panels("x", llm, log=lambda *a: None)
        story.novel_to_panels("x", llm, violence="direct", log=lambda *a: None)
        self.assertIn("imply rather than show", seen[0])
        self.assertIn("show it truthfully", seen[1])
        self.assertIn("anti-war", seen[0])
        self.assertNotIn("VIOLENCE_RULE", seen[0])


class RepairTests(unittest.TestCase):
    CHARS = [{"id": "do_yoon", "name": "Do Yoon", "aliases": []},
             {"id": "marcus_ren", "name": "마커스 렌", "aliases": []},
             {"id": "kaia_tam", "name": "카이아 탐", "aliases": ["세이지"]}]

    def test_fuzzy_names(self):
        lk = story.char_lookup(self.CHARS)
        self.assertEqual(story.resolve_name("doyoon", lk), "do_yoon")
        self.assertEqual(story.resolve_name("Do-yoon", lk), "do_yoon")
        self.assertEqual(story.resolve_name("렌", lk), "marcus_ren")
        self.assertEqual(story.resolve_name("세이지", lk), "kaia_tam")
        self.assertIsNone(story.resolve_name("lens", lk))
        self.assertEqual(story.find_mentions("Han Do-yoon stands behind a burning SUV", lk), ["do_yoon"])
        self.assertEqual(story.find_mentions("Close-up of 렌’s face", lk), ["marcus_ren"])
        self.assertEqual(story.find_mentions("A lens flare at the rendezvous point", lk), [])

    def test_shared_name_word_is_not_used(self):
        lk = story.char_lookup([{"id": "a", "name": "김 민수"}, {"id": "b", "name": "김 지우"}])
        self.assertIsNone(story.resolve_name("김", lk))
        self.assertEqual(story.resolve_name("민수", lk), "a")

    def test_repair(self):
        data = {"style": "s", "characters": [dict(c) for c in self.CHARS],
                "locations": {"unknown": {"name": "unknown", "detail": "a warehouse"},
                              "caldia_branch": {"name": "caldia_branch", "detail": "old hotel"}},
                "panels": [
                    {"id": 1, "characters": [], "action": "Han Do-yoon stands", "location": "unknown",
                     "dialogue": [{"speaker": "lens", "text": "a"}], "prompt_override": None},
                    {"id": 2, "characters": ["doyoon"], "action": "x", "location": "caldia_branch",
                     "dialogue": [{"speaker": "doyoon", "text": "b"}], "prompt_override": None},
                    {"id": 3, "characters": [], "action": "the desert at dawn", "location": "gone",
                     "dialogue": [], "prompt_override": None},
                ]}
        r = story.repair(data)
        p1, p2, p3 = data["panels"]
        self.assertEqual(p1["characters"], ["do_yoon"])
        self.assertEqual(p2["characters"], ["do_yoon"])
        self.assertEqual(p2["dialogue"][0]["speaker"], "do_yoon")
        self.assertEqual(r["unresolved"], {"lens": 1})
        self.assertEqual(r["still_empty"], 1)
        self.assertEqual(p3["location"], "")
        self.assertEqual(data["locations"]["unknown"]["name"], "")
        self.assertEqual(data["locations"]["caldia_branch"]["name"], "caldia branch")
        self.assertIn("Setting: a warehouse", p1["prompt"])
        self.assertIn("Do Yoon", r["latin_names"])
        self.assertIn("lens", story.format_report(r))

    def test_ingest_fills_empty_panel_and_keeps_misnamed_place(self):
        it = iter([reply([MINSU], [{"characters": [], "action": "Minsu runs", "location": "unknown",
                                     "location_detail": "a burnt barn"}])])
        data = story.novel_to_panels("x", lambda s, u: next(it), log=lambda *a: None)
        p = data["panels"][0]
        self.assertEqual(p["characters"], ["minsu"])
        self.assertIn("a burnt barn", p["prompt"])


class VisualPromptTests(unittest.TestCase):
    """Names and speech in prompts make the image model paint text bubbles."""
    DY = {"id": "do_yoon", "name": "Do Yoon", "aliases": []}
    REN = {"id": "marcus_ren", "name": "마커스 렌", "aliases": []}
    KID = {"id": "unnamed_child", "name": "Unnamed Child", "aliases": []}

    def v(self, text, inside, outside=()):
        return story.visual_text(text, list(inside), list(outside))

    def test_speech_becomes_gesture(self):
        self.assertEqual(self.v("Do Yoon questions the location of Caldia.", [self.DY]),
                         "Character 1 gestures with one hand, lips slightly parted, focused expression")
        out = self.v("Marcus Ren explains that Do Yoon has a good eye.", [self.REN], [self.DY])
        self.assertNotIn("Do Yoon", out)
        self.assertNotIn("explains", out)

    def test_names_quotes_titles(self):
        self.assertEqual(self.v("Han Do-yoon stands behind a burning SUV.", [self.DY]),
                         "Character 1 stands behind a burning SUV")
        self.assertIn("Character 1’s face", self.v("Close-up of 렌’s face.", [self.REN]))
        self.assertEqual(self.v("Text appears: 'Part 2 Preview'", []), "")
        self.assertNotIn("move out", self.v('Do-yoon points. He shouts "move out".', [self.DY]))
        self.assertEqual(self.v("Do Yoon talks to another person.", [], [self.DY]),
                         "Another person gestures with one hand, lips slightly parted, focused expression")

    def test_generic_words_are_not_names(self):
        self.assertIn("a child", self.v("Do Yoon carries a child.", [self.DY], [self.KID]))

    def test_person_named_in_action_joins_the_panel(self):
        chars = [dict(self.DY, appearance="soldier"), {"id": "park", "name": "박정훈", "aliases": [],
                                                       "appearance": "grey tee"}]
        data = {"style": "s", "characters": chars, "locations": {},
                "panels": [{"id": 1, "shot": "medium", "characters": ["park"],
                            "action": "Do Yoon questions the location of Caldia.", "prompt_override": None}]}
        story.rebuild_prompts(data)
        p = data["panels"][0]
        self.assertEqual(p["characters"], ["park", "do_yoon"])
        self.assertIn("Character 2: soldier", p["prompt"])
        self.assertIn("Character 2 gestures", p["prompt"])
        self.assertNotIn("another person", p["prompt"].lower())
        for w in ("talk", "speak", "bubble"):
            self.assertNotIn(w, p["prompt"].lower())

    def test_prompt_has_no_bubble_words(self):
        p = {"shot": "medium", "characters": ["do_yoon"], "action": "Do Yoon asks about the plan.",
             "emotion": "curious"}
        prompt = story.build_prompt(p, {"do_yoon": dict(self.DY, appearance="man")}, {})
        for word in ("speech bubble", "lettering", "Do Yoon", "asks"):
            self.assertNotIn(word, prompt)
        self.assertTrue(prompt.endswith("Silent, wordless illustration."))


class HangulNameTests(unittest.TestCase):
    def test_alias_then_llm(self):
        chars = [{"id": "child", "name": "Unnamed Child", "aliases": ["아이"]},
                 {"id": "do_yoon", "name": "Do Yoon", "aliases": []},
                 {"id": "ren", "name": "마커스 렌", "aliases": []}]
        seen = []

        def llm(system, user):
            seen.append(user)
            return '{"names": {"Do Yoon": "한도윤"}}'

        changed = story.hangulize_names(chars, llm, log=lambda *a: None)
        self.assertEqual([c["name"] for c in chars], ["아이", "한도윤", "마커스 렌"])
        self.assertIn("Unnamed Child", chars[0]["aliases"])
        self.assertIn("Do Yoon", chars[1]["aliases"])
        self.assertEqual(seen, ['["Do Yoon"]'])                 # only names with no Hangul alias go to the LLM
        self.assertEqual(len(changed), 2)
        lk = story.char_lookup(chars)                            # old spellings still resolve
        self.assertEqual(story.resolve_name("Do-yoon", lk), "do_yoon")

    def test_llm_failure_is_harmless(self):
        chars = [{"id": "x", "name": "Edmund Keil", "aliases": []}]
        story.hangulize_names(chars, lambda s, u: "not json", log=lambda *a: None)
        self.assertEqual(chars[0]["name"], "Edmund Keil")

    def test_run_makes_hangul_names(self):
        replies = iter([reply([{"id": "dy", "name": "Do Yoon", "appearance": "man"}],
                              [{"characters": ["dy"], "action": "Do Yoon runs"}]),
                        '{"names": {"Do Yoon": "한도윤"}}'])
        data = story.novel_to_panels("x", lambda s, u: next(replies), log=lambda *a: None)
        self.assertEqual(data["characters"][0]["name"], "한도윤")
        self.assertEqual(data["panels"][0]["characters"], ["dy"])


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.novel, self.out = d / "novel.txt", d / "ep01" / "panels.json"
        self.chars, self.locs = d / "characters.json", d / "locations.json"
        self.novel.write_text("민수는 걸었다. " * 300, encoding="utf-8")
        self._orig = story.make_ollama_llm, story.unload_ollama
        story.unload_ollama = lambda *a: None

    def tearDown(self):
        story.make_ollama_llm, story.unload_ollama = self._orig
        self.tmp.cleanup()

    def cli(self, *extra):
        return story.main([str(self.novel), "-o", str(self.out), "--characters", str(self.chars),
                           "--locations", str(self.locs), "--chunk-chars", "1000", *extra])

    def test_resume_after_failure_and_refuse_overwrite(self):
        calls = {"n": 0}

        def flaky(system, user):
            calls["n"] += 1
            if calls["n"] == 2:
                raise story.LLMError("server died")
            return reply([MINSU], [{"characters": ["minsu"], "action": f"step {calls['n']}"}])

        story.make_ollama_llm = lambda *a, **k: flaky
        self.assertEqual(self.cli(), 1)                          # dies in chunk 2
        saved = json.loads(self.out.read_text(encoding="utf-8"))
        self.assertEqual(saved["progress"]["chunks_done"], 1)
        self.assertTrue(self.chars.exists())

        self.assertEqual(self.cli(), 0)                          # resumes
        done = json.loads(self.out.read_text(encoding="utf-8"))
        total = done["progress"]["chunks_total"]
        self.assertEqual(done["progress"]["chunks_done"], total)
        self.assertEqual(len(done["panels"]), total)
        self.assertEqual(len(done["characters"]), 1)

        self.assertEqual(self.cli(), 1)                          # finished file is protected
        self.assertEqual(self.cli("--fresh"), 0)

    def test_style_preset_saved_and_rebuild_switch(self):
        story.make_ollama_llm = lambda *a, **k: (
            lambda s, u: reply([MINSU], [{"characters": ["minsu"], "action": "a"}]))
        self.assertEqual(self.cli("--violence", "direct"), 0)
        data = json.loads(self.out.read_text(encoding="utf-8"))
        self.assertEqual(data["violence"], "direct")
        self.assertTrue(data["panels"][0]["prompt"].startswith("masterpiece"))
        story.main([str(self.out), "--rebuild", "--style", "sdxl_anime",
                    "--characters", str(self.chars), "--locations", str(self.locs)])
        data = json.loads(self.out.read_text(encoding="utf-8"))
        self.assertTrue(data["panels"][0]["prompt"].startswith("masterpiece, high score"))

    def test_unload_default_follows_env(self):
        import os
        calls = []
        story.make_ollama_llm = lambda *a, **k: (
            lambda s, u: reply([MINSU], [{"characters": ["minsu"], "action": "a"}]))
        story.unload_ollama = lambda *a: calls.append("unload")
        old = os.environ.pop(story.SEPARATE_GPUS_ENV, None)
        try:
            self.assertEqual(self.cli(), 0)
            os.environ[story.SEPARATE_GPUS_ENV] = "1"
            self.assertEqual(self.cli("--fresh"), 0)
            self.assertEqual(self.cli("--fresh", "--unload"), 0)
        finally:
            os.environ.pop(story.SEPARATE_GPUS_ENV, None)
            if old is not None:
                os.environ[story.SEPARATE_GPUS_ENV] = old
        self.assertEqual(calls, ["unload", "unload"])   # 1st and 3rd run only

    def test_repair_cli_backup(self):
        story.make_ollama_llm = lambda *a, **k: (
            lambda s, u: reply([MINSU], [{"characters": ["김민수"], "action": "a",
                                          "dialogue": [{"speaker": "Min-su", "text": "x"}]}]))
        self.assertEqual(self.cli(), 0)
        self.assertEqual(story.main([str(self.out), "--repair", "--characters", str(self.chars),
                                     "--locations", str(self.locs)]), 0)
        self.assertTrue(self.out.with_name("panels.before-repair.json").exists())

    def test_repair_renames_and_saves_sheet(self):
        story.make_ollama_llm = lambda *a, **k: (
            lambda s, u: reply([{"id": "dy", "name": "Do Yoon", "appearance": "man"}],
                               [{"characters": ["dy"], "action": "Do Yoon runs"}]))
        self.assertEqual(self.cli(), 0)                          # LLM gives no Hangul: name stays English
        r = story.repair_file(self.out, self.chars, self.locs, lambda s, u: '{"names": {"Do Yoon": "한도윤"}}')
        self.assertEqual(r["renamed"], ["Do Yoon -> 한도윤"])
        sheet = json.loads(self.chars.read_text(encoding="utf-8"))
        self.assertEqual(sheet[0]["name"], "한도윤")
        self.assertIn("Do Yoon", sheet[0]["aliases"])
        self.assertIn("이름 한글로 바꿈", story.format_report(r))

    def test_rebuild_uses_edited_sheet(self):
        story.make_ollama_llm = lambda *a, **k: (
            lambda s, u: reply([MINSU], [{"characters": ["minsu"], "action": "a"}]))
        self.assertEqual(self.cli(), 0)
        sheet = json.loads(self.chars.read_text(encoding="utf-8"))
        sheet[0]["appearance"] = "silver hair, red scarf"
        self.chars.write_text(json.dumps(sheet, ensure_ascii=False), encoding="utf-8")
        story.main([str(self.out), "--rebuild", "--characters", str(self.chars),
                    "--locations", str(self.locs)])
        data = json.loads(self.out.read_text(encoding="utf-8"))
        self.assertIn("silver hair", data["panels"][0]["prompt"])


if __name__ == "__main__":
    unittest.main()
