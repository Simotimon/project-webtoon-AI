"""Offline tests for gpu.py, ollama_ctl.py and the app's helpers."""

import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from webtoon_ai import app, gpu, ollama_ctl, storyboard  # noqa: E402

SMI_TWO = """0, NVIDIA GeForce RTX 5080, GPU-aaaa-5080, 16303
1, NVIDIA GeForce RTX 5060 Ti, GPU-bbbb-5060ti, 16311
"""


class GpuTests(unittest.TestCase):
    def test_parse(self):
        g = gpu.parse_gpus(SMI_TWO + "garbage line\n")
        self.assertEqual([x["name"] for x in g], ["NVIDIA GeForce RTX 5080", "NVIDIA GeForce RTX 5060 Ti"])
        self.assertEqual(g[1]["uuid"], "GPU-bbbb-5060ti")
        self.assertEqual(g[0]["memory_mb"], 16303)

    def test_pick_prefers_5060ti(self):
        self.assertEqual(gpu.pick_llm_gpu(gpu.parse_gpus(SMI_TWO))["uuid"], "GPU-bbbb-5060ti")

    def test_pick_single_and_fallback(self):
        one = gpu.parse_gpus("0, NVIDIA GeForce RTX 5080, GPU-a, 16303\n")
        self.assertIsNone(gpu.pick_llm_gpu(one))
        two = gpu.parse_gpus("0, RTX 4090, GPU-big, 24564\n1, RTX 3060, GPU-small, 12288\n")
        self.assertEqual(gpu.pick_llm_gpu(two)["uuid"], "GPU-small")   # weaker card gets the LLM

    def test_detect_and_config_roundtrip(self):
        orig = gpu.list_gpus
        gpu.list_gpus = lambda smi=None: gpu.parse_gpus(SMI_TWO)
        try:
            cfg = gpu.detect()
        finally:
            gpu.list_gpus = orig
        self.assertTrue(cfg["separate_gpus"])
        self.assertIn("5080", cfg["image_gpu"]["name"])
        self.assertIn("LLM -> NVIDIA GeForce RTX 5060 Ti", gpu.describe(cfg))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "c.json")
            gpu.save_config(cfg, p)
            self.assertEqual(gpu.load_config(p), cfg)
            self.assertEqual(gpu.load_config(Path(d, "missing.json")), {})
        self.assertIn("not found", gpu.describe({"gpus": []}))


class ImageGpuChoiceTests(unittest.TestCase):
    def test_choose_5060_for_drawing(self):
        cfg = {"separate_gpus": True, "gpus": gpu.parse_gpus(SMI_TWO)}
        cfg["llm_gpu"] = gpu.pick_llm_gpu(cfg["gpus"])
        cfg["image_gpu"] = cfg["gpus"][0]
        self.assertFalse(gpu.image_shares_llm_gpu(cfg))
        gpu.set_image_gpu(cfg, "5060")
        self.assertEqual(cfg["image_gpu"]["uuid"], "GPU-bbbb-5060ti")
        self.assertTrue(gpu.image_shares_llm_gpu(cfg))
        self.assertIn("same card", gpu.describe(cfg))
        with self.assertRaises(ValueError):
            gpu.set_image_gpu(cfg, "4090")
        self.assertTrue(gpu.image_shares_llm_gpu({"separate_gpus": False}))


class AppHelperTests(unittest.TestCase):
    def test_episode_slug(self):
        self.assertEqual(app.episode_slug("  1화: 비 오는 날 "), "1화_비_오는_날")
        self.assertEqual(app.episode_slug("..."), "ep01")

    def test_build_command(self):
        cmd = app.build_command("C:/n.txt", "ep 02", "realistic", "implied", "", True, False)
        self.assertEqual(cmd[1:4], ["-u", "-m", "webtoon_ai.story"])
        self.assertIn("--keep-loaded", cmd)
        self.assertIn("gemma3:12b", cmd)
        self.assertTrue(cmd[cmd.index("-o") + 1].endswith(str(Path("ep_02", "panels.json"))))
        cmd = app.build_command("n.txt", "ep", "webtoon", "direct", "my:model", False, True)
        self.assertIn("--unload", cmd)
        self.assertIn("--fresh", cmd)
        self.assertIn("my:model", cmd)


class StoryboardTests(unittest.TestCase):
    DATA = {
        "style": "Cinematic", "violence": "implied",
        "characters": [{"id": "minsu", "name": "민수", "appearance": "young soldier"},
                       {"id": "x", "name": "<script>alert(1)</script>", "appearance": ""}],
        "locations": {"trench": {"name": "trench", "detail": "mud"}},
        "panels": [
            {"id": 1, "shot": "wide", "characters": ["minsu"], "location": "trench",
             "action": "crouches & waits", "narration": "포성이 멎었다.",
             "dialogue": [{"speaker": "minsu", "text": "\"조용하네\""}], "prompt": "P1", "prompt_override": None},
            {"id": 2, "characters": ["ghost"], "dialogue": [], "prompt": "P2", "prompt_override": "MY PROMPT"},
        ],
        "progress": {"chunks_done": 1, "chunks_total": 3},
    }

    def test_render(self):
        h = storyboard.render_html(self.DATA, "ep01 콘티")
        self.assertIn("포성이 멎었다.", h)
        self.assertIn("&quot;조용하네&quot;", h)
        self.assertIn("crouches &amp; waits", h)
        self.assertNotIn("<script>alert", h)                    # escaped
        self.assertIn("MY PROMPT", h)
        self.assertNotIn(">P2<", h)                             # override wins
        self.assertIn("1/3", h)                                 # unfinished warning
        self.assertIn("외모 설정 없음", h)
        self.assertIn("--r:48%", h)                             # wide frame

    def test_write(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "ep01", "panels.json")
            p.parent.mkdir()
            p.write_text(json.dumps(self.DATA, ensure_ascii=False), encoding="utf-8")
            out = storyboard.write_storyboard(p)
            self.assertEqual(out.name, "storyboard.html")
            self.assertIn("ep01 콘티", out.read_text(encoding="utf-8"))


class FakeOllama(BaseHTTPRequestHandler):
    models = ["gemma3:12b"]

    def log_message(self, *a):
        pass

    def _json(self, obj):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(obj).encode())

    def do_GET(self):
        if self.path == "/api/version":
            self._json({"version": "0.0-test"})
        elif self.path == "/api/tags":
            self._json({"models": [{"name": m} for m in self.models]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.end_headers()
        if body["model"] == "bad":
            self.wfile.write(b'{"error":"pull model manifest: file does not exist"}\n')
            return
        lines = [{"status": "pulling manifest"}]
        lines += [{"status": "pulling abc", "total": 1000, "completed": c} for c in range(0, 1001, 50)]
        lines += [{"status": "verifying sha256 digest"}, {"status": "success"}]
        for ln in lines:
            self.wfile.write((json.dumps(ln) + "\n").encode())


class OllamaCtlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), FakeOllama)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.orig = ollama_ctl.OLLAMA_URL
        ollama_ctl.OLLAMA_URL = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        ollama_ctl.OLLAMA_URL = cls.orig
        cls.srv.shutdown()

    def test_up_and_models(self):
        self.assertTrue(ollama_ctl.is_up())
        self.assertTrue(ollama_ctl.has_model("gemma3:12b"))
        self.assertFalse(ollama_ctl.has_model("gemma3:27b"))

    def test_pull_progress_and_error(self):
        logs = []
        self.assertTrue(ollama_ctl.pull("gemma3:12b", logs.append))
        pct = [x for x in logs if "%" in x]
        self.assertEqual(len(pct), 11)                     # 0%, 10%, ... 100%
        self.assertEqual(logs[-1], "success")
        logs.clear()
        self.assertFalse(ollama_ctl.pull("bad", logs.append))
        self.assertIn("pull error", logs[-1])

    def test_ensure_server_single_gpu_uses_running(self):
        logs = []
        self.assertIsNone(ollama_ctl.ensure_server({"separate_gpus": False}, logs.append))
        self.assertIn("already running", logs[0])

    def test_ensure_server_two_gpus_restarts_pinned(self):
        calls = {}
        o_stop, o_start, o_wait = ollama_ctl.stop_all, ollama_ctl.start, ollama_ctl.wait_up
        ollama_ctl.stop_all = lambda: calls.setdefault("stopped", True)
        ollama_ctl.start = lambda uuid, log_path=None: calls.setdefault("uuid", uuid) and "proc"
        ollama_ctl.wait_up = lambda timeout=40: True
        try:
            cfg = {"separate_gpus": True, "llm_gpu": {"uuid": "GPU-bbbb", "name": "RTX 5060 Ti"}}
            proc = ollama_ctl.ensure_server(cfg, lambda m: None)
        finally:
            ollama_ctl.stop_all, ollama_ctl.start, ollama_ctl.wait_up = o_stop, o_start, o_wait
        self.assertTrue(calls["stopped"])
        self.assertEqual(calls["uuid"], "GPU-bbbb")
        self.assertEqual(proc, "proc")


if __name__ == "__main__":
    unittest.main()


class RedoCharactersTest(unittest.TestCase):
    def test_flag(self):
        from webtoon_ai import app
        self.assertIn("--redo-characters", app.build_render_command("ep", "", None, None, True))
        self.assertNotIn("--redo-characters", app.build_render_command("ep"))


class Stage1ExistingTest(unittest.TestCase):
    def test_status_and_backup(self):
        import hashlib, json, tempfile
        from webtoon_ai import app, story
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            novel = d / "novel.txt"
            novel.write_text("어느 날 아침.", encoding="utf-8")
            ep = d / "ep"
            ep.mkdir()
            out = ep / "panels.json"
            self.assertEqual(app.stage1_status(novel, out), ("new", 0))
            sha = hashlib.sha1(story.read_text_file(novel).encode("utf-8")).hexdigest()
            prog = {"source_sha1": sha, "chunk_chars": story.CHUNK_CHARS, "chunks_done": 1, "chunks_total": 3}
            out.write_text(json.dumps({"panels": [{"id": 1}], "progress": prog}), encoding="utf-8")
            self.assertEqual(app.stage1_status(novel, out), ("resume", 1))           # stopped part-way
            prog["chunks_done"] = 3
            out.write_text(json.dumps({"panels": [{"id": 1}, {"id": 2}], "progress": prog}), encoding="utf-8")
            self.assertEqual(app.stage1_status(novel, out), ("exists", 2))           # finished: ask first
            (ep / "images" / "sdxl_anime").mkdir(parents=True)
            (ep / "images" / "sdxl_anime" / "0001.png").write_bytes(b"x")
            kept = app.backup_episode(ep)
            self.assertEqual(len(kept), 2)
            self.assertTrue(out.exists())                                          # still there until overwritten
            self.assertFalse((ep / "images").exists())                             # moved aside, not deleted
            self.assertTrue(any((k / "sdxl_anime" / "0001.png").exists() for k in kept if k.is_dir()))
