"""Webtoon AI desktop app (tkinter).

Pick a novel file, choose the look, press Start. The app starts Ollama on the
right GPU, downloads the model if needed, runs stage [1] (novel -> panels)
and streams the log. Launched from the desktop shortcut the installer makes:

    pythonw -m webtoon_ai.app
"""

from __future__ import annotations

import os
import queue
import re
import subprocess
import sys
import threading
from pathlib import Path

from . import __version__, gpu, ollama_ctl, storyboard
from .story import DEFAULT_MODEL, STYLE_LABELS, style_key

ROOT = gpu.PROJECT_ROOT
OUTPUTS = ROOT / "outputs"
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

STYLES = {f"{label} ({k})": k for k, label in STYLE_LABELS.items()}           # one list for 콘티 + 그림
VIOLENCE = {"암시 연출 (implied)": "implied", "직접 묘사 (direct)": "direct"}


def label_for(table: dict, value: str) -> str | None:
    return next((lbl for lbl, v in table.items() if v == value), None)


def episode_settings(episode: str) -> tuple[str | None, str | None]:
    """(style key, violence) saved in an episode, or (None, None)."""
    path = output_path(episode)
    try:
        import json
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None, None
    return style_key(data.get("style", "")), data.get("violence")


# ---------------------------------------------------------------- pure helpers

def episode_slug(name: str) -> str:
    s = re.sub(r'[<>:"/\\|?*\s]+', "_", name.strip()).strip("._")
    return s or "ep01"


def output_path(episode: str) -> Path:
    return OUTPUTS / episode_slug(episode) / "panels.json"


def console_python() -> str:
    """python.exe next to pythonw.exe, so the worker's output can be piped."""
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe":
        alt = exe.with_name("python.exe")
        if alt.exists():
            return str(alt)
    return str(exe)


def build_command(novel: str, episode: str, style: str, violence: str, model: str,
                  separate_gpus: bool, fresh: bool) -> list[str]:
    cmd = [console_python(), "-u", "-m", "webtoon_ai.story", novel,
           "-o", str(output_path(episode)), "--style", style, "--violence", violence,
           "--model", model.strip() or DEFAULT_MODEL,
           "--keep-loaded" if separate_gpus else "--unload"]
    if fresh:
        cmd.append("--fresh")
    return cmd


def stage1_status(novel: str | Path, out: Path) -> tuple[str, int]:
    """What ▶ 시작 would do with this episode: ('new', 0), ('resume', n) when a run
    of the same novel stopped part-way, or ('exists', n panels) when a finished or
    different storyboard is already there (the story step refuses to overwrite it)."""
    import hashlib
    from .story import CHUNK_CHARS, load_json, read_text_file
    if not Path(out).exists():
        return "new", 0
    old = load_json(out, {})
    n = len(old.get("panels", []))
    prog = old.get("progress", {})
    try:
        sha = hashlib.sha1(read_text_file(novel).encode("utf-8")).hexdigest()
    except OSError:
        sha = None
    if (prog.get("source_sha1") == sha and prog.get("chunk_chars") == CHUNK_CHARS
            and prog.get("chunks_done", 0) < prog.get("chunks_total", 0)):
        return "resume", n
    return "exists", n


def backup_episode(ep_dir: Path) -> list[Path]:
    """Before making a storyboard from scratch: keep the old panels.json and move
    the old pictures aside (new cuts reuse the same numbers, so old pictures would
    otherwise be taken as already drawn). Nothing is deleted."""
    import shutil
    import time
    stamp = time.strftime("%Y%m%d-%H%M%S")
    kept = []
    panels = ep_dir / "panels.json"
    if panels.exists():
        dst = ep_dir / f"panels.backup-{stamp}.json"
        shutil.copy2(panels, dst)
        kept.append(dst)
    images = ep_dir / "images"
    if images.exists():
        dst = ep_dir / f"images.backup-{stamp}"
        images.rename(dst)
        kept.append(dst)
    return kept


def build_render_command(episode: str, selection: str = "", style: str | None = None,
                         violence: str | None = None, redo_characters: bool = False) -> list[str]:
    cmd = [console_python(), "-u", "-m", "webtoon_ai.render", str(output_path(episode))]
    if redo_characters:
        cmd.append("--redo-characters")
    if style:
        cmd += ["--style", style]
    if violence:
        cmd += ["--violence", violence]
    if style or violence:
        cmd.append("--set-style")
    if selection.strip():
        cmd += ["--panels", selection.strip(), "--redo"]
    return cmd


def build_style_test_command(episode: str, selection: str = "") -> list[str]:
    cmd = [console_python(), "-u", "-m", "webtoon_ai.render", str(output_path(episode)), "--style-test"]
    if selection.strip():
        cmd.append(selection.strip())
    return cmd


def open_folder(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        os.startfile(path)  # noqa: S606
    else:
        subprocess.Popen(["xdg-open", str(path)])


# ------------------------------------------------------------------------ app

def main() -> int:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from tkinter.scrolledtext import ScrolledText

    cfg = gpu.load_config() or gpu.detect()
    q: queue.Queue = queue.Queue()
    state = {"server": None, "worker": None, "busy": False}

    root = tk.Tk()
    root.title(f"Webtoon AI  v{__version__}")
    root.geometry("760x600")
    root.minsize(620, 480)
    try:
        root.iconbitmap(str(ROOT / "assets" / "webtoon-ai.ico"))
    except Exception:
        pass

    style = ttk.Style()
    if "vista" in style.theme_names():
        style.theme_use("vista")

    frm = ttk.Frame(root, padding=14)
    frm.pack(fill="both", expand=True)
    frm.columnconfigure(1, weight=1)

    novel_var = tk.StringVar()
    ep_var = tk.StringVar(value="ep01")
    style_var = tk.StringVar(value=next(iter(STYLES)))
    vio_var = tk.StringVar(value=next(iter(VIOLENCE)))
    model_var = tk.StringVar(value=DEFAULT_MODEL)
    fresh_var = tk.BooleanVar(value=False)
    redraw_var = tk.StringVar()

    def browse():
        f = filedialog.askopenfilename(title="소설 파일 선택",
                                       filetypes=[("텍스트 파일", "*.txt"), ("모든 파일", "*.*")])
        if f:
            novel_var.set(f)
            if ep_var.get() == "ep01":
                ep_var.set(episode_slug(Path(f).stem))

    r = 0
    ttk.Label(frm, text="소설 파일").grid(row=r, column=0, sticky="w", pady=4)
    ttk.Entry(frm, textvariable=novel_var).grid(row=r, column=1, sticky="ew", padx=6)
    ttk.Button(frm, text="찾아보기…", command=browse).grid(row=r, column=2)
    r += 1
    ttk.Label(frm, text="에피소드 이름").grid(row=r, column=0, sticky="w", pady=4)
    ttk.Entry(frm, textvariable=ep_var, width=24).grid(row=r, column=1, sticky="w", padx=6)
    r += 1
    ttk.Label(frm, text="그림체").grid(row=r, column=0, sticky="w", pady=4)
    ttk.Combobox(frm, textvariable=style_var, values=list(STYLES), state="readonly",
                 width=36).grid(row=r, column=1, sticky="w", padx=6)
    r += 1
    ttk.Label(frm, text="폭력 표현").grid(row=r, column=0, sticky="w", pady=4)
    ttk.Combobox(frm, textvariable=vio_var, values=list(VIOLENCE), state="readonly",
                 width=36).grid(row=r, column=1, sticky="w", padx=6)
    r += 1
    settings_note = ttk.Label(frm, text="", foreground="#777")
    settings_note.grid(row=r, column=1, sticky="w", padx=6)
    r += 1

    def sync_from_episode(*_):
        """Show the episode's own settings so drawing never switches them by accident."""
        key, vio = episode_settings(ep_var.get())
        if key is None:
            settings_note.config(text="새 에피소드: 이 설정으로 콘티를 만들어요")
            return
        lbl = label_for(STYLES, key)
        if lbl:
            style_var.set(lbl)
        if label_for(VIOLENCE, vio or ""):
            vio_var.set(label_for(VIOLENCE, vio))
        settings_note.config(text="이 에피소드의 설정이에요. 바꾸고 그림 그리기를 누르면 그 설정으로 그려요")

    ep_var.trace_add("write", sync_from_episode)
    ttk.Label(frm, text="LLM 모델").grid(row=r, column=0, sticky="w", pady=4)
    ttk.Entry(frm, textvariable=model_var, width=28).grid(row=r, column=1, sticky="w", padx=6)
    r += 1
    ttk.Checkbutton(frm, text="처음부터 다시 만들기 (기존 결과 덮어쓰기)",
                    variable=fresh_var).grid(row=r, column=1, sticky="w", padx=6, pady=(2, 8))
    r += 1

    btns = ttk.Frame(frm)
    btns.grid(row=r, column=0, columnspan=3, sticky="w", pady=(0, 8))
    start_btn = ttk.Button(btns, text="▶ 시작")
    stop_btn = ttk.Button(btns, text="■ 중지", state="disabled")
    start_btn.pack(side="left")
    stop_btn.pack(side="left", padx=6)
    def show_board():
        path = output_path(ep_var.get())
        if not path.exists():
            messagebox.showinfo("Webtoon AI", f"아직 콘티가 없어요.\n먼저 ▶ 시작으로 만들어 주세요.\n\n({path})")
            return
        try:
            storyboard.open_in_browser(storyboard.write_storyboard(path))
        except Exception as e:
            messagebox.showerror("Webtoon AI", f"콘티를 열 수 없어요: {e}")

    def fix_board():
        path = output_path(ep_var.get())
        if not path.exists():
            messagebox.showinfo("Webtoon AI", f"고칠 콘티가 없어요.\n({path})")
            return
        if state["busy"]:
            return
        try:
            from .story import format_report, make_ollama_llm, repair_file
            llm = None
            if ollama_ctl.is_up():                       # Gemma can turn English names into Hangul
                llm = make_ollama_llm(ollama_ctl.OLLAMA_URL, model_var.get().strip() or DEFAULT_MODEL)
            else:
                log("(Ollama가 꺼져 있어서 영어 이름은 별칭으로만 한글화해요. ▶ 시작 한 번 후 다시 누르면 전부 바뀌어요)")
            report = repair_file(path, ROOT / "characters" / "characters.json",
                                 ROOT / "characters" / "locations.json", llm)
            log("\n[콘티 고치기]\n" + format_report(report))
            log(f"원본 백업: {path.with_name('panels.before-repair.json')}")
            storyboard.write_storyboard(path)
            log("콘티 다시 만듦 - '콘티 보기'로 확인하세요.")
        except Exception as e:
            messagebox.showerror("Webtoon AI", f"콘티 고치기 실패: {e}")

    ttk.Button(btns, text="콘티 보기", command=show_board).pack(side="left", padx=(0, 6))
    ttk.Button(btns, text="콘티 고치기", command=fix_board).pack(side="left", padx=(0, 6))
    ttk.Button(btns, text="결과 폴더 열기",
               command=lambda: open_folder(output_path(ep_var.get()).parent)).pack(side="left")
    r += 1

    ttk.Separator(frm).grid(row=r, column=0, columnspan=3, sticky="ew", pady=(0, 8))
    r += 1
    ttk.Label(frm, text="그림").grid(row=r, column=0, sticky="w")
    draw_row = ttk.Frame(frm)
    draw_row.grid(row=r, column=1, columnspan=2, sticky="w", padx=6)
    draw_btn = ttk.Button(draw_row, text="🎨 그림 그리기")
    draw_btn.pack(side="left")
    ttk.Label(draw_row, text="  다시 그릴 컷:").pack(side="left")
    ttk.Entry(draw_row, textvariable=redraw_var, width=12).pack(side="left", padx=4)
    ttk.Label(draw_row, text="예: 3,7-9  (비우면 아직 안 그린 컷 전부)", foreground="#777").pack(side="left")
    redo_chars_var = tk.BooleanVar(value=False)
    ttk.Checkbutton(draw_row, text="인물 얼굴 새로", variable=redo_chars_var).pack(side="left", padx=(10, 0))
    r += 1
    style_row = ttk.Frame(frm)
    style_row.grid(row=r, column=1, columnspan=2, sticky="w", padx=6, pady=(6, 0))
    compare_btn = ttk.Button(style_row, text="그림체 비교")
    compare_btn.pack(side="left")
    ttk.Label(style_row, text="  같은 컷 3개를 모든 그림체(3개)로 새로 그려서 비교 (5060 Ti 약 10분, 처음엔 모델 다운로드)",
              foreground="#777").pack(side="left")
    r += 1

    def gpu_text() -> str:
        return ("GPU: " + gpu.describe(cfg).replace("LLM ->", "LLM →").replace("images ->", "그림 →")
                .replace("(same card: LLM is unloaded before drawing)", "(같은 카드: 그리기 전에 LLM을 내려요)"))

    gpu_names = [g.get("name", "?") for g in cfg.get("gpus", [])]
    if len(gpu_names) > 1:
        ttk.Label(frm, text="그림 GPU").grid(row=r, column=0, sticky="w", pady=(6, 0))
        img_gpu_var = tk.StringVar(value=(cfg.get("image_gpu") or {}).get("name", gpu_names[0]))

        def on_gpu(_evt=None):
            if state["busy"]:
                return
            gpu.set_image_gpu(cfg, img_gpu_var.get())
            gpu.save_config(cfg)
            gpu_label.config(text=gpu_text())
            log(f"그림 GPU → {img_gpu_var.get()}")

        box = ttk.Combobox(frm, textvariable=img_gpu_var, values=gpu_names, state="readonly", width=30)
        box.grid(row=r, column=1, sticky="w", padx=6, pady=(6, 0))
        box.bind("<<ComboboxSelected>>", on_gpu)
        r += 1
    gpu_label = ttk.Label(frm, text=gpu_text(), foreground="#555")
    gpu_label.grid(row=r, column=0, columnspan=3, sticky="w")
    r += 1

    logbox = ScrolledText(frm, height=18, font=("Consolas", 10), state="disabled", wrap="word")
    logbox.grid(row=r, column=0, columnspan=3, sticky="nsew", pady=(6, 0))
    frm.rowconfigure(r, weight=1)

    def log(msg: str):
        q.put(msg)

    def pump():
        try:
            while True:
                msg = q.get_nowait()
                if msg == "\x00done":
                    state["busy"] = False
                    start_btn.config(state="normal")
                    draw_btn.config(state="normal")
                    compare_btn.config(state="normal")
                    stop_btn.config(state="disabled")
                    continue
                logbox.config(state="normal")
                logbox.insert("end", msg.rstrip() + "\n")
                logbox.see("end")
                logbox.config(state="disabled")
        except queue.Empty:
            pass
        root.after(100, pump)

    def run_job(cmd: list[str], model: str):
        try:
            OUTPUTS.mkdir(exist_ok=True)
            if not state["server"] or state["server"].poll() is not None:
                state["server"] = ollama_ctl.ensure_server(cfg, log, OUTPUTS / "ollama.log")
            if not ollama_ctl.has_model(model):
                log(f"모델 다운로드 중: {model} (처음 한 번만, 몇 분 걸려요)")
                if not ollama_ctl.pull(model, log):
                    log("모델 다운로드 실패. 모델 이름과 인터넷 연결을 확인하세요.")
                    return
            log("소설 → 컷 나누기 시작\n")
            code = stream(cmd)
            if code == 0:
                out = output_path(ep_var.get())
                log(f"\n완료! 결과: {out}")
                try:
                    board = storyboard.write_storyboard(out)
                    log(f"콘티: {board}  ('콘티 보기' 버튼으로 열기)")
                except Exception as e:
                    log(f"콘티 만들기 실패: {e}")
            elif state.get("stopped"):
                log("\n중지됨. 같은 설정으로 다시 시작하면 멈춘 곳부터 이어서 해요.")
            else:
                log("\n실패. 위의 메시지를 확인하세요.")
        except Exception as e:
            log(f"\n오류: {e}")
        finally:
            state["worker"] = None
            q.put("\x00done")

    def stream(cmd: list[str]) -> int:
        src = str(ROOT / "src")
        pp = os.environ.get("PYTHONPATH", "")
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1",
                   PYTHONPATH=src + (os.pathsep + pp if pp else ""))
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                env=env, creationflags=_NO_WINDOW)
        state["worker"] = proc
        for raw in proc.stdout:
            log(raw.decode("utf-8", "replace"))
        return proc.wait()

    def render_job(cmd: list[str], compare: bool = False):
        try:
            log("\n[그림체 비교]\n" if compare else "\n[그림 그리기] 처음엔 그림 모델 준비에 시간이 걸려요.\n")
            code = stream(cmd)
            if code == 0 and compare:
                page = output_path(ep_var.get()).parent / "style-test.html"
                log("\n비교 완료! 브라우저로 열어요. 마음에 드는 그림체를 고르고 '그림 그리기'를 누르세요.")
                if page.exists():
                    storyboard.open_in_browser(page)
            elif code == 0:
                log("\n그림 완료! '콘티 보기'로 확인하세요.")
            elif state.get("stopped"):
                log("\n중지됨. 다시 누르면 남은 컷부터 이어서 그려요.")
            else:
                log("\n실패. 위의 메시지를 확인하세요.")
        except Exception as e:
            log(f"\n오류: {e}")
        finally:
            state["worker"] = None
            q.put("\x00done")

    def begin_render(cmd: list[str], compare: bool):
        state.update(busy=True, stopped=False)
        for b in (start_btn, draw_btn, compare_btn):
            b.config(state="disabled")
        stop_btn.config(state="normal")
        threading.Thread(target=render_job, args=(cmd, compare), daemon=True).start()

    def compare_styles():
        if state["busy"]:
            return
        path = output_path(ep_var.get())
        if not path.exists():
            messagebox.showinfo("Webtoon AI", f"먼저 ▶ 시작으로 콘티를 만들어 주세요.\n({path})")
            return
        begin_render(build_style_test_command(ep_var.get()), True)

    def draw():
        if state["busy"]:
            return
        path = output_path(ep_var.get())
        if not path.exists():
            messagebox.showinfo("Webtoon AI", f"먼저 ▶ 시작으로 콘티를 만들어 주세요.\n({path})")
            return
        try:
            from .render import parse_selection
            parse_selection(redraw_var.get())
        except ValueError as e:
            messagebox.showwarning("Webtoon AI", f"컷 번호를 확인하세요: {e}")
            return
        begin_render(build_render_command(ep_var.get(), redraw_var.get(), STYLES[style_var.get()],
                                          VIOLENCE[vio_var.get()], redo_chars_var.get()), False)
        redo_chars_var.set(False)

    def start():
        if state["busy"]:
            return
        novel = novel_var.get().strip()
        if not novel or not Path(novel).is_file():
            messagebox.showwarning("Webtoon AI", "소설 파일(.txt)을 먼저 골라주세요.")
            return
        out = output_path(ep_var.get())
        fresh = fresh_var.get()
        status, n = stage1_status(novel, out)
        if status == "exists" and not fresh:
            fresh = messagebox.askyesno(
                "Webtoon AI",
                f"'{ep_var.get()}' 에피소드는 콘티가 이미 있어요 (컷 {n}개).\n\n"
                "[예] 처음부터 다시 만들기\n"
                "   - 지금 콘티는 panels.backup-날짜.json으로 보관해요\n"
                "   - 지금 그림은 images.backup-날짜 폴더로 옮겨둬요 (새 컷과 안 섞이게)\n\n"
                "[아니요] 그대로 두기\n"
                "   - 그림은 아래 '🎨 그림 그리기'나 '그림체 비교'로 그리면 돼요")
            if not fresh:
                log("그대로 뒀어요. 그림은 '🎨 그림 그리기'로 그리세요.")
                return
        if fresh and status != "new":
            for kept in backup_episode(out.parent):
                log(f"보관: {kept.name}")
        cmd = build_command(novel, ep_var.get(), STYLES[style_var.get()], VIOLENCE[vio_var.get()],
                            model_var.get(), bool(cfg.get("separate_gpus")), fresh)
        state.update(busy=True, stopped=False)
        start_btn.config(state="disabled")
        draw_btn.config(state="disabled")
        stop_btn.config(state="normal")
        threading.Thread(target=run_job, args=(cmd, model_var.get().strip() or DEFAULT_MODEL),
                         daemon=True).start()

    def stop_job():
        proc = state.get("worker")
        if proc and proc.poll() is None:
            state["stopped"] = True
            proc.terminate()

    def on_close():
        if state["busy"] and not messagebox.askyesno("Webtoon AI", "작업 중이에요. 중지하고 닫을까요?"):
            return
        stop_job()
        ollama_ctl.stop(state.get("server"))
        root.destroy()

    start_btn.config(command=start)
    draw_btn.config(command=draw)
    compare_btn.config(command=compare_styles)
    stop_btn.config(command=stop_job)
    root.protocol("WM_DELETE_WINDOW", on_close)

    if not cfg.get("gpus"):
        log("NVIDIA 그래픽카드를 못 찾았어요. 드라이버를 확인하세요.")
    if not ollama_ctl.find_ollama():
        log("Ollama가 설치돼 있지 않아요. Install.bat을 다시 실행하세요.")
    sync_from_episode()
    log("소설 파일을 고르고 ▶ 시작을 누르세요.")
    pump()
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
