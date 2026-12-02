"""panels.json -> storyboard.html (a vertical, webtoon-like preview).

No images yet: each panel is drawn as an empty frame shaped by its shot type,
with the action, characters, place, narration and dialogue laid out the way
the finished webtoon will read. Opens in any browser, works offline.

    webtoon-board outputs/ep01/panels.json          # writes + opens storyboard.html
    webtoon-board outputs/ep01/panels.json --no-open
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
import webbrowser
from pathlib import Path

# frame height as % of width, per shot type (vertical-scroll proportions)
FRAME_RATIO = {
    "establishing": 42, "wide": 48, "full body": 80, "medium": 60,
    "close-up": 54, "extreme close-up": 38,
}
SHOT_KO = {
    "establishing": "설정샷", "wide": "와이드", "full body": "풀샷", "medium": "미디엄",
    "close-up": "클로즈업", "extreme close-up": "익스트림 클로즈업",
}


def _e(s) -> str:
    return html.escape(str(s or ""), quote=True)


def render_html(data: dict, title: str = "Storyboard", ep_dir: Path | None = None,
                root: Path | None = None) -> str:
    """ep_dir: folder of panels.json (to show drawn images/NNNN.png);
    root: project folder (to show character portraits)."""
    from .story import style_key
    key = style_key(data.get("style", ""))
    chars = {c["id"]: c for c in data.get("characters", [])}
    locs = data.get("locations", {})
    panels = data.get("panels", [])
    prog = data.get("progress", {})

    def name(cid: str) -> str:
        return chars[cid]["name"] if cid in chars else cid

    def portrait(cid: str) -> str:
        if not (root and ep_dir):
            return ""
        refs = root / "characters" / "refs"
        for d in (refs / "custom", refs / key, refs):
            for ext in (".png", ".jpg", ".jpeg", ".webp"):
                f = d / f"{cid}{ext}"
                if f.exists():
                    return f'<img class="ref" src="{_e(Path(os.path.relpath(f, ep_dir)).as_posix())}" alt="">'
        return ""

    cast_html = "".join(
        f'<li>{portrait(c["id"])}<b>{_e(c["name"])}</b> <code>{_e(c["id"])}</code>'
        f'<span>{_e(c.get("appearance")) or "<i>외모 설정 없음 — characters.json에서 채워주세요</i>"}</span></li>'
        for c in chars.values()) or "<li>없음</li>"
    loc_html = "".join(
        f'<li><b>{_e(v.get("name") or "(이름 없음)")}</b><span>{_e(v.get("detail"))}</span></li>'
        for v in locs.values()) or "<li>없음</li>"

    cards = []
    for p in panels:
        shot = p.get("shot", "medium")
        ratio = FRAME_RATIO.get(shot, 95)
        _l = locs.get(p.get("location", ""), {})
        loc = _l.get("name") or (_l.get("detail", "")[:40] + "…" if len(_l.get("detail", "")) > 40 else _l.get("detail", ""))
        who = " · ".join(_e(name(c)) for c in p.get("characters", []))
        meta = []
        if loc:
            meta.append(f"📍 {_e(loc)}")
        if p.get("time_light"):
            meta.append(f"🕒 {_e(p['time_light'])}")
        bubbles = "".join(
            f'<div class="line"><span class="who">{_e(name(d.get("speaker", "")) or "?")}</span>'
            f'<span class="bubble">{_e(d.get("text"))}</span></div>'
            for d in p.get("dialogue", []))
        narration = f'<div class="narr">{_e(p["narration"])}</div>' if p.get("narration") else ""
        override = p.get("prompt_override")
        prompt = override or p.get("prompt", "")
        tag = '<span class="ovr">직접 입력</span>' if override else ""
        img = ""
        if ep_dir is not None:
            fname = f"{int(p.get('id', 0)):04d}.png"
            for f in (ep_dir / "images" / key / fname, ep_dir / "images" / fname):
                if f.exists():
                    rel = Path(os.path.relpath(f, ep_dir)).as_posix()
                    img = f'<img class="art" src="{_e(rel)}?v={int(f.stat().st_mtime)}" alt="#{_e(p.get("id"))}">'
                    break
        cards.append(f"""
<article class="panel" id="p{_e(p.get('id'))}">
  <header><span class="num">#{_e(p.get('id'))}</span><span class="shot">{_e(SHOT_KO.get(shot, shot))}</span>
  <span class="cast">{who or "인물 없음"}</span></header>
  {narration}
  {img or f"""<div class="frame" style="--r:{ratio}%">
    <div class="inner">
      <p class="action">{_e(p.get('action'))}</p>
      {f'<p class="emotion">{_e(p.get("emotion"))}</p>' if p.get('emotion') else ''}
      <p class="meta">{' &nbsp; '.join(meta)}</p>
    </div>
  </div>"""}
  {f'<p class="cap">{_e(p.get("action"))}</p>' if img else ''}
  {f'<div class="dialogue">{bubbles}</div>' if bubbles else ''}
  <details><summary>그림 프롬프트 {tag}</summary><p>{_e(prompt)}</p></details>
</article>""")

    unfinished = ""
    if prog.get("chunks_total") and prog.get("chunks_done", 0) < prog["chunks_total"]:
        unfinished = (f'<p class="warn">아직 진행 중 / 중단됨: {prog["chunks_done"]}/{prog["chunks_total"]} 구간까지만 '
                      f'들어 있어요.</p>')

    return f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_e(title)}</title>
<style>
:root {{ --bg:#16181c; --card:#1f2228; --frame:#2a2e35; --line:#3a3f48; --fg:#e6e3dd;
        --muted:#9a968e; --accent:#c9a46a; --bubble:#f3f1ec; --bubble-fg:#1b1b1b; --narr:#2f2a22; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--fg);
       font:15px/1.6 "Malgun Gothic","Apple SD Gothic Neo","Noto Sans KR",system-ui,sans-serif; }}
main {{ max-width:720px; margin:0 auto; padding:24px 16px 80px; }}
h1 {{ font-size:22px; margin:0 0 4px; }}
.sub {{ color:var(--muted); font-size:13px; margin:0 0 18px; }}
.warn {{ background:#4a2f1e; padding:8px 12px; border-radius:8px; }}
.sheets {{ display:grid; gap:12px; grid-template-columns:1fr 1fr; margin-bottom:28px; }}
@media (max-width:600px) {{ .sheets {{ grid-template-columns:1fr; }} }}
.sheet {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 14px; }}
.sheet h2 {{ font-size:13px; color:var(--accent); margin:0 0 6px; letter-spacing:.05em; }}
.sheet ul {{ list-style:none; margin:0; padding:0; font-size:13px; }}
.sheet li {{ padding:5px 0; border-top:1px solid var(--line); }}
.sheet li:first-child {{ border-top:0; }}
.sheet li span {{ display:block; color:var(--muted); }}
code {{ color:var(--muted); font-size:11px; }}
.panel {{ margin:0 0 34px; }}
.panel header {{ display:flex; gap:8px; align-items:center; font-size:12px; color:var(--muted); margin-bottom:6px; }}
.num {{ color:var(--accent); font-weight:700; }}
.shot {{ border:1px solid var(--line); border-radius:99px; padding:0 8px; }}
.cast {{ margin-left:auto; color:var(--fg); }}
.narr {{ background:var(--narr); border-left:3px solid var(--accent); padding:8px 12px; margin-bottom:6px;
        font-style:italic; }}
.frame {{ position:relative; width:100%; padding-top:var(--r); background:var(--frame);
         border:2px solid #0b0c0e; outline:1px solid var(--line); }}
.inner {{ position:absolute; inset:0; padding:16px 18px; display:flex; flex-direction:column;
         justify-content:center; text-align:center; overflow:auto; }}
.action {{ margin:0 0 6px; font-size:15px; }}
.emotion {{ margin:0 0 6px; color:var(--accent); font-size:13px; }}
.meta {{ margin:0; color:var(--muted); font-size:12px; }}
.dialogue {{ margin-top:8px; display:flex; flex-direction:column; gap:6px; }}
.line {{ display:flex; gap:8px; align-items:flex-start; }}
.who {{ flex:0 0 auto; font-size:12px; color:var(--muted); padding-top:6px; min-width:3em; text-align:right; }}
.bubble {{ background:var(--bubble); color:var(--bubble-fg); border-radius:16px; padding:6px 14px; }}
details {{ margin-top:6px; font-size:12px; color:var(--muted); }}
details p {{ margin:6px 0 0; font-family:Consolas,monospace; white-space:pre-wrap; }}
.ovr {{ color:var(--accent); }}
.art {{ display:block; width:100%; height:auto; border:2px solid #0b0c0e; outline:1px solid var(--line); }}
.cap {{ margin:4px 0 0; font-size:12px; color:var(--muted); }}
.ref {{ float:right; width:52px; height:70px; object-fit:cover; border-radius:6px; margin:0 0 4px 8px; }}
.sheet li {{ overflow:hidden; }}
</style></head>
<body><main>
<h1>{_e(title)}</h1>
<p class="sub">컷 {len(panels)}개 · 인물 {len(chars)}명 · 장소 {len(locs)}곳 · 폭력 표현: {_e(data.get('violence', '-'))}
<br>그림체: {_e(data.get('style', ''))}</p>
{unfinished}
<section class="sheets">
  <div class="sheet"><h2>등장인물</h2><ul>{cast_html}</ul></div>
  <div class="sheet"><h2>장소</h2><ul>{loc_html}</ul></div>
</section>
{''.join(cards) or '<p>컷이 없어요.</p>'}
</main></body></html>
"""


def write_storyboard(panels_path: str | Path, out: str | Path | None = None) -> Path:
    panels_path = Path(panels_path)
    data = json.loads(panels_path.read_text(encoding="utf-8-sig"))
    out = Path(out) if out else panels_path.with_name("storyboard.html")
    title = f"{panels_path.parent.name} 콘티"
    from .gpu import PROJECT_ROOT
    out.write_text(render_html(data, title, panels_path.parent, PROJECT_ROOT), encoding="utf-8")
    return out


def open_in_browser(path: Path) -> None:
    webbrowser.open(path.resolve().as_uri())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="webtoon-board", description="panels.json -> storyboard.html")
    ap.add_argument("panels", help="panels.json")
    ap.add_argument("-o", "--output", help="default: storyboard.html next to panels.json")
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args(argv)
    out = write_storyboard(args.panels, args.output)
    print(f"storyboard -> {out}")
    if not args.no_open:
        open_in_browser(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
