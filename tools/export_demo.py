"""Build the static results demo (site/demo/) from saved pipeline results.

The dashboard's own report renderers (render_report_body,
render_productivity_report_body, render_safety_report_body) are executed
against a stand-in for `streamlit` that writes HTML instead of drawing widgets.
The demo page therefore shows exactly what the dashboard shows — same charts,
same numbers, same tables — but as plain files that GitHub Pages can serve
instantly, with no server and nothing to wake up.

Usage (from the repo root, after tools/run_demo_analysis.py):
    python tools/export_demo.py
"""

import ast
import html
import io
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import types

import markdown as md
import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

RAW = "demo_raw"
OUT = os.path.join("site", "demo")
ASSETS = os.path.join(OUT, "assets")
FILES = os.path.join(OUT, "files")
LIVE_APP_URL = "../live/"


# ── Stand-in for streamlit ────────────────────────────────────────────────────

class _Ctx:
    """Collects HTML for one container (page, column, tab, expander)."""

    _figs = []        # shared list of plotly figure JSON strings
    _counter = [0]

    def __init__(self):
        self.parts = []

    # context-manager protocol: `with col:` makes this the active container
    def __enter__(self):
        _stack.append(self)
        return self

    def __exit__(self, *exc):
        _stack.pop()
        return False

    def html(self):
        return "".join(p if isinstance(p, str) else p.html() for p in self.parts)

    # text
    def markdown(self, text, unsafe_allow_html=False, **_):
        text = str(text)
        if text.strip() == "---":
            self.parts.append("<hr>")
            return
        self.parts.append(f'<div class="md">{md.markdown(text)}</div>')

    def write(self, text, **_):
        self.markdown(text)

    def header(self, text, **_):
        self.parts.append(f"<h3>{_inline(text)}</h3>")

    def subheader(self, text, **_):
        self.parts.append(f"<h4>{_inline(text)}</h4>")

    def caption(self, text, **_):
        self.parts.append(f'<p class="cap">{_inline(text)}</p>')

    def _note(self, kind, text):
        self.parts.append(f'<div class="note note-{kind}">{_inline(text)}</div>')

    def info(self, text, **_):
        self._note("info", text)

    def success(self, text, **_):
        self._note("ok", text)

    def warning(self, text, **_):
        self._note("warn", text)

    def error(self, text, **_):
        self._note("err", text)

    def metric(self, label, value, delta=None, **_):
        d = f'<div class="m-delta">{html.escape(str(delta))}</div>' if delta not in (None, "") else ""
        self.parts.append(
            f'<div class="metric"><div class="m-label">{html.escape(str(label))}</div>'
            f'<div class="m-value">{html.escape(str(value))}</div>{d}</div>')

    # data
    def dataframe(self, df, **_):
        if not isinstance(df, pd.DataFrame):
            df = pd.DataFrame(df)
        self.parts.append('<div class="table-wrap">'
                          + df.to_html(index=False, border=0, classes="df", escape=True)
                          + "</div>")

    def plotly_chart(self, fig, **_):
        fig.update_layout(autosize=True)
        fig.layout.width = None
        idx = len(_Ctx._figs)
        _Ctx._figs.append(fig.to_json())
        h = fig.layout.height or 450
        self.parts.append(f'<div class="chart" data-fig="{idx}" style="height:{h}px"></div>')

    def image(self, img, caption=None, **_):
        src = _save_image(img)
        if not src:
            return
        cap = f"<figcaption>{html.escape(caption)}</figcaption>" if caption else ""
        self.parts.append(f'<figure><img src="{src}" alt="{html.escape(caption or "")}" '
                          f'>{cap}</figure>')

    def text_area(self, label, value="", **_):
        self.parts.append(f'<label class="cap">{html.escape(label)}</label>'
                          f'<pre class="log">{html.escape(str(value))}</pre>')

    def download_button(self, label, data, file_name=None, mime=None, **_):
        file_name = file_name or re.sub(r"\W+", "_", label).strip("_") + ".txt"
        os.makedirs(FILES, exist_ok=True)
        mode = "wb" if isinstance(data, (bytes, bytearray)) else "w"
        with open(os.path.join(FILES, file_name), mode, **({} if mode == "wb" else {"encoding": "utf-8"})) as f:
            f.write(data)
        self.parts.append(f'<a class="dl" href="files/{html.escape(file_name)}" download>'
                          f'⬇ {html.escape(label)}</a>')

    # interactive widgets have nothing to do in a static page
    def button(self, label, **_):
        return False

    def text_input(self, label, value="", **_):
        return value

    def selectbox(self, label, options, index=0, **_):
        return list(options)[index] if options else None

    # layout
    def columns(self, spec, **_):
        n = spec if isinstance(spec, int) else len(spec)
        weights = [1] * n if isinstance(spec, int) else list(spec)
        cols = [_Ctx() for _ in range(n)]
        self.parts.append(_Columns(cols, weights))
        return cols

    def tabs(self, labels):
        tabs = [_Ctx() for _ in labels]
        self.parts.append(_Tabs(list(labels), tabs))
        return tabs

    def expander(self, label, expanded=False, **_):
        box = _Ctx()
        self.parts.append(_Expander(label, box, expanded))
        return box

    def container(self, **_):
        box = _Ctx()
        self.parts.append(box)
        return box

    def empty(self):
        return self.container()


class _Columns:
    def __init__(self, cols, weights):
        self.cols, self.weights = cols, weights

    def html(self):
        tmpl = " ".join(f"{w}fr" for w in self.weights)
        inner = "".join(f'<div class="col">{c.html()}</div>' for c in self.cols)
        return f'<div class="cols" style="grid-template-columns:{tmpl}">{inner}</div>'


class _Tabs:
    def __init__(self, labels, tabs):
        self.labels, self.tabs = labels, tabs

    def html(self):
        _Ctx._counter[0] += 1
        gid = f"t{_Ctx._counter[0]}"
        btns = "".join(
            f'<button role="tab" aria-selected="{str(i == 0).lower()}" '
            f'data-target="{gid}-{i}">{_inline(l)}</button>' for i, l in enumerate(self.labels))
        panes = "".join(
            f'<div class="pane" id="{gid}-{i}"{"" if i == 0 else " hidden"}>{t.html()}</div>'
            for i, t in enumerate(self.tabs))
        return f'<div class="subtabs"><div class="tablist" role="tablist">{btns}</div>{panes}</div>'


class _Expander:
    def __init__(self, label, box, expanded):
        self.label, self.box, self.expanded = label, box, expanded

    def html(self):
        o = " open" if self.expanded else ""
        return f'<details{o}><summary>{_inline(self.label)}</summary>{self.box.html()}</details>'


def _inline(text):
    """Render short markdown (bold, code, emoji) without a wrapping <p>."""
    out = md.markdown(str(text))
    return re.sub(r"^<p>(.*)</p>$", r"\1", out.strip(), flags=re.S)


def _save_image(img):
    os.makedirs(ASSETS, exist_ok=True)
    if isinstance(img, str):
        if not os.path.exists(img):
            return None
        name = os.path.basename(img)
        im = Image.open(img).convert("RGB")
    else:
        arr = np.asarray(img)
        _Ctx._counter[0] += 1
        name = f"img{_Ctx._counter[0]}.jpg"
        im = Image.fromarray(arr.astype(np.uint8)).convert("RGB")
    if im.width > 1280:
        im = im.resize((1280, int(im.height * 1280 / im.width)))
    name = os.path.splitext(name)[0] + ".jpg"
    im.save(os.path.join(ASSETS, name), quality=84)
    return f"assets/{name}"


_page = _Ctx()
_stack = [_page]


class _SessionState(dict):
    __getattr__ = dict.get

    def __setattr__(self, k, v):
        self[k] = v


def _make_st_module():
    st = types.ModuleType("streamlit")

    def proxy(name):
        return lambda *a, **k: getattr(_stack[-1], name)(*a, **k)

    for name in [n for n in dir(_Ctx) if not n.startswith("_")]:
        setattr(st, name, proxy(name))
    st.session_state = _SessionState()
    st.rerun = lambda *a, **k: None
    st.stop = lambda *a, **k: None
    st.sidebar = _Ctx()
    return st


# ── Load the dashboard's report renderers without running its UI ──────────────

def load_dashboard_functions(st):
    src = open("dashboard.py", encoding="utf-8").read()
    tree = ast.parse(src)
    keep = []
    for node in tree.body:
        # Top-level UI begins with the sidebar; everything needed is above it.
        if isinstance(node, ast.With):
            break
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names]
            if any(n in ("streamlit", "ensure_models") for n in names):
                continue
            keep.append(node)
        elif isinstance(node, (ast.FunctionDef, ast.Assign, ast.AnnAssign)):
            keep.append(node)
    module = ast.Module(body=keep, type_ignores=[])
    ns = {"st": st, "__name__": "dashboard_demo"}
    exec(compile(module, "dashboard.py", "exec"), ns)
    return ns


# ── Clip assembly ─────────────────────────────────────────────────────────────

def build_clip(analysis):
    frames = os.path.join(RAW, f"{analysis}_frames")
    if not os.path.isdir(frames) or not os.listdir(frames):
        return None
    os.makedirs(ASSETS, exist_ok=True)
    out = os.path.join(ASSETS, f"{analysis}.mp4")
    # Aim for a ~30 s clip whatever the number of saved frames.
    fps = max(6, min(24, round(len(os.listdir(frames)) / 30)))
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
        "-pattern_type", "sequence", "-i", os.path.join(frames, "%06d.jpg"),
        "-vf", "scale=1280:-2", "-c:v", "libx264", "-preset", "slow", "-crf", "30",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", out,
    ], check=True)
    # poster = middle frame
    names = sorted(os.listdir(frames))
    Image.open(os.path.join(frames, names[len(names) // 2])).save(
        os.path.join(ASSETS, f"{analysis}_poster.jpg"), quality=80)
    return f"assets/{analysis}.mp4"


def renumber_frames(analysis):
    """ffmpeg's image sequence needs contiguous numbers."""
    d = os.path.join(RAW, f"{analysis}_frames")
    if not os.path.isdir(d):
        return
    names = sorted(n for n in os.listdir(d) if n.endswith(".jpg"))
    for i, n in enumerate(names):
        os.rename(os.path.join(d, n), os.path.join(d, f"tmp_{i:06d}.jpg"))
    for i in range(len(names)):
        os.rename(os.path.join(d, f"tmp_{i:06d}.jpg"), os.path.join(d, f"{i:06d}.jpg"))


def real_seconds_per_frame(video_name, default=5):
    """Real-world seconds per video frame, from the clock burned into the
    footage (first vs last frame). The dashboard asks the user for this
    ("Timelapse Interval"); here we measure it so real-world times are right."""
    path = os.path.join(RAW, "video", video_name)
    if not os.path.exists(path):
        return default
    import cv2
    from timestamp_ocr import read_timestamp, timestamp_to_seconds
    import config
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    reads = []
    for f in (30, n - 30):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, frame = cap.read()
        ts, _ = read_timestamp(frame, config.TIMESTAMP_REGION) if ok else (None, None)
        if ts:
            reads.append((f, timestamp_to_seconds(ts)))
    cap.release()
    if len(reads) == 2 and reads[1][1] > reads[0][1]:
        return round((reads[1][1] - reads[0][1]) / (reads[1][0] - reads[0][0]), 3)
    return default


def load_raw(analysis):
    p = os.path.join(RAW, f"{analysis}.pkl")
    if not os.path.exists(p):
        return None
    with open(p, "rb") as f:
        return pickle.load(f)


# ── Page assembly ─────────────────────────────────────────────────────────────

def render_section(fn, *args):
    global _page
    box = _Ctx()
    _stack.append(box)
    try:
        fn(*args)
    finally:
        _stack.pop()
    return box.html()


def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(ASSETS)

    st = _make_st_module()
    sys.modules["streamlit"] = st
    ns = load_dashboard_functions(st)

    # Point the renderers' image paths into a scratch folder we control.
    work = os.path.join(RAW, "render")
    os.makedirs(work, exist_ok=True)
    ns["_PROD_HEATMAP_PATH"] = os.path.join(work, "productivity_heatmap.png")
    ns["_PROD_SPAGHETTI_PATH"] = os.path.join(work, "productivity_spaghetti.png")

    sections, meta = [], {}

    raw = load_raw("progress")
    if raw:
        res = raw["result"]
        renumber_frames("progress")
        clip = build_clip("progress")
        body = render_section(ns["render_report_body"], res["timelines"], res["metadata"])
        sections.append(("progress", "Progress & time-cycle", clip, body))
        meta["video"] = raw["video"]
        meta["date"] = res["metadata"].get("date")

    raw = load_raw("productivity")
    if raw:
        res = raw["result"]
        from productivity_processor import build_heatmap_overlay, build_spaghetti_diagram
        Image.fromarray(build_heatmap_overlay(res["heatmap_data"], res["first_frame"])).save(
            ns["_PROD_HEATMAP_PATH"])
        if res["worker_trajectories"]:
            Image.fromarray(build_spaghetti_diagram(res["worker_trajectories"], res["first_frame"])).save(
                ns["_PROD_SPAGHETTI_PATH"])
        data = {
            "timeline_history": {str(k): v for k, v in res["timeline_history"].items()},
            "frame_count": res["frame_count"],
            "frame_skip": res["frame_skip"],
            "timelapse_interval": real_seconds_per_frame(raw["video"], res["timelapse_interval"]),
            "unique_workers": len(res["worker_trajectories"]),
        }
        print("productivity: real seconds per frame =", data["timelapse_interval"])
        renumber_frames("productivity")
        clip = build_clip("productivity")
        body = render_section(ns["render_productivity_report_body"], data)
        sections.append(("productivity", "Worker productivity", clip, body))
        meta.setdefault("video", raw["video"])

    raw = load_raw("safety")
    if raw:
        # Same JSON round-trip the dashboard uses when it reloads saved results.
        ns["_SAFETY_REPORT_PATH"] = os.path.join(work, "safety_report.json")
        ns["save_safety_results"](raw["result"])
        data = json.load(open(ns["_SAFETY_REPORT_PATH"]))
        renumber_frames("safety")
        clip = build_clip("safety")
        body = render_section(ns["render_safety_report_body"], data)
        sections.append(("safety", "Safety", clip, body))
        meta.setdefault("video", raw["video"])

    # Self-host plotly.js at the exact version the figures were built with.
    import plotly.offline
    with open(os.path.join(ASSETS, "plotly.min.js"), "w", encoding="utf-8") as f:
        f.write(plotly.offline.get_plotlyjs())
    with open(os.path.join(ASSETS, "figs.json"), "w", encoding="utf-8") as f:
        f.write("[" + ",".join(_Ctx._figs) + "]")

    tpl = open(os.path.join(ROOT, "tools", "demo_template.html"), encoding="utf-8").read()
    nav = "".join(
        f'<button role="tab" aria-selected="{str(i == 0).lower()}" data-target="sec-{k}">{html.escape(t)}</button>'
        for i, (k, t, _, _) in enumerate(sections))
    secs = []
    for i, (k, t, clip, body) in enumerate(sections):
        video = (f'<figure class="clip"><video src="{clip}" poster="assets/{k}_poster.jpg" '
                 f'controls muted loop playsinline preload="none"></video>'
                 f'<figcaption>Model output on <code>{html.escape(meta.get("video", ""))}</code>, '
                 f'sped up — every box and label is drawn by the pipeline.</figcaption></figure>'
                 if clip else "")
        secs.append(f'<section class="pane" id="sec-{k}"{"" if i == 0 else " hidden"}>'
                    f'<h2>{html.escape(t)}</h2>{video}{body}</section>')
    page = (tpl.replace("{{NAV}}", nav)
               .replace("{{SECTIONS}}", "".join(secs))
               .replace("{{VIDEO}}", html.escape(meta.get("video", "")))
               .replace("{{DATE_SUFFIX}}",
                        f", recorded {html.escape(str(meta['date']))}" if meta.get("date") else "")
               .replace("{{LIVE_APP_URL}}", LIVE_APP_URL))
    with open(os.path.join(OUT, "index.html"), "w", encoding="utf-8") as f:
        f.write(page)

    total = sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fns in os.walk(OUT) for fn in fns)
    print(f"wrote {OUT}/ — {len(sections)} sections, {len(_Ctx._figs)} charts, "
          f"{total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
