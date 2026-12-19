"""FRACTURE AI: AI-powered bone analysis. Run with `streamlit run app.py`.

Educational prototype only. It is not a medical device.
"""
from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import logging
import math
import time
from pathlib import Path
from urllib.parse import quote

import plotly.graph_objects as go
import streamlit as st

from preprocessing import IMG_SIZE, InvalidImageError, load_xray, to_model_input

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "saved_model" / "fracture_model.keras"
EVALUATION_PATH = ROOT / "evaluation.json"
HISTORY_PATH = ROOT / "training_history.json"

MIN_SCAN_SECONDS = 1.6  # keeps the scan animation visible on fast machines
LOW_CONFIDENCE = 0.65
SERIES_TRAIN, SERIES_VALIDATION = "#3f66f0", "#10a9bf"

logger = logging.getLogger("fracture_ai")


# --------------------------------------------------------------------------- style
# Streamlit drops a <style> block that contains "<" followed by a letter, so write
# that character as the CSS escape \3C inside the stylesheet.
CSS = """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Sora:wght@500;600;700&display=swap');

:root {
  --ink: #eaf1ff; --muted: #96a6cb; --line: rgba(122, 160, 255, .18);
  --blue: #3f66f0; --blue-soft: #7ea2ff; --cyan: #22d3ee;
  --alert: #ff6b81; --good: #2ee6a8; --warn: #ffc15c;
  --display: 'Sora', 'Segoe UI', system-ui, sans-serif;
  --body: 'IBM Plex Sans', 'Segoe UI', system-ui, sans-serif;
}
@property --i { syntax: '\\3C integer>'; initial-value: 0; inherits: true; }
@property --d { syntax: '\\3C integer>'; initial-value: 0; inherits: true; }
@property --p { syntax: '\\3C number>'; initial-value: 0; inherits: true; }

html, [data-testid="stMain"] { scroll-behavior: smooth; }
.stApp {
  color: var(--ink); font-family: var(--body);
  background:
    radial-gradient(900px 520px at 8% -8%, rgba(63, 102, 240, .24), transparent 62%),
    radial-gradient(760px 480px at 102% 4%, rgba(34, 211, 238, .13), transparent 60%),
    linear-gradient(180deg, #060b1d 0%, #040713 52%, #02040b 100%);
  background-attachment: fixed;
}
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"] { display: none; }
[data-testid="stMainBlockContainer"] { max-width: 1120px; padding: 20px 28px 36px; }
[data-testid="stElementContainer"][data-stale="true"] { opacity: 1; }

.glass, [class*="st-key-chart_"] {
  background: linear-gradient(158deg, rgba(32, 52, 112, .40), rgba(9, 15, 38, .62));
  border: 1px solid var(--line); border-radius: 18px;
  backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px);
  box-shadow: 0 20px 55px rgba(0, 0, 0, .38), 0 0 32px rgba(63, 102, 240, .07),
              inset 0 1px 0 rgba(255, 255, 255, .06);
}

/* header */
.topbar {
  display: flex; align-items: center; flex-wrap: wrap; gap: 14px 22px; padding: 14px 20px;
  background: linear-gradient(158deg, rgba(26, 44, 100, .86), rgba(8, 13, 34, .90));
}
.brand { display: flex; align-items: center; gap: 13px; margin-right: auto; }
.brand img { width: 42px; height: 42px; filter: drop-shadow(0 0 10px rgba(34, 211, 238, .45)); }
.topbar .brand h1 {
  font: 700 1.2rem/1.25 var(--display); letter-spacing: .13em; color: var(--ink);
  margin: 0; padding: 0;
}
.topbar .brand p { margin: 0; font-size: .8rem; color: var(--muted); }
.nav { display: flex; gap: 4px; }
.topbar .nav a {
  color: var(--muted); text-decoration: none; font-size: .88rem; font-weight: 500;
  padding: 7px 13px; border-radius: 999px; transition: color .2s, background .2s;
}
.topbar .nav a:hover, .topbar .nav a:focus-visible { color: var(--ink); background: rgba(63, 102, 240, .22); }
.stApp:not(:has(.verdict)) .topbar .nav a[href="#results"] { opacity: .38; pointer-events: none; }
.status {
  display: flex; align-items: center; gap: 9px; font-size: .8rem; font-weight: 500;
  padding: 7px 13px; border-radius: 999px; border: 1px solid var(--line);
  background: rgba(3, 7, 20, .55); --tone: var(--good);
}
.status.loading { --tone: var(--cyan); }
.status.missing, .status.error { --tone: var(--warn); }
.status i { width: 8px; height: 8px; border-radius: 50%; background: var(--tone); animation: pulse 2s infinite; }
@keyframes pulse {
  0% { box-shadow: 0 0 0 0 color-mix(in srgb, var(--tone) 70%, transparent); }
  70% { box-shadow: 0 0 0 8px transparent; }
  100% { box-shadow: 0 0 0 0 transparent; }
}
.anchor { scroll-margin-top: 16px; }

/* upload */
[data-testid="stFileUploaderDropzone"] {
  position: relative; flex-direction: column; justify-content: center; align-items: center;
  gap: 12px; min-height: 270px; padding: 30px 20px; text-align: center; cursor: pointer;
  border-radius: 22px; border: 1.5px dashed rgba(126, 162, 255, .46);
  background:
    radial-gradient(420px 200px at 50% 0%, rgba(63, 102, 240, .22), transparent 70%),
    linear-gradient(160deg, rgba(24, 40, 92, .38), rgba(7, 12, 30, .66));
  backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
  transition: border-color .25s, box-shadow .25s, transform .25s;
}
[data-testid="stFileUploaderDropzone"]:hover, [data-testid="stFileUploaderDropzone"]:focus-within {
  border-color: var(--cyan); transform: translateY(-2px);
  box-shadow: 0 0 0 4px rgba(34, 211, 238, .10), 0 22px 60px rgba(34, 211, 238, .14);
}
[data-testid="stFileUploaderDropzone"]::before {
  content: ""; width: 62px; height: 62px; border-radius: 18px;
  border: 1px solid var(--line);
  background: rgba(63, 102, 240, .18) url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%2322d3ee' stroke-width='1.7' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 15V4m0 0L7.5 8.5M12 4l4.5 4.5M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3'/%3E%3C/svg%3E") center / 30px no-repeat;
}
[data-testid="stFileUploaderDropzone"]::after {
  content: "Upload Your X-Ray"; order: 1; font: 600 1.55rem/1.3 var(--display); color: var(--ink);
}
[data-testid="stFileUploaderDropzone"] > span { order: 3; margin: 0; }
[data-testid="stFileUploaderDropzone"] > div { order: 2; margin: 0; color: var(--muted); }
[data-testid="stFileUploaderDropzoneInstructions"] * { display: none; }
[data-testid="stFileUploaderDropzoneInstructions"]::after {
  content: "Drag and drop here, or browse. JPG, JPEG or PNG up to 15 MB."; font-size: .9rem; }
[data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"] {
  border-radius: 999px; padding: 6px 22px; border-color: rgba(34, 211, 238, .55); background: rgba(63, 102, 240, .22);
}
/* once a file is in, the drop zone folds into a slim bar */
[data-testid="stFileUploaderDropzone"] div[data-testid="stFileChips"] { flex-direction: row; align-items: center; gap: 10px; }
[data-testid="stFileUploaderDropzone"]:has([data-testid="stFileChip"]) {
  flex-direction: row; flex-wrap: wrap; justify-content: space-between; min-height: 0; padding: 12px 20px;
}
[data-testid="stFileUploaderDropzone"]:has([data-testid="stFileChip"])::before { display: none; }
[data-testid="stFileUploaderDropzone"]:has([data-testid="stFileChip"])::after { font-size: 1.05rem; }
/* Streamlit rejects other types and oversized files itself but only tints the chip: say why */
[data-testid="stFileUploaderDropzone"]:has([data-testid="stFileChip"][aria-invalid="true"])::after {
  content: "That file can’t be used. Choose a JPG, JPEG or PNG up to 15 MB."; color: #ffd0d7; font: 500 .95rem var(--body);
}

/* panels */
.film-box { position: relative; margin: 0; padding: 14px; border-radius: 18px; background: #01030a; border: 1px solid var(--line); }
.film { position: relative; display: flex; justify-content: center; overflow: hidden; border-radius: 8px; }
.film img { display: block; max-width: 100%; max-height: 440px; object-fit: contain; }
.film-box b { position: absolute; width: 22px; height: 22px; border: 2px solid var(--cyan); opacity: .85; }
.film-box b:nth-of-type(1) { top: 6px; left: 6px; border-width: 2px 0 0 2px; }
.film-box b:nth-of-type(2) { top: 6px; right: 6px; border-width: 2px 2px 0 0; }
.film-box b:nth-of-type(3) { bottom: 6px; left: 6px; border-width: 0 0 2px 2px; }
.film-box b:nth-of-type(4) { bottom: 6px; right: 6px; border-width: 0 2px 2px 0; }
.scanning { box-shadow: 0 0 44px rgba(34, 211, 238, .28); }
.scanning .film::before {
  content: ""; position: absolute; inset: 0; z-index: 1;
  background-image: linear-gradient(rgba(34, 211, 238, .16) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(34, 211, 238, .16) 1px, transparent 1px);
  background-size: 26px 26px; animation: breathe 1.4s ease-in-out infinite;
}
.scanning .film::after {
  content: ""; position: absolute; left: 0; right: 0; height: 96px; z-index: 2;
  background: linear-gradient(180deg, transparent, rgba(34, 211, 238, .34));
  border-bottom: 2px solid var(--cyan); box-shadow: 0 10px 28px rgba(34, 211, 238, .45);
  animation: sweep 1.15s cubic-bezier(.45, 0, .55, 1) infinite alternate;
}
@keyframes sweep { from { top: -96px; } to { top: calc(100% - 2px); } }
@keyframes breathe { 50% { opacity: .35; } }
.scan-note { margin: 12px 0 0; text-align: center; color: var(--cyan); font-weight: 500; animation: breathe 1.1s ease-in-out infinite; }

.loaded { padding: 20px 22px; }
.loaded strong { display: block; font: 600 1.15rem var(--display); margin-bottom: 6px; }
.loaded span { display: block; color: var(--muted); font-size: .9rem; overflow-wrap: anywhere; }

.stButton button[data-testid="stBaseButton-primary"] {
  position: relative; overflow: hidden; min-height: 56px; border: 0; border-radius: 14px;
  color: #fff; background: linear-gradient(100deg, #2f4fd8, #3f66f0 50%, #0c7d9c);
  box-shadow: 0 12px 34px rgba(63, 102, 240, .38), inset 0 1px 0 rgba(255, 255, 255, .26);
  transition: transform .18s, box-shadow .18s;
}
.stButton button[data-testid="stBaseButton-primary"] p { font: 600 1.02rem var(--display); }
.stButton button[data-testid="stBaseButton-primary"]::after {
  content: ""; position: absolute; top: 0; bottom: 0; left: -45%; width: 35%; transform: skewX(-20deg);
  background: linear-gradient(90deg, transparent, rgba(255, 255, 255, .34), transparent);
  animation: shimmer 2.8s ease-in-out infinite;
}
.stButton button[data-testid="stBaseButton-primary"]:hover:not(:disabled) {
  transform: translateY(-2px); box-shadow: 0 16px 44px rgba(34, 211, 238, .42);
}
.stButton button[data-testid="stBaseButton-primary"]:disabled { opacity: .45; filter: grayscale(.5); }
.stButton button[data-testid="stBaseButton-primary"]:disabled::after { animation: none; }
@keyframes shimmer { 0% { left: -45%; } 55%, 100% { left: 130%; } }

.notice { padding: 13px 17px; border-radius: 12px; border: 1px solid; font-size: .92rem; }
.notice.error { color: #ffd0d7; border-color: rgba(255, 107, 129, .45); background: rgba(255, 107, 129, .10); }
.notice.warn { color: #ffe3b0; border-color: rgba(255, 193, 92, .40); background: rgba(255, 193, 92, .09); }

/* results */
h2.section-title { font: 600 1.4rem var(--display); color: var(--ink); margin: 22px 0 2px; padding: 0; scroll-margin-top: 16px; }
.verdict { --tone: var(--good); padding: 28px 26px; text-align: center; animation: rise .55s ease-out both; }
.verdict.fracture { --tone: var(--alert); }
.verdict.glass { border-color: color-mix(in srgb, var(--tone) 55%, transparent);
  box-shadow: 0 0 46px color-mix(in srgb, var(--tone) 20%, transparent), inset 0 1px 0 rgba(255, 255, 255, .06); }
.verdict .headline { display: flex; align-items: center; justify-content: center; gap: 11px; color: var(--tone); }
.glyph { width: 32px; height: 32px; flex: none; background: currentColor;
  -webkit-mask: var(--glyph) center / contain no-repeat; mask: var(--glyph) center / contain no-repeat; }
.verdict .headline h3 { font: 700 clamp(1.25rem, 2.6vw, 1.65rem)/1.25 var(--display); color: var(--tone); margin: 0; padding: 0; }
.gauge { position: relative; width: 188px; height: 188px; margin: 20px auto 16px; animation: fill 1.2s ease-out both; }
.gauge::before {
  content: ""; position: absolute; inset: 0; border-radius: 50%;
  background: conic-gradient(var(--tone) calc(var(--p) * 1%), rgba(150, 166, 203, .16) 0);
  -webkit-mask: radial-gradient(farthest-side, transparent calc(100% - 13px), #000 calc(100% - 12px));
  mask: radial-gradient(farthest-side, transparent calc(100% - 13px), #000 calc(100% - 12px));
}
.gauge { filter: drop-shadow(0 0 9px color-mix(in srgb, var(--tone) 45%, transparent)); }
@keyframes fill { from { --p: 0; } }
.gauge div { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; }
.gauge strong { font: 700 2rem var(--display); font-variant-numeric: tabular-nums; }
.gauge span { color: var(--muted); font-size: .82rem; }
.facts { margin: 0; text-align: left; }
.facts div { display: flex; justify-content: space-between; gap: 14px; padding: 9px 2px; border-top: 1px solid var(--line); }
.facts dt { color: var(--muted); font-size: .88rem; }
.facts dd { margin: 0; font-weight: 600; font-size: .9rem; font-variant-numeric: tabular-nums; text-align: right; overflow-wrap: anywhere; }
.verdict .advice { margin: 12px 0 0; font-size: .86rem; color: var(--muted); }
.verdict .low { margin: 0 0 12px; font-size: .86rem; color: var(--warn); font-weight: 500; }
@keyframes rise { from { opacity: 0; transform: translateY(14px); } }

/* dashboard */
.metrics { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; }
.metric { padding: 18px 20px 20px; transition: transform .25s, border-color .25s; }
.metric:hover { transform: translateY(-3px); border-color: rgba(34, 211, 238, .55); }
.metric .name { color: var(--muted); font-size: .88rem; }
.metric .number { font: 700 1.95rem/1.5 var(--display); font-variant-numeric: tabular-nums; }
.count { animation: count 1.4s cubic-bezier(.2, .7, .2, 1) both; }
.count::after { counter-reset: i var(--i) d var(--d); content: counter(i) "." counter(d) "%"; }
@keyframes count { from { --i: 0; --d: 0; } }
.meter { height: 5px; border-radius: 4px; background: rgba(150, 166, 203, .16); overflow: hidden; }
.meter i { display: block; height: 100%; width: var(--w); border-radius: 4px;
  background: linear-gradient(90deg, var(--blue), var(--cyan)); animation: grow 1.4s cubic-bezier(.2, .7, .2, 1) both; }
@keyframes grow { from { width: 0; } }
.sr-only { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
[class*="st-key-chart_"] { padding: 8px 10px 2px; }
.empty { padding: 34px 22px; text-align: center; color: var(--muted); }
.empty strong { display: block; color: var(--ink); font: 600 1.05rem var(--display); margin-bottom: 4px; }
.foot { margin: 26px 0 0; text-align: center; color: var(--muted); font-size: .8rem; }

/* the empty anchor must not add a second gap between the header and the uploader */
[data-testid="stElementContainer"]:has(> [data-testid="stHtml"] > .anchor) { margin-bottom: -1rem; }
@media (min-width: 761px) {
  /* keeps the navigation and status in reach while scrolling */
  [data-testid="stElementContainer"]:has(.topbar) { position: sticky; top: 10px; z-index: 100; }
  .anchor, h2.section-title { scroll-margin-top: 104px; }
}
@media (max-width: 760px) {
  [data-testid="stMainBlockContainer"] { padding: 12px 14px 28px; }
  .metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
  .metric { padding: 14px 15px 16px; }
  .metric .number { font-size: 1.55rem; }
  .brand { width: 100%; }
  .topbar { column-gap: 8px; padding: 12px 14px; }
  .nav { margin-right: auto; gap: 0; }
  .topbar .nav a { padding: 6px 7px; font-size: .82rem; }
  .status { padding: 6px 10px; font-size: .74rem; gap: 7px; }
  [data-testid="stHorizontalBlock"] { gap: 14px; }
  [data-testid="stFileUploaderDropzone"]:not(:has([data-testid="stFileChip"])) { min-height: 230px; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: .001ms !important; animation-iteration-count: 1 !important;
    transition: none !important; scroll-behavior: auto !important; }
}
"""

# Streamlit's HTML sanitizer removes inline SVG, so icons are embedded as data URIs.
def svg_uri(body: str, attributes: str) -> str:
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" fill="none" {attributes}>{body}</svg>'
    return "data:image/svg+xml," + quote(svg)


STROKE = 'stroke-linecap="round" stroke-linejoin="round"'
LOGO = svg_uri(
    f'<path d="M3 12V6a3 3 0 0 1 3-3h6M32 3h6a3 3 0 0 1 3 3v6M41 32v6a3 3 0 0 1-3 3h-6M12 41H6a3 3 0 0 1-3-3v-6"'
    f' stroke="#22d3ee" stroke-width="2.4" {STROKE}/>'
    # a long bone on the diagonal
    f'<path d="M15.2 24.9 24.9 15.2a4.2 4.2 0 1 1 6.9-4.4 4.2 4.2 0 1 1-4.4 6.9l-9.7 9.7'
    f'a4.2 4.2 0 1 1-6.9 4.4 4.2 4.2 0 1 1 4.4-6.9Z" stroke="#9ab6ff" stroke-width="2.1" {STROKE}/>',
    'viewBox="0 0 44 44"')
GLYPH = f'viewBox="0 0 24 24" stroke="#000" stroke-width="2" {STROKE}'
ICON_ALERT = svg_uri('<path d="M12 3 2.5 20h19L12 3Z"/><path d="M12 10v4M12 17.2v.1"/>', GLYPH)
ICON_CHECK = svg_uri('<circle cx="12" cy="12" r="9.5"/><path d="m7.8 12.3 2.8 2.8 5.6-5.8"/>', GLYPH)
CSS += f'.glyph.alert {{ --glyph: url("{ICON_ALERT}"); }} .glyph.check {{ --glyph: url("{ICON_CHECK}"); }}'


# ---------------------------------------------------------------------------- data
def file_signature(path: Path) -> tuple[str, int, int]:
    info = path.stat()
    return str(path), info.st_mtime_ns, info.st_size


@st.cache_data(show_spinner=False)
def file_sha256(path: str, modified: int, size: int) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def valid_evaluation(data: dict | None) -> bool:
    if data is None:
        return False
    keys = ("accuracy", "precision", "recall", "f1_score", "specificity", "roc_auc")
    if not all(is_number(data.get(k)) and 0 <= data[k] <= 1 for k in keys):
        return False
    matrix = data.get("confusion_matrix")
    return (isinstance(matrix, list) and len(matrix) == 2
            and all(isinstance(row, list) and len(row) == 2
                    and all(is_number(v) and v >= 0 for v in row) for row in matrix))


def valid_history(data: dict | None) -> bool:
    if data is None:
        return False
    series = [data.get(k) for k in ("accuracy", "val_accuracy", "loss", "val_loss")]
    return (all(isinstance(s, list) and s and all(is_number(v) for v in s) for s in series)
            and len({len(s) for s in series}) == 1)


def verified_results() -> tuple[dict | None, dict | None]:
    """Metrics are returned only if they were produced for the model on disk."""
    evaluation = read_json(EVALUATION_PATH)
    if not (MODEL_PATH.is_file() and valid_evaluation(evaluation)):
        return None, None
    if evaluation.get("model_sha256") != file_sha256(*file_signature(MODEL_PATH)):
        return None, None
    history = read_json(HISTORY_PATH)
    return evaluation, history if valid_history(history) else None


@st.cache_resource(show_spinner=False, max_entries=1)
def load_model(path: str, modified: int, size: int):
    import keras  # imported late so the page appears before TensorFlow loads

    model = keras.models.load_model(path, compile=False)
    if tuple(model.input_shape[1:]) != (IMG_SIZE, IMG_SIZE, 3) or tuple(model.output_shape[1:]) != (1,):
        raise ValueError("The saved model does not match this application.")
    return model


def get_model():
    """Return (model, state) where state is 'ready', 'missing' or 'error'."""
    if not MODEL_PATH.is_file():
        return None, "missing"
    try:
        return load_model(*file_signature(MODEL_PATH)), "ready"
    except Exception:  # any load failure is reported in the interface
        logger.exception("Could not load %s", MODEL_PATH)
        return None, "error"


def predict(model, gray) -> float:
    """Probability of a fracture for one validated X-ray."""
    probability = float(model(to_model_input(gray), training=False)[0][0])
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"Model returned an invalid probability: {probability}")
    return probability


# ---------------------------------------------------------------------------- html
def data_uri(gray) -> str:
    image = gray.copy()
    image.thumbnail((1100, 1100))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def percent(value: float) -> str:
    if value > 0.999:
        return "&gt;99.9%"
    if value < 0.001:
        return "&lt;0.1%"
    return f"{value:.1%}"


def header_html(state: str) -> str:
    label = {"ready": "Model ready", "loading": "Starting model",
             "missing": "Model not found", "error": "Model error"}[state]
    return f"""<div class="topbar glass">
      <div class="brand"><img src="{LOGO}" alt=""><div><h1>FRACTURE AI</h1><p>AI-Powered Bone Analysis</p></div></div>
      <nav class="nav" aria-label="Sections">
        <a href="#upload">Upload</a><a href="#results">Results</a><a href="#performance">Performance</a>
      </nav>
      <div class="status {state}" role="status"><i></i>{label}</div>
    </div>"""


def film_html(uri: str, alt: str, scanning: bool = False) -> str:
    note = '<p class="scan-note" role="status">Analyzing X-ray…</p>' if scanning else ""
    return f"""<figure class="film-box{' scanning' if scanning else ''}">
      <div class="film"><img src="{uri}" alt="{html.escape(alt)}"></div><b></b><b></b><b></b><b></b>
    </figure>{note}"""


def notice_html(message: str, tone: str = "error") -> str:
    return f'<div class="notice {tone}" role="alert">{html.escape(message)}</div>'


def verdict_html(result: dict, threshold: float) -> str:
    probability = result["probability"]
    fractured = probability >= threshold
    confidence = probability if fractured else 1 - probability
    title = "FRACTURE DETECTED" if fractured else "NO FRACTURE DETECTED"
    advice = ("A doctor needs to confirm this finding." if fractured
              else "A fracture can still be present. Have a doctor review the X-ray.")
    low = ('<p class="low">Low confidence. Treat this result as uncertain.</p>'
           if confidence < LOW_CONFIDENCE else "")
    return f"""<div class="verdict glass{' fracture' if fractured else ''}" role="status">
      <div class="headline"><span class="glyph {'alert' if fractured else 'check'}" aria-hidden="true"></span><h3>{title}</h3></div>
      <div class="gauge" style="--p:{confidence * 100:.1f}">
        <div><strong>{percent(confidence)}</strong><span>confidence</span></div>
      </div>{low}
      <dl class="facts">
        <div><dt>Fracture probability</dt><dd>{percent(probability)}</dd></div>
        <div><dt>Decision threshold</dt><dd>{threshold:.0%}</dd></div>
        <div><dt>Image size</dt><dd>{result['width']} × {result['height']} px</dd></div>
        <div><dt>Analysis time</dt><dd>{result['seconds']:.2f} s</dd></div>
      </dl>
      <p class="advice">{advice}</p>
    </div>"""


def metric_cards_html(evaluation: dict | None) -> str:
    cards = []
    for label, key in (("Model Accuracy", "accuracy"), ("Precision", "precision"),
                       ("Recall", "recall"), ("F1-Score", "f1_score")):
        if evaluation is None:
            number, width = "&mdash;<span class='sr-only'> not available</span>", 0.0
        else:
            value = evaluation[key]
            whole, tenth = divmod(round(value * 1000), 10)
            number = (f'<span class="count" style="--i:{whole};--d:{tenth}" aria-hidden="true"></span>'
                      f'<span class="sr-only">{value:.1%}</span>')
            width = value * 100
        cards.append(f'<div class="metric glass"><div class="name">{label}</div>'
                     f'<div class="number">{number}</div>'
                     f'<div class="meter"><i style="--w:{width:.1f}%"></i></div></div>')
    return f'<div class="metrics">{"".join(cards)}</div>'


# -------------------------------------------------------------------------- charts
def style_figure(figure: go.Figure, title: str) -> go.Figure:
    figure.update_layout(
        title=dict(text=title, x=0.02, xanchor="left", font=dict(size=15, color="#eaf1ff")),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=340,
        margin=dict(l=12, r=18, t=56, b=12),
        font=dict(family="IBM Plex Sans, Segoe UI, sans-serif", color="#b8c6e8", size=12),
        hoverlabel=dict(bgcolor="#0b1330", bordercolor="#3f66f0", font=dict(color="#eaf1ff")),
    )
    figure.update_xaxes(gridcolor="rgba(150,166,203,.12)", zeroline=False, automargin=True)
    figure.update_yaxes(gridcolor="rgba(150,166,203,.12)", zeroline=False, automargin=True)
    return figure


def curve_chart(history: dict, key: str, title: str, as_percent: bool) -> go.Figure:
    epochs = list(range(1, len(history[key]) + 1))
    value_format = ".1%" if as_percent else ".3f"
    figure = go.Figure()
    for name, series, color in (("Training", key, SERIES_TRAIN),
                                ("Validation", f"val_{key}", SERIES_VALIDATION)):
        figure.add_scatter(
            x=epochs, y=history[series], name=name, mode="lines+markers",
            line=dict(color=color, width=2), marker=dict(size=8, color=color),
            hovertemplate=f"%{{y:{value_format}}}")
    style_figure(figure, title)
    figure.update_layout(hovermode="x unified", margin=dict(b=8),
                         legend=dict(orientation="h", x=0, y=-0.3, yanchor="top"))
    figure.update_xaxes(title="Epoch", showgrid=False, dtick=1 if len(epochs) <= 15 else None)
    figure.update_yaxes(tickformat=".0%" if as_percent else None)
    start = history.get("fine_tune_start")
    if is_number(start) and 1 < start <= len(epochs):
        figure.add_vline(x=start - 0.5, line=dict(color="rgba(150,166,203,.55)", width=1, dash="dot"),
                         annotation_text="Fine-tuning", annotation_position="top right",
                         annotation_font=dict(size=11, color="#96a6cb"))
    return figure


def confusion_chart(matrix: list) -> go.Figure:
    labels = ["Normal", "Fractured"]
    shares = [[v / max(sum(row), 1) for v in row] for row in matrix]
    figure = go.Figure(go.Heatmap(
        z=shares, x=labels, y=labels, zmin=0, zmax=1, showscale=False, xgap=2, ygap=2,
        colorscale=[[0, "#101a3c"], [1, "#3f66f0"]],
        text=[[f"<b>{int(matrix[r][c])}</b><br>{shares[r][c]:.0%} of actual" for c in range(2)]
              for r in range(2)],
        texttemplate="%{text}", textfont=dict(size=14, color="#ffffff"),
        customdata=matrix,
        hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>%{customdata} X-rays<extra></extra>"))
    style_figure(figure, "Confusion matrix")
    figure.update_layout(margin=dict(b=26))
    figure.update_xaxes(title="Predicted", showgrid=False)
    figure.update_yaxes(title="Actual", autorange="reversed", showgrid=False)
    return figure


def metrics_chart(evaluation: dict) -> go.Figure:
    rows = [("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"),
            ("F1-score", "f1_score"), ("Specificity", "specificity"), ("ROC AUC", "roc_auc")]
    values = [evaluation[key] for _, key in rows]
    figure = go.Figure(go.Bar(
        x=values, y=[name for name, _ in rows], orientation="h", marker_color=SERIES_TRAIN,
        text=[f"{v:.1%}" for v in values], textposition="outside", cliponaxis=False,
        textfont=dict(color="#eaf1ff"), hovertemplate="%{y}: %{x:.2%}<extra></extra>"))
    style_figure(figure, "Model evaluation metrics")
    figure.update_layout(bargap=0.42, barcornerradius=4)
    figure.update_xaxes(range=[0, 1.16], tickvals=[0, .25, .5, .75, 1], tickformat=".0%")
    figure.update_yaxes(autorange="reversed", showgrid=False, ticklabelstandoff=10)
    return figure


def show_chart(figure: go.Figure, key: str) -> None:
    with st.container(key=f"chart_{key}"):
        st.plotly_chart(figure, width="stretch", theme=None, config={"displayModeBar": False})


# ------------------------------------------------------------------------ sections
def upload_section(model, state: str) -> str | None:
    """Upload, preview and analyze. Returns the id of the current upload."""
    st.html('<div class="anchor" id="upload"></div>')
    upload = st.file_uploader("Upload Your X-Ray", type=["jpg", "jpeg", "png"],
                              label_visibility="collapsed")
    if upload is None:
        if model is None:
            st.html(notice_html(unavailable_message(state), "warn"))
        return None

    content = upload.getvalue()
    try:
        gray = load_xray(content)
    except InvalidImageError as error:
        st.session_state.pop("result", None)
        st.html(notice_html(str(error)))
        return None

    upload_id = hashlib.sha256(content).hexdigest()
    if model is not None:
        upload_id += str(MODEL_PATH.stat().st_mtime_ns)
    uri = data_uri(gray)

    left, right = st.columns([1.15, 1], gap="large", vertical_alignment="center")
    with left:
        preview = st.empty()
        preview.html(film_html(uri, "Preview of the uploaded X-ray"))
    with right:
        st.html(f'<div class="loaded glass"><strong>X-ray loaded</strong>'
                f"<span>{html.escape(upload.name)}</span>"
                f"<span>{gray.width} × {gray.height} px</span></div>")
        clicked = st.button("Analyze X-ray", type="primary", width="stretch", disabled=model is None)
        if model is None:
            st.html(notice_html(unavailable_message(state), "warn"))
        failure = st.empty()

    if clicked and model is not None:
        st.session_state.pop("result", None)
        preview.html(film_html(uri, "X-ray being analyzed", scanning=True))
        started = time.perf_counter()
        try:
            probability = predict(model, gray)
        except Exception:  # keep tracebacks and source code out of the interface
            logger.exception("Prediction failed")
            failure.html(notice_html("The analysis failed. Try again or use a different image."))
        else:
            seconds = time.perf_counter() - started
            time.sleep(max(0.0, MIN_SCAN_SECONDS - seconds))
            st.session_state["result"] = {
                "id": upload_id, "probability": probability, "seconds": seconds,
                "width": gray.width, "height": gray.height, "uri": uri,
            }
        preview.html(film_html(uri, "Preview of the uploaded X-ray"))
    return upload_id


def unavailable_message(state: str) -> str:
    if state == "missing":
        return "Analysis is unavailable because there is no trained model in saved_model/ yet."
    return "Analysis is unavailable because the model file in saved_model/ could not be loaded."


def results_section(upload_id: str | None, threshold: float) -> None:
    result = st.session_state.get("result")
    if not result or result["id"] != upload_id:
        return
    st.html('<h2 class="section-title" id="results">Detection results</h2>')
    card, image = st.columns(2, gap="large", vertical_alignment="center")
    with card:
        st.html(verdict_html(result, threshold))
    with image:
        st.html(film_html(result["uri"], "Original uploaded X-ray"))


def performance_section(evaluation: dict | None, history: dict | None, state: str) -> None:
    st.html('<h2 class="section-title" id="performance">Model performance</h2>')
    st.html(metric_cards_html(evaluation))
    if evaluation is None:
        reason = ("The saved model has no matching evaluation results."
                  if state == "ready" else
                  "Metrics and graphs appear after the model is trained and tested.")
        st.html(f'<div class="empty glass"><strong>No results to show yet</strong>{reason}</div>')
        return

    if history is not None:
        left, right = st.columns(2)
        with left:
            show_chart(curve_chart(history, "accuracy", "Training vs validation accuracy", True), "accuracy")
        with right:
            show_chart(curve_chart(history, "loss", "Training vs validation loss", False), "loss")
    left, right = st.columns(2)
    with left:
        show_chart(confusion_chart(evaluation["confusion_matrix"]), "confusion")
    with right:
        show_chart(metrics_chart(evaluation), "metrics")


def main() -> None:
    st.set_page_config(page_title="FRACTURE AI", page_icon="🦴", layout="wide",
                       initial_sidebar_state="collapsed")
    st.html(f"<style>{CSS}</style>")

    header = st.empty()
    header.html(header_html("loading"))
    model, state = get_model()
    header.html(header_html(state))

    evaluation, history = verified_results()
    threshold = evaluation.get("threshold", 0.5) if evaluation else 0.5

    upload_id = upload_section(model, state)
    results_section(upload_id, threshold)
    performance_section(evaluation, history, state)
    st.html('<p class="foot">Educational prototype. Not a clinically validated diagnostic system.</p>')


if __name__ == "__main__":
    main()
