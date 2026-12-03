"""Gradio web UI:  python -m slidescribe.app  (or `slidescribe-ui`)."""
from __future__ import annotations

import os
import queue
import threading
import time
import traceback
import zipfile
from pathlib import Path

import gradio as gr

from .enrich import DEFAULT_MODELS, LLMConfig, enrich_deck, save_deck
from .pipeline import Options, lecture_label, process_lectures
from .render import render_all
from .transcribe import MODEL_CHOICES, available_backends

RUNS_DIR = Path(os.environ.get("SLIDESCRIBE_RUNS", Path(__file__).resolve().parent.parent / "runs"))
VIDEO_EXT = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".mp3", ".m4a", ".wav", ".ogg", ".flac"}

LECTURE_LANGS = [("Auto-detect", "auto"), ("English", "en"), ("Italiano", "it"), ("Español", "es"),
                 ("Français", "fr"), ("Deutsch", "de"), ("Português", "pt"), ("Nederlands", "nl"),
                 ("Polski", "pl"), ("Русский", "ru"), ("中文", "zh"), ("日本語", "ja")]
NOTES_LANGS = ["Same as lecture", "English", "Italiano", "Español", "Français", "Deutsch", "Português"]
PROVIDERS = [("None – attach the cleaned transcript", "none"),
             ("Local LLM – Ollama / LM Studio / llama.cpp (OpenAI-compatible)", "openai"),
             ("Claude API (Anthropic)", "claude")]


def _collect(files, folder: str, exts: set[str]) -> list[Path]:
    paths = [Path(f if isinstance(f, str) else f.name) for f in (files or [])]
    for part in (folder or "").split(";"):
        part = part.strip().strip('"')
        if not part:
            continue
        p = Path(part).expanduser()
        if p.is_dir():
            paths += sorted(q for q in p.iterdir() if q.suffix.lower() in exts)
        elif p.is_file():
            paths.append(p)
    return [p for p in paths if p.suffix.lower() in exts]


def run(slides, slides_dir, lectures, lectures_dir, lang, notes_lang, whisper_model, provider,
        llm_model, llm_url, api_key, detail, progress=gr.Progress()):
    pdfs = _collect(slides, slides_dir, {".pdf"})
    videos = _collect(lectures, lectures_dir, VIDEO_EXT)
    if not videos:
        raise gr.Error("Add at least one lecture recording.")
    if not pdfs:
        gr.Warning("No slides: you will only get the transcripts.")
    language = None if lang == "auto" else lang
    if notes_lang == "Same as lecture":
        notes_lang = dict((v, k) for k, v in LECTURE_LANGS).get(lang, "English") if lang != "auto" else "English"

    out_dir = RUNS_DIR / time.strftime("%Y%m%d-%H%M%S")
    log_q: queue.Queue[str] = queue.Queue()
    state: dict = {"done": False, "error": None, "files": [], "frac": 0.0, "msg": "Starting…"}

    def log(msg: str) -> None:
        log_q.put(time.strftime("%H:%M:%S ") + msg)

    def report(frac: float, msg: str) -> None:
        state["frac"], state["msg"] = frac, msg

    def work() -> None:
        try:
            opts = Options(language=language, whisper_model=whisper_model, cache_dir=RUNS_DIR / "cache")
            decks = process_lectures(pdfs, videos, out_dir, opts, log=log,
                                     progress=lambda f, m: report(0.8 * f, m))
            cfg = LLMConfig(provider=provider, model=llm_model or None, base_url=llm_url,
                            api_key=api_key or None, notes_language=notes_lang, detail=detail)
            log(f"Writing notes ({provider}{'' if provider == 'none' else ': ' + cfg.model_name})…")
            for k, dn in enumerate(decks.values()):
                base = 0.8 + 0.18 * k / max(len(decks), 1)
                enrich_deck(dn, cfg, progress=lambda f, m: report(base + 0.18 * f / len(decks), m),
                            on_update=lambda dn=dn: save_deck(dn, out_dir))
                save_deck(dn, out_dir)
            report(0.99, "Building PDFs…")
            pdf_paths = render_all(list(decks.values()), out_dir, notes_language=notes_lang)
            files = pdf_paths + sorted((out_dir / "transcripts").glob("*.txt"))
            zip_path = out_dir / "slidescribe-output.zip"
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
                for sub in ("pdf", "transcripts", "notes"):
                    for f in sorted((out_dir / sub).glob("*")):
                        z.write(f, f"{sub}/{f.name}")
            state["files"] = [str(zip_path)] + [str(f) for f in files]
            log(f"Done. Output folder: {out_dir}")
        except Exception as e:  # surface any failure in the UI log
            state["error"] = e
            log("ERROR: " + "".join(traceback.format_exception_only(type(e), e)).strip())
            traceback.print_exc()
        finally:
            state["done"] = True

    threading.Thread(target=work, daemon=True).start()
    lines: list[str] = [f"Slides: {len(pdfs)} PDF · Lectures: {', '.join(lecture_label(v) for v in videos)}"]
    while not state["done"] or not log_q.empty():
        while not log_q.empty():
            lines.append(log_q.get())
        progress(state["frac"], desc=state["msg"])
        yield "\n".join(lines), None
        time.sleep(1.0)
    if state["error"]:
        raise gr.Error(str(state["error"]))
    yield "\n".join(lines), state["files"]


def build_ui() -> gr.Blocks:
    backends = available_backends()
    with gr.Blocks(title="Slidescribe") as ui:
        gr.Markdown("# Slidescribe\nTranscribe lecture recordings locally with Whisper, match them to "
                    "the slides, and get the slides back with everything the professor said added "
                    "as notes pages.\n\n"
                    f"Whisper backend: **{', '.join(backends) or 'none found – see README'}**")
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 1 · Material")
                slides = gr.File(label="Slides (PDF)", file_count="multiple", file_types=[".pdf"])
                slides_dir = gr.Textbox(label="…or a local folder / file paths (separate with ;)",
                                        placeholder="/home/me/course/slides")
                lectures = gr.File(label="Lecture recordings (video or audio)", file_count="multiple")
                lectures_dir = gr.Textbox(label="…or a local folder / file paths (recommended for big videos)",
                                          placeholder="/home/me/course/recordings")
            with gr.Column():
                gr.Markdown("### 2 · Languages & transcription")
                lang = gr.Dropdown(LECTURE_LANGS, value="auto", label="Language spoken in the lectures")
                notes_lang = gr.Dropdown(NOTES_LANGS, value="Same as lecture", allow_custom_value=True,
                                         label="Language of the notes")
                whisper_model = gr.Dropdown(MODEL_CHOICES, value="turbo", label="Whisper model",
                                            info="turbo = large-v3-turbo: best speed/quality trade-off")
                gr.Markdown("### 3 · Notes")
                provider = gr.Radio(PROVIDERS, value="none", label="Who writes the notes")
                with gr.Group(visible=False) as llm_box:
                    llm_model = gr.Textbox(label="Model", placeholder=DEFAULT_MODELS["openai"])
                    llm_url = gr.Textbox(label="Server URL (OpenAI-compatible)",
                                         value="http://localhost:11434/v1")
                    api_key = gr.Textbox(label="API key (blank = use environment variable)", type="password")
                detail = gr.Radio([("Complete – everything said", "complete"),
                                   ("Concise – exam essentials", "concise")], value="complete", label="Detail")

                def toggle(p):
                    return (gr.update(visible=p != "none"),
                            gr.update(placeholder=DEFAULT_MODELS.get(p, "")),
                            gr.update(visible=p == "openai"))
                provider.change(toggle, provider, [llm_box, llm_model, llm_url])
        go = gr.Button("Run", variant="primary")
        log = gr.Textbox(label="Log", lines=12, max_lines=30, autoscroll=True)
        out = gr.File(label="Results (zip with everything + annotated PDFs + transcripts)", file_count="multiple")
        go.click(run, [slides, slides_dir, lectures, lectures_dir, lang, notes_lang, whisper_model,
                       provider, llm_model, llm_url, api_key, detail], [log, out])
    return ui


def main() -> None:
    build_ui().queue().launch(inbrowser=True, allowed_paths=[str(RUNS_DIR)])


if __name__ == "__main__":
    main()
