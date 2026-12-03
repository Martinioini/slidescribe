"""Speech-to-text with Whisper, primed with vocabulary from the slides.

Backends (picked automatically, in this order):
  * "whisper.cpp"    - `whisper-cli` binary; runs on AMD (HIP/Vulkan), NVIDIA (CUDA),
                       Apple (Metal) or CPU. Small install, recommended.
  * "faster-whisper" - CTranslate2; fast on NVIDIA / CPU.
  * "openai-whisper" - PyTorch reference implementation.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

ProgressFn = Callable[[float, str], None]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.environ.get("SLIDESCRIBE_MODELS", PROJECT_ROOT / "models"))
GGML_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-{name}.bin"
# GUI name -> whisper.cpp ggml file name
GGML_NAMES = {"turbo": "large-v3-turbo", "large-v3": "large-v3", "medium": "medium",
              "small": "small", "base": "base"}
MODEL_CHOICES = list(GGML_NAMES)


@dataclass
class Segment:
    start: float
    end: float
    text: str


# --------------------------------------------------------------------------- audio

def extract_audio(media: Path, out_wav: Path) -> Path:
    if out_wav.exists():
        return out_wav
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_wav.with_suffix(".part.wav")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(media), "-vn", "-ac", "1", "-ar", "16000",
                    "-c:a", "pcm_s16le", str(tmp)], check=True)
    tmp.rename(out_wav)
    return out_wav


def media_duration(media: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                          str(media)], check=True, capture_output=True, text=True)
    return float(out.stdout.strip())


# --------------------------------------------------------------------------- backends

def whisper_cpp_binary() -> str | None:
    cands = [os.environ.get("SLIDESCRIBE_WHISPER_CPP"),
             str(PROJECT_ROOT / "third_party/whisper.cpp/build/bin/whisper-cli"),
             shutil.which("whisper-cli"), shutil.which("whisper-cpp")]
    return next((c for c in cands if c and Path(c).is_file()), None)


def available_backends() -> list[str]:
    found = []
    if whisper_cpp_binary():
        found.append("whisper.cpp")
    for mod, name in (("faster_whisper", "faster-whisper"), ("whisper", "openai-whisper")):
        try:
            __import__(mod)
            found.append(name)
        except ImportError:
            pass
    return found


def transcribe(
    media: Path,
    work_dir: Path,
    *,
    language: str | None = None,
    model_name: str = "turbo",
    backend: str = "auto",
    prompt: str = "",
    progress: ProgressFn | None = None,
) -> list[Segment]:
    """Transcribe `media`, caching the result as JSON in `work_dir`."""
    work_dir.mkdir(parents=True, exist_ok=True)
    cache = work_dir / f"transcript.v2.{model_name}.{language or 'auto'}.{backend}.json"
    if cache.exists():
        return clean_segments([Segment(**s) for s in json.loads(cache.read_text())])

    report = progress or (lambda f, m: None)
    report(0.0, "Extracting audio…")
    wav = extract_audio(media, work_dir / "audio.wav")
    duration = media_duration(wav)

    if backend == "auto":
        backends = available_backends()
        if not backends:
            raise RuntimeError("No Whisper backend found. Build whisper.cpp (see README) "
                               "or `pip install faster-whisper`.")
        backend = backends[0]
    runner = {"whisper.cpp": _run_whisper_cpp, "faster-whisper": _run_faster_whisper,
              "openai-whisper": _run_openai_whisper}[backend]
    report(0.0, f"Transcribing with {backend} ({model_name})…")
    segments = runner(wav, duration, language, model_name, prompt, report)
    cache.write_text(json.dumps([asdict(s) for s in segments], ensure_ascii=False, indent=1))
    return clean_segments(segments)


_HALLU = re.compile(r"^(\W*|thank(s| you)( for watching)?\W*|sottotitoli.*|subtitles by.*|\[.*\])$", re.I)


_REPEAT = re.compile(r"(\b.{6,120}?[,.]?)(?:\s*\1){2,}", re.I | re.S)


def _is_hallucination(text: str) -> bool:
    return bool(_HALLU.match(text.strip()))


def clean_segments(segments: list[Segment]) -> list[Segment]:
    """Remove typical Whisper artefacts: stock phrases and repetition loops
    ("Introduction to Locomotion, Introduction to Locomotion, …")."""
    out: list[Segment] = []
    for s in segments:
        text = _REPEAT.sub(r"\1", s.text).strip()
        if not text or _is_hallucination(text):
            continue
        if len(out) >= 2 and text == out[-1].text == out[-2].text:  # same line looping across segments
            continue
        out.append(Segment(s.start, s.end, text))
    return out


def ensure_ggml_model(model_name: str, report: ProgressFn) -> Path:
    name = GGML_NAMES.get(model_name, model_name)
    path = MODELS_DIR / f"ggml-{name}.bin"
    if path.exists():
        return path
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(GGML_URL.format(name=name)) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0)) or 1
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            report(done / total, f"Downloading model {name}: {done >> 20}/{total >> 20} MB")
    tmp.rename(path)
    return path


def _run_whisper_cpp(wav, duration, language, model_name, prompt, report) -> list[Segment]:
    binary = whisper_cpp_binary()
    model = ensure_ggml_model(model_name, report)
    out_base = wav.with_name("whispercpp")
    cmd = [binary, "-m", str(model), "-f", str(wav), "-l", language or "auto", "-oj", "-of", str(out_base),
           "-pp", "-t", str(min(8, os.cpu_count() or 4)),
           "-ml", "150", "-sow"]  # sentence-sized segments -> finer slide assignment
    if prompt:
        cmd += ["--prompt", prompt]
        help_text = subprocess.run([binary, "--help"], capture_output=True, text=True).stderr
        if "--carry-initial-prompt" in help_text:
            cmd.append("--carry-initial-prompt")  # keep the glossary for every 30 s window
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    tail: list[str] = []
    for line in proc.stderr:  # type: ignore[union-attr]
        tail = (tail + [line])[-20:]
        m = re.search(r"progress\s*=\s*(\d+)%", line)
        if m:
            p = int(m.group(1)) / 100
            report(p, f"Transcribing… {p * duration / 60:.0f}/{duration / 60:.0f} min")
    if proc.wait() != 0:
        raise RuntimeError("whisper.cpp failed:\n" + "".join(tail))
    data = json.loads(out_base.with_suffix(".json").read_text(encoding="utf-8", errors="replace"))
    return [Segment(s["offsets"]["from"] / 1000, s["offsets"]["to"] / 1000, s["text"].strip())
            for s in data["transcription"]]


def _run_faster_whisper(wav, duration, language, model_name, prompt, report) -> list[Segment]:
    from faster_whisper import WhisperModel

    name = {"turbo": "large-v3-turbo"}.get(model_name, model_name)
    try:
        model = WhisperModel(name, device="cuda", compute_type="float16")
    except Exception:
        model = WhisperModel(name, device="cpu", compute_type="int8")
    seg_iter, _ = model.transcribe(str(wav), language=language, initial_prompt=prompt or None,
                                   vad_filter=True, beam_size=5)
    out = []
    for s in seg_iter:
        out.append(Segment(float(s.start), float(s.end), s.text.strip()))
        report(min(s.end / duration, 1.0), f"Transcribing… {s.end / 60:.0f}/{duration / 60:.0f} min")
    return out


def _run_openai_whisper(wav, duration, language, model_name, prompt, report) -> list[Segment]:
    import torch
    import whisper

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = whisper.load_model(model_name, device=dev)
    result = model.transcribe(str(wav), language=language, initial_prompt=prompt or None,
                              fp16=dev != "cpu", verbose=None)
    report(1.0, "Transcription done")
    return [Segment(float(s["start"]), float(s["end"]), s["text"].strip()) for s in result["segments"]]


# --------------------------------------------------------------------------- output

def fmt_ts(t: float, srt: bool = False) -> str:
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    if srt:
        return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s % 1) * 1000)):03d}"
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d}"


def write_transcript_files(segments: list[Segment], out_base: Path) -> list[Path]:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    txt, srt = out_base.with_suffix(".txt"), out_base.with_suffix(".srt")
    txt.write_text("\n".join(f"[{fmt_ts(s.start)}] {s.text}" for s in segments), encoding="utf-8")
    srt.write_text("\n".join(f"{i}\n{fmt_ts(s.start, True)} --> {fmt_ts(s.end, True)}\n{s.text}\n"
                             for i, s in enumerate(segments, 1)), encoding="utf-8")
    return [txt, srt]
