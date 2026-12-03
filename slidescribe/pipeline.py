"""End-to-end orchestration: align → transcribe → group by slide → notes → PDFs."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from .align import SlideIndex, Span, align_video
from .slides import Deck, build_glossary, load_deck
from .transcribe import Segment, fmt_ts, media_duration, transcribe, write_transcript_files

LogFn = Callable[[str], None]
ProgressFn = Callable[[float, str], None]


@dataclass
class Chunk:
    """What was said during one continuous span of a lecture."""
    lecture: str
    start: float
    end: float
    text: str


@dataclass
class SlideNotes:
    page: int                                   # 0-based
    title: str
    chunks: list[Chunk] = field(default_factory=list)
    notes: str = ""                             # markdown, filled by enrich


@dataclass
class ExtraNotes:
    """Talk while no known slide was on screen; rendered after slide `after_page`."""
    after_page: int                             # -1 = before the first slide
    chunks: list[Chunk] = field(default_factory=list)
    notes: str = ""


@dataclass
class DeckNotes:
    deck: str
    pdf: str
    slides: dict[int, SlideNotes] = field(default_factory=dict)
    extras: list[ExtraNotes] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=1)

    @staticmethod
    def from_json(text: str) -> "DeckNotes":
        d = json.loads(text)
        dn = DeckNotes(deck=d["deck"], pdf=d["pdf"])
        for k, s in d["slides"].items():
            dn.slides[int(k)] = SlideNotes(page=s["page"], title=s["title"], notes=s.get("notes", ""),
                                           chunks=[Chunk(**c) for c in s["chunks"]])
        dn.extras = [ExtraNotes(after_page=e["after_page"], notes=e.get("notes", ""),
                                chunks=[Chunk(**c) for c in e["chunks"]]) for e in d["extras"]]
        return dn


@dataclass
class Options:
    language: str | None = None                 # lecture language, None = auto-detect
    whisper_model: str = "turbo"
    backend: str = "auto"
    use_glossary: bool = True
    align_step: float = 2.0
    cache_dir: Path | None = None               # shared cache (default: <out>/.cache)


def lecture_label(video: Path) -> str:
    m = re.search(r"(\d{4}-\d{2}-\d{2})", video.name)
    return m.group(1) if m else video.stem


def process_lectures(
    pdfs: list[Path],
    videos: list[Path],
    out_dir: Path,
    opts: Options,
    log: LogFn = print,
    progress: ProgressFn | None = None,
) -> dict[str, DeckNotes]:
    """Run alignment + transcription for every lecture; returns per-deck slide transcripts."""
    report = progress or (lambda f, m: None)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root = opts.cache_dir or out_dir / ".cache"
    decks = {p.stem: load_deck(p) for p in pdfs}
    log(f"Loaded {len(decks)} slide decks ({sum(len(d.pages) for d in decks.values())} pages)")

    index = SlideIndex(pdfs, progress=lambda f, m: report(0.02 * f, m)) if pdfs else None
    by_deck: dict[str, DeckNotes] = {k: DeckNotes(k, str(d.path)) for k, d in decks.items()}
    n = len(videos)

    for i, video in enumerate(sorted(videos, key=lambda v: lecture_label(v))):
        label = lecture_label(video)
        work = cache_root / video.stem if opts.cache_dir is None else \
            cache_root / f"{video.stem}-{video.stat().st_size}"
        base, span_w = 0.02 + 0.98 * i / n, 0.98 / n
        stage = lambda a, b: (lambda f, m: report(base + span_w * (a + (b - a) * f), f"[{label}] {m}"))
        duration = media_duration(video)
        log(f"[{label}] {video.name}: {duration / 60:.0f} min")

        if index:
            spans = align_video(video, index, duration, work, step=opts.align_step, progress=stage(0, 0.35))
        else:
            spans = [Span(0, duration, None, None)]
        used = [d for d in decks.values() if any(s.deck == d.id for s in spans)]
        seen = sum(s.end - s.start for s in spans if s.deck)
        log(f"[{label}] slides on screen {seen / duration:.0%} of the time; decks: "
            + (", ".join(d.name for d in used) or "none recognised"))

        glossary = build_glossary(used or list(decks.values())) if opts.use_glossary else ""
        segments = transcribe(video, work, language=opts.language, model_name=opts.whisper_model,
                              backend=opts.backend, prompt=glossary, progress=stage(0.35, 1.0))
        write_transcript_files(segments, out_dir / "transcripts" / label)
        _write_lecture_map(out_dir / "transcripts" / f"{label}.slides.md", label, spans, segments, decks)
        _assign(label, spans, segments, decks, by_deck)
        log(f"[{label}] {len(segments)} segments transcribed")

    notes_dir = out_dir / "notes"
    notes_dir.mkdir(exist_ok=True)
    for dn in by_deck.values():
        if dn.slides or dn.extras:
            path = notes_dir / f"{dn.deck}.json"
            if path.exists():  # keep notes already written (e.g. manual edits)
                old = DeckNotes.from_json(path.read_text())
                for k, s in dn.slides.items():
                    if k in old.slides and old.slides[k].notes and _same_chunks(old.slides[k].chunks, s.chunks):
                        s.notes = old.slides[k].notes
            path.write_text(dn.to_json(), encoding="utf-8")
    report(1.0, "Transcription and alignment done")
    return {k: v for k, v in by_deck.items() if v.slides or v.extras}


def _same_chunks(a: list[Chunk], b: list[Chunk]) -> bool:
    return [(c.lecture, c.start) for c in a] == [(c.lecture, c.start) for c in b]


def _assign(label: str, spans: list[Span], segments: list[Segment], decks: dict[str, Deck],
            by_deck: dict[str, DeckNotes]) -> None:
    """Attach every transcript segment to the span (slide) visible at its midpoint."""
    groups: list[tuple[Span, list[Segment]]] = [(s, []) for s in spans]
    j = 0
    for seg in segments:
        mid = (seg.start + seg.end) / 2
        while j < len(spans) - 1 and mid >= spans[j].end:
            j += 1
        groups[j][1].append(seg)

    last: tuple[str, int] | None = None
    pending_extra: list[Chunk] = []  # off-slide talk before any slide was recognised
    for span, segs in groups:
        if span.deck is not None:
            last = (span.deck, span.page)  # type: ignore[assignment]
            if pending_extra:  # attach to this deck, before this slide
                _extra(by_deck[span.deck], span.page - 1, pending_extra)  # type: ignore[operator]
                pending_extra = []
        if not segs:
            continue
        chunk = Chunk(label, segs[0].start, segs[-1].end, " ".join(s.text for s in segs))
        if span.deck is not None:
            dn = by_deck[span.deck]
            sn = dn.slides.setdefault(span.page, SlideNotes(span.page, decks[span.deck].pages[span.page].title))
            sn.chunks.append(chunk)
        elif last is not None:
            _extra(by_deck[last[0]], last[1], [chunk])
        else:
            pending_extra.append(chunk)
    if pending_extra:  # no slide recognised at all in this lecture
        dn = by_deck.setdefault(f"_lecture_{label}", DeckNotes(f"_lecture_{label}", ""))
        _extra(dn, -1, pending_extra)


def _extra(dn: DeckNotes, after_page: int, chunks: list[Chunk]) -> None:
    if dn.extras and dn.extras[-1].after_page == after_page and \
            dn.extras[-1].chunks[-1].lecture == chunks[0].lecture:
        dn.extras[-1].chunks.extend(chunks)
    else:
        dn.extras.append(ExtraNotes(after_page, list(chunks)))
    dn.extras.sort(key=lambda e: e.after_page)


def _write_lecture_map(path: Path, label: str, spans: list[Span], segments: list[Segment],
                       decks: dict[str, Deck]) -> None:
    """Human-readable transcript grouped by slide, for checking the alignment."""
    lines = [f"# Lecture {label}\n"]
    j = 0
    for span in spans:
        if span.deck:
            title = decks[span.deck].pages[span.page].title  # type: ignore[index]
            head = f"## [{fmt_ts(span.start)}–{fmt_ts(span.end)}] {span.deck} · slide {span.page + 1}: {title}"
        else:
            head = f"## [{fmt_ts(span.start)}–{fmt_ts(span.end)}] (no slide on screen)"
        texts = []
        while j < len(segments) and (segments[j].start + segments[j].end) / 2 < span.end:
            texts.append(segments[j].text)
            j += 1
        lines += [head, " ".join(texts), ""]
    path.write_text("\n".join(lines), encoding="utf-8")
