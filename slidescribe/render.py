"""Build the enriched PDF: original slides + "lecture notes" pages inserted after them."""
from __future__ import annotations

import html as html_lib
import re
import io
from pathlib import Path

import markdown
import pymupdf as fitz

from .pipeline import Chunk, DeckNotes
from .slides import load_deck
from .transcribe import fmt_ts

ACCENT = (0.13, 0.42, 0.70)        # blue bar marking the notes pages
ACCENT_HEX = "#2170b3"

LABELS = {
    "en": dict(notes="Lecture notes", slide="Slide", offslide="Said outside the slides",
               start="before the first slide", after="after slide", lecture="Lecture", cont="notes"),
    "it": dict(notes="Note dalla lezione", slide="Slide", offslide="Detto fuori dalle slide",
               start="prima della prima slide", after="dopo la slide", lecture="Lezione", cont="note"),
}


def labels_for(language: str) -> dict[str, str]:
    lang = language.strip().lower()
    key = "it" if lang.startswith(("it", "ital")) else "en"
    return LABELS[key]


def _has_notes(text: str) -> bool:
    return bool(text and text.strip() and text.strip() != "—")


def _sources(chunks: list[Chunk], L) -> str:
    by_lecture: dict[str, list[str]] = {}
    for c in chunks:
        by_lecture.setdefault(c.lecture, []).append(f"{fmt_ts(c.start)}–{fmt_ts(c.end)}")
    return " · ".join(f"{L['lecture']} {lec}: {', '.join(r)}" for lec, r in by_lecture.items())


def _css(width: float) -> str:
    base = max(8.5, min(11.0, width / 68))
    return f"""
    * {{ font-family: sans-serif; }}
    body {{ font-size: {base:.1f}pt; line-height: 1.3; color: #1a1a1a; }}
    h1 {{ font-size: {base * 1.35:.1f}pt; color: {ACCENT_HEX}; margin: 0 0 2pt 0; }}
    p.src {{ font-size: {base * 0.8:.1f}pt; color: #777777; margin: 0 0 6pt 0; }}
    h2, h3, h4 {{ font-size: {base * 1.08:.1f}pt; color: {ACCENT_HEX}; margin: 6pt 0 2pt 0; }}
    p {{ margin: 0 0 4pt 0; }}
    ul, ol {{ margin: 0 0 4pt 0; padding-left: 12pt; }}
    li {{ margin: 0 0 2pt 0; }}
    code {{ font-family: monospace; }}
    """


def _notes_pages(title: str, sources: str, notes_md: str, width: float, height: float) -> fitz.Document:
    """Lay the notes out in two flowing columns over as many pages as needed."""
    # Python-Markdown needs 4-space indentation for nested lists; LLMs and people often use 2
    notes_md = re.sub(r"^( +)(?=([-*+]|\d+\.) )", lambda m: " " * (len(m.group(1)) * 2), notes_md, flags=re.M)
    body = markdown.markdown(notes_md, extensions=["sane_lists"])
    content = f"<h1>{html_lib.escape(title)}</h1><p class='src'>{html_lib.escape(sources)}</p>{body}"
    m = width * 0.05
    gap = width * 0.03
    top, bottom = height * 0.06, height - height * 0.07
    col_w = (width - 2 * m - gap - 8) / 2
    left = m + 8  # leave room for the accent bar
    cols = [fitz.Rect(left, top, left + col_w, bottom),
            fitz.Rect(left + col_w + gap, top, left + 2 * col_w + gap, bottom)]
    buf = io.BytesIO()
    writer = fitz.DocumentWriter(buf)
    story = fitz.Story(html=content, user_css=_css(width))
    more = 1
    while more:
        dev = writer.begin_page(fitz.Rect(0, 0, width, height))
        for rect in cols:
            more, _ = story.place(rect)
            story.draw(dev)
            if not more:
                break
        writer.end_page()
    writer.close()
    doc = fitz.open("pdf", buf.getvalue())
    for i, page in enumerate(doc):
        page.draw_rect(fitz.Rect(0, 0, 8, height), color=None, fill=ACCENT)
        if len(doc) > 1:
            page.insert_text((width - m - 30, height - height * 0.035), f"{i + 1}/{len(doc)}",
                             fontsize=8, color=(0.5, 0.5, 0.5))
    return doc


def render_deck(dn: DeckNotes, out_dir: Path, notes_language: str = "English") -> Path | None:
    L = labels_for(notes_language)
    src = fitz.open(dn.pdf) if dn.pdf else None
    titles = {p.index: p.title for p in load_deck(dn.pdf).pages} if dn.pdf else {}
    width, height = (src[0].rect.width, src[0].rect.height) if src else (841.89, 595.28)
    out = fitz.open()
    toc: list[list] = []
    n_pages = len(src) if src else 0
    extras_at: dict[int, list] = {}
    for ex in dn.extras:
        if _has_notes(ex.notes):
            extras_at.setdefault(min(ex.after_page, n_pages - 1), []).append(ex)

    def add_extras(after: int) -> None:
        for ex in extras_at.get(after, []):
            where = L["start"] if after < 0 else f"{L['after']} {after + 1}"
            title = f"{L['offslide']} ({where})"
            notes = _notes_pages(title, _sources(ex.chunks, L), ex.notes, width, height)
            toc.append([1, title, len(out) + 1])
            out.insert_pdf(notes)

    add_extras(-1)
    for i in range(n_pages):
        out.insert_pdf(src, from_page=i, to_page=i)
        sn = dn.slides.get(i)
        title = titles.get(i) or f"{L['slide']} {i + 1}"
        toc.append([1, f"{i + 1}. {title}", len(out)])
        if sn and _has_notes(sn.notes):
            page = out[-1]
            page.wrap_contents()  # isolate the slide's graphics state before drawing on top
            r = page.rect
            page.draw_rect(fitz.Rect(r.width - 7, 0, r.width, r.height), color=None, fill=ACCENT)
            head = f"{L['notes']} · {L['slide']} {i + 1}: {title}"
            notes = _notes_pages(head, _sources(sn.chunks, L), sn.notes, width, height)
            toc.append([2, L["notes"], len(out) + 1])
            out.insert_pdf(notes)
        add_extras(i)
    if len(out) == 0:
        return None
    out.set_toc(toc)
    pdf_dir = out_dir / "pdf"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    name = Path(dn.pdf).stem if dn.pdf else dn.deck.lstrip("_")
    path = pdf_dir / f"{name} - annotated.pdf"
    out.save(path, garbage=3, deflate=True)
    out.close()
    _write_markdown(dn, out_dir / "pdf" / f"{name} - notes.md", L)
    return path


_MARK = re.compile(r"^<!-- (slide|extra):(\d+) -->\s*$")


def _write_markdown(dn: DeckNotes, path: Path, L) -> None:
    """The same notes as Markdown. Editable: change the text under a heading, then run
    `slidescribe import-notes` + `slidescribe render`. Keep the <!-- … --> markers."""
    lines = [f"# {Path(dn.pdf).stem if dn.pdf else dn.deck}\n"]
    items = [(sn.page, 0, f"{L['slide']} {sn.page + 1}: {sn.title}", f"slide:{sn.page}", sn)
             for sn in dn.slides.values()]
    items += [(ex.after_page, 1, f"{L['offslide']} ({L['after']} {ex.after_page + 1})", f"extra:{i}", ex)
              for i, ex in enumerate(dn.extras)]
    for _, _, title, mark, item in sorted(items, key=lambda x: (x[0], x[1])):
        if item.chunks or _has_notes(item.notes):
            lines += [f"## {title}", f"<!-- {mark} -->", f"*{_sources(item.chunks, L)}*", "",
                      item.notes if _has_notes(item.notes) else "", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def import_markdown(dn: DeckNotes, path: Path) -> int:
    """Read notes back from a Markdown file written by `_write_markdown`. Returns #items updated."""
    current, buf, n = None, [], 0

    def flush():
        nonlocal n
        if current is None:
            return
        kind, idx = current
        text = "\n".join(buf).strip()
        target = dn.slides.get(idx) if kind == "slide" else (dn.extras[idx] if idx < len(dn.extras) else None)
        if target is not None:
            target.notes = text or "—"
            n += 1

    lines = path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        m = _MARK.match(lines[i])
        if m:
            flush()
            current, buf = (m.group(1), int(m.group(2))), []
            if i + 1 < len(lines) and lines[i + 1].startswith("*") and lines[i + 1].rstrip().endswith("*"):
                i += 1  # skip the sources line
        elif lines[i].startswith("## ") or lines[i].startswith("# "):
            flush()
            current = None
        elif current is not None:
            buf.append(lines[i])
        i += 1
    flush()
    return n


def render_all(decks: list[DeckNotes], out_dir: Path, notes_language: str = "English") -> list[Path]:
    return [p for dn in decks if (p := render_deck(dn, out_dir, notes_language))]
