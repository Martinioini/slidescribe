"""Slide deck loading: page text, titles, renders and a vocabulary glossary."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf as fitz
import numpy as np

# Words that are frequent in slides but useless as a transcription hint.
_STOP = set("""
a an the and or of to in on for with by from as at is are be been was were this that these those it its
into than then there their they we you our your can may might will would should could not no yes but if
which what when where who how why all any each more most other some such only also very via using use used
per vs e.g i.e etc page slide slides figure fig table example examples
one two three four five six first second third has have had given consider respect described see let new
must does done make made many much same different between about over under both well here now just like
source adapted university studi padova degli universita
""".split())


@dataclass
class Page:
    index: int            # 0-based page index inside the deck
    title: str
    text: str


@dataclass
class Deck:
    path: Path
    name: str
    pages: list[Page] = field(default_factory=list)

    @property
    def id(self) -> str:
        return self.path.stem


def load_deck(path: str | Path) -> Deck:
    path = Path(path)
    doc = fitz.open(path)
    deck = Deck(path=path, name=path.stem)
    for i, page in enumerate(doc):
        text = page.get_text("text").strip()
        deck.pages.append(Page(index=i, title=_guess_title(page) or f"Slide {i + 1}", text=text))
    doc.close()
    return deck


def _guess_title(page: "fitz.Page") -> str:
    """Largest-font text span, preferring the upper half of the page, is usually the title."""
    spans = [s for b in page.get_text("dict")["blocks"] for line in b.get("lines", []) for s in line["spans"]
             if len(s["text"].strip()) >= 3 and not s["text"].strip().upper().startswith(("IAS-L", "UNIVERSIT"))]
    for region in (0.5, 1.0):
        cands = [s for s in spans if s["bbox"][1] <= page.rect.height * region]
        if cands:
            return max(cands, key=lambda s: s["size"])["text"].strip()
    return ""


def render_pages(path: str | Path, width: int = 800) -> list[np.ndarray]:
    """Render every page as a grayscale uint8 image `width` pixels wide."""
    doc = fitz.open(path)
    out = []
    for page in doc:
        zoom = width / page.rect.width
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csGRAY, alpha=False)
        out.append(np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy())
    doc.close()
    return out


def build_glossary(decks: list[Deck], max_chars: int = 600) -> str:
    """A comma-separated list of the most distinctive terms in the slides.

    Whisper's prompt is limited to ~224 tokens, so we keep it short and favour
    technical-looking terms (capitalised, hyphenated, acronyms, multi-word titles).
    """
    counts: Counter[str] = Counter()
    for deck in decks:
        for p in deck.pages:
            counts[p.title.strip()] += 3
            for tok in re.findall(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ0-9\-']{2,}", p.text):
                low = tok.lower()
                if low in _STOP or (tok.islower() and len(tok) < 5):
                    continue
                score = 1
                if tok[0].isupper():
                    score += 1
                if tok.isupper() and len(tok) <= 6:
                    score += 2  # acronyms (DOF, ICR, ROS...)
                if "-" in tok:
                    score += 1
                counts[tok] += score
    terms, seen, total = [], set(), 0
    for term, _ in counts.most_common():
        key = term.lower()
        if key in seen or len(term) > 40 or term.startswith("Slide "):
            continue
        seen.add(key)
        if total + len(term) + 2 > max_chars:
            break
        terms.append(term)
        total += len(term) + 2
    return ", ".join(terms)
