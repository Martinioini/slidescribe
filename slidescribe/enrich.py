"""Turn the transcript of each slide into study notes with an LLM (or without one)."""
from __future__ import annotations

import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .pipeline import Chunk, DeckNotes
from .slides import load_deck
from .transcribe import fmt_ts

ProgressFn = Callable[[float, str], None]

DEFAULT_MODELS = {"claude": "claude-opus-5-5", "openai": "qwen2.5:14b", "none": ""}


@dataclass
class LLMConfig:
    provider: str = "none"            # none | openai (any OpenAI-compatible server) | claude
    model: str | None = None
    base_url: str = "http://localhost:11434/v1"
    api_key: str | None = None
    notes_language: str = "English"
    detail: str = "complete"          # complete | concise
    effort: str = "medium"            # Claude only: low | medium | high | xhigh | max
    workers: int | None = None

    @property
    def model_name(self) -> str:
        return self.model or DEFAULT_MODELS[self.provider]


DETAIL = {
    "complete": "Capture EVERYTHING of substance the professor said: explanations, intuitions, "
                "examples, anecdotes that illustrate a concept, derivations, formulas, comparisons, "
                "warnings about common mistakes, hints about the exam, answers to students' questions.",
    "concise": "Keep only what matters for studying and the exam: key explanations, definitions, "
               "formulas, examples and anything the professor stressed as important.",
}

SYSTEM = """You are an expert teaching assistant turning a recorded university lecture into study notes \
that will be inserted in the PDF next to the professor's slides.

For each request you get one slide (its text as extracted from the PDF) and the automatic transcript \
of what the professor said while that slide was on screen. Write the notes a diligent student would \
take: {detail}

Rules:
- Write in {language}. Keep standard technical terms in their usual (often English) form.
- Do NOT restate what is already written on the slide; add what the professor said beyond it. If the \
professor explains a bullet of the slide, write the explanation, not the bullet.
- The transcript is automatic and messy: drop filler words, repetitions, false starts, "okay?", and \
pure classroom management (microphone, breaks, "can you see my screen"). Keep practical course \
information (exam, assignments, deadlines, lab) when mentioned. Silently fix obvious transcription \
errors using the slide text and the deck below as reference.
- Never invent content that was not said. If the professor said nothing substantive, answer exactly NONE.
- Format: Markdown with short bullet points (nested if useful), **bold** for key terms, and an \
occasional `### ` sub-heading for long notes. No LaTeX: write math in plain text / Unicode \
(θ, ω, ẋ, R², →, ≤, Σ). No preamble, no closing remarks, no title (it is added automatically).

For context, this is the text of the whole slide deck:
<deck title="{deck}">
{deck_text}
</deck>"""

USER_SLIDE = """Slide {n}: {title}
<slide_text>
{slide_text}
</slide_text>

<transcript>
{transcript}
</transcript>"""

USER_EXTRA = """The following was said while NO slide of the deck was on screen (e.g. the professor \
was showing a website, a demo, a video, or just talking). The last slide shown before was: {where}.

<transcript>
{transcript}
</transcript>"""


def _transcript(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[lecture {c.lecture}, {fmt_ts(c.start)}–{fmt_ts(c.end)}]\n{c.text}" for c in chunks)


def _clean_raw(chunks: list[Chunk]) -> str:
    """No-LLM fallback: the transcript with filler words removed."""
    filler = re.compile(r"\b(uh+|um+|erm|ehm)\b[,.]?\s*|\b(okay|ok)\?\s*", re.I)
    parts = []
    for c in chunks:
        text = re.sub(r"\s{2,}", " ", filler.sub("", c.text)).strip()
        text = re.sub(r"(,\s*){2,}", ", ", text)
        parts.append(f"*[{c.lecture} · {fmt_ts(c.start)}]* {text}")
    return "\n\n".join(parts)


class _Client:
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        if cfg.provider == "claude":
            import anthropic
            self.anthropic = anthropic
            self.client = anthropic.Anthropic(api_key=cfg.api_key or None, max_retries=5)
        elif cfg.provider == "openai":
            from openai import OpenAI
            self.client = OpenAI(base_url=cfg.base_url, max_retries=3,
                                 api_key=cfg.api_key or os.environ.get("OPENAI_API_KEY") or "not-needed")

    def complete(self, system: str, user: str) -> str:
        if self.cfg.provider == "claude":
            return self._claude(system, user)
        resp = self.client.chat.completions.create(
            model=self.cfg.model_name,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return resp.choices[0].message.content or ""

    def _claude(self, system: str, user: str) -> str:
        anthropic = self.anthropic
        try:
            with self.client.beta.messages.stream(
                model=self.cfg.model_name,
                max_tokens=32000,
                # the system prompt holds the whole deck: cache it across the deck's slides
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": user}],
                output_config={"effort": self.cfg.effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            ) as stream:
                msg = stream.get_final_message()
        except anthropic.AuthenticationError as e:
            raise RuntimeError("Claude API: invalid or missing API key (set ANTHROPIC_API_KEY).") from e
        except anthropic.BadRequestError as e:
            raise RuntimeError(f"Claude API rejected the request: {e.message}") from e
        except anthropic.RateLimitError as e:
            raise RuntimeError("Claude API rate limit reached even after retries; try fewer workers.") from e
        except anthropic.APIStatusError as e:
            raise RuntimeError(f"Claude API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise RuntimeError("Cannot reach the Claude API (network error).") from e
        if msg.stop_reason == "refusal":
            return ""
        return "".join(b.text for b in msg.content if b.type == "text")


def enrich_deck(dn: DeckNotes, cfg: LLMConfig, *, force: bool = False,
                progress: ProgressFn | None = None, on_update: Callable[[], None] | None = None) -> None:
    """Fill `notes` for every slide/extra of the deck that has transcript chunks."""
    report = progress or (lambda f, m: None)
    jobs: list[tuple[object, str]] = []  # (SlideNotes | ExtraNotes, user prompt)
    deck = load_deck(dn.pdf) if dn.pdf else None
    for sn in sorted(dn.slides.values(), key=lambda s: s.page):
        if sn.chunks and (force or not sn.notes):
            slide_text = deck.pages[sn.page].text if deck else ""
            jobs.append((sn, USER_SLIDE.format(n=sn.page + 1, title=sn.title, slide_text=slide_text,
                                               transcript=_transcript(sn.chunks))))
    for ex in dn.extras:
        if ex.chunks and (force or not ex.notes):
            where = "none (start of the lecture)" if ex.after_page < 0 or not deck else \
                f"slide {ex.after_page + 1} “{deck.pages[ex.after_page].title}”"
            jobs.append((ex, USER_EXTRA.format(where=where, transcript=_transcript(ex.chunks))))
    if not jobs:
        return

    if cfg.provider == "none":
        for item, _ in jobs:
            item.notes = _clean_raw(item.chunks)  # type: ignore[attr-defined]
        report(1.0, f"{dn.deck}: transcript attached to {len(jobs)} slides")
        return

    deck_text = "\n\n".join(f"--- Slide {p.index + 1}: {p.title}\n{p.text}" for p in deck.pages) if deck else ""
    system = SYSTEM.format(detail=DETAIL[cfg.detail], language=cfg.notes_language, deck=dn.deck,
                           deck_text=deck_text)
    client = _Client(cfg)
    lock = threading.Lock()
    done = 0
    workers = cfg.workers or (4 if cfg.provider == "claude" else 1)

    def run(item, user):
        text = client.complete(system, user).strip()
        return item, "" if text.upper().rstrip(".") == "NONE" else text

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run, item, user) for item, user in jobs]
        for fut in as_completed(futures):
            item, text = fut.result()
            with lock:
                item.notes = text or "—"  # "—" marks "processed, nothing to add"
                done += 1
                report(done / len(jobs), f"{dn.deck}: notes {done}/{len(jobs)}")
                if on_update:
                    on_update()


def save_deck(dn: DeckNotes, out_dir: Path) -> Path:
    path = out_dir / "notes" / f"{dn.deck}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dn.to_json(), encoding="utf-8")
    return path
