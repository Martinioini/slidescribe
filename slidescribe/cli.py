"""Command line interface.

  slidescribe run --slides *.pdf --lectures *.mkv -o out/ [--lang en] [--notes-lang it] [--llm claude]
  slidescribe transcribe ...      # only alignment + transcription (writes out/notes/*.json)
  slidescribe notes -o out/ ...   # (re)generate notes for out/notes/*.json
  slidescribe import-notes -o out/  # read edited out/pdf/*- notes.md back
  slidescribe render -o out/      # build the enriched PDFs from out/notes/*.json
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .pipeline import DeckNotes, Options, process_lectures


def _progress():
    last = [0.0, 0.0]

    def report(f: float, msg: str) -> None:
        now = time.time()
        if now - last[1] > 5 or f >= 1:
            last[1] = now
            print(f"  {f:5.1%}  {msg}", flush=True)
    return report


def _llm_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--llm", default="none", choices=["none", "openai", "claude"],
                   help="none = cleaned transcript only; openai = any OpenAI-compatible server "
                        "(Ollama, LM Studio, llama.cpp…); claude = Anthropic API")
    p.add_argument("--llm-model", default=None)
    p.add_argument("--llm-url", default="http://localhost:11434/v1")
    p.add_argument("--notes-lang", default="English")
    p.add_argument("--detail", default="complete", choices=["complete", "concise"])
    p.add_argument("--workers", type=int, default=None)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="slidescribe")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "transcribe"):
        p = sub.add_parser(name)
        p.add_argument("--slides", nargs="+", type=Path, default=[])
        p.add_argument("--lectures", nargs="+", type=Path, required=True)
        p.add_argument("-o", "--out", type=Path, required=True)
        p.add_argument("--lang", default=None, help="lecture language code (en, it, …); default auto")
        p.add_argument("--whisper-model", default="turbo")
        p.add_argument("--backend", default="auto")
        if name == "run":
            _llm_args(p)
    p = sub.add_parser("notes")
    p.add_argument("-o", "--out", type=Path, required=True)
    p.add_argument("--force", action="store_true", help="regenerate notes that already exist")
    _llm_args(p)
    p = sub.add_parser("import-notes", help="read edited '<deck> - notes.md' files back into notes/*.json")
    p.add_argument("-o", "--out", type=Path, required=True)
    p.add_argument("files", nargs="*", type=Path, help="default: out/pdf/*- notes.md")
    p = sub.add_parser("render")
    p.add_argument("-o", "--out", type=Path, required=True)
    p.add_argument("--notes-lang", default="English")
    args = ap.parse_args(argv)

    if args.cmd in ("run", "transcribe"):
        opts = Options(language=args.lang, whisper_model=args.whisper_model, backend=args.backend)
        process_lectures(args.slides, args.lectures, args.out, opts, progress=_progress())
        if args.cmd == "transcribe":
            return 0
    decks = [DeckNotes.from_json(p.read_text()) for p in sorted((args.out / "notes").glob("*.json"))]
    if args.cmd == "import-notes":
        from .enrich import save_deck
        from .render import import_markdown
        by_name = {(Path(d.pdf).stem if d.pdf else d.deck.lstrip("_")): d for d in decks}
        for md in args.files or sorted((args.out / "pdf").glob("* - notes.md")):
            dn = by_name.get(md.name.removesuffix(" - notes.md"))
            if dn is None:
                print("skip (no matching deck):", md)
                continue
            print(f"{md.name}: {import_markdown(dn, md)} notes imported")
            save_deck(dn, args.out)
        return 0
    if args.cmd in ("run", "notes"):
        from .enrich import LLMConfig, enrich_deck, save_deck
        cfg = LLMConfig(provider=args.llm, model=args.llm_model, base_url=args.llm_url,
                        notes_language=args.notes_lang, detail=args.detail, workers=args.workers)
        for dn in decks:
            enrich_deck(dn, cfg, force=getattr(args, "force", False), progress=_progress())
            save_deck(dn, args.out)
    from .render import render_all
    for path in render_all(decks, args.out, notes_language=args.notes_lang):
        print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
