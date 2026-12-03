"""Apply hand-written note drafts to notes/*.json.

Draft format (one file per deck, named like the deck: drafts/<deck>.md):

    <!-- slide:5 -->      notes for slide 5 (1-based)
    <!-- after:5 -->      notes for what was said off-slide after slide 5 (after:0 = before slide 1)

Slides/extras that have a transcript but no draft section are marked as "nothing to add".
Usage: python scripts/apply_drafts.py OUT_DIR
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from slidescribe.pipeline import DeckNotes, ExtraNotes  # noqa: E402

MARK = re.compile(r"^<!-- (slide|after):(\d+) -->\s*$")


def parse(path: Path) -> dict[tuple[str, int], str]:
    out, cur, buf = {}, None, []
    for line in path.read_text(encoding="utf-8").splitlines() + ["<!-- end:0 -->"]:
        m = MARK.match(line) or re.match(r"^<!-- (end):(\d+) -->", line)
        if m:
            if cur:
                out[cur] = (out.get(cur, "") + "\n\n" + "\n".join(buf)).strip()
            cur, buf = (m.group(1), int(m.group(2))), []
        elif cur:
            buf.append(line)
    return out


def main(out_dir: Path) -> None:
    for draft in sorted((out_dir / "drafts").glob("*.md")):
        jpath = out_dir / "notes" / f"{draft.stem}.json"
        if not jpath.exists():
            print("no notes json for", draft.name)
            continue
        dn = DeckNotes.from_json(jpath.read_text())
        notes = parse(draft)
        for sn in dn.slides.values():
            sn.notes = notes.pop(("slide", sn.page + 1), "") or "—"
        for ex in dn.extras:
            ex.notes = notes.pop(("after", ex.after_page + 1), "") or "—"
        for (kind, n), text in notes.items():
            if kind == "slide":
                print(f"  warning: {draft.stem}: slide {n} has notes but no transcript; added anyway")
                from slidescribe.pipeline import SlideNotes
                dn.slides[n - 1] = SlideNotes(n - 1, "", [], text)
            else:
                dn.extras.append(ExtraNotes(n - 1, [], text))
        dn.extras.sort(key=lambda e: e.after_page)
        jpath.write_text(dn.to_json(), encoding="utf-8")
        print(f"{draft.stem}: applied")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
