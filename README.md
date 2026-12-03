# Slidescribe

**Turn lecture recordings + slides into annotated slides.**
Slidescribe transcribes your lecture recordings *locally* with Whisper, figures out which slide was on
screen at every moment, and gives you back the slide PDFs with **everything the professor said** added
as notes pages right after each slide.

```
 recordings (.mkv/.mp4/…) ─┐                      ┌─► transcripts (.txt / .srt, per lecture)
                           ├─► align ─► transcribe ┤
 slides (.pdf) ────────────┘   video↔slide  Whisper └─► notes per slide ─► "<deck> - annotated.pdf"
                                            + slide glossary   (LLM or raw)
```

## What it does

1. **Slide matching from the video.** It samples the recording every 2 s, and each time the picture
   changes it matches the frame against every PDF page with ORB features and a RANSAC homography. It
   works with screen recordings, Zoom/Teams/Meet captures with a webcam thumbnail, and slides shown
   at any size or position. The deck's template (logo, header bar) is masked out automatically, so
   pages are told apart by their content. Time spent on browsers or demos is detected as
   "no slide on screen".
   It also works out **which deck belongs to which lecture**, even when a lecture spans several
   decks or a deck spans several lectures.
2. **Transcription with Whisper**, run locally. The prompt is primed with a glossary of technical terms
   extracted from the decks used in that lecture, which makes Whisper much better at jargon and names.
3. **Notes per slide.** Every sentence is assigned to the slide visible while it was spoken. Then:
   * **None**: the cleaned transcript is attached to each slide (fully offline, no LLM).
   * **Local LLM**: any OpenAI-compatible server (Ollama, LM Studio, llama.cpp server, vLLM…).
   * **Claude API**: highest quality notes. The deck is cached in the prompt, so the cost per slide is low.
   The notes add what is *not* on the slide: explanations, examples, exam hints, answers to questions.
   They can be written in any language.
4. **Annotated PDF.** The original slides are kept untouched. A notes page (two columns, as many pages as
   needed) is inserted after each slide that has something extra, with a blue bar to tell it apart and
   timestamps back to the recording. Talk that happened off-slide gets its own pages in the right
   place. Bookmarks are included, and a Markdown version is written alongside.

## Quick start

```bash
# 1. System packages (pick your OS)
sudo apt install git ffmpeg cmake build-essential python3-venv   # Ubuntu / Debian
brew install git ffmpeg cmake python                              # macOS
#    Windows: use WSL2 (Ubuntu) and follow the Ubuntu line.

# 2. Get the code and install
git clone https://github.com/Martinioini/slidescribe && cd slidescribe
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[all]"

# 3. Build the Whisper engine (auto-detects CUDA / ROCm / Vulkan / Metal / CPU)
./scripts/build_whisper_cpp.sh

# 4. Start the web UI
slidescribe-ui          # then open http://127.0.0.1:7860
```

Every new terminal: `cd slidescribe && . .venv/bin/activate` before running `slidescribe` or `slidescribe-ui`.

## Install (details)

Requirements: Python 3.10+, `ffmpeg`, `cmake`, a C++ compiler. The Whisper model
(`large-v3-turbo`, 1.6 GB) is downloaded automatically on first use into `models/`.

* **GPU:** the build script picks the best backend it finds. To force one:
  `./scripts/build_whisper_cpp.sh cuda` (or `hip`, `vulkan`, `metal`, `cpu`).
  For AMD with ROCm you can set the GPU arch, e.g. `AMDGPU_TARGETS=gfx1100`.
* **No GPU:** it still works on CPU, just slower (roughly real-time or worse for a 90-min lecture).
* **Alternatives to whisper.cpp:** `pip install faster-whisper` (NVIDIA/CPU) or `pip install openai-whisper`
  (PyTorch), then pass `--backend faster-whisper` or `--backend openai-whisper` (auto-detected if whisper.cpp is missing). Set `SLIDESCRIBE_WHISPER_CPP=/path/to/whisper-cli`
  to use an existing whisper.cpp build.
* **Environment variables:** `SLIDESCRIBE_MODELS` (where models are stored),
  `SLIDESCRIBE_RUNS` (where the web UI saves results), `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`.

Speed on an RX 6700 XT with ROCm: a 90-minute lecture takes about 3 min to align and about 7 min to transcribe.

### Who writes the notes?

| Option | Flag | Cost | Needs |
|---|---|---|---|
| **Claude Code (no API key)** | see below | included in a Claude subscription | [Claude Code](https://claude.com/claude-code) |
| Raw transcript only | `--llm none` (default) | free, offline | nothing |
| Local LLM | `--llm openai --llm-model qwen2.5:14b` | free | [Ollama](https://ollama.com) or any OpenAI-compatible server (`--llm-url`) |
| Claude | `--llm claude` | a few cents per lecture | `ANTHROPIC_API_KEY` from console.anthropic.com |

### Notes with Claude Code (no API key)

If you have a Claude subscription, you can let Claude Code write the notes instead of using the API:

```bash
# 1. Transcribe and align only (no LLM)
slidescribe transcribe --slides slides/*.pdf --lectures recordings/*.mkv -o out/ --lang en

# 2. Open Claude Code in the repo folder and ask, for example:
#    "Read out/transcripts/*.slides.md and out/notes/*.json and, for each deck, write
#     out/drafts/<deck>.md with the notes for each slide in English, using the format
#     described in scripts/apply_drafts.py"

# 3. Put the drafts into the notes and build the PDFs
python scripts/apply_drafts.py out/
slidescribe render -o out/ --notes-lang English
```

Draft format (`out/drafts/<deck>.md`, same name as the deck):

```
<!-- slide:5 -->
- notes for slide 5 (1-based)

<!-- after:5 -->
- what was said off-slide after slide 5 (after:0 = before slide 1)
```

## Use

### Web UI

```bash
slidescribe-ui          # opens http://127.0.0.1:7860
```

Upload or point to the slide PDFs and the recordings. For large videos a local folder path avoids
copying gigabytes through the browser. Then choose the lecture language, the notes language and who
writes the notes, and press **Run**. Results are saved in `runs/<timestamp>/`, and intermediate
results (audio, alignment, transcripts) are cached in `runs/cache/`, so re-runs are fast.

### Command line

```bash
# everything in one go, notes written by Claude, in Italian
export ANTHROPIC_API_KEY=...
slidescribe run --slides slides/*.pdf --lectures recordings/*.mkv -o out/ \
    --lang en --llm claude --notes-lang Italiano

# or step by step
slidescribe transcribe --slides slides/*.pdf --lectures recordings/*.mkv -o out/ --lang en
slidescribe notes  -o out/ --llm openai --llm-model qwen2.5:14b --notes-lang English   # Ollama
slidescribe render -o out/ --notes-lang English
```

Output:

```
out/
  pdf/<deck> - annotated.pdf     slides + notes pages
  pdf/<deck> - notes.md          same notes as Markdown
  transcripts/<date>.txt|.srt    full transcript of each lecture
  transcripts/<date>.slides.md   transcript grouped by slide (check the alignment here)
  notes/<deck>.json              per-slide transcript + notes: edit, then `slidescribe render`
```

## Tips

* Notes in `notes/*.json` are kept when you re-run, so you can edit them by hand (or with any tool)
  and just `render` again. Use `notes --force` to regenerate them.
* If a lecture shows slides that are not in your PDFs, that talk ends up in "said outside the
  slides" pages. Add the missing deck and re-run (the transcription is cached).
* Lecture date labels are taken from the file name when it contains `YYYY-MM-DD`.
* Edited the `- notes.md` files by hand? Run `slidescribe import-notes -o out/` and then `render`.
* `--detail concise` gives shorter notes than the default `complete`.

## Troubleshooting

* `slidescribe: command not found`: activate the venv (`. .venv/bin/activate`).
* `whisper-cli not found`: run `./scripts/build_whisper_cpp.sh` (needs `cmake` and a C++ compiler).
* Wrong slides matched: check `transcripts/<date>.slides.md`; make sure the PDF you pass is the same
  deck shown in the recording.
* Out of GPU memory: build with `cpu`, or use a smaller model with `--whisper-model small`.

## License

MIT
