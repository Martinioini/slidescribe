"""Find which slide (deck + page) is on screen at every moment of a recording.

Approach
  1. Render every PDF page, detect ORB features *outside* the deck's template
     (logo, header bar, footer: pixels identical on most pages), so pages are
     told apart by their content.
  2. Decode the video at a low frame rate. A new "keyframe" is taken when the
     picture changes (ignoring the top/bottom bands where video-call UIs and
     webcam thumbnails live) or after `refresh` seconds.
  3. Each keyframe is matched against all pages (ratio test + RANSAC homography);
     the page with most inliers wins, if above a threshold. Otherwise nothing
     known is on screen (browser, demo, webcam...).
  4. Very short dwell times are merged away and a timeline is returned.
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .slides import render_pages

ProgressFn = Callable[[float, str], None]

FRAME_W, FRAME_H = 1280, 720
PAGE_W = 900


@dataclass
class Span:
    start: float
    end: float
    deck: str | None      # deck id (pdf stem) or None when no slide is recognised
    page: int | None      # 0-based page index
    score: int = 0


@dataclass
class _PageFeat:
    deck: str
    page: int
    kp: np.ndarray        # Nx2 float32 points
    des: np.ndarray


class SlideIndex:
    def __init__(self, pdfs: list[Path], progress: ProgressFn | None = None):
        self.orb = cv2.ORB_create(nfeatures=1500, scaleFactor=1.2, nlevels=8, fastThreshold=12)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.pages: list[_PageFeat] = []
        report = progress or (lambda f, m: None)
        for i, pdf in enumerate(pdfs):
            report(i / max(len(pdfs), 1), f"Indexing slides: {pdf.name}")
            imgs = render_pages(pdf, PAGE_W)
            masks = _content_masks(imgs)
            for p, (img, mask) in enumerate(zip(imgs, masks)):
                kp, des = self.orb.detectAndCompute(img, mask)
                if des is None or len(kp) < 8:  # nearly-empty page: fall back to whole page
                    kp, des = self.orb.detectAndCompute(img, None)
                if des is None:
                    continue
                order = np.argsort([-k.response for k in kp])
                pts = np.float32([kp[j].pt for j in order])
                des = des[order]
                self.pages.append(_PageFeat(pdf.stem, p, pts, des))

    def match(self, frame: np.ndarray, frame_mask: np.ndarray | None, hint: int = -1,
              accept: int = 60, global_min: int = 40, near_min: int = 15) -> tuple[int, int]:
        """Return (index into self.pages, inliers) of the slide on screen, or (-1, 0).

        `hint` is the previously matched page: it and its neighbours are tried first and
        accepted without a global search if they reach `accept` inliers (lectures are
        mostly sequential, so this avoids scanning every page for every frame).
        Jumping elsewhere in the decks needs stronger evidence (`global_min`) than
        staying next to the current slide (`near_min`): this avoids spurious matches on
        browsers, demos or nearly-empty slides.
        """
        kp, des = self.orb.detectAndCompute(frame, frame_mask)
        if des is None or len(kp) < 15:
            return -1, 0
        fpts = np.float32([k.pt for k in kp])
        near_best, near_inl = -1, 0
        if hint >= 0:
            near = [i for i in range(hint - 2, hint + 4)
                    if 0 <= i < len(self.pages) and self.pages[i].deck == self.pages[hint].deck]
            near_best, near_inl = self._verify(near, des, fpts, top=len(near))
            if near_inl >= accept:
                return near_best, near_inl
        best, inl = self._verify(range(len(self.pages)), des, fpts, top=4)
        if inl >= global_min and inl > near_inl:
            return best, inl
        if near_inl >= near_min:
            return near_best, near_inl
        return -1, 0

    def _verify(self, candidates, des, fpts, top: int) -> tuple[int, int]:
        # cheap pass: ratio-test match counts, then RANSAC only on the top candidates
        counts = []
        for i in candidates:
            good = self._good(self.pages[i].des, des)
            counts.append((len(good), i, good))
        counts.sort(key=lambda c: -c[0])
        best, best_inl = -1, 0
        for n, i, good in counts[:top]:
            if n < 10:
                break
            src = self.pages[i].kp[[m.queryIdx for m in good]]
            dst = fpts[[m.trainIdx for m in good]]
            H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 6.0)
            if H is None or not _plausible(H):
                continue
            k = int(inl.sum())
            if k > best_inl:
                best, best_inl = i, k
        return best, best_inl

    def _good(self, des_page, des_frame):
        pairs = self.matcher.knnMatch(des_page, des_frame, k=2)
        return [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]


def _content_masks(imgs: list[np.ndarray]) -> list[np.ndarray]:
    """Mask out template pixels (same value on >=60% of the deck's pages)."""
    if len(imgs) < 4:
        return [None] * len(imgs)  # type: ignore[list-item]
    h = min(i.shape[0] for i in imgs)
    stack = np.stack([i[:h] for i in imgs]).astype(np.int16)
    median = np.median(stack, axis=0)
    same = (np.abs(stack - median) < 12).mean(axis=0) >= 0.6
    # template = constant pixels that are not plain background (i.e. drawn elements)
    background = np.abs(median - np.median(median)) < 12
    template = same & ~background
    template = cv2.dilate(template.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    masks = []
    for img in imgs:
        m = np.full(img.shape, 255, np.uint8)
        m[:h][template] = 0
        masks.append(m)
    return masks


def _plausible(H: np.ndarray) -> bool:
    """Reject degenerate homographies (flips, extreme scaling, strong perspective)."""
    a = H[:2, :2]
    det = np.linalg.det(a)
    if det <= 0:
        return False
    scale = np.sqrt(det)
    return 0.15 < scale < 4.0 and abs(H[2, 0]) < 2e-3 and abs(H[2, 1]) < 2e-3


def _frames(video: Path, step: float):
    """Yield (t, gray frame) every `step` seconds, decoded by ffmpeg."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(video), "-an", "-sn",
           "-vf", f"fps=1/{step},scale={FRAME_W}:{FRAME_H}:flags=area,format=gray",
           "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = FRAME_W * FRAME_H
    i = 0
    try:
        while True:
            buf = proc.stdout.read(size)  # type: ignore[union-attr]
            if len(buf) < size:
                break
            yield i * step, np.frombuffer(buf, np.uint8).reshape(FRAME_H, FRAME_W)
            i += 1
    finally:
        proc.kill()
        proc.wait()


def align_video(
    video: Path,
    index: SlideIndex,
    duration: float,
    work_dir: Path,
    *,
    step: float = 2.0,
    refresh: float = 30.0,
    min_inliers: int = 1,   # match() already rejects weak matches
    min_dwell: float = 6.0,
    ignore_top: float = 0.16,
    ignore_bottom: float = 0.10,
    offslide_every: float = 8.0,
    progress: ProgressFn | None = None,
) -> list[Span]:
    cache = work_dir / "timeline.json"
    if cache.exists():
        return [Span(**s) for s in json.loads(cache.read_text())]
    report = progress or (lambda f, m: None)

    mask = np.full((FRAME_H, FRAME_W), 255, np.uint8)
    mask[: int(FRAME_H * ignore_top)] = 0
    mask[FRAME_H - int(FRAME_H * ignore_bottom):] = 0
    y0, y1 = int(FRAME_H * ignore_top), FRAME_H - int(FRAME_H * ignore_bottom)

    samples: list[tuple[float, int, int]] = []  # (t, page idx, inliers)
    last_thumb, last_t, last_label = None, -1e9, (-1, 0)
    for t, frame in _frames(video, step):
        thumb = cv2.resize(frame[y0:y1], (160, 72), interpolation=cv2.INTER_AREA).astype(np.int16)
        changed = last_thumb is None or np.abs(thumb - last_thumb).mean() > 2.5
        on_slide = last_label[0] >= 0
        # off-slide (browser, demo…) content changes constantly: throttle the costly global search
        due = t - last_t >= (refresh if on_slide else offslide_every)
        if (changed and (on_slide or due)) or t - last_t >= refresh:
            last_label = index.match(frame, mask, hint=last_label[0] if on_slide else -1)
            last_thumb, last_t = thumb, t
        samples.append((t, *last_label))
        report(min(t / duration, 1.0), f"Matching slides… {t / 60:.0f}/{duration / 60:.0f} min")

    spans = _to_spans(samples, index, step, min_inliers, min_dwell, duration)
    work_dir.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps([asdict(s) for s in spans], indent=1))
    return spans


def _to_spans(samples, index: SlideIndex, step, min_inliers, min_dwell, duration) -> list[Span]:
    raw: list[Span] = []
    for t, idx, inl in samples:
        if idx >= 0 and inl >= min_inliers:
            deck, page = index.pages[idx].deck, index.pages[idx].page
        else:
            deck, page, inl = None, None, 0
        if raw and (raw[-1].deck, raw[-1].page) == (deck, page):
            raw[-1].end = t + step
            raw[-1].score = max(raw[-1].score, inl)
        else:
            raw.append(Span(t, t + step, deck, page, inl))
    # absorb short spans (quick flicks through slides) into the previous span
    merged: list[Span] = []
    for s in raw:
        if merged and (s.end - s.start < min_dwell or (merged[-1].deck, merged[-1].page) == (s.deck, s.page)):
            merged[-1].end = s.end
        else:
            merged.append(s)
    # a short first span gets absorbed into the next one instead
    if len(merged) > 1 and merged[0].end - merged[0].start < min_dwell:
        merged[1].start = merged[0].start
        merged.pop(0)
    if merged:
        merged[-1].end = max(merged[-1].end, duration)
    return merged
