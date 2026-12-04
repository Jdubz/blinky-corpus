"""The owner's section markers, for studies: where each track's sections and phrases start.

Section truth is only the owner's reviewed markers: a human file (edm/drums_human/) with
``"sections_reviewed": true`` (blinky-firmware docs/COUPLED_RHYTHM_PLAN_2026_12.md §4.20, the same rule as
``complete: true`` for the drums). A track without that flag is skipped and listed, never scored, whatever
markers or seeds it has: the seeds (edm/section_seeds/, scripts/section_seeds.py) are never read here, so
nothing falls back to them. A reviewed track's markers count with or without types (a ``null`` type is a
phrase change inside the current section); a reviewed track with no markers has no section starts.

Standard library only.
"""

from __future__ import annotations

import json
from itertools import pairwise
from dataclasses import dataclass
from pathlib import Path

HUMAN_DIR = "drums_human"
HUMAN_SUFFIX = ".drums.json"
SECTIONS_KEY = "sections"
SECTIONS_REVIEWED_KEY = "sections_reviewed"
SECTION_TYPES = ("intro", "build", "drop", "breakdown", "outro", "other")  # tools/labels/labelcheck.py's


@dataclass(frozen=True)
class SectionStart:
    time: float
    type: str | None  # None: a phrase change inside the current section


def reviewed_starts(doc: dict, name: str = "label file") -> list[SectionStart] | None:
    """A human file's section starts if the owner marked them reviewed, else None. Raises ValueError on
    markers that aren't the label checks' shape (no silent fallback)."""
    if not isinstance(doc, dict):
        raise ValueError(f"{name}: not a JSON object")
    flag = doc.get(SECTIONS_REVIEWED_KEY, False)
    if not isinstance(flag, bool):
        raise ValueError(f"{name}: {SECTIONS_REVIEWED_KEY} must be true or false, got {flag!r:.40}")
    if not flag:
        return None
    marks = doc.get(SECTIONS_KEY, [])
    if not isinstance(marks, list):
        raise ValueError(f"{name}: {SECTIONS_KEY} must be a list")
    out = []
    for m in marks:
        if not isinstance(m, dict) or set(m) != {"time", "type"}:
            raise ValueError(f"{name}: a section marker must be {{time, type}}, got {m!r:.80}")
        t, ty = m["time"], m["type"]
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not t >= 0:
            raise ValueError(f"{name}: a section marker's time must be a number >= 0, got {t!r:.40}")
        if ty is not None and ty not in SECTION_TYPES:
            raise ValueError(f"{name}: unknown section type {ty!r:.40}")
        out.append(SectionStart(float(t), ty))
    if any(b.time <= a.time for a, b in pairwise(out)):
        raise ValueError(f"{name}: section markers must be sorted, one per time")
    return out


def load_reviewed_sections(edm: Path) -> tuple[dict[str, list[SectionStart]], list[tuple[str, str]]]:
    """({stem: section starts} for every edm track whose sections are reviewed, [(stem, why skipped)] for
    every other track). Raises when there are no tracks or a file can't be read."""
    edm = Path(edm)
    stems = sorted(p.stem for p in edm.glob("*.mp3"))
    if not stems:
        raise FileNotFoundError(f"no tracks (*.mp3) in {edm}")
    starts: dict[str, list[SectionStart]] = {}
    skipped: list[tuple[str, str]] = []
    for stem in stems:
        path = edm / HUMAN_DIR / f"{stem}{HUMAN_SUFFIX}"
        if not path.is_file():
            skipped.append((stem, "no human label file"))
            continue
        doc = json.loads(path.read_text())
        got = reviewed_starts(doc, path.name)
        if got is None:
            n = len(doc.get(SECTIONS_KEY) or [])
            skipped.append((stem, f"sections not reviewed ({n} marker{'' if n == 1 else 's'} so far)"))
            continue
        starts[stem] = got
    return starts, skipped
