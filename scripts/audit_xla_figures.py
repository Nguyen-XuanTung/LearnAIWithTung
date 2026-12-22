"""Audit the figures of the Xử lý ảnh lessons.

Fails (exit 1) when a lesson points at a missing file, a figure item has no caption, a caption's
parameter (D0, σ, γ, A) disagrees with figures.json, or a source picture loaded by the figure or
example scripts has no row in samples/LICENSES.md. Also prints, for review by eye: generated
files no lesson uses, the same picture shown twice in one lesson, and image weight per lesson.

    python scripts/audit_xla_figures.py
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PUB = ROOT / "public"
XLA = PUB / "images" / "xla"
LESSONS = sorted((ROOT / "content" / "image-processing").glob("*.md"))
CAPTION_PARAMS = {"D0": r"D_?0\s*=\s*(\d+(?:,\d+)?)", "sigma": r"σ\s*=\s*(\d+(?:,\d+)?)", "gamma": r"γ\s*=\s*(\d+(?:,\d+)?)", "A": r"\bA\s*=\s*(\d+)"}


def figure_items(text: str):
    for block in re.finditer(r"```figure\n(.*?)```", text, re.S):
        for line in block.group(1).splitlines():
            line = line.lstrip("> ").strip()
            if "|" in line and not line.startswith(("caption:", "cols:")):
                parts = [p.strip() for p in line.split("|")]
                yield parts[0].lstrip("/"), parts[1] if len(parts) > 1 else ""


def main() -> int:
    errors: list[str] = []
    meta = json.loads((XLA / "fig" / "figures.json").read_text(encoding="utf-8"))
    used: dict[str, list[str]] = defaultdict(list)
    weight: list[tuple[float, str, int]] = []
    repeats = 0
    checked = 0
    for lesson in LESSONS:
        text = lesson.read_text(encoding="utf-8")
        seen: dict[str, int] = defaultdict(int)
        for path, caption in figure_items(text):
            used[path].append(lesson.stem)
            seen[path] += 1
            if not (PUB / path).exists():
                errors.append(f"{lesson.stem}: missing file {path}")
                continue
            if not caption:
                errors.append(f"{lesson.stem}: no caption for {path}")
            params = meta.get(Path(path).stem, {})
            for key, rx in CAPTION_PARAMS.items():
                m = re.search(rx, caption)
                if m and isinstance(params.get(key), (int, float)):
                    checked += 1
                    if abs(float(m.group(1).replace(",", ".")) - float(params[key])) > 1e-6:
                        errors.append(f"{lesson.stem}: caption '{caption}' says {key}={m.group(1)}, figures.json {params[key]}")
        for path in re.findall(r"!\[[^\]]*\]\(/?(images/xla/[^ )]+)", text):
            used[path].append(lesson.stem)
            if not (PUB / path).exists():
                errors.append(f"{lesson.stem}: missing file {path}")
        repeats += sum(1 for n in seen.values() if n > 1)
        files = {p for p in seen if (PUB / p).exists()}
        weight.append((sum((PUB / p).stat().st_size for p in files) / 1024, lesson.stem, len(files)))

    licences = (XLA / "samples" / "LICENSES.md").read_text(encoding="utf-8")
    sources = ROOT / "scripts" / "gen_xla_figures.py", *sorted((ROOT / "examples" / "image-processing").glob("*.py"))
    pictures = set()
    for src in sources:
        code = src.read_text(encoding="utf-8")
        pictures |= set(re.findall(r"load_(?:gray|rgb)\([\"']([a-z_]+)[\"']\)", code))
        pictures |= {Path(p).stem for p in re.findall(r"[\"'/]([a-z_]+\.png)[\"']", code)}
    for name in sorted(pictures):
        on_disk = (XLA / f"{name}.png").exists() or (XLA / "samples" / f"{name}.png").exists()
        if on_disk and f"{name}.png" not in licences:
            errors.append(f"source picture {name}.png has no row in samples/LICENSES.md")

    generated = {f"images/xla/fig/{p.name}" for p in (XLA / "fig").glob("*.png")}
    unused = sorted(generated - set(used))
    total = sum(w for w, _, _ in weight) / 1024
    weight.sort(reverse=True)
    print(f"{len(LESSONS)} lessons, {len(used)} pictures shown, {len(generated)} generated, {total:.1f} MB shown in all")
    print(f"caption parameters checked: {checked}; pictures repeated inside one lesson: {repeats} (a baseline next to a new result)")
    print(f"generated but not shown: {len(unused)}" + (f" (e.g. {', '.join(Path(u).stem for u in unused[:5])})" if unused else ""))
    print("heaviest lessons: " + ", ".join(f"{s} {w:.0f} KB" for w, s, _ in weight[:3]))
    if errors:
        print(f"FAIL: {len(errors)} problem(s)")
        for e in errors:
            print("  " + e)
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
