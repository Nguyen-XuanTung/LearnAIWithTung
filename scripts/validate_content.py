#!/usr/bin/env python3
"""Validate LearnAIWithTung v2 curriculum, lessons, exercises, hubs, and build generated JSON."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

IMAGE_REF_RE = re.compile(r"(/images/[^\s|)\"']+\.(?:png|jpe?g|webp|svg))")
_SIZE_CACHE: dict[str, list[int] | None] = {}


def image_sizes(markdown: str) -> dict[str, list[int]]:
    """Pixel size of every image a lesson shows, so the reader can reserve the space before it loads."""
    out: dict[str, list[int]] = {}
    for src in IMAGE_REF_RE.findall(markdown):
        if src not in _SIZE_CACHE:
            path = ROOT / "public" / src.lstrip("/")
            size = None
            if path.exists():
                if path.suffix == ".svg":
                    m = re.search(r'viewBox="\s*[-\d.]+\s+[-\d.]+\s+([\d.]+)\s+([\d.]+)"', path.read_text(encoding="utf-8"))
                    size = [round(float(m.group(1))), round(float(m.group(2)))] if m else None
                else:
                    from PIL import Image

                    with Image.open(path) as im:
                        size = [im.width, im.height]
            _SIZE_CACHE[src] = size
        if _SIZE_CACHE[src]:
            out[src] = _SIZE_CACHE[src]
    return out

ROUNDOFF_RE = re.compile(r"\d\.\d+[eE]-(0?[7-9]|[1-9]\d)\b")

ROOT = Path(__file__).resolve().parent.parent
CONTENT_DIR = ROOT / "content"
EXERCISES_DIR = ROOT / "exercises"
SOLUTIONS_DIR = ROOT / "solutions"
EXAMPLES_DIR = ROOT / "examples"
NOTEBOOKS_DIR = ROOT / "notebooks"
DIAGRAMS_DIR = ROOT / "public" / "diagrams"
DOWNLOADS_DIR = ROOT / "public" / "downloads"
GENERATED_DIR = ROOT / "src" / "generated"

TIER_MARKERS = ("quick", "practice", "deep")
TIER_MARKER_RE = re.compile(r"^\s*<!--\s*tier\s*:\s*(quick|practice|deep)\s*-->\s*$", re.I | re.M)
SUMMARY_HEADING_RE = re.compile(r"^##\s+Tổng kết nhanh\s*$", re.I | re.M)

VALID_EXERCISE_TYPES = {"read_code", "modify_code", "debug", "apply", "improve", "compare"}
PLACEHOLDER_PATTERNS = ("TODO", "TBD", "coming soon", "sẽ bổ sung sau", "lorem ipsum")


def split_quick_summary(quick_md: str) -> tuple[str, str, list[str], list[str]]:
    """Separate trailing '## Tổng kết nhanh' from quick tier and verify 3-7 bullet items."""
    matches = list(SUMMARY_HEADING_RE.finditer(quick_md))
    if not matches:
        return quick_md, "", [], ["quick tier missing required heading 'Tổng kết nhanh'"]
    if len(matches) > 1:
        return quick_md, "", [], ["duplicate '## Tổng kết nhanh' heading in quick tier"]
    pos = matches[0].start()
    quick_body = quick_md[:pos].strip()
    summary_md = quick_md[pos:].strip()
    bullets = [line.strip() for line in summary_md.splitlines() if re.match(r"^\s*[-*]\s+", line)]
    errs: list[str] = []
    if len(bullets) < 3 or len(bullets) > 7:
        errs.append(f"'Tổng kết nhanh' must contain 3 to 7 bullets (found {len(bullets)})")
    if re.search(r"^##\s+", summary_md[matches[0].end() - pos :], re.M):
        errs.append("'Tổng kết nhanh' must be the final section in quick tier")
    return quick_body, summary_md, bullets, errs


def split_tiers(body: str) -> tuple[dict[str, str] | None, list[str]]:
    """Parse <!-- tier:quick -->, <!-- tier:practice -->, <!-- tier:deep --> sections."""
    matches = list(TIER_MARKER_RE.finditer(body))
    if not matches:
        return None, []
    errs: list[str] = []
    tiers: dict[str, str] = {}
    seen_order: list[str] = []
    for idx, m in enumerate(matches):
        key = m.group(1).lower()
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        chunk = body[start:end].strip()
        if key in tiers:
            errs.append(f"duplicate tier marker '{key}'")
        tiers[key] = chunk
        seen_order.append(key)
    if tuple(seen_order) != TIER_MARKERS:
        errs.append(f"tiers must appear once in order quick, practice, deep (got {seen_order})")
    for req in TIER_MARKERS:
        if not tiers.get(req):
            errs.append(f"tier '{req}' is missing or empty")
    return (tiers if not errs else None), errs


def count_prose_words(md: str) -> int:
    no_code = re.sub(r"```.*?```", " ", md, flags=re.S)
    return len(re.findall(r"\S+", no_code))


def strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFD", text)
    no_marks = "".join(ch for ch in nfkd if unicodedata.category(ch) != "Mn")
    return no_marks.replace("đ", "d").replace("Đ", "D").lower()


def parse_frontmatter(raw: str) -> tuple[dict[str, str], str]:
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, raw
    meta: dict[str, str] = {}
    end = 0
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end = i
            break
        if ":" in lines[i]:
            k, v = lines[i].split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, "\n".join(lines[end + 1 :]).lstrip("\n")


def extract_headings(body: str) -> list[dict[str, object]]:
    headings = []
    in_code = False
    for line in body.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        m = re.match(r"^(#{2,3})\s+(.+?)\s*$", line)
        if m:
            level = len(m.group(1))
            # Markdown escapes such as L\*a\*b\* render without the backslash; show the text the same way.
            text = re.sub(r"\\([\\`*_{}\[\]()#+.!-])", r"\1", m.group(2))
            slug = re.sub(r"[^a-z0-9-]+", "-", strip_accents(text)).strip("-")
            headings.append({"level": level, "text": text, "id": slug})
    return headings


def check_dag(lessons: list[dict[str, object]]) -> list[str]:
    errors: list[str] = []
    by_id = {l["id"]: l for l in lessons}
    state: dict[str, int] = {}

    def dfs(lid: str) -> None:
        s = state.get(lid, 0)
        if s == 1:
            errors.append(f"Prerequisite cycle involving {lid}")
            return
        if s == 2:
            return
        state[lid] = 1
        for pre in by_id[lid].get("prerequisites", []):  # type: ignore[union-attr]
            if pre not in by_id:
                errors.append(f"{lid}: invalid prerequisite '{pre}'")
            else:
                dfs(pre)
        state[lid] = 2

    for lid in by_id:
        dfs(lid)
    return errors


def parse_source_ids() -> set[str]:
    reg = ROOT / "docs" / "research" / "SOURCE_REGISTRY.md"
    ids: set[str] = set()
    if reg.exists():
        for line in reg.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^\|\s*`([a-z0-9-]+)`\s*\|", line)
            if m:
                ids.add(m.group(1))
    return ids


DIAGRAM_MESSAGE_RE = re.compile(r"^(.+?)\s*(-->|->)\s*(.+?)\s*:\s*(.+)$")
DIAGRAM_NOTE_RE = re.compile(r"^([^:]+?)\s*:\s*(.+)$")
LESSON_LINK_RE = re.compile(r"\]\((?:/)?#/lesson/([a-z0-9-]+)\)")
FOLDED_CALLOUT_RE = re.compile(r"^>\s*\[!(deep|sources|solution|hint)\]")


def check_diagram(lid: str, lang: str, content: str) -> list[str]:
    """Same grammar as src/features/lesson-reader/diagramSpec.ts."""
    errors: list[str] = []
    lines = [ln.strip() for ln in content.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    body = [ln for ln in lines if not ln.startswith("caption:")]
    if lang == "sequence":
        actors: list[str] = []
        steps = 0
        for ln in body:
            if ln.startswith("actors:"):
                actors += [a.strip() for a in ln[7:].split(",") if a.strip() and a.strip() not in actors]
                continue
            m = DIAGRAM_MESSAGE_RE.match(ln)
            n = DIAGRAM_NOTE_RE.match(ln)
            if m:
                for a in (m.group(1).strip(), m.group(3).strip()):
                    if a not in actors:
                        actors.append(a)
                steps += 1
            elif n:
                if n.group(1).strip() not in actors:
                    actors.append(n.group(1).strip())
                steps += 1
            else:
                errors.append(f"{lid}: ```sequence line not understood: {ln[:60]!r}")
        if not 2 <= len(actors) <= 5:
            errors.append(f"{lid}: ```sequence needs 2 to 5 actors, found {len(actors)}: {actors}")
        if steps == 0:
            errors.append(f"{lid}: ```sequence has no steps")
    else:
        boxes = [ln for ln in body if not ln.startswith("loop:")]
        lo, hi = (2, 7) if lang == "pipeline" else (2, 6)
        if not lo <= len(boxes) <= hi:
            errors.append(f"{lid}: ```{lang} needs {lo} to {hi} boxes, found {len(boxes)}")
    for ch in ("\u2014", "\u2013"):
        if ch in content:
            errors.append(f"{lid}: forbidden dash inside ```{lang} block")
    return errors


def reading_text(md: str) -> str:
    """The main reading path: folded deep dives, solutions and the sources list are not counted."""
    out: list[str] = []
    skipping = False
    for ln in md.splitlines():
        if FOLDED_CALLOUT_RE.match(ln):
            skipping = True
            continue
        if skipping and ln.startswith(">"):
            continue
        skipping = False
        out.append(ln)
    return "\n".join(out)


_QUOTE_RE = re.compile(r"^(?:>\s*)+")
_FENCE_OPEN_RE = re.compile(r"^```([a-z]*)\s*$")


def study_minutes(md: str) -> int:
    """Study time of the main reading path, shown on the home, course and lesson pages alike.

    Counted: prose, figure and matrix captions, text diagrams and ```text blocks at 200 syllables
    a minute, plus 15 seconds for each image, matrix or display formula and one minute for each
    interactive figure. Not counted: code, snippets, output blocks, folded solutions, hints,
    deep dives and the sources list. Never under 3 minutes.
    """
    lines = reading_text(md).splitlines()
    prose: list[str] = []
    extra = 0.0
    i = 0
    while i < len(lines):
        s = _QUOTE_RE.sub("", lines[i])
        m = _FENCE_OPEN_RE.match(s.strip())
        if m:
            lang, block = m.group(1), []
            i += 1
            while i < len(lines) and not _QUOTE_RE.sub("", lines[i]).strip().startswith("```"):
                block.append(_QUOTE_RE.sub("", lines[i]))
                i += 1
            i += 1
            if lang == "figure":
                for b in block:
                    if b.startswith("caption:"):
                        prose.append(b[len("caption:"):])
                    elif b.strip().startswith("/"):
                        extra += 0.25
                        prose.extend(b.split("|")[1:2])
            elif lang in ("sim", "playground"):
                extra += 1
            elif lang == "matrix":
                extra += 0.25
                prose.extend(b[len("caption:"):] for b in block if b.startswith("caption:"))
            elif lang in ("pipeline", "stack", "sequence", "text"):
                prose.extend(block)
            continue
        if s.strip().startswith("$$"):
            j = i + 1
            while j < len(lines) and not _QUOTE_RE.sub("", lines[j]).strip().startswith("$$"):
                j += 1
            extra += 0.25
            i = j + 1
            continue
        if IMAGE_ANY_RE.search(s):
            extra += 0.25
        prose.append(s)
        i += 1
    syllables = len(re.findall(r"\S+", "\n".join(prose)))
    return max(3, round(syllables / 200 + extra))


# remark-math 6 reads $$x$$ on one line as inline math; display math needs $$ alone on the lines around it.
ONE_LINE_DISPLAY_RE = re.compile(r"^(?:>\s*)*\$\$[^$].*\$\$\s*$")
# An image must be a paragraph of its own: text on the line before or after joins it, and the figure lands inside <p>.
# The optional title is quoted and may itself contain parentheses.
IMAGE_LINE_RE = re.compile(r'^\s*(?:>\s*)*!\[[^\]]*\]\(\S+(?:\s+"[^"]*")?\)\s*$')
IMAGE_ANY_RE = re.compile(r"!\[[^\]]*\]\(")
# A link to a lesson shows that lesson's title (case aside), so a renamed lesson cannot leave stale link text behind.
TITLED_LINK_RE = re.compile(r"\[([^\]\n]+)\]\((?:/)?#/lesson/([a-z0-9-]+)\)")
LESSON_TITLES: dict[str, str] = {}


def check_embedded_blocks(lid: str, md: str, gen_ex_path: Path, known_ids: set[str] | None = None) -> list[str]:
    """Lecture blocks must point at real things: verified output, real snippets, real images, real lessons."""
    errors: list[str] = []
    if known_ids is not None:
        for target in LESSON_LINK_RE.findall(md):
            if target not in known_ids:
                errors.append(f"{lid}: link to unknown or unwritten lesson '{target}'")
    for text, target in TITLED_LINK_RE.findall(md):
        title = LESSON_TITLES.get(target)
        if title is not None and text.casefold() != title.casefold():
            errors.append(f"{lid}: link text {text!r} is not the title of {target} ({title!r})")
    # Blocks inside callouts (solutions, deep dives) count too: strip the quote markers first.
    unquoted = "\n".join(re.sub(r"^>\s?", "", ln) for ln in md.splitlines())
    fences = re.findall(r"^```([a-z]+)[^\n]*\n(.*?)^```", unquoted, flags=re.S | re.M)
    gen_ex = json.loads(gen_ex_path.read_text(encoding="utf-8")) if gen_ex_path.exists() else None
    stdout_lines = {ln.rstrip() for ln in (gen_ex or {}).get("stdout", "").splitlines()}
    snippet_keys = {s["key"] for s in (gen_ex or {}).get("snippets", [])}
    for lang, content in fences:
        if lang == "output":
            if gen_ex is None:
                errors.append(f"{lid}: ```output block but no verified example output")
                continue
            for ln in content.splitlines():
                if ln.strip() and ln.rstrip() not in stdout_lines:
                    errors.append(f"{lid}: ```output line not found in verified stdout: {ln.strip()[:70]!r}")
                # Digits of floating-point round-off (1e-7 and below) change with the CPU and the math
                # library, so a quoted line like that fails on another machine: print a comparison
                # with a justified tolerance instead (see dl-07 and xla-52).
                if ROUNDOFF_RE.search(ln):
                    errors.append(f"{lid}: ```output line quotes round-off digits, compare with a tolerance: {ln.strip()[:70]!r}")
        elif lang == "snippet":
            key = content.strip()
            if key not in snippet_keys:
                errors.append(f"{lid}: ```snippet '{key}' not found in verified example")
        elif lang in ("sequence", "pipeline", "stack"):
            errors.extend(check_diagram(lid, lang, content))
        elif lang == "sim":
            if not re.fullmatch(r"[a-z0-9-]+(\s+[a-z0-9=._-]+)*", content.strip()):
                errors.append(f"{lid}: malformed ```sim block {content.strip()!r}")
        elif lang == "playground":
            if content.strip() not in playground_ids():
                errors.append(f"{lid}: ```playground '{content.strip()}' not in src/visualizations/PlaygroundSwitch.tsx")
        elif lang == "figure":
            paths = [ln.split("|")[0].strip() for ln in content.splitlines() if ln.strip().startswith("/images/")]
            if not paths:
                errors.append(f"{lid}: ```figure block without images")
            for src in paths:
                if not (ROOT / "public" / src.lstrip("/")).exists():
                    errors.append(f"{lid}: figure image not found public/{src.lstrip('/')}")
        elif lang == "matrix":
            rows = [ln.strip() for ln in content.splitlines() if not re.match(r"^\s*(\[|op:|caption:)", ln)]
            # A row may start with a text label (k, f(k), x=0) as long as one of its cells is a number.
            if not any(re.search(r"(?:^|\s)[*!~]?-?[\d−]", ln) for ln in rows):
                errors.append(f"{lid}: ```matrix block without numeric rows")
    for src in re.findall(r"!\[[^\]]*\]\((/?images/[^)\s]+)", md):
        if not (ROOT / "public" / src.lstrip("/")).exists():
            errors.append(f"{lid}: image not found public/{src.lstrip('/')}")
    for ln in md.splitlines():
        if ONE_LINE_DISPLAY_RE.match(ln):
            errors.append(f"{lid}: $$...$$ on one line renders as small inline math, put each $$ on its own line: {ln.strip()[:60]!r}")
    lines = md.splitlines()
    for i, ln in enumerate(lines):
        if not IMAGE_LINE_RE.match(ln):
            if IMAGE_ANY_RE.search(ln):
                errors.append(f"{lid}: image shares a line with text, put it on a line of its own: {ln.strip()[:60]!r}")
            continue
        for j in (i - 1, i + 1):
            if 0 <= j < len(lines) and lines[j].strip().lstrip(">").strip() and not IMAGE_LINE_RE.match(lines[j]):
                errors.append(f"{lid}: image shares a paragraph with text, leave a blank line around it: {lines[j].strip()[:60]!r}")
    return errors


_PLAYGROUND_IDS: set[str] | None = None


def playground_ids() -> set[str]:
    """Ids the old interactive labs answer to, read from PlaygroundSwitch.tsx (case 'id':)."""
    global _PLAYGROUND_IDS
    if _PLAYGROUND_IDS is None:
        src = (ROOT / "src" / "visualizations" / "PlaygroundSwitch.tsx").read_text(encoding="utf-8")
        _PLAYGROUND_IDS = set(re.findall(r"case '([a-z0-9-]+)':", src))
    return _PLAYGROUND_IDS


def validate_lesson(
    lesson: dict[str, object],
    valid_sources: set[str],
    require_full: bool,
    known_ids: set[str] | None = None,
) -> tuple[list[str], dict[str, object] | None, dict[str, object] | None]:
    errors: list[str] = []
    lid = str(lesson["id"])
    course = str(lesson["course"])

    for src in lesson.get("sources", []):  # type: ignore[union-attr]
        if src not in valid_sources:
            errors.append(f"{lid}: unknown source ID '{src}'")

    md_path = CONTENT_DIR / course / f"{lid}.md"
    ex_path = EXERCISES_DIR / course / f"{lid}.json"
    py_path = EXAMPLES_DIR / course / f"{lid}.py"
    sol_path = SOLUTIONS_DIR / course / f"{lid}_solution.py"
    nb_path = NOTEBOOKS_DIR / course / f"{lid}.ipynb"
    svg_path = DIAGRAMS_DIR / f"{lid}.svg"
    gen_ex_path = GENERATED_DIR / "examples" / f"{lid}.json"

    if not md_path.exists():
        if require_full:
            errors.append(f"{lid}: missing markdown {md_path.relative_to(ROOT)}")
        return errors, None, None

    raw_md = md_path.read_text(encoding="utf-8")
    meta_fm, body = parse_frontmatter(raw_md)
    for pat in PLACEHOLDER_PATTERNS:
        if pat.lower() in body.lower():
            errors.append(f"{lid}: placeholder text '{pat}' found in lesson markdown")

    fmt = str(meta_fm.get("format", "classic")).strip() or "classic"
    if fmt not in ("classic", "lecture"):
        errors.append(f"{lid}: unknown lesson format '{fmt}' (use 'lecture' or omit)")
        return errors, None, None

    if fmt == "lecture":
        if TIER_MARKER_RE.search(body):
            errors.append(f"{lid}: lecture lessons must not contain tier markers")
        body_md = body.strip()
        extra_md = ""
    else:
        tiers, tier_errs = split_tiers(body)
        for te in tier_errs:
            errors.append(f"{lid}: {te}")
        if tiers is None:
            errors.append(f"{lid}: missing required 3-tier markers (<!-- tier:quick/practice/deep -->)")
            return errors, None, None
        quick_body, summary_md, _, sum_errs = split_quick_summary(tiers["quick"])
        for se in sum_errs:
            errors.append(f"{lid}: {se}")
        # One continuous lecture: quick + summary + practice; the old deep tier becomes optional reading.
        body_md = "\n\n".join(x for x in (quick_body, summary_md, tiers["practice"]) if x)
        extra_md = tiers["deep"]
        deep_h_lower = " ".join(str(h["text"]).lower() for h in extract_headings(extra_md))
        if "tài liệu" not in deep_h_lower:
            errors.append(f"{lid}: deep tier missing required heading 'Tài liệu chính thức và tham khảo'")

    body_headings = extract_headings(body_md)
    extra_headings = extract_headings(extra_md)
    headings = [*body_headings, *extra_headings]
    clean_markdown = f"{body_md}\n\n{extra_md}"
    body_words = count_prose_words(re.sub(r"\$\$.*?\$\$", " ", reading_text(body_md), flags=re.S))
    # Vietnamese words are counted per syllable; about 200 syllables a minute for careful reading.
    reading_minutes = max(3, round(body_words / 200))
    if fmt == "lecture" and not lid.startswith("xla-"):
        want = study_minutes(body_md)
        if lesson["estimatedMinutes"] != want:
            errors.append(
                f"{lid}: estimatedMinutes is {lesson['estimatedMinutes']}, the main reading path takes {want}"
                " (run scripts/set_minutes.py)"
            )

    in_fence = False
    for line_no, line in enumerate(body.splitlines(), start=1):
        # Fenced blocks (code, output, figure...) are not parsed as math, so a "$" there is literal text.
        if line.lstrip("> ").startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        for m in re.finditer(r"(?<!\$)\$(?!\$)([^$\n]+)(?<!\$)\$(?!\$)", line):
            expr = m.group(1)
            if re.search(r"(?<!\\)\|", expr) and "\\mid" not in expr and "\\lvert" not in expr and "\\rvert" not in expr:
                errors.append(f"{lid}.md:{line_no}: raw '|' inside inline math '{m.group(0)}'; use \\mid")

    is_lecture = fmt == "lecture"
    errors.extend(check_embedded_blocks(lid, f"{body_md}\n\n{extra_md}", gen_ex_path, known_ids))
    if svg_path.exists():
        try:
            ET.fromstring(svg_path.read_text(encoding="utf-8"))
        except ET.ParseError as exc:
            errors.append(f"{lid}: invalid SVG {svg_path.name}: {exc}")
    elif not is_lecture:
        errors.append(f"{lid}: missing diagram {svg_path.relative_to(ROOT)}")

    if py_path.exists():
        if gen_ex_path.exists():
            gen_ex = json.loads(gen_ex_path.read_text(encoding="utf-8"))
            cur_sha = hashlib.sha256(py_path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
            if gen_ex.get("sha256") != cur_sha:
                errors.append(f"{lid}: code drift detected! Re-run verify_examples.py")
        else:
            errors.append(f"{lid}: missing verified output {gen_ex_path.relative_to(ROOT)}; run verify_examples.py")
    elif not is_lecture:
        errors.append(f"{lid}: missing Python example {py_path.relative_to(ROOT)}")

    if not is_lecture and not sol_path.exists():
        errors.append(f"{lid}: missing solution {sol_path.relative_to(ROOT)}")
    if not is_lecture and not nb_path.exists():
        errors.append(f"{lid}: missing notebook {nb_path.relative_to(ROOT)}")

    quizzes: list[dict[str, object]] = []
    exercises: list[dict[str, object]] = []
    if not ex_path.exists():
        if not is_lecture:
            errors.append(f"{lid}: missing quiz/exercise JSON {ex_path.relative_to(ROOT)}")
    else:
        ex_data = json.loads(ex_path.read_text(encoding="utf-8"))
        quizzes = ex_data.get("quizzes", [])
        exercises = ex_data.get("exercises", [])
        if not is_lecture and len(quizzes) < 3:
            errors.append(f"{lid}: needs >= 3 quizzes, found {len(quizzes)}")
        min_ex = 2 if lesson.get("isSupplementary") else 3
        if not is_lecture and len(exercises) < min_ex and require_full:
            errors.append(f"{lid}: needs >= {min_ex} exercises, found {len(exercises)}")
        for q in quizzes:
            if not q.get("explanation"):
                errors.append(f"{lid}: quiz {q.get('id')} missing explanation")
            review_of = q.get("reviewOf")
            if review_of is not None:
                ref = LESSON_INDEX.get(str(review_of))
                if ref is None or ref["course"] != lesson["course"] or ref["order"] >= lesson["order"]:
                    errors.append(f"{lid}: quiz {q.get('id')} reviewOf {review_of} must be an earlier lesson of the same course")
        for ex in exercises:
            if not ex.get("solution") or not ex.get("hints"):
                errors.append(f"{lid}: exercise {ex.get('id')} missing solution or hints")
            ex_type = ex.get("exerciseType")
            if require_full and not is_lecture and ex_type not in VALID_EXERCISE_TYPES:
                errors.append(f"{lid}: exercise {ex.get('id')} missing/invalid exerciseType '{ex_type}'")
            if require_full and not ex.get("explanation"):
                errors.append(f"{lid}: exercise {ex.get('id')} missing explanation")

    lesson_payload = {
        **lesson,
        "format": fmt,
        "body": body_md,
        "extra": extra_md,
        "headings": body_headings,
        "extraHeadings": extra_headings,
        "readingMinutes": reading_minutes,
        "diagramUrl": f"diagrams/{lid}.svg" if (svg_path.exists() and not is_lecture) else None,
        "quizzes": quizzes,
        "exercises": exercises,
        "hasPython": py_path.exists(),
        "hasNotebook": nb_path.exists(),
        "hasSolution": sol_path.exists(),
    }
    sizes = image_sizes(f"{body_md}\n\n{extra_md}")
    if sizes:
        # Width and height of each image, so the reader reserves the space before it loads.
        lesson_payload["imageSizes"] = sizes

    prose_only = re.sub(r"```.*?```", " ", clean_markdown, flags=re.S)
    prose_only = re.sub(r"\$\$.*?\$\$", " ", prose_only, flags=re.S)
    prose_only = re.sub(r"\\[a-zA-Z]+", " ", prose_only)
    plain_text = re.sub(r"[#`*_\[\]()>$]", " ", prose_only)
    plain_text = re.sub(r"\s+", " ", plain_text).strip()
    lib_tokens = " ".join(str(x) for x in lesson.get("libraries", []))  # type: ignore[union-attr]
    obj_tokens = " ".join(str(x) for x in lesson.get("objectives", []))  # type: ignore[union-attr]
    raw_norm = strip_accents(
        f"{lesson['title']} {lesson['englishTitle']} {' '.join(lesson.get('tags', []))} "
        f"{lib_tokens} {obj_tokens} {' '.join(str(h['text']) for h in headings)} {plain_text}"
    )
    dedup_tokens = list(dict.fromkeys(tok for tok in re.split(r"[^a-z0-9_.-]+", raw_norm) if tok))
    search_entry = {
        "id": lid,
        "slug": lesson["slug"],
        "course": course,
        "title": lesson["title"],
        "englishTitle": lesson["englishTitle"],
        "tags": lesson.get("tags", []),
        "libraries": lesson.get("libraries", []),
        "headings": [h["text"] for h in headings],
        "excerpt": plain_text[:260],
        "normalizedText": " ".join(dedup_tokens),
    }

    return errors, lesson_payload, search_entry


def validate_hubs(seen_ids: set[str], require_full: bool) -> list[str]:
    errors: list[str] = []

    # 1. Library Guide
    lib_src = CONTENT_DIR / "libraries" / "libraries.json"
    if lib_src.exists():
        libs = json.loads(lib_src.read_text(encoding="utf-8"))
        if require_full and len(libs) < 20:
            errors.append(f"libraries.json needs >= 20 libraries, found {len(libs)}")
        for lib in libs:
            for lid in lib.get("relatedLessons", []):
                if lid not in seen_ids:
                    errors.append(f"libraries.json#{lib.get('id')}: invalid lesson '{lid}'")
        (GENERATED_DIR / "libraries.json").write_text(json.dumps(libs, ensure_ascii=False, indent=2), encoding="utf-8")
    elif require_full:
        errors.append("Missing content/libraries/libraries.json")

    # 2. Model Selection Guide
    ms_src = CONTENT_DIR / "labs" / "model-selection.json"
    if ms_src.exists():
        ms = json.loads(ms_src.read_text(encoding="utf-8"))
        domains = ms.get("domains", [])
        if require_full and len(domains) < 9:
            errors.append(f"model-selection.json needs >= 9 domains, found {len(domains)}")
        for dom in domains:
            for c in dom.get("constraints", []):
                for lid in c.get("lessonIds", []):
                    if lid not in seen_ids:
                        errors.append(f"model-selection.json#{dom.get('id')}/{c.get('id')}: invalid lesson '{lid}'")
        (GENERATED_DIR / "model-selection.json").write_text(json.dumps(ms, ensure_ascii=False, indent=2), encoding="utf-8")
    elif require_full:
        errors.append("Missing content/labs/model-selection.json")

    # 3. Code Reading Labs
    crl_src = CONTENT_DIR / "labs" / "code-reading-labs.json"
    if crl_src.exists():
        crl = json.loads(crl_src.read_text(encoding="utf-8"))
        if require_full and len(crl) < 12:
            errors.append(f"code-reading-labs.json needs >= 12 labs, found {len(crl)}")
        for item in crl:
            if not item.get("code") or not item.get("questions"):
                errors.append(f"code-reading-labs.json#{item.get('id')}: missing code or questions")
        (GENERATED_DIR / "code-reading-labs.json").write_text(json.dumps(crl, ensure_ascii=False, indent=2), encoding="utf-8")
    elif require_full:
        errors.append("Missing content/labs/code-reading-labs.json")

    # 4. Debugging Labs
    dbg_src = CONTENT_DIR / "labs" / "debugging-labs.json"
    if dbg_src.exists():
        dbg = json.loads(dbg_src.read_text(encoding="utf-8"))
        if require_full and len(dbg) < 15:
            errors.append(f"debugging-labs.json needs >= 15 labs, found {len(dbg)}")
        for item in dbg:
            for req in ("buggyCode", "errorMessage", "rootCause", "fixedCode", "prevention"):
                if not item.get(req):
                    errors.append(f"debugging-labs.json#{item.get('id')}: missing {req}")
        (GENERATED_DIR / "debugging-labs.json").write_text(json.dumps(dbg, ensure_ascii=False, indent=2), encoding="utf-8")
    elif require_full:
        errors.append("Missing content/labs/debugging-labs.json")

    # 5. Projects
    proj_src = CONTENT_DIR / "projects" / "projects.json"
    if proj_src.exists():
        projs = json.loads(proj_src.read_text(encoding="utf-8"))
        if require_full and len(projs) < 15:
            errors.append(f"projects.json needs >= 15 projects, found {len(projs)}")
        for pr in projs:
            for lid in pr.get("relatedLessons", []):
                if lid not in seen_ids:
                    errors.append(f"projects.json#{pr.get('id')}: invalid lesson '{lid}'")
            for nb_key in ("starterNotebook", "solutionNotebook"):
                rel = str(pr.get(nb_key, ""))
                if not rel or not (ROOT / rel).exists():
                    errors.append(f"projects.json#{pr.get('id')}: missing {nb_key} '{rel}'")
                elif require_full and not (DOWNLOADS_DIR / rel).exists():
                    errors.append(f"projects.json#{pr.get('id')}: missing download copy 'public/downloads/{rel}'")
        (GENERATED_DIR / "projects.json").write_text(json.dumps(projs, ensure_ascii=False, indent=2), encoding="utf-8")
    elif require_full:
        errors.append("Missing content/projects/projects.json")

    return errors


# id -> lesson entry of curriculum.json, filled by main() before lessons are validated.
LESSON_INDEX: dict[str, dict] = {}


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate curriculum and compile generated JSON payloads.")
    parser.add_argument("--partial", action="store_true", help="Allow incomplete curriculum during intermediate milestones.")
    args = parser.parse_args()

    curriculum = json.loads((CONTENT_DIR / "curriculum.json").read_text(encoding="utf-8"))
    LESSON_INDEX.update({str(x["id"]): x for x in curriculum["lessons"]})
    lessons = curriculum["lessons"]
    courses = curriculum["courses"]

    errors: list[str] = []
    if len(courses) < 14:
        errors.append(f"Expected >= 14 courses, got {len(courses)}")
    if len(lessons) < 109:
        errors.append(f"Expected >= 109 lessons, got {len(lessons)}")

    seen_ids: set[str] = set()
    seen_slugs: set[str] = set()
    course_ids = {c["id"] for c in courses}
    grouped = [cid for g in curriculum.get("homeGroups", []) for cid in g["courses"]]
    if sorted(grouped) != sorted(course_ids):
        missing = course_ids - set(grouped)
        extra = [cid for cid in grouped if cid not in course_ids or grouped.count(cid) > 1]
        errors.append(f"homeGroups must list every course exactly once (missing {sorted(missing)}, unknown or repeated {sorted(set(extra))})")
    for l in lessons:
        if l["id"] in seen_ids:
            errors.append(f"Duplicate lesson ID: {l['id']}")
        seen_ids.add(l["id"])
        if l["slug"] in seen_slugs:
            errors.append(f"Duplicate lesson slug: {l['slug']}")
        seen_slugs.add(l["slug"])
        if l["course"] not in course_ids:
            errors.append(f"{l['id']}: invalid course '{l['course']}'")
        if l["estimatedMinutes"] <= 0:
            errors.append(f"{l['id']}: non-positive estimatedMinutes")

    for c in courses:
        mand = sum(1 for l in lessons if l["course"] == c["id"] and not l.get("isSupplementary"))
        if mand != c["mandatoryCount"]:
            errors.append(f"Course {c['id']}: mandatoryCount={c['mandatoryCount']} != actual {mand}")

    errors.extend(check_dag(lessons))
    valid_sources = parse_source_ids()

    (GENERATED_DIR / "lessons").mkdir(parents=True, exist_ok=True)
    search_index: list[dict[str, object]] = []
    coverage_rows: list[str] = [
        "# Curriculum Coverage Matrix",
        "",
        "Module | Lesson ID | Type | Source | Prose | Formula | Example | Notebook | Quiz | Exercise | Review Status",
        "---|---|---|---|---|---|---|---|---|---|---",
    ]

    ex_manifest_path = GENERATED_DIR / "examples-manifest.json"
    ex_manifest = json.loads(ex_manifest_path.read_text(encoding="utf-8")) if ex_manifest_path.exists() else {}
    nb_manifest_path = GENERATED_DIR / "notebook-manifest.json"
    nb_manifest = json.loads(nb_manifest_path.read_text(encoding="utf-8")) if nb_manifest_path.exists() else {}

    authored_count = 0
    total_quizzes = 0
    total_exercises = 0

    LESSON_TITLES.update({str(x["id"]): str(x["title"]) for x in lessons})
    for lesson in lessons:
        lid = str(lesson["id"])
        kind = "Optional" if lesson.get("isSupplementary") else "Core"
        l_errs, payload, s_entry = validate_lesson(lesson, valid_sources, require_full=not args.partial, known_ids=seen_ids)
        errors.extend(l_errs)
        if payload is not None and s_entry is not None:
            authored_count += 1
            total_quizzes += len(payload["quizzes"])
            total_exercises += len(payload["exercises"])
            (GENERATED_DIR / "lessons" / f"{lid}.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            search_index.append(s_entry)
            ex_ok = ex_manifest.get(lid, {}).get("status") == "PASS"
            nb_ok = nb_manifest.get(lid, {}).get("status") == "PASS"
            has_formula = "$" in f"{payload['body']}{payload['extra']}"
            coverage_rows.append(
                f"{lesson['course']} | {lid} | {kind} | {', '.join(lesson['sources'])} | PASS | "
                f"{'PASS' if has_formula else 'N/A'} | {'PASS' if ex_ok else 'PENDING'} | "
                f"{'PASS' if nb_ok else 'PENDING'} | {len(payload['quizzes'])} | {len(payload['exercises'])} | "
                f"{'VERIFIED' if (((ex_ok and nb_ok) or payload['format'] == 'lecture') and not l_errs) else 'DRAFT'}"
            )
        else:
            coverage_rows.append(
                f"{lesson['course']} | {lid} | {kind} | {', '.join(lesson['sources'])} | TODO | TODO | TODO | TODO | 0 | 0 | TODO"
            )

    errors.extend(validate_hubs(seen_ids, require_full=not args.partial))

    glossary_path = CONTENT_DIR / "glossary" / "glossary.json"
    glossary_count = 0
    if glossary_path.exists():
        g_data = json.loads(glossary_path.read_text(encoding="utf-8"))
        glossary_count = len(g_data)
        if not args.partial and glossary_count < 150:
            errors.append(f"Glossary requires >= 150 terms, found {glossary_count}")
        (GENERATED_DIR / "glossary.json").write_text(json.dumps(g_data, ensure_ascii=False, indent=2), encoding="utf-8")

    alg_path = CONTENT_DIR / "references" / "algorithms.json"
    alg_count = 0
    if alg_path.exists():
        a_data = json.loads(alg_path.read_text(encoding="utf-8"))
        alg_count = len(a_data)
        (GENERATED_DIR / "algorithms.json").write_text(json.dumps(a_data, ensure_ascii=False, indent=2), encoding="utf-8")

    formula_path = CONTENT_DIR / "references" / "formulas.json"
    formula_count = 0
    if formula_path.exists():
        f_data = json.loads(formula_path.read_text(encoding="utf-8"))
        formula_count = len(f_data)
        (GENERATED_DIR / "formulas.json").write_text(json.dumps(f_data, ensure_ascii=False, indent=2), encoding="utf-8")

    assessments_out: dict[str, object] = {}
    assessment_mins = {
        "foundations": 15,
        "machine-learning": 40,
        "deep-learning": 30,
        "computer-vision": 25,
        "natural-language-processing": 20,
    }
    for course_id, min_q in assessment_mins.items():
        ap = EXERCISES_DIR / "assessments" / f"{course_id}.json"
        if ap.exists():
            adata = json.loads(ap.read_text(encoding="utf-8"))
            qlist = adata.get("questions", [])
            if not args.partial and len(qlist) < min_q:
                errors.append(f"Assessment {course_id}: needs >= {min_q} questions, found {len(qlist)}")
            assessments_out[course_id] = adata
        elif not args.partial:
            errors.append(f"Missing course assessment: {ap.relative_to(ROOT)}")

    (GENERATED_DIR / "assessments.json").write_text(json.dumps(assessments_out, ensure_ascii=False, indent=2), encoding="utf-8")

    supp_path = CONTENT_DIR / "references" / "islp-supplementary.json"
    if supp_path.exists():
        (GENERATED_DIR / "islp-supplementary.json").write_text(supp_path.read_text(encoding="utf-8"), encoding="utf-8")

    (GENERATED_DIR / "curriculum-manifest.json").write_text(json.dumps(curriculum, ensure_ascii=False, indent=2), encoding="utf-8")
    (GENERATED_DIR / "search-index.json").write_text(json.dumps(search_index, ensure_ascii=False, indent=2), encoding="utf-8")

    cov_path = ROOT / "docs" / "verification" / "CURRICULUM_COVERAGE.md"
    cov_path.parent.mkdir(parents=True, exist_ok=True)
    cov_path.write_text("\n".join(coverage_rows) + "\n", encoding="utf-8")

    if errors:
        for err in errors:
            print(f"[ERROR] {err}")
        print(f"FAIL: {len(errors)} validation errors.")
        return 1

    print(
        f"PASS: authored={authored_count}/{len(lessons)}, quizzes={total_quizzes}, "
        f"exercises={total_exercises}, glossary={glossary_count}, algorithms={alg_count}, formulas={formula_count}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
