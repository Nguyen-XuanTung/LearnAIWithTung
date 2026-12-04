#!/usr/bin/env python3
"""Validate LearnAIWithTung curriculum, lessons, exercises, references, and build generated JSON."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONTENT_DIR = ROOT / "content"
EXERCISES_DIR = ROOT / "exercises"
SOLUTIONS_DIR = ROOT / "solutions"
EXAMPLES_DIR = ROOT / "examples"
NOTEBOOKS_DIR = ROOT / "notebooks"
DIAGRAMS_DIR = ROOT / "public" / "diagrams"
GENERATED_DIR = ROOT / "src" / "generated"

TIER_MARKERS = ("quick", "core", "deep")
TIER_MARKER_RE = re.compile(r"^\s*<!--\s*tier\s*:\s*(quick|core|deep)\s*-->\s*$", re.I | re.M)
SUMMARY_HEADING_RE = re.compile(r"^##\s+Kiến thức cần nhớ\s*$", re.I | re.M)

PLACEHOLDER_PATTERNS = ("TODO", "TBD", "coming soon", "sẽ bổ sung sau", "lorem ipsum")


def split_core_summary(core_md: str) -> tuple[str, str, list[str], list[str]]:
    """Separate trailing '## Kiến thức cần nhớ' from core body and verify 3-5 bullet items."""
    matches = list(SUMMARY_HEADING_RE.finditer(core_md))
    if not matches:
        return core_md, "", [], ["core tier missing required heading 'Kiến thức cần nhớ'"]
    if len(matches) > 1:
        return core_md, "", [], ["duplicate '## Kiến thức cần nhớ' heading in core tier"]
    pos = matches[0].start()
    core_body = core_md[:pos].strip()
    summary_md = core_md[pos:].strip()
    bullets = [l.strip() for l in summary_md.splitlines() if re.match(r"^\s*[-*]\s+", l)]
    errs: list[str] = []
    if len(bullets) < 3 or len(bullets) > 5:
        errs.append(f"'Kiến thức cần nhớ' must contain 3 to 5 bullets (found {len(bullets)})")
    if re.search(r"^##\s+", summary_md[matches[0].end() - pos :], re.M):
        errs.append("'Kiến thức cần nhớ' must be the final section in core tier")
    return core_body, summary_md, bullets, errs


def split_tiers(body: str) -> tuple[dict[str, str] | None, list[str]]:
    """Parse <!-- tier:quick -->, <!-- tier:core -->, <!-- tier:deep --> sections if present."""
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
        errs.append(f"tiers must appear once in order quick, core, deep (got {seen_order})")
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
            text = m.group(2)
            slug = re.sub(r"[^a-z0-9-]+", "-", strip_accents(text)).strip("-")
            headings.append({"level": level, "text": text, "id": slug})
    return headings


def check_dag(lessons: list[dict[str, object]]) -> list[str]:
    errors: list[str] = []
    by_id = {l["id"]: l for l in lessons}
    state: dict[str, int] = {}  # 0 unvisited, 1 visiting, 2 done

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


def validate_lesson(
    lesson: dict[str, object],
    valid_sources: set[str],
    require_full: bool,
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
    _, body = parse_frontmatter(raw_md)
    for pat in PLACEHOLDER_PATTERNS:
        if pat.lower() in body.lower():
            errors.append(f"{lid}: placeholder text '{pat}' found in lesson markdown")

    tiers, tier_errs = split_tiers(body)
    for te in tier_errs:
        errors.append(f"{lid}: {te}")
    if tiers is None:
        errors.append(f"{lid}: missing required 3-tier markers (<!-- tier:quick/core/deep -->)")
        return errors, None, None

    core_body, summary_md, _, sum_errs = split_core_summary(tiers["core"])
    for se in sum_errs:
        errors.append(f"{lid}: {se}")

    tier_payload = {
        "quick": tiers["quick"],
        "core": core_body,
        "summary": summary_md,
        "deep": tiers["deep"],
    }
    tier_headings = {k: extract_headings(tier_payload[k]) for k in ("quick", "core", "summary", "deep")}
    headings = [
        *tier_headings["quick"],
        *tier_headings["core"],
        *tier_headings["summary"],
        *tier_headings["deep"],
    ]
    clean_markdown = "\n\n".join(tier_payload[k] for k in ("quick", "core", "summary", "deep"))
    deep_h_lower = " ".join(str(h["text"]).lower() for h in tier_headings["deep"])
    if "tài liệu tham khảo" not in deep_h_lower:
        errors.append(f"{lid}: deep tier missing required heading 'Tài liệu tham khảo'")

    qw = count_prose_words(tier_payload["quick"])
    sw = count_prose_words(tier_payload["summary"])
    cw = count_prose_words(tier_payload["core"]) + sw
    dw = count_prose_words(tier_payload["deep"])
    default_words = qw + cw
    reading_stats = {
        "quickWords": qw,
        "coreWords": cw,
        "deepWords": dw,
        "defaultWords": default_words,
        "totalWords": default_words + dw,
        "quickMinutes": max(3, min(5, round((qw + sw) / 140))) if qw > 0 else 3,
        "coreMinutes": max(6, round(default_words / 140)) if default_words > 0 else int(lesson["estimatedMinutes"]),
    }

    # Check raw | inside inline math
    for line_no, line in enumerate(body.splitlines(), start=1):
        for m in re.finditer(r"(?<!\$)\$(?!\$)([^$\n]+)(?<!\$)\$(?!\$)", line):
            if "|" in m.group(1) and "\\mid" not in m.group(1) and "\\lvert" not in m.group(1) and "\\rvert" not in m.group(1):
                errors.append(f"{lid}.md:{line_no}: raw '|' inside inline math '{m.group(0)}'; use \\mid")

    if not svg_path.exists():
        errors.append(f"{lid}: missing diagram {svg_path.relative_to(ROOT)}")
    else:
        try:
            ET.fromstring(svg_path.read_text(encoding="utf-8"))
        except ET.ParseError as exc:
            errors.append(f"{lid}: invalid SVG {svg_path.name}: {exc}")

    if not py_path.exists():
        errors.append(f"{lid}: missing Python example {py_path.relative_to(ROOT)}")
    elif gen_ex_path.exists():
        gen_ex = json.loads(gen_ex_path.read_text(encoding="utf-8"))
        cur_sha = hashlib.sha256(py_path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
        if gen_ex.get("sha256") != cur_sha:
            errors.append(f"{lid}: code drift detected! Re-run verify_examples.py")
    else:
        errors.append(f"{lid}: missing verified output {gen_ex_path.relative_to(ROOT)}; run verify_examples.py")

    if not sol_path.exists():
        errors.append(f"{lid}: missing solution {sol_path.relative_to(ROOT)}")
    if not nb_path.exists():
        errors.append(f"{lid}: missing notebook {nb_path.relative_to(ROOT)}")

    quizzes: list[dict[str, object]] = []
    exercises: list[dict[str, object]] = []
    if not ex_path.exists():
        errors.append(f"{lid}: missing quiz/exercise JSON {ex_path.relative_to(ROOT)}")
    else:
        ex_data = json.loads(ex_path.read_text(encoding="utf-8"))
        quizzes = ex_data.get("quizzes", [])
        exercises = ex_data.get("exercises", [])
        if len(quizzes) < 3:
            errors.append(f"{lid}: needs >= 3 quizzes, found {len(quizzes)}")
        if len(exercises) < 1:
            errors.append(f"{lid}: needs >= 1 exercise, found {len(exercises)}")
        for q in quizzes:
            if not q.get("explanation"):
                errors.append(f"{lid}: quiz {q.get('id')} missing explanation")
        for ex in exercises:
            if not ex.get("solution") or not ex.get("hints"):
                errors.append(f"{lid}: exercise {ex.get('id')} missing solution or hints")

    lesson_payload = {
        **lesson,
        "tiers": tier_payload,
        "tierHeadings": tier_headings,
        "readingStats": reading_stats,
        "diagramUrl": f"diagrams/{lid}.svg",
        "quizzes": quizzes,
        "exercises": exercises,
        "hasPython": py_path.exists(),
        "hasNotebook": nb_path.exists(),
        "hasSolution": sol_path.exists(),
    }

    # Strip fenced code blocks and display/inline LaTeX boilerplate before indexing search words
    prose_only = re.sub(r"```.*?```", " ", clean_markdown, flags=re.S)
    prose_only = re.sub(r"\$\$.*?\$\$", " ", prose_only, flags=re.S)
    prose_only = re.sub(r"\\[a-zA-Z]+", " ", prose_only)
    plain_text = re.sub(r"[#`*_\[\]()>$]", " ", prose_only)
    plain_text = re.sub(r"\s+", " ", plain_text).strip()
    raw_norm = strip_accents(
        f"{lesson['title']} {lesson['englishTitle']} {' '.join(lesson.get('tags', []))} {' '.join(str(h['text']) for h in headings)} {plain_text}"
    )
    dedup_tokens = list(dict.fromkeys(tok for tok in re.split(r"[^a-z0-9_.-]+", raw_norm) if tok))
    search_entry = {
        "id": lid,
        "slug": lesson["slug"],
        "course": course,
        "title": lesson["title"],
        "englishTitle": lesson["englishTitle"],
        "tags": lesson.get("tags", []),
        "headings": [h["text"] for h in headings],
        "excerpt": plain_text[:260],
        "normalizedText": " ".join(dedup_tokens),
    }

    return errors, lesson_payload, search_entry


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate curriculum and compile generated JSON payloads.")
    parser.add_argument("--partial", action="store_true", help="Allow incomplete curriculum during early milestones.")
    args = parser.parse_args()

    curriculum = json.loads((CONTENT_DIR / "curriculum.json").read_text(encoding="utf-8"))
    lessons = curriculum["lessons"]
    courses = curriculum["courses"]

    errors: list[str] = []
    if len(lessons) < 82:
        errors.append(f"Expected >= 82 lessons, got {len(lessons)}")

    seen_ids: set[str] = set()
    seen_slugs: set[str] = set()
    for l in lessons:
        if l["id"] in seen_ids:
            errors.append(f"Duplicate lesson ID: {l['id']}")
        seen_ids.add(l["id"])
        if l["slug"] in seen_slugs:
            errors.append(f"Duplicate lesson slug: {l['slug']}")
        seen_slugs.add(l["slug"])
        if l["estimatedMinutes"] <= 0:
            errors.append(f"{l['id']}: non-positive estimatedMinutes")

    errors.extend(check_dag(lessons))
    valid_sources = parse_source_ids()

    (GENERATED_DIR / "lessons").mkdir(parents=True, exist_ok=True)
    search_index: list[dict[str, object]] = []
    coverage_rows: list[str] = [
        "# Curriculum Coverage Matrix",
        "",
        "Course | Lesson ID | Source | Theory | Formula | Example | Notebook | Quiz | Exercise | Review Status",
        "---|---|---|---|---|---|---|---|---|---",
    ]

    ex_manifest_path = GENERATED_DIR / "examples-manifest.json"
    ex_manifest = json.loads(ex_manifest_path.read_text(encoding="utf-8")) if ex_manifest_path.exists() else {}
    nb_manifest_path = GENERATED_DIR / "notebook-manifest.json"
    nb_manifest = json.loads(nb_manifest_path.read_text(encoding="utf-8")) if nb_manifest_path.exists() else {}

    authored_count = 0
    total_quizzes = 0
    total_exercises = 0

    for lesson in lessons:
        lid = str(lesson["id"])
        l_errs, payload, s_entry = validate_lesson(lesson, valid_sources, require_full=not args.partial)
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
            has_formula = "$" in "".join(str(v) for v in payload["tiers"].values())  # type: ignore[union-attr]
            coverage_rows.append(
                f"{lesson['course']} | {lid} | {', '.join(lesson['sources'])} | PASS | {'PASS' if has_formula else 'N/A'} | "
                f"{'PASS' if ex_ok else 'PENDING'} | {'PASS' if nb_ok else 'PENDING'} | {len(payload['quizzes'])} | {len(payload['exercises'])} | "
                f"{'VERIFIED' if (ex_ok and nb_ok and not l_errs) else 'DRAFT'}"
            )
        else:
            coverage_rows.append(
                f"{lesson['course']} | {lid} | {', '.join(lesson['sources'])} | TODO | TODO | TODO | TODO | 0 | 0 | TODO"
            )

    # Validate optional reference datasets if present or full mode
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

    # Validate course assessments in full mode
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

    # ISLP supplementary notes
    supp_path = CONTENT_DIR / "machine-learning" / "islp-supplementary.json"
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
