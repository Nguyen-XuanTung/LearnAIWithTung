import fs from 'node:fs';
import path from 'node:path';
import katex from 'katex';

const root = process.cwd();
const lessonsDir = path.join(root, 'src', 'generated', 'lessons');
const assessmentsPath = path.join(root, 'src', 'generated', 'assessments.json');
const formulasPath = path.join(root, 'src', 'generated', 'formulas.json');
const algorithmsPath = path.join(root, 'src', 'generated', 'algorithms.json');
const glossaryPath = path.join(root, 'src', 'generated', 'glossary.json');
const crlPath = path.join(root, 'src', 'generated', 'code-reading-labs.json');
const dbgPath = path.join(root, 'src', 'generated', 'debugging-labs.json');

const stats = {
  lessonDisplay: 0,
  lessonInline: 0,
  quickDisplay: 0,
  quickInline: 0,
  practiceDisplay: 0,
  practiceInline: 0,
  deepDisplay: 0,
  deepInline: 0,
  quizAndExercise: 0,
  assessments: 0,
  references: 0,
};
const uniqueDisplay = new Set();
const uniqueAll = new Set();
const errors = [];

function checkLatex(sourceName, tex, displayMode, bucket) {
  stats[bucket] += 1;
  const trimmed = tex.trim();
  uniqueAll.add(trimmed);
  if (displayMode) uniqueDisplay.add(trimmed);
  try {
    katex.renderToString(tex, {
      displayMode,
      throwOnError: true,
      strict: false,
    });
  } catch (err) {
    errors.push(`${sourceName}: ${err.message} | TeX: ${tex.slice(0, 120)}`);
  }
}

function scanMarkdown(sourceName, md, displayBucket, inlineBucket) {
  if (!md) return;
  const lines = md.split(/\r?\n/);
  let inCode = false;
  let inBlockMath = false;
  let blockBuf = [];

  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];
    if (line.trim().startsWith('```')) {
      inCode = !inCode;
      continue;
    }
    if (inCode) continue;

    if (line.trim() === '$$') {
      if (!inBlockMath) {
        inBlockMath = true;
        blockBuf = [];
      } else {
        inBlockMath = false;
        checkLatex(`${sourceName}:L${i + 1}`, blockBuf.join('\n'), true, displayBucket);
      }
      continue;
    }
    if (inBlockMath) {
      blockBuf.push(line);
      continue;
    }

    let cleaned = line.replace(/\$\$([^$]+)\$\$/g, (_, expr) => {
      checkLatex(`${sourceName}:L${i + 1}`, expr, true, displayBucket);
      return '';
    });
    cleaned = cleaned.replace(/`[^`]+`/g, '');
    const inlineMatches = cleaned.matchAll(/\$([^$\n]+)\$/g);
    for (const m of inlineMatches) {
      checkLatex(`${sourceName}:L${i + 1}`, m[1], false, inlineBucket);
    }
  }
}

if (fs.existsSync(lessonsDir)) {
  for (const file of fs.readdirSync(lessonsDir).sort()) {
    if (!file.endsWith('.json')) continue;
    const data = JSON.parse(fs.readFileSync(path.join(lessonsDir, file), 'utf8'));
    const tiers = data.tiers || {};
    scanMarkdown(file, `${tiers.quick || ''}\n${tiers.summary || ''}`, 'quickDisplay', 'quickInline');
    scanMarkdown(file, tiers.practice || tiers.core || '', 'practiceDisplay', 'practiceInline');
    scanMarkdown(file, tiers.deep || '', 'deepDisplay', 'deepInline');
    stats.lessonDisplay = stats.quickDisplay + stats.practiceDisplay + stats.deepDisplay;
    stats.lessonInline = stats.quickInline + stats.practiceInline + stats.deepInline;
    for (const q of data.quizzes || []) {
      scanMarkdown(`${file}#${q.id}`, q.question || '', 'quizAndExercise', 'quizAndExercise');
      scanMarkdown(`${file}#${q.id}-exp`, q.explanation || '', 'quizAndExercise', 'quizAndExercise');
      for (const [oi, opt] of (q.options || []).entries()) {
        scanMarkdown(`${file}#${q.id}-opt${oi}`, opt || '', 'quizAndExercise', 'quizAndExercise');
      }
    }
    for (const ex of data.exercises || []) {
      scanMarkdown(`${file}#${ex.id}-prompt`, ex.prompt || '', 'quizAndExercise', 'quizAndExercise');
      scanMarkdown(`${file}#${ex.id}-exp`, ex.explanation || '', 'quizAndExercise', 'quizAndExercise');
      for (const [hi, hint] of (ex.hints || []).entries()) {
        scanMarkdown(`${file}#${ex.id}-hint${hi}`, hint || '', 'quizAndExercise', 'quizAndExercise');
      }
    }
  }
}

if (fs.existsSync(assessmentsPath)) {
  const assessments = JSON.parse(fs.readFileSync(assessmentsPath, 'utf8'));
  for (const [courseId, block] of Object.entries(assessments)) {
    for (const q of block.questions || []) {
      scanMarkdown(`assessments/${courseId}#${q.id}`, q.question || '', 'assessments', 'assessments');
      scanMarkdown(`assessments/${courseId}#${q.id}-exp`, q.explanation || '', 'assessments', 'assessments');
      for (const [oi, opt] of (q.options || []).entries()) {
        scanMarkdown(`assessments/${courseId}#${q.id}-opt${oi}`, opt || '', 'assessments', 'assessments');
      }
    }
  }
}

if (fs.existsSync(formulasPath)) {
  const formulas = JSON.parse(fs.readFileSync(formulasPath, 'utf8'));
  for (const f of formulas) {
    if (f.latex) checkLatex(`formulas.json#${f.id}`, f.latex, true, 'references');
  }
}

if (fs.existsSync(algorithmsPath)) {
  const algs = JSON.parse(fs.readFileSync(algorithmsPath, 'utf8'));
  for (const a of algs) {
    scanMarkdown(`algorithms.json#${a.id}-idea`, a.coreIdea || '', 'references', 'references');
    scanMarkdown(`algorithms.json#${a.id}-formula`, a.keyFormula || '', 'references', 'references');
  }
}

if (fs.existsSync(glossaryPath)) {
  const glossary = JSON.parse(fs.readFileSync(glossaryPath, 'utf8'));
  for (const g of glossary) {
    scanMarkdown(`glossary.json#${g.id}`, `${g.definition || ''}\n${g.example || ''}`, 'references', 'references');
  }
}

if (fs.existsSync(crlPath)) {
  const crl = JSON.parse(fs.readFileSync(crlPath, 'utf8'));
  for (const lab of crl) {
    for (const q of lab.questions || []) {
      scanMarkdown(`crl#${lab.id}`, `${q.question || ''}\n${q.answer || ''}\n${q.explanation || ''}`, 'references', 'references');
    }
  }
}

if (fs.existsSync(dbgPath)) {
  const dbg = JSON.parse(fs.readFileSync(dbgPath, 'utf8'));
  for (const lab of dbg) {
    scanMarkdown(`dbg#${lab.id}`, `${lab.errorDescription || ''}\n${lab.rootCause || ''}\n${lab.prevention || ''}`, 'references', 'references');
  }
}

const totalChecks =
  stats.lessonDisplay +
  stats.lessonInline +
  stats.quizAndExercise +
  stats.assessments +
  stats.references;

if (errors.length > 0) {
  for (const e of errors) console.error(e);
  console.error(`FAIL: ${errors.length} KaTeX syntax errors across ${totalChecks} rendered expressions.`);
  process.exit(1);
}

const quickCount = stats.quickDisplay + stats.quickInline;
const practiceCount = stats.practiceDisplay + stats.practiceInline;
const deepDiveCount = stats.deepDisplay + stats.deepInline;

console.log(
  `PASS: 0 KaTeX syntax errors (strict: false) across ${totalChecks} expressions ` +
    `(unique=${uniqueAll.size}, uniqueDisplay=${uniqueDisplay.size}; ` +
    `lessonQuick=${quickCount} [${stats.quickDisplay} disp, ${stats.quickInline} inl], ` +
    `lessonPractice=${practiceCount} [${stats.practiceDisplay} disp, ${stats.practiceInline} inl], ` +
    `lessonDeep=${deepDiveCount} [${stats.deepDisplay} disp, ${stats.deepInline} inl], ` +
    `lessonDisplay=${stats.lessonDisplay}, lessonInline=${stats.lessonInline}, ` +
    `quizExercise=${stats.quizAndExercise}, assessments=${stats.assessments}, references=${stats.references}).`,
);
