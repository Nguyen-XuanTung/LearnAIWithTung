import fs from 'node:fs';
import path from 'node:path';
import katex from 'katex';

const root = process.cwd();
const lessonsDir = path.join(root, 'src', 'generated', 'lessons');
const formulasPath = path.join(root, 'src', 'generated', 'formulas.json');

let checked = 0;
const errors = [];

function checkLatex(sourceName, tex, displayMode) {
  checked += 1;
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

function scanMarkdown(sourceName, md) {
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
        checkLatex(`${sourceName}:L${i + 1}`, blockBuf.join('\n'), true);
      }
      continue;
    }
    if (inBlockMath) {
      blockBuf.push(line);
      continue;
    }

    // Inline $$...$$ on single line
    let cleaned = line.replace(/\$\$([^$]+)\$\$/g, (_, expr) => {
      checkLatex(`${sourceName}:L${i + 1}`, expr, true);
      return '';
    });
    // Strip inline code before scanning $...$
    cleaned = cleaned.replace(/`[^`]+`/g, '');
    const inlineMatches = cleaned.matchAll(/\$([^$\n]+)\$/g);
    for (const m of inlineMatches) {
      checkLatex(`${sourceName}:L${i + 1}`, m[1], false);
    }
  }
}

if (fs.existsSync(lessonsDir)) {
  for (const file of fs.readdirSync(lessonsDir).sort()) {
    if (!file.endsWith('.json')) continue;
    const data = JSON.parse(fs.readFileSync(path.join(lessonsDir, file), 'utf8'));
    scanMarkdown(file, data.markdown || '');
    for (const q of data.quizzes || []) {
      scanMarkdown(`${file}#${q.id}`, q.question || '');
      scanMarkdown(`${file}#${q.id}-exp`, q.explanation || '');
    }
  }
}

if (fs.existsSync(formulasPath)) {
  const formulas = JSON.parse(fs.readFileSync(formulasPath, 'utf8'));
  for (const f of formulas) {
    if (f.latex) checkLatex(`formulas.json#${f.id}`, f.latex, true);
  }
}

if (errors.length > 0) {
  for (const e of errors) console.error(e);
  console.error(`FAIL: ${errors.length} KaTeX math errors across ${checked} formulas.`);
  process.exit(1);
}

console.log(`PASS: 0 KaTeX errors across ${checked} formulas.`);
