import React, { useMemo, useState } from 'react';
import { Check, Copy, Maximize2, Minimize2 } from 'lucide-react';

const PYTHON_KEYWORDS = new Set([
  'False', 'None', 'True', 'and', 'as', 'assert', 'async', 'await', 'break',
  'class', 'continue', 'def', 'del', 'elif', 'else', 'except', 'finally', 'for',
  'from', 'global', 'if', 'import', 'in', 'is', 'lambda', 'nonlocal', 'not',
  'or', 'pass', 'raise', 'return', 'try', 'while', 'with', 'yield',
]);

const PYTHON_BUILTINS = new Set([
  'abs', 'all', 'any', 'bool', 'dict', 'enumerate', 'float', 'int', 'isinstance',
  'len', 'list', 'map', 'max', 'min', 'print', 'range', 'round', 'set', 'sorted',
  'str', 'sum', 'tuple', 'type', 'zip', 'ValueError', 'RuntimeError', 'KeyError',
  'TypeError', 'Exception', 'self', 'super',
]);

interface Token {
  text: string;
  kind: 'plain' | 'kw' | 'builtin' | 'str' | 'num' | 'com' | 'dec' | 'defname';
}

const TOKEN_REGEX =
  /(#[^\n]*)|("""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|(@[A-Za-z_][A-Za-z0-9_.]*)|(\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b)|(\b[A-Za-z_][A-Za-z0-9_]*\b)/gi;

function tokenizePythonLine(line: string, prevWasDefOrClass: { value: boolean }): Token[] {
  const tokens: Token[] = [];
  let lastIndex = 0;
  TOKEN_REGEX.lastIndex = 0;

  let match: RegExpExecArray | null;
  while ((match = TOKEN_REGEX.exec(line)) !== null) {
    if (match.index > lastIndex) {
      tokens.push({ text: line.slice(lastIndex, match.index), kind: 'plain' });
    }
    const [full, comment, strLit, decorator, numLit, ident] = match;
    if (comment) {
      tokens.push({ text: full, kind: 'com' });
      prevWasDefOrClass.value = false;
    } else if (strLit) {
      tokens.push({ text: full, kind: 'str' });
      prevWasDefOrClass.value = false;
    } else if (decorator) {
      tokens.push({ text: full, kind: 'dec' });
      prevWasDefOrClass.value = false;
    } else if (numLit) {
      tokens.push({ text: full, kind: 'num' });
      prevWasDefOrClass.value = false;
    } else if (ident) {
      if (prevWasDefOrClass.value) {
        tokens.push({ text: full, kind: 'defname' });
        prevWasDefOrClass.value = false;
      } else if (PYTHON_KEYWORDS.has(ident)) {
        tokens.push({ text: full, kind: 'kw' });
        prevWasDefOrClass.value = ident === 'def' || ident === 'class';
      } else if (PYTHON_BUILTINS.has(ident)) {
        tokens.push({ text: full, kind: 'builtin' });
        prevWasDefOrClass.value = false;
      } else {
        tokens.push({ text: full, kind: 'plain' });
        prevWasDefOrClass.value = false;
      }
    }
    lastIndex = match.index + full.length;
  }

  if (lastIndex < line.length) {
    tokens.push({ text: line.slice(lastIndex), kind: 'plain' });
  }
  return tokens;
}

const TOKEN_CLASS: Record<Token['kind'], string> = {
  plain: 'text-slate-100',
  kw: 'text-sky-300 font-semibold',
  builtin: 'text-cyan-300',
  str: 'text-emerald-300',
  num: 'text-amber-300',
  com: 'text-slate-400 italic',
  dec: 'text-violet-300',
  defname: 'text-yellow-200 font-semibold',
};

interface CodeBlockProps {
  code: string;
  language?: 'python' | 'text' | 'bash' | 'json' | string;
  title?: string;
  showLineNumbers?: boolean;
  startLine?: number;
  collapseAfterLines?: number;
  showCopyButton?: boolean;
  className?: string;
}

export const CodeBlock: React.FC<CodeBlockProps> = ({
  code,
  language = 'python',
  title,
  showLineNumbers = false,
  startLine = 1,
  collapseAfterLines,
  showCopyButton = true,
  className = '',
}) => {
  const [copied, setCopied] = useState(false);
  const [expanded, setExpanded] = useState(false);

  const lines = useMemo(() => code.replace(/\r\n/g, '\n').split('\n'), [code]);
  const isLong = Boolean(collapseAfterLines && lines.length > collapseAfterLines);
  const displayedLines =
    !expanded && isLong && collapseAfterLines ? lines.slice(0, collapseAfterLines) : lines;

  const isPython = language === 'python' || language === 'py';
  // Plain text (chat transcripts, prompts) wraps so phones never need sideways scrolling.
  const wrapLines = language === 'text';

  const tokenizedLines = useMemo(() => {
    if (!isPython) return null;
    const prevWasDef = { value: false };
    return displayedLines.map((line) => tokenizePythonLine(line, prevWasDef));
  }, [displayedLines, isPython]);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div
      className={`max-w-full rounded-lg border border-slate-800 bg-[var(--bg-code)] text-slate-100 overflow-hidden ${className}`.trim()}
    >
      {(title || showCopyButton) && (
        <div className="flex items-center justify-between gap-2 border-b border-slate-800/90 bg-slate-950/70 px-3 py-1.5 text-[11px] text-slate-300">
          <span className="font-mono uppercase tracking-wide text-slate-400 truncate">
            {title ?? language}
          </span>
          {showCopyButton && (
            <button
              type="button"
              onClick={handleCopy}
              aria-label="Sao chép đoạn mã"
              className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[11px] font-medium text-slate-200 hover:border-sky-400 hover:text-white transition shrink-0"
            >
              {copied ? (
                <Check className="h-3 w-3 text-emerald-400" />
              ) : (
                <Copy className="h-3 w-3" />
              )}
              {copied ? 'Đã sao chép' : 'Sao chép'}
            </button>
          )}
        </div>
      )}

      {/* Code that scrolls sideways must be reachable by keyboard; wrapped text never scrolls. */}
      <div
        className="max-w-full overflow-x-auto focus-visible:outline focus-visible:outline-2 focus-visible:outline-[var(--accent)]"
        {...(wrapLines ? {} : { tabIndex: 0, role: 'region', 'aria-label': `Mã ${title ?? language}` })}
      >
        <pre className="p-3.5 text-xs sm:text-[13px] leading-relaxed m-0">
          <code>
            {displayedLines.map((line, i) => (
              <div key={i} className="table-row">
                {showLineNumbers && (
                  <span className="table-cell select-none pr-4 text-right text-slate-500 w-10">
                    {startLine + i}
                  </span>
                )}
                <span className={`table-cell ${wrapLines ? 'whitespace-pre-wrap break-words' : 'whitespace-pre'}`}>
                  {tokenizedLines
                    ? tokenizedLines[i].map((tok, tIdx) => (
                        <span key={tIdx} className={TOKEN_CLASS[tok.kind]}>
                          {tok.text}
                        </span>
                      ))
                    : line}
                </span>
              </div>
            ))}
          </code>
        </pre>
      </div>

      {isLong && (
        <div className="border-t border-slate-800 bg-slate-950/50 px-3.5 py-1.5 text-right">
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            className="inline-flex items-center gap-1 text-xs text-sky-300 hover:text-sky-200"
          >
            {expanded ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
            {expanded ? 'Thu gọn code' : `Xem toàn bộ ${lines.length} dòng`}
          </button>
        </div>
      )}
    </div>
  );
};
