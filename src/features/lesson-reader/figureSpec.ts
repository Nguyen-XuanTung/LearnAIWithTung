/**
 * Parsers for the ```figure and ```matrix lesson blocks. Pure functions, shared with the tests.
 *
 * ```figure
 * cols: 3
 * phone: 1            (optional: columns on phones, default min(cols, 2))
 * /images/xla/fig/a.png | Ảnh gốc | hist
 * /images/xla/fig/b.png | Sau khi lọc
 * caption: Một câu nói người đọc cần nhìn vào đâu.
 * ```
 *
 * ```matrix
 * [Ảnh vào | shade=255]
 * 10 12 *200
 * op: ×
 * [Cửa sổ]
 * 1 1 1
 * caption: ...
 * ```
 */

export interface FigureItem {
  src: string;
  caption: string;
  /** Alt text: the item caption, or the block caption when a lone image has none. */
  alt: string;
  hist: boolean;
  pixelated: boolean;
}

export interface FigureSpec {
  cols: number;
  /** Columns on phones; 1 stacks charts whose labels would be too small side by side. */
  phoneCols: number;
  items: FigureItem[];
  caption: string;
  pixelated: boolean;
}

export function parseFigureSpec(source: string): FigureSpec {
  const items: FigureItem[] = [];
  let cols = 0;
  let phoneCols = 0;
  let caption = '';
  let pixelated = false;
  for (const raw of source.split('\n')) {
    const line = raw.trim();
    if (!line) continue;
    const kv = /^(cols|phone|caption):\s*(.*)$/.exec(line);
    if (kv) {
      if (kv[1] === 'cols') cols = Math.max(1, Math.min(4, Number(kv[2]) || 1));
      else if (kv[1] === 'phone') phoneCols = Math.max(1, Math.min(2, Number(kv[2]) || 1));
      else caption = kv[2];
      continue;
    }
    if (line === 'pixelated') {
      pixelated = true;
      continue;
    }
    const [src = '', cap = '', ...flags] = line.split('|').map((s) => s.trim());
    if (!src.startsWith('/images/')) continue;
    items.push({ src, caption: cap, alt: cap, hist: flags.includes('hist'), pixelated: flags.includes('pixelated') });
  }
  for (const item of items) if (!item.alt) item.alt = caption || 'Hình minh họa';
  const finalCols = cols || Math.min(3, Math.max(1, items.length));
  return { cols: finalCols, phoneCols: phoneCols || Math.min(finalCols, 2), items, caption, pixelated };
}

export type CellTone = 'plain' | 'hl' | 'hl2' | 'dim' | 'empty';

export interface MatrixCell {
  text: string;
  tone: CellTone;
  /** Numeric value when the text is a number (comma or dot decimal, unicode minus). */
  value: number | null;
}

export interface MatrixItem {
  kind: 'matrix';
  title: string;
  shade: number | null;
  rows: MatrixCell[][];
}

export interface MatrixOp {
  kind: 'op';
  text: string;
}

export interface MatrixSpec {
  parts: (MatrixItem | MatrixOp)[];
  caption: string;
}

export function parseNumber(text: string): number | null {
  const t = text.replace('−', '-').replace(',', '.');
  if (!/^-?\d+(\.\d+)?$/.test(t)) return null;
  return Number(t);
}

function parseCell(token: string): MatrixCell {
  if (token === '.') return { text: '', tone: 'empty', value: null };
  const prefix = token[0];
  const tone: CellTone = prefix === '*' ? 'hl' : prefix === '!' ? 'hl2' : prefix === '~' ? 'dim' : 'plain';
  const text = tone === 'plain' ? token : token.slice(1);
  return { text, tone, value: parseNumber(text) };
}

export function parseMatrixSpec(source: string): MatrixSpec {
  const parts: (MatrixItem | MatrixOp)[] = [];
  let caption = '';
  let current: MatrixItem | null = null;
  for (const raw of source.split('\n')) {
    const line = raw.trim();
    if (!line) continue;
    const head = /^\[(.*)\]$/.exec(line);
    if (head) {
      const [title = '', ...opts] = head[1].split('|').map((s) => s.trim());
      const shadeOpt = opts.find((o) => o.startsWith('shade='));
      current = { kind: 'matrix', title, shade: shadeOpt ? Number(shadeOpt.slice(6)) || 255 : null, rows: [] };
      parts.push(current);
      continue;
    }
    const kv = /^(op|caption):\s*(.*)$/.exec(line);
    if (kv) {
      if (kv[1] === 'op') {
        parts.push({ kind: 'op', text: kv[2] });
        current = null;
      } else caption = kv[2];
      continue;
    }
    if (!current) {
      current = { kind: 'matrix', title: '', shade: null, rows: [] };
      parts.push(current);
    }
    current.rows.push(line.split(/\s+/).map(parseCell));
  }
  return { parts, caption };
}
