/**
 * Text diagrams written inside lessons as fenced blocks:
 *
 *   ```sequence            ```pipeline              ```stack
 *   A -> B: message        Box | short note         Outer | note
 *   B --> A: reply         *Highlighted box | note  *Inner | note
 *   B: note on B           loop: back to the start  caption: text
 *   caption: text          caption: text
 *   ```                    ```                      ```
 *
 * Parsing is kept apart from rendering so the content validator and unit tests can check every block.
 */

export interface SequenceStep {
  kind: 'message' | 'note';
  from: number;
  to: number;
  text: string;
  dashed: boolean;
}

export interface SequenceDiagram {
  type: 'sequence';
  actors: string[];
  steps: SequenceStep[];
  caption?: string;
}

export interface DiagramBox {
  title: string;
  note?: string;
  highlight: boolean;
}

export interface PipelineDiagram {
  type: 'pipeline';
  boxes: DiagramBox[];
  loop?: string;
  caption?: string;
}

export interface StackDiagram {
  type: 'stack';
  layers: DiagramBox[];
  caption?: string;
}

export type Diagram = SequenceDiagram | PipelineDiagram | StackDiagram;
export type DiagramKind = Diagram['type'];
export const DIAGRAM_KINDS: DiagramKind[] = ['sequence', 'pipeline', 'stack'];

export class DiagramError extends Error {}

const MESSAGE_RE = /^(.+?)\s*(-->|->)\s*(.+?)\s*:\s*(.+)$/;
const NOTE_RE = /^([^:]+?)\s*:\s*(.+)$/;

function contentLines(src: string): string[] {
  return src
    .split('\n')
    .map((l) => l.trim())
    .filter((l) => l && !l.startsWith('#'));
}

function parseBox(line: string): DiagramBox {
  const highlight = line.startsWith('*');
  const body = highlight ? line.slice(1).trim() : line;
  const bar = body.indexOf('|');
  const title = (bar >= 0 ? body.slice(0, bar) : body).trim();
  const note = bar >= 0 ? body.slice(bar + 1).trim() : '';
  if (!title) throw new DiagramError(`Thiếu tên hộp: "${line}"`);
  return { title, note: note || undefined, highlight };
}

function parseSequence(src: string): SequenceDiagram {
  const actors: string[] = [];
  const steps: SequenceStep[] = [];
  let caption: string | undefined;
  const actorIndex = (name: string) => {
    let i = actors.indexOf(name);
    if (i < 0) {
      actors.push(name);
      i = actors.length - 1;
    }
    return i;
  };
  for (const line of contentLines(src)) {
    if (line.startsWith('caption:')) {
      caption = line.slice('caption:'.length).trim();
      continue;
    }
    if (line.startsWith('actors:')) {
      for (const a of line.slice('actors:'.length).split(',')) if (a.trim()) actorIndex(a.trim());
      continue;
    }
    const m = MESSAGE_RE.exec(line);
    if (m) {
      const from = actorIndex(m[1].trim());
      const to = actorIndex(m[3].trim());
      if (from === to) throw new DiagramError(`Mũi tên phải nối hai bên khác nhau: "${line}"`);
      steps.push({ kind: 'message', from, to, text: m[4].trim(), dashed: m[2] === '-->' });
      continue;
    }
    const n = NOTE_RE.exec(line);
    if (n) {
      const who = actorIndex(n[1].trim());
      steps.push({ kind: 'note', from: who, to: who, text: n[2].trim(), dashed: false });
      continue;
    }
    throw new DiagramError(`Không hiểu dòng: "${line}"`);
  }
  if (actors.length < 2) throw new DiagramError('Sơ đồ tuần tự cần ít nhất hai bên.');
  if (actors.length > 5) throw new DiagramError('Sơ đồ tuần tự có tối đa năm bên để còn đọc được trên điện thoại.');
  if (steps.length === 0) throw new DiagramError('Sơ đồ tuần tự chưa có bước nào.');
  return { type: 'sequence', actors, steps, caption };
}

function parsePipeline(src: string): PipelineDiagram {
  const boxes: DiagramBox[] = [];
  let loop: string | undefined;
  let caption: string | undefined;
  for (const line of contentLines(src)) {
    if (line.startsWith('caption:')) caption = line.slice('caption:'.length).trim();
    else if (line.startsWith('loop:')) loop = line.slice('loop:'.length).trim();
    else boxes.push(parseBox(line));
  }
  if (boxes.length < 2) throw new DiagramError('Sơ đồ luồng cần ít nhất hai hộp.');
  if (boxes.length > 7) throw new DiagramError('Sơ đồ luồng có tối đa bảy hộp.');
  return { type: 'pipeline', boxes, loop, caption };
}

function parseStack(src: string): StackDiagram {
  const layers: DiagramBox[] = [];
  let caption: string | undefined;
  for (const line of contentLines(src)) {
    if (line.startsWith('caption:')) caption = line.slice('caption:'.length).trim();
    else layers.push(parseBox(line));
  }
  if (layers.length < 2) throw new DiagramError('Sơ đồ lớp cần ít nhất hai lớp.');
  if (layers.length > 6) throw new DiagramError('Sơ đồ lớp có tối đa sáu lớp.');
  return { type: 'stack', layers, caption };
}

export function parseDiagram(kind: DiagramKind, src: string): Diagram {
  if (kind === 'sequence') return parseSequence(src);
  if (kind === 'pipeline') return parsePipeline(src);
  return parseStack(src);
}

export function isDiagramKind(lang: string): lang is DiagramKind {
  return (DIAGRAM_KINDS as string[]).includes(lang);
}
