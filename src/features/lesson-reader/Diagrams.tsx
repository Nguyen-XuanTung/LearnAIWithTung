import React from 'react';
import { ArrowDown, ArrowRight, Repeat } from 'lucide-react';
import {
  DiagramError,
  parseDiagram,
  type DiagramKind,
  type PipelineDiagram,
  type SequenceDiagram,
  type StackDiagram,
} from './diagramSpec';

/** Inline code in diagram text: `read_file` becomes <code>. */
function richText(text: string): React.ReactNode {
  const parts = text.split(/(`[^`]+`)/g);
  return parts.map((p, i) =>
    p.startsWith('`') && p.endsWith('`') && p.length > 2 ? <code key={i}>{p.slice(1, -1)}</code> : <React.Fragment key={i}>{p}</React.Fragment>,
  );
}

const Caption: React.FC<{ text?: string }> = ({ text }) =>
  text ? <figcaption className="diagram-caption">{richText(text)}</figcaption> : null;

const Sequence: React.FC<{ d: SequenceDiagram }> = ({ d }) => {
  const n = d.actors.length;
  // A message takes two grid rows (label, arrow); a note takes one.
  const rows: React.ReactNode[] = [];
  let row = 2;
  let stepNo = 0;
  d.steps.forEach((s, idx) => {
    if (s.kind === 'note') {
      const rightHalf = s.from >= n / 2 && n > 2;
      const span = rightHalf ? s.from + 1 : n - s.from;
      rows.push(
        <div
          key={idx}
          className={`seq-note ${rightHalf ? 'is-right' : ''}`}
          style={{ gridColumn: rightHalf ? `1 / ${s.from + 2}` : `${s.from + 1} / ${n + 1}`, gridRow: row }}
        >
          <span className="seq-note-box" style={{ [rightHalf ? 'marginRight' : 'marginLeft']: `calc(${50 / span}% - 0.6rem)` }}>
            {richText(s.text)}
          </span>
        </div>,
      );
      row += 1;
      return;
    }
    stepNo += 1;
    const lo = Math.min(s.from, s.to);
    const hi = Math.max(s.from, s.to);
    const inset = `${50 / (hi - lo + 1)}%`;
    const cols = { '--seq-from': lo + 1, '--seq-to': hi + 2 } as React.CSSProperties;
    rows.push(
      <p key={`${idx}-l`} className="seq-label" style={{ ...cols, gridRow: row }}>
        <span className="seq-no">{stepNo}</span>
        <span className="seq-text">{richText(s.text)}</span>
      </p>,
      <div key={`${idx}-a`} className="seq-arrow-cell" style={{ gridColumn: `${lo + 1} / ${hi + 2}`, gridRow: row + 1 }} aria-hidden="true">
        <span
          className={`seq-arrow ${s.to > s.from ? 'to-right' : 'to-left'} ${s.dashed ? 'is-dashed' : ''}`}
          style={{ marginLeft: inset, marginRight: inset }}
        />
      </div>,
    );
    row += 2;
  });
  return (
    <figure className="diagram diagram-sequence wide" aria-label="Sơ đồ tuần tự">
      <div className="seq-grid" style={{ gridTemplateColumns: `repeat(${n}, minmax(0, 1fr))` }}>
        {d.actors.map((a, i) => (
          <div key={a} className="seq-actor" style={{ gridColumn: i + 1, gridRow: 1 }}>
            <span>{a}</span>
          </div>
        ))}
        {d.actors.map((a, i) => (
          <div key={`life-${a}`} className="seq-lifeline" aria-hidden="true" style={{ gridColumn: i + 1, gridRow: `2 / ${row}` }} />
        ))}
        {rows}
      </div>
      <Caption text={d.caption} />
    </figure>
  );
};

const Pipeline: React.FC<{ d: PipelineDiagram }> = ({ d }) => (
  <figure className="diagram diagram-pipeline wide" aria-label="Sơ đồ luồng">
    <ol className="pipe-row">
      {d.boxes.map((b, i) => (
        <React.Fragment key={`${b.title}-${i}`}>
          {i > 0 && (
            <li className="pipe-arrow" aria-hidden="true">
              <ArrowRight className="pipe-arrow-h" />
              <ArrowDown className="pipe-arrow-v" />
            </li>
          )}
          <li className={`pipe-box ${b.highlight ? 'is-hl' : ''}`}>
            <span className="pipe-title">{richText(b.title)}</span>
            {b.note && <span className="pipe-note">{richText(b.note)}</span>}
          </li>
        </React.Fragment>
      ))}
    </ol>
    {d.loop && (
      <p className="pipe-loop">
        <Repeat className="h-4 w-4 shrink-0" aria-hidden="true" />
        <span>{richText(d.loop)}</span>
      </p>
    )}
    <Caption text={d.caption} />
  </figure>
);

const Stack: React.FC<{ d: StackDiagram }> = ({ d }) => {
  const render = (i: number): React.ReactNode => {
    const layer = d.layers[i];
    return (
      <div className={`stack-layer ${i % 2 ? 'is-alt' : ''} ${layer.highlight ? 'is-hl' : ''}`}>
        <p className="stack-head">
          <span className="stack-title">{richText(layer.title)}</span>
          {layer.note && <span className="stack-note">{richText(layer.note)}</span>}
        </p>
        {i + 1 < d.layers.length && render(i + 1)}
      </div>
    );
  };
  return (
    <figure className="diagram diagram-stack" aria-label="Sơ đồ các lớp lồng nhau">
      {render(0)}
      <Caption text={d.caption} />
    </figure>
  );
};

export const DiagramBlock: React.FC<{ kind: DiagramKind; source: string }> = ({ kind, source }) => {
  try {
    const d = parseDiagram(kind, source);
    if (d.type === 'sequence') return <Sequence d={d} />;
    if (d.type === 'pipeline') return <Pipeline d={d} />;
    return <Stack d={d} />;
  } catch (err) {
    const msg = err instanceof DiagramError ? err.message : 'Lỗi không xác định';
    return <p className="text-sm text-[var(--danger)]">Sơ đồ bị lỗi: {msg}</p>;
  }
};
