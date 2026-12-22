import React from 'react';

/**
 * A small drawing of the one idea each course is about, so the home page list can be scanned by eye:
 * a decision boundary for machine learning, a network for deep learning, a blurred pixel grid for image
 * processing. Pure SVG in the page's own colours; it is decoration next to the title, not information,
 * so it is hidden from screen readers.
 */
const B = 'var(--data-1)';
const O = 'var(--data-2)';
const G = 'var(--data-3)';
const INK = 'currentColor';

const Dot: React.FC<{ x: number; y: number; c?: string; r?: number }> = ({ x, y, c = B, r = 2.2 }) => (
  <circle cx={x} cy={y} r={r} fill={c} />
);
const Sq: React.FC<{ x: number; y: number; c?: string }> = ({ x, y, c = O }) => (
  <rect x={x - 2} y={y - 2} width={4} height={4} fill={c} />
);

const GLYPHS: Record<string, React.ReactNode> = {
  'ai-basics': (
    <>
      <path d="M6 33 H34 M6 33 V6" stroke={INK} strokeOpacity={0.35} strokeWidth={1.2} fill="none" />
      <Dot x={10} y={28} />
      <Dot x={15} y={24} />
      <Dot x={20} y={21} />
      <Dot x={25} y={16} />
      <path d="M8 30 L33 11" stroke={B} strokeWidth={1.4} />
      <circle cx={30} cy={13.3} r={2.6} fill="none" stroke={O} strokeWidth={1.6} />
    </>
  ),
  'python-practical': (
    <>
      <rect x={5} y={8} width={30} height={24} rx={3} fill="none" stroke={INK} strokeOpacity={0.5} strokeWidth={1.4} />
      <path d="M5 13 H35" stroke={INK} strokeOpacity={0.3} strokeWidth={1.2} />
      <path d="M10 19 L14 22 L10 25" stroke={B} strokeWidth={1.8} fill="none" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M17 25 H25" stroke={O} strokeWidth={1.8} strokeLinecap="round" />
    </>
  ),
  'data-science': (
    <>
      <path d="M5 34 H35" stroke={INK} strokeOpacity={0.35} strokeWidth={1.2} />
      {[
        [7, 6],
        [12, 13],
        [17, 21],
        [22, 18],
        [27, 10],
        [32, 4],
      ].map(([x, h]) => (
        <rect key={x} x={x - 2} y={34 - h} width={4} height={h} fill={B} opacity={0.75} />
      ))}
      <path d="M5 31 C12 31 13 10 19.5 10 C26 10 27 31 35 31" stroke={O} strokeWidth={1.5} fill="none" />
    </>
  ),
  'ml-fundamentals': (
    <>
      <Dot x={9} y={10} />
      <Dot x={14} y={15} />
      <Dot x={8} y={19} />
      <Dot x={16} y={8} />
      <Sq x={26} y={28} />
      <Sq x={31} y={22} />
      <Sq x={24} y={33} />
      <Sq x={32} y={31} />
      <path d="M6 34 L34 6" stroke={INK} strokeOpacity={0.6} strokeWidth={1.3} strokeDasharray="3 2.5" />
    </>
  ),
  'model-evaluation': (
    <>
      <rect x={7} y={7} width={12} height={12} fill={B} opacity={0.85} />
      <rect x={21} y={7} width={12} height={12} fill={O} opacity={0.35} />
      <rect x={7} y={21} width={12} height={12} fill={O} opacity={0.35} />
      <rect x={21} y={21} width={12} height={12} fill={B} opacity={0.85} />
    </>
  ),
  'ml-advanced': (
    <>
      {[9, 27].map((x, i) => (
        <g key={x}>
          <path d={`M${x} 9 L${x - 5} 19 M${x} 9 L${x + 5} 19 M${x - 5} 19 L${x - 7} 29 M${x - 5} 19 L${x - 2} 29 M${x + 5} 19 L${x + 7} 29`} stroke={INK} strokeOpacity={0.45} strokeWidth={1.2} />
          <Dot x={x} y={9} c={i ? O : B} r={2.4} />
          <Dot x={x - 5} y={19} c={i ? O : B} r={2} />
          <Dot x={x + 5} y={19} c={i ? O : B} r={2} />
          <Dot x={x - 7} y={29} c={i ? O : B} r={1.7} />
          <Dot x={x - 2} y={29} c={i ? O : B} r={1.7} />
          <Dot x={x + 7} y={29} c={i ? O : B} r={1.7} />
        </g>
      ))}
      <path d="M17 33 H19 M18 32 V34" stroke={INK} strokeWidth={1.3} />
    </>
  ),
  unsupervised: (
    <>
      <ellipse cx={13} cy={13} rx={8} ry={7} fill="none" stroke={INK} strokeOpacity={0.45} strokeDasharray="2.5 2" />
      <ellipse cx={27} cy={27} rx={8} ry={7} fill="none" stroke={INK} strokeOpacity={0.45} strokeDasharray="2.5 2" />
      <Dot x={10} y={11} />
      <Dot x={15} y={10} />
      <Dot x={12} y={16} />
      <Dot x={16} y={15} />
      <Dot x={24} y={26} c={O} />
      <Dot x={29} y={24} c={O} />
      <Dot x={27} y={30} c={O} />
      <Dot x={31} y={28} c={O} />
    </>
  ),
  'time-series-finance': (
    <>
      <path d="M5 34 H35" stroke={INK} strokeOpacity={0.35} strokeWidth={1.2} />
      <path d="M5 25 L9 20 L13 23 L17 15 L21 18 L25 12" stroke={B} strokeWidth={1.6} fill="none" strokeLinejoin="round" />
      <path d="M25 12 L29 14 L35 9" stroke={O} strokeWidth={1.6} fill="none" strokeDasharray="2.5 2" />
      <path d="M25 5 V34" stroke={INK} strokeOpacity={0.4} strokeWidth={1} />
    </>
  ),
  'image-processing': (
    <>
      {[0, 1, 2].map((r) =>
        [0, 1, 2].map((c) => (
          <rect
            key={`a${r}${c}`}
            x={4 + c * 5}
            y={12 + r * 5}
            width={5}
            height={5}
            fill={INK}
            opacity={(r + c) % 2 === 0 ? 0.8 : 0.1}
          />
        )),
      )}
      {[0, 1, 2].map((r) =>
        [0, 1, 2].map((c) => (
          <rect key={`b${r}${c}`} x={22 + c * 5} y={12 + r * 5} width={5} height={5} fill={INK} opacity={r === 1 && c === 1 ? 0.55 : 0.4} />
        )),
      )}
      <path d="M19.5 19.5 H21.5" stroke={B} strokeWidth={1.6} />
      <rect x={22} y={12} width={15} height={15} fill="none" stroke={B} strokeWidth={1.2} />
    </>
  ),
  'deep-learning': (
    <>
      {[12, 28].map((y) => [14, 20, 26].map((y2) => <path key={`${y}-${y2}`} d={`M7 ${y} L20 ${y2}`} stroke={INK} strokeOpacity={0.3} strokeWidth={1} />))}
      {[14, 20, 26].map((y) => (
        <path key={y} d={`M20 ${y} L33 20`} stroke={INK} strokeOpacity={0.3} strokeWidth={1} />
      ))}
      <Dot x={7} y={12} r={2.8} />
      <Dot x={7} y={28} r={2.8} />
      <Dot x={20} y={14} c={G} r={2.8} />
      <Dot x={20} y={20} c={G} r={2.8} />
      <Dot x={20} y={26} c={G} r={2.8} />
      <Dot x={33} y={20} c={O} r={3} />
    </>
  ),
  'computer-vision': (
    <>
      <circle cx={18} cy={22} r={7} fill={B} opacity={0.5} />
      <path d="M11 29 L26 29 L22 19 Z" fill={B} opacity={0.35} />
      <rect x={9} y={13} width={20} height={19} fill="none" stroke={O} strokeWidth={1.6} />
      <rect x={9} y={8} width={12} height={5} fill={O} />
    </>
  ),
  nlp: (
    <>
      <rect x={3} y={15} width={11} height={10} rx={3} fill={B} opacity={0.25} />
      <rect x={16} y={15} width={8} height={10} rx={3} fill={O} opacity={0.85} />
      <rect x={26} y={15} width={11} height={10} rx={3} fill={B} opacity={0.25} />
      <path d="M20 29 V34 M17 32 L20 35 L23 32" stroke={INK} strokeOpacity={0.5} strokeWidth={1.2} fill="none" />
    </>
  ),
  'genai-llm': (
    <>
      <rect x={6} y={6} width={18} height={24} rx={2} fill="none" stroke={INK} strokeOpacity={0.5} strokeWidth={1.3} />
      <path d="M10 12 H20 M10 16 H20 M10 20 H16" stroke={INK} strokeOpacity={0.35} strokeWidth={1.3} />
      <circle cx={25} cy={24} r={6} fill="none" stroke={B} strokeWidth={1.8} />
      <path d="M29.5 28.5 L34 33" stroke={B} strokeWidth={2.2} strokeLinecap="round" />
    </>
  ),
  llm: (
    <>
      <path d="M5 34 H35" stroke={INK} strokeOpacity={0.35} strokeWidth={1.2} />
      {[
        [8, 9, B],
        [14, 24, O],
        [20, 13, B],
        [26, 6, B],
        [32, 3, B],
      ].map(([x, h, c]) => (
        <rect key={x as number} x={(x as number) - 2.3} y={34 - (h as number)} width={4.6} height={h as number} fill={c as string} opacity={c === O ? 0.95 : 0.45} />
      ))}
    </>
  ),
  'llm-apps': (
    <>
      <rect x={4} y={9} width={12} height={4} rx={1.5} fill={B} />
      <rect x={4} y={18} width={12} height={4} rx={1.5} fill={O} />
      <rect x={4} y={27} width={12} height={4} rx={1.5} fill={G} />
      <path d="M17 11 C21 11 20 20 23 20 M17 20 H23 M17 29 C21 29 20 20 23 20" stroke={INK} strokeOpacity={0.45} strokeWidth={1.2} fill="none" />
      <rect x={24} y={12} width={12} height={16} rx={2.5} fill="none" stroke={INK} strokeOpacity={0.7} strokeWidth={1.5} />
    </>
  ),
  agents: (
    <>
      <path d="M30 13 A11 11 0 1 0 31 25" stroke={B} strokeWidth={2} fill="none" strokeLinecap="round" />
      <path d="M26 12.5 L31 12.5 L31 7.5" stroke={B} strokeWidth={2} fill="none" strokeLinecap="round" strokeLinejoin="round" />
      <Dot x={20} y={20} c={O} r={3.2} />
    </>
  ),
  harness: (
    <>
      <rect x={5} y={5} width={30} height={30} rx={4} fill="none" stroke={INK} strokeOpacity={0.55} strokeWidth={1.5} />
      <path d="M24 15 A6.5 6.5 0 1 0 24.5 23" stroke={B} strokeWidth={1.8} fill="none" strokeLinecap="round" />
      <path d="M21.5 14.5 L24.5 14.5 L24.5 11.5" stroke={B} strokeWidth={1.8} fill="none" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M26 29 L28.5 31.5 L33 26" stroke={G} strokeWidth={2} fill="none" strokeLinecap="round" strokeLinejoin="round" />
    </>
  ),
  'kaggle-applied': (
    <>
      <path d="M4 34 H36" stroke={INK} strokeOpacity={0.35} strokeWidth={1.2} />
      <rect x={6} y={20} width={8} height={14} fill={B} opacity={0.45} />
      <rect x={16} y={11} width={8} height={23} fill={O} opacity={0.9} />
      <rect x={26} y={25} width={8} height={9} fill={B} opacity={0.3} />
    </>
  ),
  mlops: (
    <>
      {[8, 17, 26].map((y, i) => (
        <g key={y}>
          <rect x={6} y={y} width={20} height={7} rx={1.5} fill="none" stroke={INK} strokeOpacity={0.55} strokeWidth={1.3} />
          <Dot x={10} y={y + 3.5} c={i === 0 ? G : B} r={1.4} />
        </g>
      ))}
      <path d="M28 20 H35 M32 17 L35 20 L32 23" stroke={O} strokeWidth={1.6} fill="none" strokeLinecap="round" strokeLinejoin="round" />
    </>
  ),
  'paper-repro': (
    <>
      <path d="M9 5 H25 L31 11 V35 H9 Z" fill="none" stroke={INK} strokeOpacity={0.55} strokeWidth={1.3} />
      <path d="M25 5 V11 H31" fill="none" stroke={INK} strokeOpacity={0.55} strokeWidth={1.3} />
      <path d="M13 13 H21 M13 17 H26" stroke={INK} strokeOpacity={0.35} strokeWidth={1.2} />
      <path d="M13 30 L17 25 L21 27 L26 21" stroke={B} strokeWidth={1.5} fill="none" />
      <Dot x={26} y={21} c={O} r={1.8} />
    </>
  ),
};

export const CourseGlyph: React.FC<{ courseId: string; className?: string }> = ({ courseId, className }) => (
  <svg viewBox="0 0 40 40" className={className} aria-hidden="true" focusable="false">
    {GLYPHS[courseId] ?? <circle cx={20} cy={20} r={6} fill={B} />}
  </svg>
);
