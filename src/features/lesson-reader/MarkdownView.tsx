import React, { createContext, useContext, useEffect, useRef } from 'react';
import ReactMarkdown, { type Components } from 'react-markdown';
import { Link } from 'react-router-dom';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { assetPath } from '../../lib/contentLoader';
import { stripVietnameseAccents } from '../../lib/text';
import { CodeBlock } from '../../components/code/CodeBlock';
import { SimBlock } from '../../sims/SimBlock';
import { PlaygroundHost } from '../../visualizations/PlaygroundHost';
import { DiagramBlock } from './Diagrams';
import { FigureBlock } from './FigureBlock';
import { MatrixBlock } from './MatrixBlock';
import { isDiagramKind } from './diagramSpec';
import { useImageSize } from './imageSizes';
import type { VerifiedExamplePayload } from '../../types/curriculum';

/*
 * Callouts: "> [!solution] Lời giải", "> [!hint] Gợi ý", "> [!deep] Đào sâu: ..." and
 * "> [!book]" fold away, "> [!note]", "> [!warn]" and "> [!sources]" are boxes. A folded book
 * note shows the first textbook page it cites, so the reader knows what it is about without
 * opening it; the details of misprints stay out of the main line of the lesson.
 */

interface MdNode {
  type: string;
  value?: string;
  children?: MdNode[];
  data?: { hName?: string; hProperties?: Record<string, unknown> };
}

const CALLOUT_RE = /^\[!(solution|hint|book|note|deep|warn|sources)\][ \t]*([^\n]*)\n?/;
const CALLOUT_DEFAULT_TITLE: Record<string, string> = {
  solution: 'Lời giải',
  hint: 'Gợi ý',
  book: 'Đối chiếu giáo trình',
  note: 'Ghi chú',
  deep: 'Đào sâu',
  warn: 'Cần lưu ý',
  sources: 'Nguồn tham khảo',
};
const FOLDED_CALLOUTS = new Set(['solution', 'hint', 'deep', 'book']);

function plainText(node: MdNode): string {
  if (typeof node.value === 'string') return node.value;
  return (node.children ?? []).map(plainText).join('');
}

/** "tr.79" or "tr.224-229" from the first page reference in a book note. */
export function firstPageRef(text: string): string | null {
  const m = /\btr\.\s?(\d+(?:\s?-\s?\d+)?)/.exec(text);
  return m ? `tr.${m[1].replace(/\s/g, '')}` : null;
}

function transformCallout(node: MdNode): void {
  const first = node.children?.[0];
  const firstText = first?.type === 'paragraph' ? first.children?.[0] : undefined;
  if (!first || !firstText || firstText.type !== 'text' || !firstText.value) return;
  const match = CALLOUT_RE.exec(firstText.value);
  if (!match) return;
  const kind = match[1];
  let title = match[2].trim() || CALLOUT_DEFAULT_TITLE[kind];
  if (kind === 'book' && title === CALLOUT_DEFAULT_TITLE.book) {
    const page = firstPageRef(plainText(node));
    if (page) title = `${title}, ${page}`;
  }
  firstText.value = firstText.value.slice(match[0].length);
  if (!firstText.value) first.children!.shift();
  if (first.children!.length === 0) node.children!.shift();

  const folded = FOLDED_CALLOUTS.has(kind);
  const titleNode: MdNode = {
    type: 'calloutTitle',
    data: {
      hName: folded ? 'summary' : 'span',
      hProperties: folded ? {} : { className: ['callout-title'] },
    },
    children: [{ type: 'text', value: title }],
  };

  if (folded) {
    node.data = { hName: 'details', hProperties: { className: kind === 'solution' ? ['solution'] : ['solution', kind] } };
    node.children = [
      titleNode,
      {
        type: 'calloutBody',
        data: { hName: 'div', hProperties: { className: ['solution-body'] } },
        children: node.children ?? [],
      },
    ];
  } else {
    node.data = { hName: 'aside', hProperties: { className: ['callout', `callout-${kind}`] } };
    node.children = [titleNode, ...(node.children ?? [])];
  }
}

function walk(node: MdNode): void {
  if (node.type === 'blockquote') transformCallout(node);
  node.children?.forEach(walk);
}

function remarkCallouts() {
  return (tree: MdNode) => walk(tree);
}

/* ---------- Keep inline math and its trailing punctuation on one line ---------- */

interface HastNode {
  type: string;
  tagName?: string;
  value?: string;
  properties?: { className?: unknown };
  children?: HastNode[];
}

/** Text right after a formula that must stay on its line: punctuation and closing quotes. */
const TRAILING_PUNCT_RE = /^[.,;:!?)\]"\u201d]+/;

function isInlineKatex(node: HastNode | undefined): boolean {
  const cls = node?.type === 'element' ? node.properties?.className : undefined;
  return Array.isArray(cls) && cls.includes('katex');
}

/** Text right before a formula that must stay with it: opening brackets and quotes. */
const LEADING_PUNCT_RE = /[(["\u201c]+$/;

function glueMathPunctuation(node: HastNode): void {
  const kids = node.children;
  if (!kids) return;
  for (let i = 0; i < kids.length; i++) {
    if (!isInlineKatex(kids[i])) {
      glueMathPunctuation(kids[i]);
      continue;
    }
    const prev = kids[i - 1];
    const next = kids[i + 1];
    const lead = prev?.type === 'text' && prev.value ? LEADING_PUNCT_RE.exec(prev.value) : null;
    const trail = next?.type === 'text' && next.value ? TRAILING_PUNCT_RE.exec(next.value) : null;
    if (!lead && !trail) continue;
    const children: HastNode[] = [kids[i]];
    if (lead && prev?.value) {
      children.unshift({ type: 'text', value: lead[0] });
      prev.value = prev.value.slice(0, -lead[0].length);
    }
    if (trail && next?.value) {
      children.push({ type: 'text', value: trail[0] });
      next.value = next.value.slice(trail[0].length);
    }
    kids[i] = { type: 'element', tagName: 'span', properties: { className: ['math-glue'] }, children };
    if (trail && next && !next.value) kids.splice(i + 1, 1);
    if (lead && prev && !prev.value) {
      kids.splice(i - 1, 1);
      i--;
    }
  }
}

/** Without this a period can wrap alone onto the next line after a formula. */
function rehypeMathGlue() {
  return (tree: HastNode) => glueMathPunctuation(tree);
}

/* ---------- Helpers ---------- */

const REMARK_PLUGINS = [remarkGfm, remarkMath, remarkCallouts];
const REHYPE_PLUGINS = [rehypeKatex, rehypeMathGlue];

/** The verified example of the lesson being read, for ```snippet blocks. */
export const LessonExampleContext = createContext<VerifiedExamplePayload | null>(null);

function slugifyHeading(children: React.ReactNode): string {
  const text = extractText(children);
  return stripVietnameseAccents(text)
    .replace(/[^a-z0-9-]+/g, '-')
    .replace(/^-|-$/g, '');
}

function extractText(node: React.ReactNode): string {
  if (typeof node === 'string' || typeof node === 'number') return String(node);
  if (Array.isArray(node)) return node.map(extractText).join('');
  if (React.isValidElement<{ children?: React.ReactNode }>(node)) {
    return extractText(node.props.children);
  }
  return '';
}

function resolveMarkdownAssetSrc(src: string | undefined): string | undefined {
  if (!src) return src;
  if (/^(https?:|data:|blob:)/i.test(src)) return src;
  if (/^\/?(diagrams|downloads|images)\//i.test(src)) return assetPath(src);
  return src;
}

/** A plain markdown image, shown as a figure with its title as caption and its size reserved. */
const MarkdownImage: React.FC<{ src?: string; alt?: string | null; title?: string | null }> = ({ src, alt, title }) => {
  const size = useImageSize(src);
  return (
    <figure>
      <img src={resolveMarkdownAssetSrc(src)} alt={alt ?? ''} loading="lazy" {...size} />
      {title && <figcaption>{title}</figcaption>}
    </figure>
  );
};

/** Lessons link to each other as "/#/lesson/id"; route them so the GitHub Pages base path is kept. */
function internalRoute(href: string | undefined): string | null {
  const m = href ? /^\/?#(\/.*)$/.exec(href) : null;
  return m ? m[1] : null;
}

const SnippetBlock: React.FC<{ snippetKey: string }> = ({ snippetKey }) => {
  const example = useContext(LessonExampleContext);
  const snippet = example?.snippets.find((s) => s.key === snippetKey);
  if (!example || !snippet) {
    return <p className="text-sm text-[var(--text-muted)]">Không tìm thấy đoạn code {snippetKey}.</p>;
  }
  return (
    <CodeBlock
      code={snippet.code}
      language="python"
      title={`${example.fileName} · ${snippet.title}`}
      className="my-5"
      // Long snippets open on their first lines so the lesson stays short on phones. The
      // image-processing course keeps the full listings the owner accepted.
      collapseAfterLines={example.course === 'image-processing' ? undefined : SNIPPET_PREVIEW_LINES}
    />
  );
};

/** Lines a snippet shows before "Xem toàn bộ N dòng" outside the image-processing course. */
export const SNIPPET_PREVIEW_LINES = 14;

/** One block per line, so a long line wraps on phones with a hanging indent instead of scrolling sideways. */
/**
 * A line laid out in columns (values separated by two or more spaces), printed as an array, or
 * holding a row of five or more numbers keeps its exact layout and the block scrolls sideways:
 * wrapping such a row would make one row of pixels look like two. A line of prose wraps with a
 * hanging indent.
 */
export function isFixedOutputLine(line: string): boolean {
  return /\S {2,}\S/.test(line) || /^\s*\[/.test(line) || /(?:-?\d+(?:\.\d+)?[ ,;]+){4,}-?\d/.test(line);
}

const OutputBlock: React.FC<{ text: string }> = ({ text }) => (
  <div className="output-block">
    <div className="output-label">Kết quả khi chạy file ví dụ</div>
    <pre>
      {text.replace(/\n+$/, '').split('\n').map((line, i) => (
        <span key={i} className={isFixedOutputLine(line) ? 'output-line output-line-fixed' : 'output-line'}>
          {line || ' '}
        </span>
      ))}
    </pre>
  </div>
);

const SCROLLABLE = '.table-wrap, .katex-display, .mx-item, .output-block pre';

/**
 * Marks every block in the lesson that scrolls sideways with data-overflow (left, right, both) so CSS
 * can fade the edge that hides content, and makes it reachable by keyboard.
 */
function useScrollHints(root: React.RefObject<HTMLDivElement | null>, deps: unknown) {
  useEffect(() => {
    const el = root.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const blocks = Array.from(el.querySelectorAll<HTMLElement>(SCROLLABLE));
    const update = (b: HTMLElement) => {
      const max = b.scrollWidth - b.clientWidth;
      if (max <= 2) {
        b.removeAttribute('data-overflow');
        b.removeAttribute('tabindex');
        return;
      }
      const left = b.scrollLeft > 2;
      const right = b.scrollLeft < max - 2;
      b.setAttribute('data-overflow', left && right ? 'both' : left ? 'left' : right ? 'right' : 'none');
      b.setAttribute('tabindex', '0');
    };
    const onScroll = (e: Event) => update(e.currentTarget as HTMLElement);
    const ro = new ResizeObserver((entries) => entries.forEach((entry) => update(entry.target as HTMLElement)));
    for (const b of blocks) {
      update(b);
      b.addEventListener('scroll', onScroll, { passive: true });
      ro.observe(b);
    }
    return () => {
      ro.disconnect();
      for (const b of blocks) b.removeEventListener('scroll', onScroll);
    };
  }, [root, deps]);
}

function renderMarkdownPre(children: React.ReactNode, className = 'my-4') {
  if (React.isValidElement<{ className?: string; children?: React.ReactNode }>(children)) {
    const codeClass = children.props.className ?? '';
    const match = /language-([a-z0-9_-]+)/i.exec(codeClass);
    const language = match ? match[1].toLowerCase() : 'text';
    const rawCode = extractText(children.props.children).replace(/\n$/, '');
    if (language === 'sim') return <SimBlock spec={rawCode.trim()} />;
    if (language === 'playground')
      return (
        <div className="wide sim-legacy">
          <PlaygroundHost playgroundId={rawCode.trim()} />
        </div>
      );
    if (language === 'snippet') return <SnippetBlock snippetKey={rawCode.trim()} />;
    if (language === 'output') return <OutputBlock text={rawCode} />;
    if (language === 'figure') return <FigureBlock source={rawCode} />;
    if (language === 'matrix') return <MatrixBlock source={rawCode} />;
    if (isDiagramKind(language)) return <DiagramBlock kind={language} source={rawCode} />;
    return (
      <CodeBlock
        code={rawCode}
        language={language}
        title={language === 'python' || language === 'py' ? 'Python' : language === 'text' ? 'Văn bản' : language.toUpperCase()}
        className={className}
      />
    );
  }
  return (
    <pre className="my-3 rounded-lg bg-[var(--bg-code)] p-3.5 text-xs sm:text-sm text-slate-100 overflow-x-auto leading-relaxed">
      {children}
    </pre>
  );
}

const MARKDOWN_COMPONENTS: Components = {
  h2: ({ children }) => <h2 id={slugifyHeading(children)}>{children}</h2>,
  h3: ({ children }) => <h3 id={slugifyHeading(children)}>{children}</h3>,
  pre: ({ children }) => renderMarkdownPre(children, 'my-5'),
  table: ({ children }) => (
    <div className="table-wrap">
      <table>{children}</table>
    </div>
  ),
  p: ({ node, children }) => {
    // A paragraph holding only an image becomes a figure (react-markdown puts images inside <p>).
    const only = node?.children?.length === 1 ? node.children[0] : null;
    if (only && only.type === 'element' && only.tagName === 'img') return <>{children}</>;
    return <p>{children}</p>;
  },
  img: ({ src, alt, title }) => <MarkdownImage src={typeof src === 'string' ? src : undefined} alt={alt} title={title} />,
  a: ({ href, children }) => {
    const route = internalRoute(href);
    if (route) return <Link to={route}>{children}</Link>;
    const isExternal = href?.startsWith('http://') || href?.startsWith('https://');
    return (
      <a href={href} target={isExternal ? '_blank' : undefined} rel={isExternal ? 'noopener noreferrer' : undefined}>
        {children}
      </a>
    );
  },
};

const RICH_TEXT_SHARED_COMPONENTS: Pick<Components, 'pre' | 'code' | 'a'> = {
  pre: ({ children }) => renderMarkdownPre(children, 'my-2'),
  code: ({ className: codeClass, children }) => {
    const isBlock = Boolean(codeClass && codeClass.startsWith('language-'));
    if (isBlock) {
      return <code className={codeClass}>{children}</code>;
    }
    return <code className="rounded bg-[var(--bg-subtle)] px-1 py-0.5 text-[0.88em] font-mono">{children}</code>;
  },
  a: ({ href, children }) => {
    const route = internalRoute(href);
    if (route) {
      return (
        <Link to={route} className="text-[var(--accent)] underline decoration-1 underline-offset-2">
          {children}
        </Link>
      );
    }
    const isExternal = href?.startsWith('http://') || href?.startsWith('https://');
    return (
      <a
        href={href}
        target={isExternal ? '_blank' : undefined}
        rel={isExternal ? 'noopener noreferrer' : undefined}
        className="text-[var(--accent)] underline decoration-1 underline-offset-2"
      >
        {children}
      </a>
    );
  },
};

const RICH_TEXT_INLINE_COMPONENTS: Components = {
  p: ({ children }) => <span>{children}</span>,
  ...RICH_TEXT_SHARED_COMPONENTS,
};

const RICH_TEXT_BLOCK_COMPONENTS: Components = {
  p: ({ children }) => <p className="m-0 leading-relaxed">{children}</p>,
  ...RICH_TEXT_SHARED_COMPONENTS,
};

interface MarkdownViewProps {
  markdown: string;
  className?: string;
}

export const MarkdownView: React.FC<MarkdownViewProps> = React.memo(({ markdown, className = '' }) => {
  const ref = useRef<HTMLDivElement>(null);
  useScrollHints(ref, markdown);
  return (
    <div ref={ref} className={`lesson-prose ${className}`.trim()}>
      <ReactMarkdown remarkPlugins={REMARK_PLUGINS} rehypePlugins={REHYPE_PLUGINS} components={MARKDOWN_COMPONENTS}>
        {markdown}
      </ReactMarkdown>
    </div>
  );
});
MarkdownView.displayName = 'MarkdownView';

interface RichTextProps {
  text: string;
  inline?: boolean;
  className?: string;
}

/** Render Markdown + KaTeX inside quizzes, exercises, and reference pages. */
export const RichText: React.FC<RichTextProps> = React.memo(({ text, inline = false, className = '' }) => {
  const Wrapper = inline ? 'span' : 'div';
  return (
    <Wrapper className={`rich-text ${inline ? 'inline' : 'space-y-2'} ${className}`.trim()}>
      <ReactMarkdown
        remarkPlugins={REMARK_PLUGINS}
        rehypePlugins={REHYPE_PLUGINS}
        components={inline ? RICH_TEXT_INLINE_COMPONENTS : RICH_TEXT_BLOCK_COMPONENTS}
      >
        {text}
      </ReactMarkdown>
    </Wrapper>
  );
});
RichText.displayName = 'RichText';
