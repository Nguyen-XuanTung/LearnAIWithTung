import React from 'react';
import ReactMarkdown, { type Components } from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { assetPath } from '../../lib/contentLoader';
import { stripVietnameseAccents } from '../../lib/text';
import { CodeBlock } from '../../components/code/CodeBlock';

const REMARK_PLUGINS = [remarkGfm, remarkMath];
const REHYPE_PLUGINS = [rehypeKatex];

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
  if (/^\/?(diagrams|downloads)\//i.test(src)) {
    return assetPath(src);
  }
  return src;
}

function renderMarkdownPre(children: React.ReactNode, className = 'my-4') {
  if (React.isValidElement<{ className?: string; children?: React.ReactNode }>(children)) {
    const codeClass = children.props.className ?? '';
    const match = /language-([a-z0-9_-]+)/i.exec(codeClass);
    const language = match ? match[1].toLowerCase() : 'text';
    const rawCode = extractText(children.props.children).replace(/\n$/, '');
    return (
      <CodeBlock
        code={rawCode}
        language={language}
        title={language === 'python' || language === 'py' ? 'Python' : language.toUpperCase()}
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
  h2: ({ children }) => {
    const id = slugifyHeading(children);
    return <h2 id={id}>{children}</h2>;
  },
  h3: ({ children }) => {
    const id = slugifyHeading(children);
    return <h3 id={id}>{children}</h3>;
  },
  pre: ({ children }) => renderMarkdownPre(children, 'my-4'),
  img: ({ src, alt }) => (
    <img
      src={resolveMarkdownAssetSrc(src)}
      alt={alt ?? ''}
      loading="lazy"
      className="mx-auto my-4 max-h-96 w-auto max-w-full h-auto rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-3"
    />
  ),
  a: ({ href, children }) => {
    const isExternal = href?.startsWith('http://') || href?.startsWith('https://');
    return (
      <a
        href={href}
        target={isExternal ? '_blank' : undefined}
        rel={isExternal ? 'noopener noreferrer' : undefined}
        className="text-[var(--accent)] underline decoration-1 underline-offset-2 hover:opacity-80"
      >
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
    return (
      <code className="rounded bg-[var(--bg-subtle)] px-1 py-0.5 text-[0.88em] font-mono">
        {children}
      </code>
    );
  },
  a: ({ href, children }) => {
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
}

export const MarkdownView: React.FC<MarkdownViewProps> = React.memo(({ markdown }) => {
  return (
    <div className="lesson-prose">
      <ReactMarkdown
        remarkPlugins={REMARK_PLUGINS}
        rehypePlugins={REHYPE_PLUGINS}
        components={MARKDOWN_COMPONENTS}
      >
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
