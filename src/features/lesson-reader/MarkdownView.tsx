import React from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { assetPath } from '../../lib/contentLoader';
import { stripVietnameseAccents } from '../../lib/text';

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

interface MarkdownViewProps {
  markdown: string;
}

export const MarkdownView: React.FC<MarkdownViewProps> = ({ markdown }) => {
  return (
    <div className="lesson-prose">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[rehypeKatex]}
        components={{
          h2: ({ children }) => {
            const id = slugifyHeading(children);
            return <h2 id={id}>{children}</h2>;
          },
          h3: ({ children }) => {
            const id = slugifyHeading(children);
            return <h3 id={id}>{children}</h3>;
          },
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
        }}
      >
        {markdown}
      </ReactMarkdown>
    </div>
  );
};

interface RichTextProps {
  text: string;
  inline?: boolean;
  className?: string;
}

/** Render Markdown + KaTeX inside quizzes, exercises, and reference pages. */
export const RichText: React.FC<RichTextProps> = ({ text, inline = false, className = '' }) => {
  const Wrapper = inline ? 'span' : 'div';
  return (
    <Wrapper className={`rich-text ${inline ? 'inline' : 'space-y-2'} ${className}`.trim()}>
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[rehypeKatex]}
        components={{
          p: ({ children }) =>
            inline ? <span>{children}</span> : <p className="m-0 leading-relaxed">{children}</p>,
          pre: ({ children }) => (
            <pre className="my-2 rounded-md bg-[var(--bg-code)] p-3 text-xs text-slate-100 overflow-x-auto leading-relaxed">
              {children}
            </pre>
          ),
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
        }}
      >
        {text}
      </ReactMarkdown>
    </Wrapper>
  );
};
