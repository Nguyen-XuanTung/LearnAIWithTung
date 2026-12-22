import { describe, expect, it } from 'vitest';
import { parseFigureSpec } from '../../src/features/lesson-reader/figureSpec';

describe('```figure block parser', () => {
  it('reads items, captions and flags', () => {
    const spec = parseFigureSpec(
      ['cols: 2', '/images/fig/ml/a.png | K = 1 | pixelated', '/images/fig/ml/b.png | K = 15', 'caption: So hai ranh giới.'].join('\n'),
    );
    expect(spec.cols).toBe(2);
    expect(spec.items.map((i) => i.caption)).toEqual(['K = 1', 'K = 15']);
    expect(spec.items[0].pixelated).toBe(true);
    expect(spec.caption).toBe('So hai ranh giới.');
  });

  it('shows at most two columns on phones unless the lesson asks for one', () => {
    const three = ['/images/a.png | a', '/images/b.png | b', '/images/c.png | c'].join('\n');
    expect(parseFigureSpec(three).phoneCols).toBe(2);
    expect(parseFigureSpec(`cols: 3\nphone: 1\n${three}`).phoneCols).toBe(1);
    expect(parseFigureSpec('/images/a.png | a').phoneCols).toBe(1);
  });

  it('ignores lines that are not images under /images/', () => {
    const spec = parseFigureSpec('https://example.com/x.png | ngoài\n/images/ok.png | ok');
    expect(spec.items.map((i) => i.src)).toEqual(['/images/ok.png']);
  });

  it('gives a lone image without its own caption the block caption as alt text', () => {
    const spec = parseFigureSpec('/images/fig/ml/knn-vote.png\ncaption: Ba láng giềng gần nhất bỏ phiếu.');
    expect(spec.items[0].caption).toBe('');
    expect(spec.items[0].alt).toBe('Ba láng giềng gần nhất bỏ phiếu.');
    expect(parseFigureSpec('/images/a.png | a').items[0].alt).toBe('a');
  });
});
