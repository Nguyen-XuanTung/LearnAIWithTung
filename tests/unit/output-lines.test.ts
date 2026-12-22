import { describe, expect, it } from 'vitest';
import { isFixedOutputLine } from '../../src/features/lesson-reader/MarkdownView';

describe('isFixedOutputLine', () => {
  it('keeps columns, arrays and rows of numbers on one line', () => {
    expect(isFixedOutputLine('bước  1: 256 x 256 = 65536 mẫu')).toBe(true);
    expect(isFixedOutputLine('hàng gốc:       [0, 255, 0, 255]')).toBe(true);
    expect(isFixedOutputLine('[[ 10  20  30]')).toBe(true);
    expect(isFixedOutputLine('trung vị 3 x 3: 0 0 0 0 255 255 255 255 0 0 0 0')).toBe(true);
    expect(isFixedOutputLine('điểm giữa 3 x 3: 0 0 0 127.5 127.5 255')).toBe(true);
  });

  it('lets sentences wrap', () => {
    expect(isFixedOutputLine('  bằng 255: 5 cột, khác 0: 5 cột, khe đen: 11/11, cao 255: 60 hàng')).toBe(false);
    expect(isFixedOutputLine('Gaussian σ = 20: ảnh nhiễu 20.08')).toBe(false);
    expect(isFixedOutputLine('bằng 3 f: True')).toBe(false);
  });
});
