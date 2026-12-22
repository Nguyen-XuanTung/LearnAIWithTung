import { describe, expect, it } from 'vitest';
import { readGrayPng } from './png-gray';
import { histogram, rmse, type GrayImage } from '../../src/sims/math/image';
import { bestThreshold } from '../../src/sims/math/xla';
import { DEFAULT_SETTINGS, grayOf, levelsUsed, prepareImage, runTool, shiftKernel, type LabImage, type ToolSettings } from '../../src/features/lab/labMath';

const camera = readGrayPng('public/images/xla/camera.png');
const lab: LabImage = { gray: camera, rgb: null };

function rgbaFrom(width: number, height: number, px: (x: number, y: number) => [number, number, number]): Uint8ClampedArray {
  const out = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) {
      const [r, g, b] = px(x, y);
      out.set([r, g, b, 255], (y * width + x) * 4);
    }
  return out;
}

const at = (img: GrayImage, r: number, c: number) => img.data[r * img.width + c];

describe('lab: preparing an image', () => {
  it('keeps a small gray picture, crops to multiples of 8 and reports no colour', () => {
    const im = prepareImage(rgbaFrom(16, 12, (x, y) => [x * 10 + y, x * 10 + y, x * 10 + y]), 16, 12);
    expect(im.rgb).toBeNull();
    expect([im.gray.width, im.gray.height]).toEqual([16, 8]);
    expect(at(im.gray, 3, 5)).toBe(53);
  });

  it('converts colour with (5.17) and keeps the colour planes', () => {
    const im = prepareImage(rgbaFrom(8, 8, () => [200, 100, 50]), 8, 8);
    expect(grayOf(200, 100, 50)).toBe(124);
    expect(im.gray.data[0]).toBe(124);
    expect(im.rgb?.r[0]).toBe(200);
  });

  it('shrinks the longer side to 256 by area averaging', () => {
    const big = prepareImage(rgbaFrom(600, 400, () => [90, 90, 90]), 600, 400);
    expect(big.gray.width).toBe(256);
    expect(big.gray.height % 8).toBe(0);
    expect(big.gray.height).toBeLessThanOrEqual(171);
    const checker = prepareImage(rgbaFrom(512, 512, (x, y) => ((x + y) % 2 ? [255, 255, 255] : [0, 0, 0])), 512, 512);
    expect([checker.gray.width, checker.gray.height]).toEqual([256, 256]);
    expect(new Set(checker.gray.data)).toEqual(new Set([128]));
  });
});

describe('lab: tools on the camera image', () => {
  const run = (s: ToolSettings) => runTool(lab, s);

  it('every tool returns a byte image of the same size', () => {
    for (const s of Object.values(DEFAULT_SETTINGS)) {
      const res = run(s);
      expect([res.output.width, res.output.height]).toEqual([camera.width, camera.height]);
      const bad = res.output.data.filter((v) => !Number.isInteger(v) || v < 0 || v > 255);
      expect(bad.length, s.tool).toBe(0);
    }
  });

  it('sampling with step 1 and negative twice give the image back', () => {
    expect(rmse(run({ tool: 'sample', step: 1 }).output, camera)).toBe(0);
    const neg = run({ tool: 'negative' }).output;
    expect(rmse(runTool({ gray: neg, rgb: null }, { tool: 'negative' }).output, camera)).toBe(0);
  });

  it('k bits leave at most 2^k levels', () => {
    for (const bits of [1, 2, 3, 5]) expect(levelsUsed(run({ tool: 'quantize', bits }).output)).toBeLessThanOrEqual(2 ** bits);
  });

  it('the automatic threshold is the one of the segmentation lesson', () => {
    const res = run({ tool: 'threshold', t: null });
    const otsu = bestThreshold(histogram(camera.data, 256));
    expect(res.hist?.marker).toBe(otsu);
    expect(res.notes[0].value).toBe(String(otsu));
  });

  it('correlation and convolution move the shift window in opposite directions', () => {
    expect(shiftKernel(1)).toEqual([
      [0, 0, 0],
      [0, 0, 1],
      [0, 0, 0],
    ]);
    const corr = run({ tool: 'kernel', kernel: 'shift', mode: 'corr' }).output;
    const conv = run({ tool: 'kernel', kernel: 'shift', mode: 'conv' }).output;
    for (const [r, c] of [
      [50, 60],
      [120, 100],
      [200, 180],
    ]) {
      expect(at(corr, r, c)).toBe(at(camera, r, c + 6));
      expect(at(conv, r, c)).toBe(at(camera, r, c - 6));
    }
    expect(run({ tool: 'kernel', kernel: 'mean3', mode: 'corr' }).notes[0].value.startsWith('0 ')).toBe(true);
  });

  it('noise is repeatable and the median removes most salt and pepper', () => {
    const s: ToolSettings = { tool: 'noise', noise: 'saltpepper', amount: 0.1, filter: 'median3' };
    const a = run(s);
    const b = run(s);
    expect(rmse(a.output, b.output)).toBe(0);
    expect(rmse(a.output, camera)).toBeLessThan(rmse(a.middle!.img, camera) / 3);
  });

  it('JPEG with a larger quantizer zeroes more coefficients and loses more', () => {
    const fine = run({ tool: 'jpeg', qs: 1 });
    const coarse = run({ tool: 'jpeg', qs: 8 });
    expect(rmse(coarse.output, camera)).toBeGreaterThan(rmse(fine.output, camera));
    expect(parseFloat(coarse.notes[0].value.replace(',', '.'))).toBeGreaterThan(parseFloat(fine.notes[0].value.replace(',', '.')));
  });

  it('a gray picture has R = gray, Y = gray and Cb at 128', () => {
    expect(rmse(run({ tool: 'channels', model: 'rgb', channel: 0 }).output, camera)).toBe(0);
    expect(rmse(run({ tool: 'channels', model: 'ycbcr', channel: 0 }).output, camera)).toBe(0);
    expect(new Set(run({ tool: 'channels', model: 'ycbcr', channel: 1 }).output.data)).toEqual(new Set([128]));
  });
});
