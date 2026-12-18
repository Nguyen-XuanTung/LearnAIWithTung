import { readFileSync } from 'node:fs';
import { inflateSync } from 'node:zlib';
import type { GrayImage } from '../../src/sims/math/image';

/** Minimal decoder for 8-bit grayscale, non-interlaced PNG files (the lesson images under public/images/xla). */
export function readGrayPng(path: string): GrayImage {
  const buf = readFileSync(path);
  let pos = 8;
  let width = 0;
  let height = 0;
  const idat: Buffer[] = [];
  while (pos < buf.length) {
    const len = buf.readUInt32BE(pos);
    const type = buf.toString('ascii', pos + 4, pos + 8);
    const body = buf.subarray(pos + 8, pos + 8 + len);
    if (type === 'IHDR') {
      width = body.readUInt32BE(0);
      height = body.readUInt32BE(4);
      if (body[8] !== 8 || body[9] !== 0 || body[12] !== 0) throw new Error('only 8-bit gray, non-interlaced');
    } else if (type === 'IDAT') idat.push(body);
    else if (type === 'IEND') break;
    pos += 12 + len;
  }
  const raw = inflateSync(Buffer.concat(idat));
  const data = new Float64Array(width * height);
  const prev = new Uint8Array(width);
  const cur = new Uint8Array(width);
  for (let r = 0; r < height; r++) {
    const filter = raw[r * (width + 1)];
    for (let c = 0; c < width; c++) {
      const x = raw[r * (width + 1) + 1 + c];
      const a = c > 0 ? cur[c - 1] : 0;
      const b = prev[c];
      const d = c > 0 ? prev[c - 1] : 0;
      let v = x;
      if (filter === 1) v = x + a;
      else if (filter === 2) v = x + b;
      else if (filter === 3) v = x + ((a + b) >> 1);
      else if (filter === 4) {
        const p = a + b - d;
        const pa = Math.abs(p - a);
        const pb = Math.abs(p - b);
        const pc = Math.abs(p - d);
        v = x + (pa <= pb && pa <= pc ? a : pb <= pc ? b : d);
      }
      cur[c] = v & 255;
      data[r * width + c] = cur[c];
    }
    prev.set(cur);
  }
  return { width, height, data };
}
