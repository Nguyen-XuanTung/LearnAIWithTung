/** K-nearest-neighbour helpers for the KNN lesson. Checked against Python in pilot-sims.test.ts. */

export interface LabeledPoint {
  id: string;
  x: number;
  y: number;
  label: string;
}

export interface Neighbour extends LabeledPoint {
  distance: number;
}

export function euclid(ax: number, ay: number, bx: number, by: number): number {
  return Math.hypot(ax - bx, ay - by);
}

/** Points sorted by distance to (qx, qy); ties keep the original order so results are stable. */
export function sortByDistance(points: LabeledPoint[], qx: number, qy: number, yScale = 1): Neighbour[] {
  return points
    .map((p, i) => ({ ...p, distance: euclid(qx, qy * yScale, p.x, p.y * yScale), i }))
    .sort((a, b) => a.distance - b.distance || a.i - b.i)
    .map(({ i: _i, ...rest }) => rest);
}

export interface Vote {
  counts: Record<string, number>;
  /** null when the top labels tie. */
  winner: string | null;
}

export function majorityVote(neighbours: Neighbour[], k: number): Vote {
  const counts: Record<string, number> = {};
  for (const n of neighbours.slice(0, k)) counts[n.label] = (counts[n.label] ?? 0) + 1;
  const ranked = Object.entries(counts).sort((a, b) => b[1] - a[1]);
  if (ranked.length === 0) return { counts, winner: null };
  if (ranked.length > 1 && ranked[0][1] === ranked[1][1]) return { counts, winner: null };
  return { counts, winner: ranked[0][0] };
}

export function predict(points: LabeledPoint[], qx: number, qy: number, k: number): string | null {
  return majorityVote(sortByDistance(points, qx, qy), k).winner;
}

/** Deterministic two-class toy data whose true boundary is a curve, with a few noisy labels. */
export function curvedDataset(n = 60, seed = 3): LabeledPoint[] {
  let s = seed >>> 0;
  const rnd = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
  const pts: LabeledPoint[] = [];
  for (let i = 0; i < n; i++) {
    const x = 0.3 + rnd() * 9.4;
    const y = 0.3 + rnd() * 9.4;
    const boundary = 5 + 2.2 * Math.sin(x / 1.6);
    let label = y > boundary ? 'A' : 'B';
    if (rnd() < 0.1) label = label === 'A' ? 'B' : 'A';
    pts.push({ id: `p${i}`, x, y, label });
  }
  return pts;
}
