/**
 * The two tiny networks of the backpropagation lesson, computed exactly as on paper.
 * Checked against torch.autograd in pilot-sims.test.ts.
 */

export interface LinearStep {
  yHat: number;
  loss: number;
  dLdyHat: number;
  dLdw: number;
  dLdb: number;
}

/** yHat = w*x + b, L = (yHat - y)^2 */
export function linearStep(x: number, y: number, w: number, b: number): LinearStep {
  const yHat = w * x + b;
  const loss = (yHat - y) ** 2;
  const dLdyHat = 2 * (yHat - y);
  return { yHat, loss, dLdyHat, dLdw: dLdyHat * x, dLdb: dLdyHat };
}

export interface TwoLayerStep {
  z: number;
  h: number;
  yHat: number;
  loss: number;
  dLdyHat: number;
  dLdw2: number;
  dLdh: number;
  /** ReLU derivative at z: 1 if z > 0, else 0. */
  reluGate: number;
  dLdz: number;
  dLdw1: number;
}

/** z = w1*x, h = ReLU(z), yHat = w2*h, L = (yHat - y)^2 */
export function twoLayerStep(x: number, y: number, w1: number, w2: number): TwoLayerStep {
  const z = w1 * x;
  const h = Math.max(0, z);
  const yHat = w2 * h;
  const loss = (yHat - y) ** 2;
  const dLdyHat = 2 * (yHat - y);
  // "+ 0" turns -0 into 0 so a closed ReLU gate shows a clean 0 on screen.
  const dLdw2 = dLdyHat * h + 0;
  const dLdh = dLdyHat * w2;
  const reluGate = z > 0 ? 1 : 0;
  const dLdz = reluGate ? dLdh : 0;
  const dLdw1 = dLdz * x + 0;
  return { z, h, yHat, loss, dLdyHat, dLdw2, dLdh, reluGate, dLdz, dLdw1 };
}

/** Plain gradient descent on the two-layer network; returns the loss after each step. */
export function trainTwoLayer(x: number, y: number, w1: number, w2: number, lr: number, steps: number) {
  const history: { w1: number; w2: number; loss: number }[] = [];
  let a = w1;
  let b = w2;
  for (let i = 0; i <= steps; i++) {
    const s = twoLayerStep(x, y, a, b);
    history.push({ w1: a, w2: b, loss: s.loss });
    a -= lr * s.dLdw1;
    b -= lr * s.dLdw2;
  }
  return history;
}
