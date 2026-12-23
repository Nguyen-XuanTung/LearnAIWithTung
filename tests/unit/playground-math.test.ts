import { describe, expect, it } from 'vitest';
import fixtures from '../fixtures/playground_reference.json';
import {
  computeMatrixTransform,
  computeVectorOps,
  sampleGaussianHistogram,
  simulateGradientDescent1D,
} from '../../src/visualizations/math/foundations';
import {
  computeConfusionMetrics,
  computeKMeansInertia,
  computePca2D,
  computeRocPrCurves,
  entropyImpurity,
  fitLinearRegression1D,
  fitPolynomialRidge1D,
  giniImpurity,
  predictKnn2D,
  predictKnn2DWithNeighbors,
  runDbscan2D,
  runKMeansStep,
  sigmoid,
  solveSvm2D,
} from '../../src/visualizations/math/ml';
import {
  applyBpeMerges,
  computeIoU,
  computeTfIdf,
  conv2dOutputSize,
  conv2dValid,
  geluApprox,
  leakyRelu,
  mlpTwoLayerForward,
  pool2dValid,
  relu,
  scalarBackpropStep,
  scaledDotProductAttention,
  simpleBpeSteps,
  softmax,
  trainCorpusBpe,
} from '../../src/visualizations/math/dl_cv_nlp';

describe('Playground math engines verified against Python fixtures', () => {
  it('matches Python vector dot product and cosine similarity', () => {
    const res = computeVectorOps(3, 1, 1, 3);
    expect(res.dotProduct).toBeCloseTo(fixtures.vectorOps.dotProduct, 6);
    expect(res.cosineSimilarity).toBeCloseTo(fixtures.vectorOps.cosineSimilarity, 6);
  });

  it('computes 2x2 matrix determinant, Gaussian sampling, and 1D GD convergence', () => {
    const mat = computeMatrixTransform(2, 1, 0, 3);
    expect(mat.determinant).toBeCloseTo(6, 6);
    const hist = sampleGaussianHistogram(0, 1, 400, 42);
    expect(Math.abs(hist.sampleMean)).toBeLessThan(0.25);
    const gd = simulateGradientDescent1D(-4, 0.2, 20);
    expect(gd[gd.length - 1].x).toBeCloseTo(2.0, 2);
  });

  it('matches scikit-learn LinearRegression 1D and checks polynomial, logistic, KNN, Tree, KMeans, DBSCAN, PCA', () => {
    const pts = [
      { x: 1, y: 2.1 }, { x: 2, y: 3.8 }, { x: 3, y: 5.2 },
      { x: 4, y: 6.9 }, { x: 5, y: 8.7 }, { x: 6, y: 10.4 },
    ];
    const lr = fitLinearRegression1D(pts);
    expect(lr.w).toBeCloseTo(fixtures.linearRegression.w, 5);
    expect(lr.b).toBeCloseTo(fixtures.linearRegression.b, 5);
    expect(lr.mse).toBeCloseTo(fixtures.linearRegression.mse, 5);

    const poly = fitPolynomialRidge1D(pts, 2, 1e-4);
    expect(poly.trainMse).toBeLessThan(0.05);
    expect(sigmoid(0)).toBeCloseTo(0.5, 6);

    const metrics = computeConfusionMetrics([1, 0, 1, 0], [0.9, 0.2, 0.4, 0.1], 0.5);
    expect(metrics.tp).toBe(1);
    expect(metrics.fn).toBe(1);
    expect(metrics.tn).toBe(2);

    expect(
      predictKnn2D(
        [{ x1: 0, x2: 0, label: 0 }, { x1: 5, x2: 5, label: 1 }],
        0.2,
        0.1,
        1,
      ),
    ).toBe(0);
    expect(giniImpurity([2, 2])).toBeCloseTo(0.5, 6);
    expect(entropyImpurity([2, 2])).toBeCloseTo(1.0, 6);

    const km = runKMeansStep([[0, 0], [0, 1], [5, 5]], [[0, 0.5], [5, 5]]);
    expect(km.assignments).toEqual([0, 0, 1]);

    const db = runDbscan2D([[0, 0], [0.1, 0.1], [0.2, 0.0], [9, 9]], 0.5, 3);
    expect(db[3]).toBe(-1);

    const pca = computePca2D([[-2, -1.4], [-1, -0.9], [0, 0.1], [1, 0.95], [2, 1.4]]);
    expect(pca.explainedVarianceRatio[0]).toBeCloseTo(fixtures.pca2D.explainedVarianceRatio[0], 5);
    expect(pca.explainedVarianceRatio[1]).toBeCloseTo(fixtures.pca2D.explainedVarianceRatio[1], 5);
  });

  it('matches Python softmax, scaled dot-product attention, IoU, and DL/CV/NLP calculations', () => {
    const sm = softmax([1.2, 0.5, -0.5]);
    sm.forEach((v, idx) => expect(v).toBeCloseTo(fixtures.softmax[idx], 6));

    const Q = [[1.0, 0.2], [0.1, 1.0], [0.6, 0.6]];
    const K = [[1.0, 0.1], [0.1, 1.0], [0.7, 0.7]];
    const V = [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]];
    const att = scaledDotProductAttention(Q, K, V);
    att.weights.forEach((row, i) =>
      row.forEach((w, j) => expect(w).toBeCloseTo(fixtures.attention.weights[i][j], 6)),
    );
    att.output.forEach((row, i) =>
      row.forEach((v, j) => expect(v).toBeCloseTo(fixtures.attention.output[i][j], 6)),
    );

    expect(relu(-2)).toBe(0);
    expect(leakyRelu(-2, 0.1)).toBeCloseTo(-0.2, 6);
    expect(geluApprox(0)).toBeCloseTo(0, 6);
    const mlp = mlpTwoLayerForward([1, -0.5], [[1, 0], [0, 1]], [0, 0], [1, 1], 0);
    expect(mlp.yHat).toBeGreaterThan(0.5);
    const bp = scalarBackpropStep(2, 0.5, 0, 5);
    expect(bp.dL_dw).toBeCloseTo(-8, 6);

    expect(conv2dOutputSize(5, 3, 0, 1)).toBe(3);
    expect(conv2dValid([[1, 1, 1], [1, 1, 1], [1, 1, 1]], [[1, 1, 1], [1, 1, 1], [1, 1, 1]])[0][0]).toBe(9);

    const iou = computeIoU({ x1: 30, y1: 30, x2: 130, y2: 130 }, { x1: 55, y1: 55, x2: 155, y2: 155 });
    expect(iou).toBeCloseTo(fixtures.iou, 6);

    const tfidf = computeTfIdf(['hoc may la nen tang ai', 'hoc sau va mang neural']);
    expect(tfidf.vocab).toEqual(fixtures.tfidfVocab);
    // Same numbers as scikit-learn's TfidfVectorizer with its defaults, the rule the NLP lesson teaches.
    tfidf.matrix.forEach((row, i) => row.forEach((v, j) => expect(v).toBeCloseTo(fixtures.tfidfMatrix[i][j], 9)));
    expect(simpleBpeSteps('aab', 1)).toEqual(['aa', 'b', '</w>']);
  });

  it('handles zero-vector guard, unbiased ddof=1 sample std, and gradient descent divergence', () => {
    const zeroVec = computeVectorOps(0, 0, 1, 3);
    expect(zeroVec.isZeroVector).toBe(true);
    expect(zeroVec.cosineSimilarity).toBeNull();
    expect(zeroVec.angleDegrees).toBeNull();

    const hist = sampleGaussianHistogram(2, 1.5, 500, 7);
    expect(Math.abs(hist.sampleMean - 2)).toBeLessThan(0.2);
    expect(Math.abs(hist.sampleStd - 1.5)).toBeLessThan(0.2);

    const div = simulateGradientDescent1D(-4, 1.2, 10);
    expect(div.some((s) => s.diverged)).toBe(true);
    expect(div[div.length - 1].x).toBeLessThanOrEqual(25);
  });

  it('matches scikit-learn SVM (linear + RBF), ROC/PR AUC, DBSCAN, and K-Means inertia monotonicity', () => {
    const svmPts = [
      { x1: 1.0, x2: 1.0, y: -1 as const },
      { x1: 1.4, x2: 2.0, y: -1 as const },
      { x1: 2.0, x2: 1.2, y: -1 as const },
      { x1: 2.3, x2: 2.4, y: -1 as const },
      { x1: 3.6, x2: 3.4, y: 1 as const },
      { x1: 4.0, x2: 4.4, y: 1 as const },
      { x1: 4.4, x2: 3.6, y: 1 as const },
      { x1: 4.8, x2: 4.8, y: 1 as const },
    ];
    const svmLin = solveSvm2D(svmPts, 1.0, 'linear');
    expect(svmLin.accuracy).toBeCloseTo(fixtures.svm2D.linearAcc, 6);
    expect(svmLin.marginWidth).not.toBeNull();
    expect(svmLin.marginWidth!).toBeCloseTo(fixtures.svm2D.linearMarginWidth, 2);
    expect(svmLin.supportVectorIndices.length).toBeGreaterThanOrEqual(2);

    const svmRbf = solveSvm2D(svmPts, 1.0, 'rbf', 0.5);
    expect(svmRbf.accuracy).toBeCloseTo(fixtures.svm2D.rbfAcc, 6);

    const yTrue = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0];
    const yProb = [0.92, 0.78, 0.56, 0.34, 0.71, 0.48, 0.42, 0.29, 0.15, 0.08];
    const curves = computeRocPrCurves(yTrue, yProb);
    expect(curves.rocAuc).toBeCloseTo(fixtures.rocPr.rocAuc, 6);
    expect(curves.prAuc).toBeCloseTo(fixtures.rocPr.prAuc, 6);

    const knn = predictKnn2DWithNeighbors(
      [
        { x1: 0, x2: 0, label: 0 },
        { x1: 0.2, x2: 0.1, label: 0 },
        { x1: 5, x2: 5, label: 1 },
      ],
      0.1,
      0.1,
      2,
    );
    expect(knn.label).toBe(0);
    expect(knn.neighbors).toHaveLength(2);

    const kmPts: [number, number][] = [[0, 0], [0, 2], [4, 4], [4, 6]];
    const initCentroids: [number, number][] = [[0, 0.5], [4, 4.5]];
    const initInertia = computeKMeansInertia(kmPts, initCentroids).inertia;
    const step1 = runKMeansStep(kmPts, initCentroids);
    expect(step1.inertia).toBeLessThanOrEqual(initInertia);

    const dbPts: [number, number][] = [
      [1.0, 1.0], [1.2, 1.3], [1.5, 1.1], [1.3, 1.6],
      [4.0, 4.0], [4.3, 4.2], [4.1, 4.5], [2.6, 4.8],
    ];
    expect(runDbscan2D(dbPts, 0.6, 3)).toEqual(fixtures.dbscanLabels);
  });

  it('matches PyTorch Conv2d/Pooling, handles invalid conv bounds, and verifies Corpus BPE + empty TF-IDF', () => {
    const img5 = [
      [1, 2, 0, 1, 3],
      [0, 1, 2, 2, 1],
      [3, 1, 1, 0, 2],
      [2, 0, 1, 3, 1],
      [1, 2, 2, 1, 0],
    ];
    const sobelV = [
      [1, 0, -1],
      [2, 0, -2],
      [1, 0, -1],
    ];
    const convOut = conv2dValid(img5, sobelV);
    expect(convOut).toEqual(fixtures.conv2dSobelV);
    expect(pool2dValid(convOut, 2, 2, 'max')[0][0]).toBeCloseTo(fixtures.maxPool2d, 6);
    expect(pool2dValid(convOut, 2, 2, 'avg')[0][0]).toBeCloseTo(fixtures.avgPool2d, 6);

    expect(conv2dOutputSize(2, 3, 0, 1)).toBe(0);
    expect(conv2dOutputSize(5, 3, 0, 0)).toBe(0);

    const corpus = { low: 5, lower: 2, newest: 6, widest: 3, lowest: 4 };
    const merges = trainCorpusBpe(corpus, 5);
    expect(merges).toEqual(fixtures.bpeMerges5);
    expect(applyBpeMerges('lowest', merges)).toEqual(['low', 'est</w>']);

    const emptyTfIdf = computeTfIdf(['   ', '']);
    expect(emptyTfIdf.vocab).toEqual([]);
    expect(emptyTfIdf.matrix).toEqual([[], []]);
  });
});
