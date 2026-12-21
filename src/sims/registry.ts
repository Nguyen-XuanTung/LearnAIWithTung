import { lazy, type ComponentType, type LazyExoticComponent } from 'react';

export interface SimProps {
  /** Options written after the sim id in the lesson, e.g. ```sim window-grid kernel=mean```. */
  params: Record<string, string | true>;
}

type SimComponent = LazyExoticComponent<ComponentType<SimProps>>;

/** Every ```sim id``` used in a lesson must be listed here (checked in tests/unit/sim-registry.test.ts). */
export const SIM_REGISTRY: Record<string, SimComponent> = {
  'window-grid': lazy(() => import('./WindowGrid')),
  'image-window': lazy(() => import('./ImageWindow')),
  'histogram-eq': lazy(() => import('./HistogramEq')),
  'filter-window': lazy(() => import('./FilterWindow')),
  'noise-lab': lazy(() => import('./NoiseLab')),
  'knn-explorer': lazy(() => import('./KnnExplorer')),
  'knn-regions': lazy(() => import('./KnnRegions')),
  'backprop-stepper': lazy(() => import('./BackpropStepper')),
  'quantize-sample': lazy(() => import('./QuantizeSample')),
  aliasing: lazy(() => import('./Aliasing')),
  'point-transform': lazy(() => import('./PointTransform')),
  'morph-grid': lazy(() => import('./MorphGrid')),
  'dft-1d': lazy(() => import('./Dft1d')),
  'spectrum-2d': lazy(() => import('./Spectrum2d')),
  'freq-filter': lazy(() => import('./FreqFilter')),
  wiener: lazy(() => import('./WienerSim')),
  'color-space': lazy(() => import('./ColorSpace')),
  'edge-detect': lazy(() => import('./EdgeDetect')),
  'threshold-seg': lazy(() => import('./ThresholdSeg')),
  huffman: lazy(() => import('./CodingLab')),
  'dct-block': lazy(() => import('./DctBlock')),
  tokenizer: lazy(() => import('./Tokenizer')),
  'next-token': lazy(() => import('./NextToken')),
  'vector-sim': lazy(() => import('./VectorSim')),
  attention: lazy(() => import('./AttentionSim')),
  'context-window': lazy(() => import('./ContextWindow')),
  'rag-pipeline': lazy(() => import('./RagPipeline')),
  'tool-call': lazy(() => import('./ToolCallSim')),
  'agent-loop': lazy(() => import('./AgentLoop')),
  'harness-debugger': lazy(() => import('./HarnessDebugger')),
  'retry-strategies': lazy(() => import('./RetrySim')),
};

export function parseSimSpec(spec: string): { id: string; params: Record<string, string | true> } {
  const [id = '', ...rest] = spec.trim().split(/\s+/);
  const params: Record<string, string | true> = {};
  for (const token of rest) {
    const eq = token.indexOf('=');
    if (eq > 0) params[token.slice(0, eq)] = token.slice(eq + 1);
    else params[token] = true;
  }
  return { id, params };
}
