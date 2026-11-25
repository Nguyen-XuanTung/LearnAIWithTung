import React from 'react';
import {
  ActivationExplorerLab,
  AttentionHeatmapLab,
  BackpropStepperLab,
  BboxIouNmsLab,
  BpeTokenizerLab,
  ConvPoolingLab,
  ImageFilterEdgeLab,
  MlpForwardPassLab,
  TfIdfExplorerLab,
} from './DL_CV_NLP_Playgrounds';
import {
  GradientDescent1DLab,
  MatrixTransformationLab,
  ProbabilitySamplingLab,
  VectorDotProductLab,
} from './FoundationsPlaygrounds';
import {
  BaggingVarianceLab,
  ConfusionMatrixMetricsLab,
  DbscanExplorerLab,
  DecisionTreeSplitLab,
  KMeansStepperLab,
  KnnBoundaryLab,
  LinearRegressionLab,
  LogisticThresholdLab,
  PcaProjectionLab,
  PolynomialOverfittingLab,
  RocPrExplorerLab,
  SvmMarginKernelLab,
} from './MLPlaygrounds';

interface PlaygroundSwitchProps {
  playgroundId: string;
}

const PlaygroundSwitch: React.FC<PlaygroundSwitchProps> = ({ playgroundId }) => {
  switch (playgroundId) {
    case 'vector-dot-product':
      return <VectorDotProductLab />;
    case 'matrix-transformation':
      return <MatrixTransformationLab />;
    case 'probability-sampling':
      return <ProbabilitySamplingLab />;
    case 'gradient-descent-1d2d':
      return <GradientDescent1DLab />;
    case 'linear-regression':
      return <LinearRegressionLab />;
    case 'polynomial-overfitting':
      return <PolynomialOverfittingLab />;
    case 'logistic-threshold':
      return <LogisticThresholdLab />;
    case 'knn-boundary':
      return <KnnBoundaryLab />;
    case 'decision-tree-split':
      return <DecisionTreeSplitLab />;
    case 'bagging-variance':
      return <BaggingVarianceLab />;
    case 'svm-margin-kernel':
      return <SvmMarginKernelLab />;
    case 'confusion-matrix-metrics':
      return <ConfusionMatrixMetricsLab />;
    case 'roc-pr-explorer':
      return <RocPrExplorerLab />;
    case 'kmeans-stepper':
      return <KMeansStepperLab />;
    case 'dbscan-explorer':
      return <DbscanExplorerLab />;
    case 'pca-projection':
      return <PcaProjectionLab />;
    case 'mlp-forward-pass':
      return <MlpForwardPassLab />;
    case 'activation-explorer':
      return <ActivationExplorerLab />;
    case 'backprop-stepper':
      return <BackpropStepperLab />;
    case 'conv-pooling-explorer':
      return <ConvPoolingLab />;
    case 'attention-heatmap':
      return <AttentionHeatmapLab />;
    case 'image-filter-edge':
      return <ImageFilterEdgeLab />;
    case 'bbox-iou-nms':
      return <BboxIouNmsLab />;
    case 'tfidf-explorer':
      return <TfIdfExplorerLab />;
    case 'bpe-tokenizer-explorer':
      return <BpeTokenizerLab />;
    default:
      return (
        <div className="rounded-lg border border-dashed border-[var(--border-color)] p-4 text-sm text-[var(--text-secondary)]">
          Playground <code>{playgroundId}</code> chưa được đăng ký.
        </div>
      );
  }
};

export default PlaygroundSwitch;
