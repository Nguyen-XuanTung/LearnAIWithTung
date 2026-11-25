import React from 'react';
import {
  GradientDescent1DLab,
  MatrixTransformationLab,
  ProbabilitySamplingLab,
  VectorDotProductLab,
} from './FoundationsPlaygrounds';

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
    default:
      return (
        <div className="rounded-lg border border-dashed border-[var(--border-color)] p-4 text-sm text-[var(--text-secondary)]">
          Playground <code>{playgroundId}</code> đang được hoàn thiện cho môn học tương ứng.
        </div>
      );
  }
};

export default PlaygroundSwitch;
