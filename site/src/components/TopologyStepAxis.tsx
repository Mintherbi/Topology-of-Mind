import { ChevronLeft, ChevronRight } from 'lucide-react';
import type { TopologyStepKey } from '../utils/topologyLayouts';

export interface TopologyAxisStep {
  key: TopologyStepKey;
  label: string;
}

interface TopologyStepAxisProps {
  steps: TopologyAxisStep[];
  activeStep: number;
  isTransitioning: boolean;
  onStepChange: (stepIndex: number) => void;
  onPrevious: () => void;
  onNext: () => void;
}

export default function TopologyStepAxis({
  steps,
  activeStep,
  isTransitioning,
  onStepChange,
  onPrevious,
  onNext
}: TopologyStepAxisProps) {
  return (
    <nav className="topology-step-axis" aria-label="Topology analysis steps">
      <button
        className="topology-axis-nav"
        type="button"
        onClick={onPrevious}
        disabled={activeStep === 0 || isTransitioning}
        aria-label="Previous topology step"
      >
        <ChevronLeft size={18} />
      </button>

      <div className="topology-axis-track" role="list">
        {steps.map((step, index) => (
          <div key={step.key} className="topology-axis-item" role="listitem">
            <button
              className={`topology-axis-step${activeStep === index ? ' active' : ''}${index < activeStep ? ' complete' : ''}`}
              type="button"
              onClick={() => onStepChange(index)}
              disabled={isTransitioning}
              aria-current={activeStep === index ? 'step' : undefined}
            >
              <span className="topology-axis-tick" aria-hidden="true" />
              <span className="topology-axis-label">{step.label}</span>
            </button>
          </div>
        ))}
      </div>

      <button
        className="topology-axis-nav"
        type="button"
        onClick={onNext}
        disabled={activeStep === steps.length - 1 || isTransitioning}
        aria-label="Next topology step"
      >
        <ChevronRight size={18} />
      </button>
    </nav>
  );
}