import type { TopologyStepKey } from '../utils/topologyLayouts';

export interface TopologyAxisStep {
  key: TopologyStepKey;
  label: string;
  symbol: string;
  notation: string;
  mapping?: string;
}

interface TopologyStepAxisProps {
  steps: TopologyAxisStep[];
  activeStep: number;
  isTransitioning: boolean;
  onStepChange: (stepIndex: number) => void;
}

export default function TopologyStepAxis({
  steps,
  activeStep,
  isTransitioning,
  onStepChange
}: TopologyStepAxisProps) {
  return (
    <nav className="topology-step-axis" aria-label="Topology analysis steps">
      <div className="topology-space-flow" role="list">
        {steps.map((step, index) => (
          <div key={step.key} className="topology-space-segment" role="listitem">
            <div className="topology-space-node">
              <button
                className={`topology-axis-step${activeStep === index ? ' active' : ''}${index < activeStep ? ' complete' : ''}`}
                type="button"
                onClick={() => onStepChange(index)}
                disabled={isTransitioning}
                aria-current={activeStep === index ? 'step' : undefined}
                aria-label={`${step.label}: ${step.notation}`}
              >
                <span className="topology-space-symbol" aria-hidden="true">{step.symbol}</span>
                <span className="topology-axis-label">{step.label}</span>
              </button>
            </div>
            {step.mapping && (
              <div className="topology-space-mapping" aria-hidden="true">
                <span>{step.mapping}</span>
                <span className="topology-space-arrow">→</span>
              </div>
            )}
          </div>
        ))}
      </div>

      <div className="topology-notation" aria-label="Notation">
        <span className="topology-notation-title">Notation</span>
        <dl>
          {steps.map((step) => (
            <div key={step.key}>
              <dt>{step.symbol}</dt>
              <dd>{step.notation}</dd>
            </div>
          ))}
        </dl>
      </div>
    </nav>
  );
}