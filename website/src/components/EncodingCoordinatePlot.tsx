import EncodingPc3DPlot from './EncodingPc3DPlot';

interface EncodingCoordinateAxis {
  id: string;
  label: string;
  value: number;
  min: number;
  max: number;
}

interface EncodingCoordinatePlotProps {
  region: string;
  policy: string;
  axes: EncodingCoordinateAxis[];
  samples: Record<string, number>[];
  color: string;
}

interface Projection {
  x: EncodingCoordinateAxis;
  y?: EncodingCoordinateAxis;
  circular?: boolean;
}

const WIDTH = 320;
const HEIGHT = 190;
const PADDING = 28;
const PLOT_WIDTH = WIDTH - PADDING * 2;
const PLOT_HEIGHT = HEIGHT - PADDING * 2;

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

function unitValue(axis: EncodingCoordinateAxis, value: number): number {
  return clamp01((value - axis.min) / (axis.max - axis.min || 1));
}

function formatValue(axis: EncodingCoordinateAxis, value: number): string {
  const span = Math.abs(axis.max - axis.min);
  if (span < 0.05) return value.toFixed(5);
  if (Math.abs(value) >= 10) return value.toFixed(1);
  return value.toFixed(2);
}

function CurrentMarker({ x, y, color }: { x: number; y: number; color: string }) {
  return (
    <g className="coordinate-current-marker" transform={`translate(${x} ${y})`}>
      <circle r="8" fill="#ffffff" stroke={color} strokeWidth="2.5" />
      <circle r="3" fill={color} />
    </g>
  );
}

function ReadOnlyPlot({ region, projection, samples, color }: {
  region: string;
  projection: Projection;
  samples: Record<string, number>[];
  color: string;
}) {
  const { x: xAxis, y: yAxis, circular } = projection;
  const samplePoints = samples.flatMap((sample) => {
    const xValue = sample[xAxis.id];
    const yValue = yAxis ? sample[yAxis.id] : undefined;
    if (!Number.isFinite(xValue) || (yAxis && !Number.isFinite(yValue))) return [];
    if (circular && yAxis && yValue !== undefined) {
      const magnitude = Math.hypot(xValue, yValue) || 1;
      return [{
        x: WIDTH / 2 + (xValue / magnitude) * (PLOT_HEIGHT / 2),
        y: HEIGHT / 2 - (yValue / magnitude) * (PLOT_HEIGHT / 2)
      }];
    }
    return [{
      x: PADDING + unitValue(xAxis, xValue) * PLOT_WIDTH,
      y: yAxis && yValue !== undefined ? HEIGHT - PADDING - unitValue(yAxis, yValue) * PLOT_HEIGHT : HEIGHT / 2
    }];
  });

  let markerX = PADDING + unitValue(xAxis, xAxis.value) * PLOT_WIDTH;
  let markerY = HEIGHT / 2;
  if (circular && yAxis) {
    const magnitude = Math.hypot(xAxis.value, yAxis.value) || 1;
    markerX = WIDTH / 2 + (xAxis.value / magnitude) * (PLOT_HEIGHT / 2);
    markerY = HEIGHT / 2 - (yAxis.value / magnitude) * (PLOT_HEIGHT / 2);
  } else if (yAxis) {
    markerY = HEIGHT - PADDING - unitValue(yAxis, yAxis.value) * PLOT_HEIGHT;
  }

  const sampledPoints = samplePoints.filter((_, index) => index % Math.max(1, Math.ceil(samplePoints.length / 360)) === 0);
  const axisLabel = yAxis ? `${xAxis.label} by ${yAxis.label}` : xAxis.label;

  return (
    <div className="coordinate-plot encoding-coordinate-plot">
      <div className="coordinate-plot-readout">
        <strong>{yAxis ? `${xAxis.label} / ${yAxis.label}` : xAxis.label}</strong>
        <span>
          {formatValue(xAxis, xAxis.value)}
          {yAxis ? ` · ${formatValue(yAxis, yAxis.value)}` : ''}
        </span>
      </div>
      <svg
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        className="coordinate-plot-svg encoding-coordinate-plot-svg"
        role="img"
        aria-label={`${region} predicted ${axisLabel}`}
      >
        {circular ? (
          <>
            <line className="coordinate-axis" x1={WIDTH / 2 - PLOT_HEIGHT / 2} y1={HEIGHT / 2} x2={WIDTH / 2 + PLOT_HEIGHT / 2} y2={HEIGHT / 2} />
            <line className="coordinate-axis" x1={WIDTH / 2} y1={PADDING} x2={WIDTH / 2} y2={HEIGHT - PADDING} />
            <circle className="coordinate-domain-ring" cx={WIDTH / 2} cy={HEIGHT / 2} r={PLOT_HEIGHT / 2} />
          </>
        ) : (
          <>
            <line className="coordinate-axis" x1={PADDING} y1={yAxis ? HEIGHT - PADDING : HEIGHT / 2} x2={WIDTH - PADDING} y2={yAxis ? HEIGHT - PADDING : HEIGHT / 2} />
            {yAxis ? <line className="coordinate-axis" x1={PADDING} y1={PADDING} x2={PADDING} y2={HEIGHT - PADDING} /> : null}
          </>
        )}
        <g className="coordinate-sample-cloud" aria-hidden="true">
          {sampledPoints.map((point, index) => (
            <circle key={`${index}-${point.x}-${point.y}`} cx={point.x} cy={point.y} r="2.8" fill={color} />
          ))}
        </g>
        <CurrentMarker x={markerX} y={markerY} color={color} />
        <text className="coordinate-axis-label min" x={PADDING} y={HEIGHT - 8}>{formatValue(xAxis, xAxis.min)}</text>
        <text className="coordinate-axis-label max" x={WIDTH - PADDING} y={HEIGHT - 8}>{formatValue(xAxis, xAxis.max)}</text>
        <text className="coordinate-axis-name x" x={WIDTH / 2} y={HEIGHT - 8}>{xAxis.label}</text>
        {yAxis ? (
          <>
            <text className="coordinate-axis-label y-max" x={8} y={PADDING + 4}>{formatValue(yAxis, yAxis.max)}</text>
            <text className="coordinate-axis-label y-min" x={8} y={HEIGHT - PADDING}>{formatValue(yAxis, yAxis.min)}</text>
            <text className="coordinate-axis-name y" x={10} y={HEIGHT / 2} transform={`rotate(-90 10 ${HEIGHT / 2})`}>{yAxis.label}</text>
          </>
        ) : null}
      </svg>
    </div>
  );
}

export default function EncodingCoordinatePlot({ region, policy, axes, samples, color }: EncodingCoordinatePlotProps) {
  if (axes.length === 0) return null;

  if (policy === 'circular') {
    const sinAxis = axes.find((axis) => axis.id === 'sin_theta');
    const cosAxis = axes.find((axis) => axis.id === 'cos_theta');
    if (!sinAxis || !cosAxis) return null;
    return (
      <div className="encoding-coordinate-selector circular-selector">
        <ReadOnlyPlot region={region} projection={{ x: cosAxis, y: sinAxis, circular: true }} samples={samples} color={color} />
      </div>
    );
  }

  if (policy === 'pc' && axes.length >= 3) {
    return (
      <div className="encoding-coordinate-selector pc-3d-selector">
        <EncodingPc3DPlot region={region} axes={axes.slice(0, 3)} samples={samples} color={color} />
      </div>
    );
  }

  return (
    <div className={`encoding-coordinate-selector ${axes.length === 1 ? 'linear-selector' : 'planar-selector'}`}>
      <ReadOnlyPlot region={region} projection={{ x: axes[0], y: axes[1] }} samples={samples} color={color} />
    </div>
  );
}
