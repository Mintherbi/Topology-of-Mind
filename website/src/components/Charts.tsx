import { useMemo, type CSSProperties } from 'react';
import type { EncodingCoordinatePair, EncodingCoordinateValue, Point3D, TopologyFrame } from '../types';
import { buildTopologyPolicyLayout } from '../utils/topologyLayouts';
import StateSpaceScene3D from './StateSpaceScene3D';

interface ChartPoint {
  x: number;
  y: number;
}

interface TopologyPlotPoint extends ChartPoint {
  value: number;
  sourceIndex: number;
}

interface SignalChannel {
  label: string;
  values: number[];
  color?: string;
}

function smoothPath(points: ChartPoint[]): string {
  if (points.length === 0) return '';
  if (points.length === 1) return `M${points[0].x.toFixed(1)},${points[0].y.toFixed(1)}`;

  const segments = [`M${points[0].x.toFixed(1)},${points[0].y.toFixed(1)}`];
  for (let index = 0; index < points.length - 1; index += 1) {
    const previousPoint = points[Math.max(0, index - 1)];
    const currentPoint = points[index];
    const nextPoint = points[index + 1];
    const followingPoint = points[Math.min(points.length - 1, index + 2)];
    const firstControlX = currentPoint.x + (nextPoint.x - previousPoint.x) / 6;
    const firstControlY = currentPoint.y + (nextPoint.y - previousPoint.y) / 6;
    const secondControlX = nextPoint.x - (followingPoint.x - currentPoint.x) / 6;
    const secondControlY = nextPoint.y - (followingPoint.y - currentPoint.y) / 6;
    segments.push(
      `C${firstControlX.toFixed(1)},${firstControlY.toFixed(1)} ${secondControlX.toFixed(1)},${secondControlY.toFixed(1)} ${nextPoint.x.toFixed(1)},${nextPoint.y.toFixed(1)}`
    );
  }
  return segments.join(' ');
}

function normalizeRange(values: number[]): { min: number; max: number; range: number } {
  const safeValues = values.length > 0 ? values : [0];
  const min = Math.min(...safeValues);
  const max = Math.max(...safeValues);
  return { min, max, range: max - min || 1 };
}

function topologyGradientColor(value: number): string {
  const stops = ['#29465a', '#4f7f9d', '#5f7c68', '#c2a15f', '#9a5f55'];
  const normalizedValue = Math.max(0, Math.min(1, value));
  const scaled = normalizedValue * (stops.length - 1);
  const lowerIndex = Math.floor(scaled);
  const upperIndex = Math.min(stops.length - 1, lowerIndex + 1);
  const localProgress = scaled - lowerIndex;
  const lower = stops[lowerIndex];
  const upper = stops[upperIndex];
  const channel = (hex: string, offset: number) => Number.parseInt(hex.slice(offset, offset + 2), 16);
  const red = Math.round(channel(lower, 1) + (channel(upper, 1) - channel(lower, 1)) * localProgress);
  const green = Math.round(channel(lower, 3) + (channel(upper, 3) - channel(lower, 3)) * localProgress);
  const blue = Math.round(channel(lower, 5) + (channel(upper, 5) - channel(lower, 5)) * localProgress);
  return `rgb(${red}, ${green}, ${blue})`;
}

function projectTopologyPoints(points: ReturnType<typeof buildTopologyPolicyLayout>, width: number, height: number): TopologyPlotPoint[] {
  const projected = points.map((point) => ({
    x: point.x + point.z * 0.16,
    y: point.y - point.z * 0.08,
    value: point.value,
    sourceIndex: point.sourceIndex
  }));
  const xs = projected.map((point) => point.x);
  const ys = projected.map((point) => point.y);
  const minX = Math.min(...xs, -1);
  const maxX = Math.max(...xs, 1);
  const minY = Math.min(...ys, -1);
  const maxY = Math.max(...ys, 1);
  const padding = 18;
  const plotWidth = width - padding * 2;
  const plotHeight = height - padding * 2;
  return projected.map((point) => ({
    ...point,
    x: padding + ((point.x - minX) / (maxX - minX || 1)) * plotWidth,
    y: height - padding - ((point.y - minY) / (maxY - minY || 1)) * plotHeight
  }));
}

export function MiniTrace({ values, color = '#4f7f9d', currentFrame }: { values: number[]; color?: string; currentFrame?: number }) {
  const width = 420;
  const height = 120;
  const safeValues = values.length > 0 ? values : [0];
  const { min, range } = normalizeRange(safeValues);
  const tracePoints = safeValues.map((value, index) => {
      const x = (index / Math.max(safeValues.length - 1, 1)) * width;
      const y = height - ((value - min) / range) * height;
      return { x, y };
    });
  const path = smoothPath(tracePoints);
  const activeFrame = typeof currentFrame === 'number' ? Math.max(0, Math.min(currentFrame, safeValues.length - 1)) : null;
  const playheadX = activeFrame === null ? null : (activeFrame / Math.max(safeValues.length - 1, 1)) * width;
  const activeValue = activeFrame === null ? null : safeValues[activeFrame];
  const activeY = activeValue === null ? null : height - ((activeValue - min) / range) * height;

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg" role="img" aria-label="Neural time-intensity trace">
      <path d={path} fill="none" stroke={color} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
      <path d={`${path} L${width},${height} L0,${height} Z`} fill={color} opacity="0.08" />
      {playheadX !== null && activeY !== null && (
        <>
          <line className="trace-playhead" x1={playheadX} y1="0" x2={playheadX} y2={height} stroke={color} strokeWidth="1.2" />
          <circle className="trace-active-point" cx={playheadX} cy={activeY} r="4" fill={color} />
        </>
      )}
    </svg>
  );
}

export function SignalTracePanel({
  channels,
  timeValues,
  color = '#4f7f9d',
  currentFrame,
  className = '',
  showChannelLabels = true
}: {
  channels: SignalChannel[];
  timeValues: number[];
  color?: string;
  currentFrame?: number;
  className?: string;
  showChannelLabels?: boolean;
}) {
  const width = 640;
  const height = 360;
  const labelWidth = showChannelLabels ? 78 : 22;
  const signalWidth = width - labelWidth - 20;
  const topPadding = 40;
  const bottomPadding = 40;
  const safeChannels = (channels.length > 0 ? channels.slice(0, 6) : [{ label: 'signal 1', values: [0], color }]).map((channel, index) => ({
    ...channel,
    label: channel.label || `signal ${index + 1}`
  }));
  const maxLength = Math.max(1, ...safeChannels.map((channel) => channel.values.length));
  const activeFrame = typeof currentFrame === 'number' ? Math.max(0, Math.min(currentFrame, maxLength - 1)) : null;
  const activeTime = activeFrame === null ? 0 : timeValues[Math.min(activeFrame, timeValues.length - 1)] ?? 0;
  const laneHeight = (height - topPadding - bottomPadding) / safeChannels.length;

  const channelLayouts = safeChannels.map((channel, channelIndex) => {
    const safeValues = channel.values.length > 0 ? channel.values : [0];
    const { min, range } = normalizeRange(safeValues);
    const laneTop = topPadding + channelIndex * laneHeight;
    const traceHeight = laneHeight * 0.62;
    const traceTop = laneTop + laneHeight * 0.18;
    const tracePoints = safeValues.map((value, valueIndex) => ({
      x: labelWidth + (valueIndex / Math.max(safeValues.length - 1, 1)) * signalWidth,
      y: traceTop + traceHeight - ((value - min) / range) * traceHeight
    }));
    const activePoint = activeFrame === null ? null : tracePoints[Math.min(activeFrame, tracePoints.length - 1)];
    return {
      channel,
      path: smoothPath(tracePoints),
      activePoint,
      baselineY: traceTop + traceHeight,
      labelY: laneTop + laneHeight * 0.5 + 4,
      color: channel.color ?? color
    };
  });

  const playheadX = activeFrame === null ? null : labelWidth + (activeFrame / Math.max(maxLength - 1, 1)) * signalWidth;

  return (
    <div className={`signal-trace-panel standalone-signal-trace ${className}`.trim()} role="img" aria-label="Neural signal traces">
      <span className="bridge-panel-caption">signals</span>
      <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg signal-traces-svg" aria-hidden="true">
        {channelLayouts.map((layout) => (
          <g key={layout.channel.label} className="bridge-channel">
            {showChannelLabels && <text x="14" y={layout.labelY} className="bridge-channel-label">{layout.channel.label}</text>}
            <path className="signal-trace-line" d={layout.path} fill="none" stroke={layout.color} strokeWidth="1.55" strokeLinecap="round" strokeLinejoin="round" opacity="0.86" />
            <path d={`${layout.path} L${width - 20},${layout.baselineY.toFixed(1)} L${labelWidth},${layout.baselineY.toFixed(1)} Z`} fill={layout.color} opacity="0.04" />
            {layout.activePoint && <circle className="signal-active-point" cx={layout.activePoint.x} cy={layout.activePoint.y} r="3.6" fill={layout.color} stroke="#ffffff" strokeWidth="1.2" />}
          </g>
        ))}
        {playheadX !== null && <line className="trace-playhead" x1={playheadX} y1={topPadding - 8} x2={playheadX} y2={height - bottomPadding + 8} stroke={color} strokeWidth="1.15" />}
      </svg>
      <span className="bridge-timestamp">t={activeTime.toFixed(2)}s</span>
    </div>
  );
}

export function SignalStateSpaceBridge({
  channels,
  points,
  timeValues,
  color = '#4f7f9d',
  currentFrame
}: {
  channels: SignalChannel[];
  points: Point3D[];
  timeValues: number[];
  color?: string;
  currentFrame?: number;
}) {
  const width = 520;
  const height = 360;
  const labelWidth = 86;
  const signalWidth = width - labelWidth - 18;
  const topPadding = 42;
  const bottomPadding = 42;
  const activeFrame = typeof currentFrame === 'number' && points.length > 0 ? Math.max(0, Math.min(currentFrame, points.length - 1)) : null;
  const activeTime = activeFrame === null ? 0 : timeValues[activeFrame] ?? 0;
  const safeChannels = (channels.length > 0 ? channels.slice(0, 3) : [{ label: 'signal 1', values: [0], color }]).map((channel, index) => ({
    ...channel,
    label: `signal ${index + 1}`
  }));
  const laneHeight = (height - topPadding - bottomPadding) / safeChannels.length;

  const channelLayouts = safeChannels.map((channel, channelIndex) => {
    const safeValues = channel.values.length > 0 ? channel.values : [0];
    const { min, range } = normalizeRange(safeValues);
    const laneTop = topPadding + channelIndex * laneHeight;
    const traceHeight = laneHeight * 0.66;
    const traceTop = laneTop + laneHeight * 0.15;
    const tracePoints = safeValues.map((value, valueIndex) => ({
      x: labelWidth + (valueIndex / Math.max(safeValues.length - 1, 1)) * signalWidth,
      y: traceTop + traceHeight - ((value - min) / range) * traceHeight
    }));
    const activePoint = activeFrame === null ? null : tracePoints[Math.min(activeFrame, tracePoints.length - 1)];
    return {
      channel,
      path: smoothPath(tracePoints),
      tracePoints,
      activePoint,
      baselineY: traceTop + traceHeight,
      labelY: laneTop + laneHeight * 0.5 + 4,
      color: channel.color ?? color
    };
  });

  const playheadX = activeFrame === null ? null : labelWidth + (activeFrame / Math.max(points.length - 1, 1)) * signalWidth;

  return (
    <div className="signal-state-bridge" role="img" aria-label="Signals projected into 3D neural state space">
      <div className="signal-trace-panel">
        <span className="bridge-panel-caption">signals</span>
        <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg signal-traces-svg" aria-hidden="true">
          {channelLayouts.map((layout) => (
            <g key={layout.channel.label} className="bridge-channel">
              <text x="14" y={layout.labelY} className="bridge-channel-label">{layout.channel.label}</text>
              <path d={layout.path} fill="none" stroke={layout.color} strokeWidth="1.45" strokeLinecap="round" strokeLinejoin="round" opacity="0.82" />
              <path d={`${layout.path} L${width - 18},${layout.baselineY.toFixed(1)} L${labelWidth},${layout.baselineY.toFixed(1)} Z`} fill={layout.color} opacity="0.035" />
              {layout.activePoint && <circle cx={layout.activePoint.x} cy={layout.activePoint.y} r="3.4" fill={layout.color} stroke="#ffffff" strokeWidth="1.2" />}
            </g>
          ))}

          {playheadX !== null && <line className="trace-playhead" x1={playheadX} y1={topPadding - 8} x2={playheadX} y2={height - bottomPadding + 8} stroke={color} strokeWidth="1.1" />}
        </svg>
      </div>

      <div className="bridge-transform-indicator" aria-hidden="true" />

      <div className="state-space-panel">
        <span className="bridge-panel-caption">state space</span>
        <StateSpaceScene3D
          points={points}
          currentFrame={currentFrame}
          color={color}
          axisLabels={['signal 1', 'signal 2', 'signal 3']}
          className="stage-3d-scene state-space-scene"
        />
        <span className="bridge-timestamp">t={activeTime.toFixed(2)}s</span>
      </div>
    </div>
  );
}

export function ProjectionPlot({ points, color = '#4f7f9d', currentFrame }: { points: Point3D[]; color?: string; currentFrame?: number }) {
  const width = 420;
  const height = 260;
  const xs = points.map((point) => point.x);
  const ys = points.map((point) => point.y);
  const minX = Math.min(...xs, -1);
  const maxX = Math.max(...xs, 1);
  const minY = Math.min(...ys, -1);
  const maxY = Math.max(...ys, 1);
  const normX = (value: number) => ((value - minX) / (maxX - minX || 1)) * width;
  const normY = (value: number) => height - ((value - minY) / (maxY - minY || 1)) * height;
  const activeFrame = typeof currentFrame === 'number' && points.length > 0 ? Math.max(0, Math.min(currentFrame, points.length - 1)) : null;
  const visibleTrajectoryLength = activeFrame === null ? Math.min(90, points.length) : activeFrame + 1;
  const trajectory = points
    .slice(0, visibleTrajectoryLength)
    .map((point, index) => `${index === 0 ? 'M' : 'L'}${normX(point.x).toFixed(1)},${normY(point.y).toFixed(1)}`)
    .join(' ');
  const activePoint = activeFrame === null ? null : points[activeFrame];

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg projection" role="img" aria-label="Projected neural trajectory">
      <path d={trajectory} fill="none" stroke={color} strokeWidth="2.2" opacity="0.86" />
      {points.slice(0, 240).map((point, index) => (
        <circle
          key={`${point.x}-${point.y}-${index}`}
          cx={normX(point.x)}
          cy={normY(point.y)}
          r={index < 90 ? 2.5 : 1.5}
          fill={color}
          opacity={activeFrame === null || index <= activeFrame ? 0.22 + ((point.value ?? index / points.length) * 0.55) : 0.08}
        />
      ))}
      {activePoint && (
        <circle
          className="projection-active-point"
          cx={normX(activePoint.x)}
          cy={normY(activePoint.y)}
          r="7"
          fill={color}
          stroke="#ffffff"
          strokeWidth="2"
        />
      )}
    </svg>
  );
}

export function TopologyStatePlot({
  points,
  trajectory = [],
  policy,
  region,
  color = '#4f7f9d',
  currentFrame
}: {
  points: Point3D[];
  trajectory?: TopologyFrame[];
  policy?: string;
  region: string;
  color?: string;
  currentFrame?: number;
}) {
  const width = 420;
  const height = 260;
  const plotPoints = useMemo(() => {
    const layout = buildTopologyPolicyLayout({ frames: trajectory, topologyPoints: points, policy, region });
    return projectTopologyPoints(layout, width, height);
  }, [points, trajectory, policy, region]);
  const activeFrame = typeof currentFrame === 'number' && plotPoints.length > 0 ? Math.max(0, Math.min(currentFrame, plotPoints.length - 1)) : null;
  const trajectoryPath = plotPoints.map((point, index) => `${index === 0 ? 'M' : 'L'}${point.x.toFixed(1)},${point.y.toFixed(1)}`).join(' ');
  const sampleStep = Math.max(1, Math.ceil(plotPoints.length / 520));
  const visiblePoints = plotPoints.filter((_, index) => index % sampleStep === 0);
  const activePoint = activeFrame === null ? null : plotPoints[activeFrame];

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg topology-state-plot" role="img" aria-label="Topology state point cloud">
      <path className="topology-state-trajectory" d={trajectoryPath} fill="none" stroke={color} strokeWidth="1.15" opacity="0.1" strokeLinecap="round" strokeLinejoin="round" />
      {visiblePoints.map((point, index) => (
        <circle
          key={`${point.sourceIndex}-${index}`}
          className="topology-state-point"
          cx={point.x}
          cy={point.y}
          r={point.sourceIndex === activeFrame ? 3.6 : 2.45}
          fill={topologyGradientColor(point.value)}
          opacity={point.sourceIndex === activeFrame ? 0.98 : 0.74 + Math.max(0, Math.min(1, point.value)) * 0.18}
        />
      ))}
      {activePoint && (
        <circle
          className="topology-state-active-point"
          cx={activePoint.x}
          cy={activePoint.y}
          r="6.2"
          fill={topologyGradientColor(activePoint.value)}
          stroke="#151719"
          strokeWidth="1.4"
          opacity="0.98"
        />
      )}
    </svg>
  );
}

export function VietorisRipsDemo({ eps, currentFrame }: { eps: number; currentFrame?: number }) {
  const points = Array.from({ length: 28 }, (_, index) => {
    const angle = (index / 28) * Math.PI * 2;
    const radius = 95 + Math.sin(index * 1.7) * 16;
    return {
      x: 150 + Math.cos(angle) * radius + Math.sin(index) * 8,
      y: 135 + Math.sin(angle) * radius + Math.cos(index * 0.8) * 8
    };
  });
  const threshold = 24 + eps * 110;
  const edges: Array<[number, number]> = [];
  for (let firstIndex = 0; firstIndex < points.length; firstIndex += 1) {
    for (let secondIndex = firstIndex + 1; secondIndex < points.length; secondIndex += 1) {
      const deltaX = points[firstIndex].x - points[secondIndex].x;
      const deltaY = points[firstIndex].y - points[secondIndex].y;
      if (Math.sqrt(deltaX * deltaX + deltaY * deltaY) < threshold) edges.push([firstIndex, secondIndex]);
    }
  }
  const activePointIndex = typeof currentFrame === 'number' ? currentFrame % points.length : -1;

  return (
    <svg viewBox="0 0 300 270" className="chart-svg vr" role="img" aria-label="Vietoris-Rips complex epsilon demo">
      {edges.slice(0, 180).map(([a, b]) => (
        <line
          key={`${a}-${b}`}
          x1={points[a].x}
          y1={points[a].y}
          x2={points[b].x}
          y2={points[b].y}
          stroke="#8fa4af"
          strokeWidth="1"
          opacity="0.22"
        />
      ))}
      {points.map((point, index) => (
        <circle key={index} cx={point.x} cy={point.y} r={index === activePointIndex ? 7 : 4} fill="#8c7760" opacity={index === activePointIndex ? 1 : 0.78} />
      ))}
    </svg>
  );
}

export function RegionBars({
  values,
  activeLabel,
  threshold,
  thresholdLabel = 'recommended threshold',
  onSelect
}: {
  values: Array<{ label: string; value: number; color: string }>;
  activeLabel?: string;
  threshold?: number;
  thresholdLabel?: string;
  onSelect?: (label: string) => void;
}) {
  const safeThreshold = typeof threshold === 'number' && Number.isFinite(threshold) ? Math.max(0, Math.min(1, threshold)) : null;
  const thresholdPercent = safeThreshold === null ? null : safeThreshold * 100;
  const style = thresholdPercent === null ? undefined : ({ '--region-threshold-position': `${thresholdPercent}%` } as CSSProperties);

  return (
    <div className={`region-bars ${safeThreshold === null ? '' : 'with-threshold'}`.trim()} style={style}>
      {safeThreshold !== null && (
        <div className="region-threshold-readout">
          <span>{thresholdLabel}</span>
          <strong>{safeThreshold.toFixed(2)}</strong>
        </div>
      )}
      {values.map((item) => {
        const rowContent = (
          <>
            <span className="region-bar-label">{item.label}</span>
            <div className="region-bar-track">
              {safeThreshold !== null && <i className="region-bar-threshold" aria-hidden="true" />}
              <div className="region-bar-fill" style={{ width: `${Math.max(2, Math.min(100, item.value * 100))}%`, background: item.color }} />
            </div>
            <strong>{item.value.toFixed(3)}</strong>
          </>
        );

        const rowClassName = `region-bar-row ${item.label === activeLabel ? 'active' : ''}`.trim();
        return onSelect ? (
          <button className={rowClassName} key={item.label} type="button" onClick={() => onSelect(item.label)} aria-pressed={item.label === activeLabel}>
            {rowContent}
          </button>
        ) : (
          <div className={rowClassName} key={item.label}>
            {rowContent}
          </div>
        );
      })}
    </div>
  );
}

function valueExtent(values: Array<number | null | undefined>): { min: number; max: number; span: number } {
  const numeric = values.filter((value): value is number => typeof value === 'number' && Number.isFinite(value));
  if (numeric.length === 0) return { min: -1, max: 1, span: 2 };
  const min = Math.min(...numeric, 0);
  const max = Math.max(...numeric, 0);
  return { min, max, span: max - min || 1 };
}

export function CoordinateComparisonBars({ coordinates, color = '#4f7f9d' }: { coordinates: EncodingCoordinatePair[]; color?: string }) {
  const extent = valueExtent(coordinates.flatMap((coordinate) => [coordinate.trueValue, coordinate.predValue]));
  const zero = ((0 - extent.min) / extent.span) * 100;

  return (
    <div className="coordinate-bars" role="img" aria-label="True and predicted coordinate comparison">
      {coordinates.map((coordinate) => {
        const trueValue = coordinate.trueValue;
        const predValue = coordinate.predValue;
        const truePosition = trueValue === null ? null : ((trueValue - extent.min) / extent.span) * 100;
        const predPosition = predValue === null ? null : ((predValue - extent.min) / extent.span) * 100;
        return (
          <div className="coordinate-bar-row" key={coordinate.id}>
            <span>{coordinate.label}</span>
            <div className="coordinate-axis">
              <i className="coordinate-zero" style={{ left: `${zero}%` }} />
              {truePosition !== null && <b className="coordinate-marker true" style={{ left: `${truePosition}%` }} />}
              {predPosition !== null && <b className="coordinate-marker pred" style={{ left: `${predPosition}%`, background: color }} />}
            </div>
            <strong>{coordinate.error === null ? 'n/a' : coordinate.error.toFixed(3)}</strong>
          </div>
        );
      })}
    </div>
  );
}

export function CoordinateValueBars({ coordinates, color = '#4f7f9d' }: { coordinates: EncodingCoordinateValue[]; color?: string }) {
  const extent = valueExtent(coordinates.map((coordinate) => coordinate.value));
  const zero = ((0 - extent.min) / extent.span) * 100;

  return (
    <div className="coordinate-bars value-only" role="img" aria-label="Predicted coordinate values">
      {coordinates.map((coordinate) => {
        const position = ((coordinate.value - extent.min) / extent.span) * 100;
        return (
          <div className="coordinate-bar-row" key={coordinate.id}>
            <span>{coordinate.label}</span>
            <div className="coordinate-axis">
              <i className="coordinate-zero" style={{ left: `${zero}%` }} />
              <b className="coordinate-marker pred" style={{ left: `${position}%`, background: color }} />
            </div>
            <strong>{coordinate.value.toFixed(3)}</strong>
          </div>
        );
      })}
    </div>
  );
}