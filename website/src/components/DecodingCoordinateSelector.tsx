import { useMemo, type KeyboardEvent, type PointerEvent } from 'react';
import type { DecodingConditionDimension, DecodingConditionGroup, Point3D, TopologyFrame } from '../types';
import { buildTopologyPolicyLayout, type MorphPoint } from '../utils/topologyLayouts';

interface DecodingCoordinateSelectorProps {
  group: DecodingConditionGroup;
  values: Record<string, number>;
  points: Point3D[];
  trajectory?: TopologyFrame[];
  color: string;
  onChange: (updates: Record<string, number>) => void;
}

interface Projection {
  xIndex: number;
  yIndex?: number;
  xSource: keyof Pick<MorphPoint, 'x' | 'y' | 'z'>;
  ySource?: keyof Pick<MorphPoint, 'x' | 'y' | 'z'>;
  circular?: boolean;
}

const VIEWBOX_WIDTH = 320;
const VIEWBOX_HEIGHT = 190;
const PADDING = 28;
const PLOT_WIDTH = VIEWBOX_WIDTH - PADDING * 2;
const PLOT_HEIGHT = VIEWBOX_HEIGHT - PADDING * 2;

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function unitValue(dimension: DecodingConditionDimension, value: number): number {
  return clamp((value - dimension.min) / (dimension.max - dimension.min || 1), 0, 1);
}

function valueFromUnit(dimension: DecodingConditionDimension, value: number): number {
  return dimension.min + clamp(value, 0, 1) * (dimension.max - dimension.min);
}

function valueStep(dimension: DecodingConditionDimension): number {
  const span = Math.abs(dimension.max - dimension.min);
  return span < 0.05 ? 0.0001 : Math.max(0.01, span / 100);
}

function precision(dimension: DecodingConditionDimension): number {
  return Math.abs(dimension.max - dimension.min) < 0.05 ? 5 : 2;
}

function formatValue(dimension: DecodingConditionDimension, value: number): string {
  return value.toFixed(precision(dimension));
}

function sourceRange(points: MorphPoint[], source: Projection['xSource']): { min: number; span: number } {
  const values = points.map((point) => point[source]);
  const min = Math.min(...values, -1);
  const max = Math.max(...values, 1);
  return { min, span: max - min || 1 };
}

function PointerMarker({ x, y, color }: { x: number; y: number; color: string }) {
  return (
    <g className="coordinate-current-marker" transform={`translate(${x} ${y})`}>
      <circle r="8" fill="#ffffff" stroke={color} strokeWidth="2.5" />
      <circle r="3" fill={color} />
    </g>
  );
}

function CoordinatePlot({
  group,
  values,
  layout,
  color,
  projection,
  compact = false,
  onChange
}: {
  group: DecodingConditionGroup;
  values: Record<string, number>;
  layout: MorphPoint[];
  color: string;
  projection: Projection;
  compact?: boolean;
  onChange: (updates: Record<string, number>) => void;
}) {
  const xDimension = group.dimensions[projection.xIndex];
  const yDimension = projection.yIndex === undefined ? undefined : group.dimensions[projection.yIndex];
  const xRange = sourceRange(layout, projection.xSource);
  const yRange = projection.ySource ? sourceRange(layout, projection.ySource) : null;
  const circularScale = projection.circular && projection.ySource
    ? 1 / Math.max(...layout.map((point) => Math.hypot(point[projection.xSource], point[projection.ySource!])), 1)
    : 1;
  const plottedPoints = layout.map((point) => {
    if (projection.circular && projection.ySource) {
      return {
        x: VIEWBOX_WIDTH / 2 + point[projection.xSource] * circularScale * (PLOT_HEIGHT / 2),
        y: VIEWBOX_HEIGHT / 2 - point[projection.ySource] * circularScale * (PLOT_HEIGHT / 2)
      };
    }
    return {
      x: PADDING + ((point[projection.xSource] - xRange.min) / xRange.span) * PLOT_WIDTH,
      y: projection.ySource && yRange
        ? VIEWBOX_HEIGHT - PADDING - ((point[projection.ySource] - yRange.min) / yRange.span) * PLOT_HEIGHT
        : VIEWBOX_HEIGHT / 2
    };
  });
  const xValue = values[xDimension.id] ?? xDimension.defaultValue;
  const yValue = yDimension ? values[yDimension.id] ?? yDimension.defaultValue : undefined;
  let markerX = PADDING + unitValue(xDimension, xValue) * PLOT_WIDTH;
  let markerY = VIEWBOX_HEIGHT / 2;

  if (projection.circular && yDimension && yValue !== undefined) {
    const magnitude = Math.hypot(xValue, yValue) || 1;
    markerX = VIEWBOX_WIDTH / 2 + (xValue / magnitude) * (PLOT_HEIGHT / 2);
    markerY = VIEWBOX_HEIGHT / 2 - (yValue / magnitude) * (PLOT_HEIGHT / 2);
  } else if (yDimension && yValue !== undefined) {
    markerY = VIEWBOX_HEIGHT - PADDING - unitValue(yDimension, yValue) * PLOT_HEIGHT;
  }

  const updateFromPointer = (event: PointerEvent<SVGSVGElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    const svgX = ((event.clientX - rect.left) / rect.width) * VIEWBOX_WIDTH;
    const svgY = ((event.clientY - rect.top) / rect.height) * VIEWBOX_HEIGHT;

    if (projection.circular && yDimension) {
      const deltaX = svgX - VIEWBOX_WIDTH / 2;
      const deltaY = VIEWBOX_HEIGHT / 2 - svgY;
      const magnitude = Math.hypot(deltaX, deltaY);
      if (magnitude === 0) return;
      onChange({
        [xDimension.id]: clamp(deltaX / magnitude, xDimension.min, xDimension.max),
        [yDimension.id]: clamp(deltaY / magnitude, yDimension.min, yDimension.max)
      });
      return;
    }

    const updates: Record<string, number> = {
      [xDimension.id]: valueFromUnit(xDimension, (svgX - PADDING) / PLOT_WIDTH)
    };
    if (yDimension) {
      updates[yDimension.id] = valueFromUnit(yDimension, (VIEWBOX_HEIGHT - PADDING - svgY) / PLOT_HEIGHT);
    }
    onChange(updates);
  };

  const handlePointerDown = (event: PointerEvent<SVGSVGElement>) => {
    event.currentTarget.setPointerCapture(event.pointerId);
    updateFromPointer(event);
  };

  const handlePointerMove = (event: PointerEvent<SVGSVGElement>) => {
    if (event.currentTarget.hasPointerCapture(event.pointerId)) updateFromPointer(event);
  };

  const handleKeyDown = (event: KeyboardEvent<SVGSVGElement>) => {
    const multiplier = event.shiftKey ? 10 : 1;
    if (projection.circular && yDimension && yValue !== undefined) {
      if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(event.key)) return;
      event.preventDefault();
      const direction = event.key === 'ArrowLeft' || event.key === 'ArrowDown' ? -1 : 1;
      const angle = Math.atan2(yValue, xValue) + direction * 0.03 * multiplier;
      onChange({
        [xDimension.id]: clamp(Math.cos(angle), xDimension.min, xDimension.max),
        [yDimension.id]: clamp(Math.sin(angle), yDimension.min, yDimension.max)
      });
      return;
    }

    const updates: Record<string, number> = {};
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      updates[xDimension.id] = clamp(xValue + (event.key === 'ArrowLeft' ? -1 : 1) * valueStep(xDimension) * multiplier, xDimension.min, xDimension.max);
    } else if (yDimension && yValue !== undefined && (event.key === 'ArrowDown' || event.key === 'ArrowUp')) {
      updates[yDimension.id] = clamp(yValue + (event.key === 'ArrowDown' ? -1 : 1) * valueStep(yDimension) * multiplier, yDimension.min, yDimension.max);
    } else {
      return;
    }
    event.preventDefault();
    onChange(updates);
  };

  const axisLabel = yDimension ? `${xDimension.label} by ${yDimension.label}` : xDimension.label;
  const sampledPoints = plottedPoints.filter((_, index) => index % Math.max(1, Math.ceil(plottedPoints.length / 360)) === 0);

  return (
    <div className={`coordinate-plot ${compact ? 'compact' : ''}`}>
      <div className="coordinate-plot-readout">
        <strong>{yDimension ? `${xDimension.label} / ${yDimension.label}` : xDimension.label}</strong>
        <span>
          {formatValue(xDimension, xValue)}
          {yDimension && yValue !== undefined ? ` · ${formatValue(yDimension, yValue)}` : ''}
        </span>
      </div>
      <svg
        viewBox={`0 0 ${VIEWBOX_WIDTH} ${VIEWBOX_HEIGHT}`}
        className="coordinate-plot-svg"
        role="group"
        tabIndex={0}
        aria-label={`Select ${group.region} ${axisLabel}`}
        aria-valuetext={`${xDimension.label} ${formatValue(xDimension, xValue)}${yDimension && yValue !== undefined ? `, ${yDimension.label} ${formatValue(yDimension, yValue)}` : ''}`}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onKeyDown={handleKeyDown}
      >
        {projection.circular ? (
          <>
            <line className="coordinate-axis" x1={VIEWBOX_WIDTH / 2 - PLOT_HEIGHT / 2} y1={VIEWBOX_HEIGHT / 2} x2={VIEWBOX_WIDTH / 2 + PLOT_HEIGHT / 2} y2={VIEWBOX_HEIGHT / 2} />
            <line className="coordinate-axis" x1={VIEWBOX_WIDTH / 2} y1={PADDING} x2={VIEWBOX_WIDTH / 2} y2={VIEWBOX_HEIGHT - PADDING} />
            <circle className="coordinate-domain-ring" cx={VIEWBOX_WIDTH / 2} cy={VIEWBOX_HEIGHT / 2} r={PLOT_HEIGHT / 2} />
          </>
        ) : (
          <>
            <line className="coordinate-axis" x1={PADDING} y1={markerY === VIEWBOX_HEIGHT / 2 && !yDimension ? markerY : VIEWBOX_HEIGHT - PADDING} x2={VIEWBOX_WIDTH - PADDING} y2={markerY === VIEWBOX_HEIGHT / 2 && !yDimension ? markerY : VIEWBOX_HEIGHT - PADDING} />
            {yDimension ? <line className="coordinate-axis" x1={PADDING} y1={PADDING} x2={PADDING} y2={VIEWBOX_HEIGHT - PADDING} /> : null}
          </>
        )}
        <g className="coordinate-sample-cloud" aria-hidden="true">
          {sampledPoints.map((point, index) => (
            <circle key={`${index}-${point.x}-${point.y}`} cx={point.x} cy={point.y} r={compact ? 2.5 : 2.8} fill={color} />
          ))}
        </g>
        <PointerMarker x={markerX} y={markerY} color={color} />
        <text className="coordinate-axis-label min" x={PADDING} y={VIEWBOX_HEIGHT - 8}>{formatValue(xDimension, xDimension.min)}</text>
        <text className="coordinate-axis-label max" x={VIEWBOX_WIDTH - PADDING} y={VIEWBOX_HEIGHT - 8}>{formatValue(xDimension, xDimension.max)}</text>
        <text className="coordinate-axis-name x" x={VIEWBOX_WIDTH / 2} y={VIEWBOX_HEIGHT - 8}>{xDimension.label}</text>
        {yDimension ? (
          <>
            <text className="coordinate-axis-label y-max" x={8} y={PADDING + 4}>{formatValue(yDimension, yDimension.max)}</text>
            <text className="coordinate-axis-label y-min" x={8} y={VIEWBOX_HEIGHT - PADDING}>{formatValue(yDimension, yDimension.min)}</text>
            <text className="coordinate-axis-name y" x={10} y={VIEWBOX_HEIGHT / 2} transform={`rotate(-90 10 ${VIEWBOX_HEIGHT / 2})`}>{yDimension.label}</text>
          </>
        ) : null}
      </svg>
    </div>
  );
}

export default function DecodingCoordinateSelector({ group, values, points, trajectory = [], color, onChange }: DecodingCoordinateSelectorProps) {
  const layout = useMemo(
    () => buildTopologyPolicyLayout({ frames: trajectory, topologyPoints: points, policy: group.policy, region: group.region }),
    [group.policy, group.region, points, trajectory]
  );

  if (group.policy === 'circular' && group.dimensions.length >= 2) {
    return (
      <div className="decoding-coordinate-selector circular-selector">
        <CoordinatePlot group={group} values={values} layout={layout} color={color} projection={{ xIndex: 1, yIndex: 0, xSource: 'x', ySource: 'y', circular: true }} onChange={onChange} />
      </div>
    );
  }

  if (group.policy === 'density_diffusion_1d' || group.dimensions.length === 1) {
    return (
      <div className="decoding-coordinate-selector linear-selector">
        <CoordinatePlot group={group} values={values} layout={layout} color={color} projection={{ xIndex: 0, xSource: 'x' }} onChange={onChange} />
      </div>
    );
  }

  if (group.policy === 'pc' && group.dimensions.length >= 3) {
    return (
      <div className="decoding-coordinate-selector pc-selector">
        <CoordinatePlot compact group={group} values={values} layout={layout} color={color} projection={{ xIndex: 0, yIndex: 1, xSource: 'x', ySource: 'y' }} onChange={onChange} />
        <CoordinatePlot compact group={group} values={values} layout={layout} color={color} projection={{ xIndex: 0, yIndex: 2, xSource: 'x', ySource: 'z' }} onChange={onChange} />
        <CoordinatePlot compact group={group} values={values} layout={layout} color={color} projection={{ xIndex: 1, yIndex: 2, xSource: 'y', ySource: 'z' }} onChange={onChange} />
      </div>
    );
  }

  return (
    <div className="decoding-coordinate-selector planar-selector">
      <CoordinatePlot group={group} values={values} layout={layout} color={color} projection={{ xIndex: 0, yIndex: 1, xSource: 'x', ySource: 'y' }} onChange={onChange} />
    </div>
  );
}
