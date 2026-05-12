import { useEffect, useMemo } from 'react';
import { Pause, Play } from 'lucide-react';
import { REGION_COLORS } from '../fallbackData';
import type { BrainUnit, StimulusCondition, UnitSignalTrace } from '../types';

const MAX_VISIBLE_SIGNALS = 24;
const FALLBACK_SIGNAL_SAMPLES = 96;
const SVG_WIDTH = 1800;
const LABEL_WIDTH = 126;
const RIGHT_PADDING = 16;
const TOP_PADDING = 16;
const BOTTOM_PADDING = 10;
const HEATMAP_COLUMNS = 96;

interface DatasetSignalTimelineProps {
  units: BrainUnit[];
  trace?: UnitSignalTrace;
  stimulus?: StimulusCondition;
  selectedRegion: string;
  currentFrame: number;
  isPlaying: boolean;
  highlightedUnitIds: string[];
  onTogglePlayback: () => void;
  onFrameChange: (frame: number) => void;
  onHighlightedUnitIdsChange: (unitIds: string[]) => void;
}

interface SignalRow {
  unitId: string;
  label: string;
  region: string;
  color: string;
  values: number[];
  meanRate: number;
  source: 'exported' | 'generated';
}

function hashText(text: string): number {
  let hash = 2166136261;
  for (let index = 0; index < text.length; index += 1) {
    hash ^= text.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

function normalizeValues(values: number[]): number[] {
  const safeValues = values.length > 0 ? values : [0];
  const min = Math.min(...safeValues);
  const max = Math.max(...safeValues);
  const range = max - min || 1;
  return safeValues.map((value) => (value - min) / range);
}

function generatedSignal(unit: BrainUnit, stimulus: StimulusCondition | undefined, sampleCount = FALLBACK_SIGNAL_SAMPLES): number[] {
  const stimulusHash = hashText(`${stimulus?.id ?? 'baseline'}:${stimulus?.name ?? 'stimulus'}`);
  const unitHash = hashText(`${unit.id}:${unit.region}`);
  const rateScale = Math.max(0.05, Math.min(1, unit.firingRate / 18));
  const frequency = 1.2 + (stimulusHash % 9) * 0.18 + (unitHash % 7) * 0.045;
  const phase = (unitHash % 628) / 100;

  return Array.from({ length: sampleCount }, (_, index) => {
    const t = index / Math.max(sampleCount - 1, 1);
    const carrier = (Math.sin(t * Math.PI * 2 * frequency + phase) + 1) * 0.5;
    const burst = Math.pow((Math.sin(t * Math.PI * (4 + (unitHash % 5)) + phase * 0.7) + 1) * 0.5, 9);
    const drift = (Math.sin(t * Math.PI * 2 + stimulusHash * 0.0007) + 1) * 0.5;
    return Math.max(0, unit.firingRate * (0.28 + carrier * 0.26 + burst * (0.54 + rateScale * 0.44) + drift * 0.1));
  });
}

function formatUnitLabel(unitId: string): string {
  if (unitId.length <= 10) return unitId;
  return unitId.slice(-9);
}

function rowsFromTrace(trace: UnitSignalTrace | undefined, units: BrainUnit[], selectedRegion: string): SignalRow[] {
  if (!trace?.units.length) return [];
  const unitMap = new Map(units.map((unit) => [unit.id, unit]));
  return trace.units
    .filter((series) => selectedRegion === 'ALL' || series.region === selectedRegion)
    .map((series) => {
      const unit = unitMap.get(series.unitId);
      const values = series.values.length > 0 ? series.values : [0];
      const meanRate = series.meanRate ?? values.reduce((sum, value) => sum + value, 0) / Math.max(values.length, 1);
      return {
        unitId: series.unitId,
        label: series.label ?? formatUnitLabel(series.unitId),
        region: unit?.region ?? series.region,
        color: REGION_COLORS[unit?.region ?? series.region] ?? REGION_COLORS.Other,
        values,
        meanRate,
        source: 'exported' as const
      };
    })
    .sort((left, right) => right.meanRate - left.meanRate)
    .slice(0, MAX_VISIBLE_SIGNALS);
}

function generatedRows(units: BrainUnit[], stimulus: StimulusCondition | undefined, selectedRegion: string): SignalRow[] {
  return units
    .filter((unit) => selectedRegion === 'ALL' || unit.region === selectedRegion)
    .sort((left, right) => right.firingRate - left.firingRate)
    .slice(0, MAX_VISIBLE_SIGNALS)
    .map((unit) => ({
      unitId: unit.id,
      label: formatUnitLabel(unit.id),
      region: unit.region,
      color: REGION_COLORS[unit.region] ?? REGION_COLORS.Other,
      values: generatedSignal(unit, stimulus),
      meanRate: unit.firingRate,
      source: 'generated' as const
    }));
}

function frameCountForRows(rows: SignalRow[], trace: UnitSignalTrace | undefined): number {
  const rowFrameCount = Math.max(0, ...rows.map((row) => row.values.length));
  return Math.max(trace?.timeValues.length ?? 0, rowFrameCount, 1);
}

function frameToTime(trace: UnitSignalTrace | undefined, currentFrame: number, frameCount: number): number {
  if (trace?.timeValues.length) return trace.timeValues[Math.min(currentFrame, trace.timeValues.length - 1)] ?? 0;
  const duration = trace?.durationSeconds ?? 2.4;
  return (currentFrame / Math.max(frameCount - 1, 1)) * duration;
}

function wrappedFrameIndex(currentFrame: number, columnIndex: number, columnCount: number, frameCount: number): number {
  if (frameCount <= 1) return 0;
  const rawIndex = currentFrame - columnCount + 1 + columnIndex;
  return ((rawIndex % frameCount) + frameCount) % frameCount;
}

function heatmapOpacity(value: number, columnIndex: number, columnCount: number, highlighted: boolean): number {
  const temporalFade = 0.5 + (columnIndex / Math.max(columnCount - 1, 1)) * 0.5;
  const activity = 0.08 + Math.pow(Math.max(0, Math.min(1, value)), 0.72) * 0.74;
  const highlightBoost = highlighted ? 0.12 : 0;
  return Math.min(0.96, (activity + highlightBoost) * temporalFade);
}

export default function DatasetSignalTimeline({
  units,
  trace,
  stimulus,
  selectedRegion,
  currentFrame,
  isPlaying,
  highlightedUnitIds,
  onTogglePlayback,
  onFrameChange,
  onHighlightedUnitIdsChange
}: DatasetSignalTimelineProps) {
  const exportedRows = useMemo(() => rowsFromTrace(trace, units, selectedRegion), [trace, units, selectedRegion]);
  const rows = useMemo(
    () => (exportedRows.length > 0 ? exportedRows : generatedRows(units, stimulus, selectedRegion)),
    [exportedRows, selectedRegion, stimulus, units]
  );
  const rowKey = rows.map((row) => row.unitId).join('|');
  const frameCount = frameCountForRows(rows, trace);
  const safeFrame = Math.max(0, Math.min(currentFrame, frameCount - 1));
  const columnCount = Math.min(HEATMAP_COLUMNS, Math.max(frameCount, 1));
  const heatmapWidth = SVG_WIDTH - LABEL_WIDTH - RIGHT_PADDING;
  const cellWidth = heatmapWidth / Math.max(columnCount, 1);
  const laneHeight = 8.4;
  const laneGap = 1.6;
  const chartHeight = TOP_PADDING + BOTTOM_PADDING + rows.length * laneHeight + Math.max(0, rows.length - 1) * laneGap;
  const highlightedSet = new Set(highlightedUnitIds);
  const activeTime = frameToTime(trace, safeFrame, frameCount);
  const signalSource = rows[0]?.source === 'exported' ? 'exported heatmap' : 'generated heatmap';

  useEffect(() => {
    if (rows.length === 0) return;
    onHighlightedUnitIdsChange(rows.slice(0, Math.min(12, rows.length)).map((row) => row.unitId));
  }, [onHighlightedUnitIdsChange, rowKey, rows]);

  return (
    <section className="dataset-signal-panel" aria-label="Selected stimulus unit signals">
      <div className="dataset-signal-header">
        <button className="icon-button dataset-signal-play" onClick={onTogglePlayback} aria-label={isPlaying ? 'Pause unit signal playback' : 'Play unit signal playback'} title={isPlaying ? 'Pause' : 'Play'}>
          {isPlaying ? <Pause size={17} /> : <Play size={17} />}
        </button>
        <div className="dataset-signal-title">
          <strong>Unit signals</strong>
          <span>
            {rows.length} units | {signalSource} | streaming | t={activeTime.toFixed(2)}s
          </span>
        </div>
        <input
          className="dataset-signal-scrubber"
          type="range"
          min="0"
          max={Math.max(frameCount - 1, 0)}
          value={safeFrame}
          onChange={(event) => onFrameChange(Number(event.currentTarget.value))}
          aria-label="Unit signal playback frame"
        />
      </div>

      <svg viewBox={`0 0 ${SVG_WIDTH} ${chartHeight}`} preserveAspectRatio="none" className="dataset-signal-svg dataset-signal-heatmap" role="img" aria-label="Streaming unit firing-rate heatmap for selected stimulus">
        <rect className="dataset-signal-stream-glow" x={SVG_WIDTH - RIGHT_PADDING - cellWidth * 3} y="8" width={cellWidth * 3} height={chartHeight - 14} />
        {rows.map((row, rowIndex) => {
          const top = TOP_PADDING + rowIndex * (laneHeight + laneGap);
          const normalized = normalizeValues(row.values);
          const isHighlighted = highlightedSet.has(row.unitId);
          return (
            <g
              key={row.unitId}
              className={`dataset-signal-row dataset-signal-heatmap-row ${isHighlighted ? 'highlighted' : ''}`}
              onClick={() => {
                const next = isHighlighted ? highlightedUnitIds.filter((unitId) => unitId !== row.unitId) : [...highlightedUnitIds, row.unitId];
                onHighlightedUnitIdsChange(next.slice(-16));
              }}
            >
              <rect className="dataset-signal-row-hitbox" x="0" y={top - 2} width={SVG_WIDTH} height={laneHeight + 4} rx="4" />
              <circle cx="12" cy={top + laneHeight * 0.5} r="2.2" fill={row.color} />
              <text x="22" y={top + laneHeight * 0.5 + 2.3}>{row.region}</text>
              <text x="70" y={top + laneHeight * 0.5 + 2.3}>{row.label}</text>
              {Array.from({ length: columnCount }, (_, columnIndex) => {
                const frameIndex = wrappedFrameIndex(safeFrame, columnIndex, columnCount, frameCount);
                const value = normalized[frameIndex % Math.max(normalized.length, 1)] ?? 0;
                const opacity = heatmapOpacity(value, columnIndex, columnCount, isHighlighted);
                return (
                  <rect
                    key={`${row.unitId}:${columnIndex}`}
                    className="dataset-signal-heatmap-cell"
                    x={LABEL_WIDTH + columnIndex * cellWidth + 0.45}
                    y={top}
                    width={Math.max(1.4, cellWidth - 0.9)}
                    height={laneHeight}
                    rx="1.3"
                    opacity={opacity}
                    style={{ fill: row.color }}
                  />
                );
              })}
              <rect
                className="dataset-signal-current-cell"
                x={LABEL_WIDTH + (columnCount - 1) * cellWidth + 0.45}
                y={top - 0.4}
                width={Math.max(1.4, cellWidth - 0.9)}
                height={laneHeight + 0.8}
                rx="1.5"
              />
            </g>
          );
        })}
        <line className="dataset-signal-stream-edge" x1={SVG_WIDTH - RIGHT_PADDING} y1="8" x2={SVG_WIDTH - RIGHT_PADDING} y2={chartHeight - 7} />
      </svg>
    </section>
  );
}
/*
import { useEffect, useMemo } from 'react';
import { Pause, Play } from 'lucide-react';
import { REGION_COLORS } from '../fallbackData';
import type { BrainUnit, StimulusCondition, UnitSignalTrace } from '../types';

const MAX_VISIBLE_SIGNALS = 24;
const FALLBACK_SIGNAL_SAMPLES = 96;
const SVG_WIDTH = 1800;
const LABEL_WIDTH = 118;
const RIGHT_PADDING = 16;
const TOP_PADDING = 16;
const BOTTOM_PADDING = 10;

interface DatasetSignalTimelineProps {
  units: BrainUnit[];
  trace?: UnitSignalTrace;
  stimulus?: StimulusCondition;
  selectedRegion: string;
  currentFrame: number;
  isPlaying: boolean;
  highlightedUnitIds: string[];
  onTogglePlayback: () => void;
  onFrameChange: (frame: number) => void;
  onHighlightedUnitIdsChange: (unitIds: string[]) => void;
}

interface SignalRow {
  unitId: string;
  label: string;
    const rowKey = rows.map((row) => row.unitId).join('|');
    const frameCount = frameCountForRows(rows, trace);
    const safeFrame = Math.max(0, Math.min(currentFrame, frameCount - 1));
    const columnCount = Math.min(HEATMAP_COLUMNS, Math.max(frameCount, 1));
    const heatmapWidth = SVG_WIDTH - LABEL_WIDTH - RIGHT_PADDING;
    const cellWidth = heatmapWidth / Math.max(columnCount, 1);
    const laneHeight = 8.4;
    const laneGap = 1.6;
    const chartHeight = TOP_PADDING + BOTTOM_PADDING + rows.length * laneHeight + Math.max(0, rows.length - 1) * laneGap;
    const highlightedSet = new Set(highlightedUnitIds);
    const activeTime = frameToTime(trace, safeFrame, frameCount);
    const signalSource = rows[0]?.source === 'exported' ? 'exported heatmap' : 'generated heatmap';
}

function hashText(text: string): number {
  let hash = 2166136261;
  for (let index = 0; index < text.length; index += 1) {
    hash ^= text.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

function normalizeValues(values: number[]): number[] {
  const safeValues = values.length > 0 ? values : [0];
  const min = Math.min(...safeValues);
  const max = Math.max(...safeValues);
  const range = max - min || 1;
  return safeValues.map((value) => (value - min) / range);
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

function generatedSignal(unit: BrainUnit, stimulus: StimulusCondition | undefined, sampleCount = FALLBACK_SIGNAL_SAMPLES): number[] {
  const stimulusHash = hashText(`${stimulus?.id ?? 'baseline'}:${stimulus?.name ?? 'stimulus'}`);
  const unitHash = hashText(`${unit.id}:${unit.region}`);
  const rateScale = Math.max(0.05, Math.min(1, unit.firingRate / 18));
  const frequency = 1.2 + (stimulusHash % 9) * 0.18 + (unitHash % 7) * 0.045;
  const phase = (unitHash % 628) / 100;

  return Array.from({ length: sampleCount }, (_, index) => {
    const t = index / Math.max(sampleCount - 1, 1);
    const carrier = (Math.sin(t * Math.PI * 2 * frequency + phase) + 1) * 0.5;
    const burst = Math.pow((Math.sin(t * Math.PI * (4 + (unitHash % 5)) + phase * 0.7) + 1) * 0.5, 9);
    const drift = (Math.sin(t * Math.PI * 2 + stimulusHash * 0.0007) + 1) * 0.5;
    return Math.max(0, unit.firingRate * (0.28 + carrier * 0.26 + burst * (0.54 + rateScale * 0.44) + drift * 0.1));
  });
}

function formatUnitLabel(unitId: string): string {
  if (unitId.length <= 10) return unitId;
  return unitId.slice(-9);
}

function rowsFromTrace(trace: UnitSignalTrace | undefined, units: BrainUnit[], selectedRegion: string): SignalRow[] {
  if (!trace?.units.length) return [];
  const unitMap = new Map(units.map((unit) => [unit.id, unit]));
  return trace.units
    .filter((series) => selectedRegion === 'ALL' || series.region === selectedRegion)
    .map((series) => {
      const unit = unitMap.get(series.unitId);
      const values = series.values.length > 0 ? series.values : [0];
      const meanRate = series.meanRate ?? values.reduce((sum, value) => sum + value, 0) / Math.max(values.length, 1);
      return {
        unitId: series.unitId,
        label: series.label ?? formatUnitLabel(series.unitId),
        region: unit?.region ?? series.region,
        color: REGION_COLORS[unit?.region ?? series.region] ?? REGION_COLORS.Other,
        values,
        meanRate,
        source: 'exported' as const
      };
    })
    .sort((left, right) => right.meanRate - left.meanRate)
    .slice(0, MAX_VISIBLE_SIGNALS);
}

function generatedRows(units: BrainUnit[], stimulus: StimulusCondition | undefined, selectedRegion: string): SignalRow[] {
  return units
    .filter((unit) => selectedRegion === 'ALL' || unit.region === selectedRegion)
    .sort((left, right) => right.firingRate - left.firingRate)
    .slice(0, MAX_VISIBLE_SIGNALS)
    .map((unit) => ({
      unitId: unit.id,
      label: formatUnitLabel(unit.id),
      region: unit.region,
      color: REGION_COLORS[unit.region] ?? REGION_COLORS.Other,
      values: generatedSignal(unit, stimulus),
      meanRate: unit.firingRate,
      source: 'generated' as const
    }));
}

function frameCountForRows(rows: SignalRow[], trace: UnitSignalTrace | undefined): number {
  const rowFrameCount = Math.max(0, ...rows.map((row) => row.values.length));
  return Math.max(trace?.timeValues.length ?? 0, rowFrameCount, 1);
}

function frameToTime(trace: UnitSignalTrace | undefined, currentFrame: number, frameCount: number): number {
  if (trace?.timeValues.length) return trace.timeValues[Math.min(currentFrame, trace.timeValues.length - 1)] ?? 0;
  const duration = trace?.durationSeconds ?? 2.4;
  return (currentFrame / Math.max(frameCount - 1, 1)) * duration;
}

export default function DatasetSignalTimeline({
  units,
  trace,
  stimulus,
  selectedRegion,
  currentFrame,
  isPlaying,
  highlightedUnitIds,
  onTogglePlayback,
  onFrameChange,
  onHighlightedUnitIdsChange
}: DatasetSignalTimelineProps) {
  const exportedRows = useMemo(() => rowsFromTrace(trace, units, selectedRegion), [trace, units, selectedRegion]);
  const rows = useMemo(
    () => (exportedRows.length > 0 ? exportedRows : generatedRows(units, stimulus, selectedRegion)),
    [exportedRows, selectedRegion, stimulus, units]
  );
  const rowKey = rows.map((row) => row.unitId).join('|');
  const frameCount = frameCountForRows(rows, trace);
  const safeFrame = Math.max(0, Math.min(currentFrame, frameCount - 1));
  const playheadX = LABEL_WIDTH + (safeFrame / Math.max(frameCount - 1, 1)) * (SVG_WIDTH - LABEL_WIDTH - RIGHT_PADDING);
  const laneHeight = 7.4;
  const laneGap = 2.1;
  const chartHeight = TOP_PADDING + BOTTOM_PADDING + rows.length * laneHeight + Math.max(0, rows.length - 1) * laneGap;
  const highlightedSet = new Set(highlightedUnitIds);
  const activeTime = frameToTime(trace, safeFrame, frameCount);
  const signalSource = rows[0]?.source === 'exported' ? 'exported traces' : 'generated traces';

  useEffect(() => {
    if (rows.length === 0) return;
    onHighlightedUnitIdsChange(rows.slice(0, Math.min(12, rows.length)).map((row) => row.unitId));
  }, [onHighlightedUnitIdsChange, rowKey, rows]);

  return (
    <section className="dataset-signal-panel" aria-label="Selected stimulus unit signals">
      <div className="dataset-signal-header">
        <button className="icon-button dataset-signal-play" onClick={onTogglePlayback} aria-label={isPlaying ? 'Pause unit signal playback' : 'Play unit signal playback'} title={isPlaying ? 'Pause' : 'Play'}>
          {isPlaying ? <Pause size={17} /> : <Play size={17} />}
        </button>
        <div className="dataset-signal-title">
          <strong>Unit signals</strong>
          <span>
            {rows.length} units | {signalSource} | t={activeTime.toFixed(2)}s
          </span>
        </div>
        <input
          className="dataset-signal-scrubber"
          type="range"
          min="0"
          max={Math.max(frameCount - 1, 0)}
          value={safeFrame}
          onChange={(event) => onFrameChange(Number(event.currentTarget.value))}
          aria-label="Unit signal playback frame"
        />
      </div>

      <svg viewBox={`0 0 ${SVG_WIDTH} ${chartHeight}`} preserveAspectRatio="none" className="dataset-signal-svg" role="img" aria-label="Unit firing-rate traces for selected stimulus">
        <line className="dataset-signal-playhead" x1={playheadX} y1="10" x2={playheadX} y2={chartHeight - 8} />
        {rows.map((row, rowIndex) => {
          const top = TOP_PADDING + rowIndex * (laneHeight + laneGap);
          const normalized = normalizeValues(row.values);
          const points = normalized.map((value, valueIndex) => ({
            x: LABEL_WIDTH + (valueIndex / Math.max(normalized.length - 1, 1)) * (SVG_WIDTH - LABEL_WIDTH - RIGHT_PADDING),
            y: top + laneHeight - value * laneHeight
          }));
          const path = smoothPath(points);
          const isHighlighted = highlightedSet.has(row.unitId);
          return (
            <g
              key={row.unitId}
              className={`dataset-signal-row ${isHighlighted ? 'highlighted' : ''}`}
              onClick={() => {
                const next = isHighlighted ? highlightedUnitIds.filter((unitId) => unitId !== row.unitId) : [...highlightedUnitIds, row.unitId];
                onHighlightedUnitIdsChange(next.slice(-16));
              }}
            >
              <rect x="0" y={top - 3} width={SVG_WIDTH} height={laneHeight + 6} rx="5" />
              <circle cx="12" cy={top + laneHeight * 0.5} r="2.2" fill={row.color} />
              <text x="22" y={top + laneHeight * 0.5 + 2.3}>{row.region}</text>
              <text x="66" y={top + laneHeight * 0.5 + 2.3}>{row.label}</text>
              <path d={path} fill="none" stroke={row.color} strokeWidth={isHighlighted ? 1.8 : 1.05} strokeLinecap="round" strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
              <path d={`${path} L${SVG_WIDTH - RIGHT_PADDING},${(top + laneHeight).toFixed(1)} L${LABEL_WIDTH},${(top + laneHeight).toFixed(1)} Z`} fill={row.color} opacity={isHighlighted ? 0.09 : 0.035} />
              {points[Math.min(safeFrame, points.length - 1)] ? (
                <circle
                  cx={points[Math.min(safeFrame, points.length - 1)].x}
                  cy={points[Math.min(safeFrame, points.length - 1)].y}
                  r={isHighlighted ? 2.7 : 2}
                  fill={row.color}
                  stroke="#ffffff"
                  strokeWidth="1.1"
                  vectorEffect="non-scaling-stroke"
                />
              ) : null}
            </g>
          );
        })}
      </svg>
    </section>
  );
}
*/