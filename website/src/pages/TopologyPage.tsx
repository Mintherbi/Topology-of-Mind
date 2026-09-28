import { useEffect, useMemo, useRef, useState } from 'react';
import { SignalTracePanel } from '../components/Charts';
import TopologyMorphScene from '../components/TopologyMorphScene';
import TopologyStepAxis from '../components/TopologyStepAxis';
import type { Point3D, SiteData, TopologyFrame, TopologyRegion } from '../types';
import { REGION_COLORS } from '../fallbackData';
import { buildTopologyStepLayouts, type ProjectionMode, type TopologyStepKey } from '../utils/topologyLayouts';

interface TopologyPageProps {
  data: SiteData;
}

const steps: Array<{ key: TopologyStepKey; label: string }> = [
  { key: 'signal', label: 'Signal' },
  { key: 'state', label: 'Neural State Space' },
  { key: 'projection', label: 'PCA/UMAP' },
  { key: 'vr', label: 'Vietoris-Rips' },
  { key: 'topology', label: 'Topology' }
];

const VR_TRAILING_WINDOW_SECONDS = 2;
const VR_MIN_WINDOW_POINTS = 72;
const MAX_DISPLAY_FRAMES = 900;
const MAX_DISPLAY_CLOUD_POINTS = 900;
const MORPH_TRANSITION_MS = 520;
const SIGNAL_HANDOFF_MS = 720;
const SIGNAL_CHANNEL_COUNT = 6;

interface PlaybackTimeValues {
  values: number[];
  source: 'real' | 'demo';
}

interface SignalChannel {
  label: string;
  values: number[];
  color: string;
}

interface TimeWindowResult {
  points: Point3D[];
  originalIndices: number[];
  activePointIndex: number;
  startTime: number;
  endTime: number;
  duration: number;
  sampleCount: number;
}

interface ViewportBox {
  left: number;
  top: number;
  width: number;
  height: number;
}

interface SignalHandoffState {
  from: ViewportBox;
  to: ViewportBox;
  phase: 'staged' | 'moving';
}

function viewportBoxForElement(element: Element | null): ViewportBox | null {
  if (!element) return null;
  const rect = element.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return null;
  return { left: rect.left, top: rect.top, width: rect.width, height: rect.height };
}

function sourceSignalSubsetBox(element: Element | null): ViewportBox | null {
  const box = viewportBoxForElement(element);
  if (!box) return null;
  return { ...box, height: box.height * 0.56 };
}

function attachRegion(points: Point3D[], region: string): Point3D[] {
  return points.map((point) => (point.region === region ? point : { ...point, region }));
}

function sampleEvenly<T>(items: T[], maxItems: number): T[] {
  if (items.length <= maxItems) return items;
  if (maxItems <= 1) return items.slice(0, Math.max(0, maxItems));

  const lastIndex = items.length - 1;
  return Array.from({ length: maxItems }, (_, index) => {
    const sourceIndex = Math.round((index / (maxItems - 1)) * lastIndex);
    return items[sourceIndex];
  });
}

function getDisplayFrameSequence(topology: TopologyRegion | undefined): TopologyFrame[] {
  const source = topology?.trajectory?.length ? topology.trajectory : topology?.points ?? [];
  return sampleEvenly(source, MAX_DISPLAY_FRAMES);
}

function getDisplayCloudPoints(topology: TopologyRegion): Point3D[] {
  const source = topology.points.length ? topology.points : topology.trajectory ?? [];
  return sampleEvenly(source, MAX_DISPLAY_CLOUD_POINTS);
}

function signalFromPoints(points: Array<Point3D & { signal?: number }>): number[] {
  if (points.length === 0) return [0];
  const rawValues = points.map((point, index) => {
    const radius = Math.sqrt(point.x * point.x + point.y * point.y + point.z * point.z);
    const phase = Math.sin(index * 0.17) * 0.18 + Math.cos(index * 0.071) * 0.11;
    return (point.signal ?? point.value ?? radius) + phase;
  });
  const min = Math.min(...rawValues);
  const max = Math.max(...rawValues);
  const range = max - min || 1;
  return rawValues.map((value) => 0.08 + ((value - min) / range) * 0.92);
}

function normalizeValues(values: number[]): number[] {
  if (values.length === 0) return [0];
  const min = Math.min(...values);
  const max = Math.max(...values);
  const range = max - min || 1;
  return values.map((value) => 0.08 + ((value - min) / range) * 0.92);
}

function fallbackSignalValues(points: TopologyFrame[], channelIndex: number): number[] {
  switch (channelIndex % SIGNAL_CHANNEL_COUNT) {
    case 0:
      return points.map((point, index) => point.x + Math.sin(index * 0.07) * 0.05);
    case 1:
      return points.map((point, index) => point.y + Math.cos(index * 0.09) * 0.05);
    case 2:
      return points.map((point, index) => point.z + Math.sin(index * 0.13 + 0.7) * 0.04);
    case 3:
      return signalFromPoints(points);
    case 4:
      return points.map((point, index) => Math.sqrt(point.x * point.x + point.y * point.y) + Math.sin(index * 0.11 + 0.4) * 0.05);
    default:
      return points.map((point, index) => point.x - point.y + point.z * 0.7 + Math.cos(index * 0.05 + 0.8) * 0.04);
  }
}

function signalChannelsFromPoints(points: TopologyFrame[], baseColor: string): SignalChannel[] {
  const palette = [baseColor, '#8c7760', '#29465a', '#687279', '#9a5f55', '#5f7c68'];
  return Array.from({ length: SIGNAL_CHANNEL_COUNT }, (_, channelIndex) => {
    const hasExplicitChannel = points.some((point) => {
      const value = point.signals?.[channelIndex];
      return typeof value === 'number' && Number.isFinite(value);
    });
    const values = hasExplicitChannel
      ? points.map((point) => {
          const value = point.signals?.[channelIndex];
          return typeof value === 'number' && Number.isFinite(value) ? value : 0;
        })
      : fallbackSignalValues(points, channelIndex);

    return {
      label: `Ch ${channelIndex + 1}`,
      values: normalizeValues(values),
      color: palette[channelIndex % palette.length]
    };
  });
}

function deriveTimeValues(points: TopologyFrame[]): PlaybackTimeValues {
  if (points.length === 0) return { values: [0], source: 'demo' };
  const rawTimes = points.map((point) => (typeof point.time === 'number' && Number.isFinite(point.time) ? point.time : null));
  const hasRealTime = rawTimes.some((timeValue) => timeValue !== null);
  if (!hasRealTime) {
    return { values: points.map((_, index) => index / 30), source: 'demo' };
  }

  const filledTimes = rawTimes.reduce<number[]>((times, timeValue, index) => {
    if (timeValue !== null) {
      times.push(timeValue);
      return times;
    }
    const previousTime = times[index - 1] ?? 0;
    times.push(previousTime + 1 / 30);
    return times;
  }, []);
  const firstTime = filledTimes[0] ?? 0;
  return { values: filledTimes.map((timeValue) => Math.max(0, timeValue - firstTime)), source: 'real' };
}

function frameForTime(timeValues: number[], playbackTime: number): number {
  if (timeValues.length <= 1) return 0;
  let low = 0;
  let high = timeValues.length - 1;
  while (low <= high) {
    const middle = Math.floor((low + high) / 2);
    if (timeValues[middle] <= playbackTime) low = middle + 1;
    else high = middle - 1;
  }
  return Math.max(0, Math.min(high, timeValues.length - 1));
}

function buildTrailingTimeWindow(
  points: Point3D[],
  timeValues: number[],
  currentFrame: number,
  currentTime: number,
  windowSeconds: number = VR_TRAILING_WINDOW_SECONDS,
  minWindowPoints: number = VR_MIN_WINDOW_POINTS
): TimeWindowResult {
  if (points.length === 0) {
    return {
      points: [],
      originalIndices: [],
      activePointIndex: -1,
      startTime: 0,
      endTime: 0,
      duration: 0,
      sampleCount: 0
    };
  }

  const activeFrame = Math.max(0, Math.min(points.length - 1, currentFrame));
  const frameTime = timeValues[activeFrame];
  const endTime = typeof frameTime === 'number' && Number.isFinite(frameTime) ? frameTime : currentTime;
  const firstTime = typeof timeValues[0] === 'number' && Number.isFinite(timeValues[0]) ? timeValues[0] : 0;
  const requestedStartTime = Math.max(firstTime, endTime - windowSeconds);
  const originalIndices: number[] = [];

  for (let index = 0; index <= activeFrame; index += 1) {
    const sampleTime = typeof timeValues[index] === 'number' && Number.isFinite(timeValues[index]) ? timeValues[index] : index / 30;
    if (sampleTime >= requestedStartTime && sampleTime <= endTime) originalIndices.push(index);
  }

  if (!originalIndices.includes(activeFrame)) originalIndices.push(activeFrame);

  if (originalIndices.length < minWindowPoints) {
    const targetCount = Math.min(points.length, Math.max(minWindowPoints, originalIndices.length));
    const startIndex = Math.max(0, Math.min(activeFrame, points.length - targetCount));
    const endIndex = Math.min(points.length - 1, startIndex + targetCount - 1);
    for (let index = startIndex; index <= endIndex; index += 1) {
      if (!originalIndices.includes(index)) originalIndices.push(index);
    }
  }

  originalIndices.sort((first, second) => first - second);

  const startTime = originalIndices.length > 0 ? timeValues[originalIndices[0]] ?? requestedStartTime : requestedStartTime;
  const finalIndex = originalIndices[originalIndices.length - 1] ?? activeFrame;
  const finalTime = timeValues[finalIndex] ?? endTime;
  return {
    points: originalIndices.map((index) => points[index]),
    originalIndices,
    activePointIndex: originalIndices.indexOf(activeFrame),
    startTime,
    endTime: finalTime,
    duration: Math.max(0, finalTime - startTime),
    sampleCount: originalIndices.length
  };
}

export default function TopologyPage({ data }: TopologyPageProps) {
  const [activeStep, setActiveStep] = useState(0);
  const [isTransitioning, setIsTransitioning] = useState(false);
  const [epsilon, setEpsilon] = useState(0.42);
  const [region, setRegion] = useState(data.topology[0]?.region ?? 'VISp');
  const [currentFrame, setCurrentFrame] = useState(0);
  const [projectionMode, setProjectionMode] = useState<ProjectionMode>('pca');
  const [isPlaying, setIsPlaying] = useState(() => {
    const initialTopology = data.topology[0];
    const initialFrameCount = initialTopology?.trajectory?.length || initialTopology?.points.length || 0;
    return initialFrameCount > 1;
  });
  const [speed, setSpeed] = useState(1);
  const [signalHandoff, setSignalHandoff] = useState<SignalHandoffState | null>(null);
  const playbackRef = useRef({ lastTime: 0, playbackTime: 0 });
  const currentFrameRef = useRef(0);
  const transitionTimerRef = useRef<number | undefined>(undefined);
  const signalOverlayRef = useRef<HTMLDivElement | null>(null);
  const stateSignalStripRef = useRef<HTMLDivElement | null>(null);
  const pendingHandoffFromRef = useRef<ViewportBox | null>(null);
  const handoffTimerRef = useRef<number | undefined>(undefined);
  const handoffMoveTimerRef = useRef<number | undefined>(undefined);
  const handoffFrameRef = useRef<number | undefined>(undefined);
  const activeTopology = data.topology.find((item) => item.region === region) ?? data.topology[0];
  const frameSequence = useMemo<TopologyFrame[]>(() => getDisplayFrameSequence(activeTopology), [activeTopology]);
  const playbackTimes = useMemo(() => deriveTimeValues(frameSequence), [frameSequence]);
  const timeValues = playbackTimes.values;
  const totalTime = timeValues[timeValues.length - 1] ?? 0;
  const totalFrames = Math.max(frameSequence.length, 1);
  const color = REGION_COLORS[activeTopology?.region ?? 'Other'] ?? REGION_COLORS.Other;
  const activePoints = useMemo(() => attachRegion(frameSequence, activeTopology?.region ?? region), [activeTopology, frameSequence, region]);
  const activeTopologyPoints = useMemo(
    () => (activeTopology ? attachRegion(getDisplayCloudPoints(activeTopology), activeTopology.region) : []),
    [activeTopology]
  );
  const signalChannels = useMemo(() => signalChannelsFromPoints(frameSequence, color), [color, frameSequence]);
  const stateSignalChannels = useMemo(() => signalChannels.slice(0, 3), [signalChannels]);
  const stateCoordinateValues = useMemo(
    () =>
      stateSignalChannels.map((channel) => {
        const frameIndex = Math.max(0, Math.min(currentFrame, channel.values.length - 1));
        return channel.values[frameIndex] ?? 0;
      }),
    [currentFrame, stateSignalChannels]
  );
  const stateCoordinateText = `[CH1, CH2, CH3] = [${stateCoordinateValues.map((value) => value.toFixed(2)).join(', ')}]`;
  const currentTime = timeValues[currentFrame] ?? 0;
  const timestampSource = playbackTimes.source === 'real' ? 'real' : 'demo';
  const canPlay = totalFrames > 1 && totalTime > 0;
  const vrWindow = useMemo(
    () => buildTrailingTimeWindow(activePoints, timeValues, currentFrame, currentTime),
    [activePoints, timeValues, currentFrame, currentTime]
  );
  const activeStepKey = steps[activeStep]?.key ?? 'signal';
  const isStateStep = activeStepKey === 'state';
  const isProjectionStep = activeStepKey === 'projection';
  const isTopologyStep = activeStepKey === 'topology';
  const topologyLayouts = useMemo(
    () => buildTopologyStepLayouts({
      frames: activePoints,
      topologyPoints: activeTopologyPoints,
      signalChannels,
      projectionMode,
      policy: activeTopology?.policy,
      region: activeTopology?.region ?? region,
      epsilon,
      vrOriginalIndices: vrWindow.originalIndices
    }),
    [activePoints, activeTopologyPoints, signalChannels, projectionMode, activeTopology?.policy, activeTopology?.region, region, epsilon, vrWindow.originalIndices]
  );

  const updatePlaybackFrame = (nextFrame: number) => {
    const boundedFrame = Math.max(0, Math.min(totalFrames - 1, Math.floor(nextFrame)));
    currentFrameRef.current = boundedFrame;
    playbackRef.current.playbackTime = timeValues[boundedFrame] ?? 0;
    setCurrentFrame(boundedFrame);
  };

  useEffect(() => {
    if (data.topology.length === 0) return;
    if (!data.topology.some((item) => item.region === region)) {
      setRegion(data.topology[0].region);
      updatePlaybackFrame(0);
    }
  }, [data.topology, region]);

  useEffect(() => {
    setCurrentFrame((frame) => {
      const boundedFrame = Math.max(0, Math.min(frame, totalFrames - 1));
      currentFrameRef.current = boundedFrame;
      playbackRef.current.playbackTime = timeValues[boundedFrame] ?? 0;
      return boundedFrame;
    });
  }, [timeValues, totalFrames]);

  useEffect(() => {
    currentFrameRef.current = currentFrame;
  }, [currentFrame]);

  useEffect(() => {
    if (!isPlaying || !canPlay) return;
    playbackRef.current = { lastTime: performance.now(), playbackTime: timeValues[currentFrameRef.current] ?? 0 };
    let frameId = 0;

    const tick = (time: number) => {
      const elapsedMs = time - playbackRef.current.lastTime;
      playbackRef.current.lastTime = time;
      const nextPlaybackTime = playbackRef.current.playbackTime + (elapsedMs / 1000) * Math.max(0.01, speed);
      playbackRef.current.playbackTime = nextPlaybackTime >= totalTime ? nextPlaybackTime % totalTime : nextPlaybackTime;
      const nextFrame = frameForTime(timeValues, playbackRef.current.playbackTime);
      currentFrameRef.current = nextFrame;
      setCurrentFrame(nextFrame);
      frameId = window.requestAnimationFrame(tick);
    };

    frameId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(frameId);
  }, [isPlaying, canPlay, speed, timeValues, totalTime]);

  useEffect(() => {
    return () => {
      if (transitionTimerRef.current !== undefined) window.clearTimeout(transitionTimerRef.current);
      if (handoffTimerRef.current !== undefined) window.clearTimeout(handoffTimerRef.current);
      if (handoffMoveTimerRef.current !== undefined) window.clearTimeout(handoffMoveTimerRef.current);
      if (handoffFrameRef.current !== undefined) window.cancelAnimationFrame(handoffFrameRef.current);
    };
  }, []);

  useEffect(() => {
    if (!isStateStep || !pendingHandoffFromRef.current) return;
    const from = pendingHandoffFromRef.current;
    pendingHandoffFromRef.current = null;

    handoffFrameRef.current = window.requestAnimationFrame(() => {
      handoffFrameRef.current = window.requestAnimationFrame(() => {
        const targetElement = stateSignalStripRef.current?.querySelector<HTMLElement>('.standalone-signal-trace') ?? stateSignalStripRef.current;
        const to = viewportBoxForElement(targetElement);
        if (!to) {
          setSignalHandoff(null);
          return;
        }

        if (handoffTimerRef.current !== undefined) window.clearTimeout(handoffTimerRef.current);
        if (handoffMoveTimerRef.current !== undefined) window.clearTimeout(handoffMoveTimerRef.current);
        setSignalHandoff({ from, to, phase: 'staged' });
        handoffMoveTimerRef.current = window.setTimeout(() => {
          setSignalHandoff({ from, to, phase: 'moving' });
          handoffMoveTimerRef.current = undefined;
        }, 48);
        handoffTimerRef.current = window.setTimeout(() => {
          setSignalHandoff(null);
          handoffTimerRef.current = undefined;
        }, SIGNAL_HANDOFF_MS + 48);
      });
    });
  }, [isStateStep]);

  const primeSignalHandoff = () => {
    const sourceElement = signalOverlayRef.current?.querySelector<HTMLElement>('.standalone-signal-trace') ?? signalOverlayRef.current;
    pendingHandoffFromRef.current = sourceSignalSubsetBox(sourceElement);
  };

  const navigateToStep = (nextStep: number) => {
    if (isTransitioning) return;
    const boundedStep = Math.max(0, Math.min(steps.length - 1, nextStep));
    if (boundedStep === activeStep) return;
    const nextStepKey = steps[boundedStep]?.key;
    if (activeStepKey === 'signal' && nextStepKey === 'state') primeSignalHandoff();
    else pendingHandoffFromRef.current = null;
    setActiveStep(boundedStep);
    setIsTransitioning(true);
    if (transitionTimerRef.current !== undefined) window.clearTimeout(transitionTimerRef.current);
    transitionTimerRef.current = window.setTimeout(() => {
      setIsTransitioning(false);
      transitionTimerRef.current = undefined;
    }, MORPH_TRANSITION_MS);
  };

  const signalHandoffBox = signalHandoff ? (signalHandoff.phase === 'moving' ? signalHandoff.to : signalHandoff.from) : null;

  return (
    <section className="topology-page">
      <div className="topology-stage">
        <div className="topology-left-rail">
          <div className="section-heading compact tab-stage-heading topology-stage-heading">
            <p className="eyebrow">From spikes to shape</p>
            <h1>Topology</h1>
            <p>Move through neural traces, state-space geometry, complexes, and region-specific topological coordinates.</p>
          </div>

          <aside className={`tool-panel topology-playback-panel${isStateStep ? ' state-signal-active' : ''}`} aria-label="Topology playback controls">
            <div className="panel-title">
              <span>Playback controls</span>
            </div>
            <label className="field-label">
              Region
              <select
                value={region}
                onChange={(event) => {
                  setRegion(event.target.value);
                  updatePlaybackFrame(0);
                }}
              >
                {data.topology.map((item) => (
                  <option key={item.region} value={item.region}>
                    {item.region}
                  </option>
                ))}
              </select>
            </label>

            <div className="playback-row">
              <button className="primary-action playback-button" onClick={() => setIsPlaying((playing) => !playing)} disabled={!canPlay}>
                <span>{isPlaying ? 'Pause' : 'Play'}</span>
              </button>
              <span className="timestamp-display">t={currentTime.toFixed(2)}s {timestampSource}</span>
            </div>

            <div className="frame-display">Frame {currentFrame + 1} / {totalFrames}</div>

            <label className="field-label">
              Frame
              <input
                type="range"
                min="0"
                max={totalFrames - 1}
                step="1"
                value={currentFrame}
                onChange={(event) => {
                  const nextFrame = Number(event.target.value);
                  updatePlaybackFrame(nextFrame);
                }}
              />
            </label>

            <label className="field-label">
              Speed: {speed.toFixed(2)}x
              <input type="range" min="0.25" max="3" step="0.25" value={speed} onChange={(event) => setSpeed(Number(event.target.value))} />
            </label>

            <label className="field-label">
              Epsilon: {epsilon.toFixed(2)}
              <input type="range" min="0.05" max="1" step="0.01" value={epsilon} onChange={(event) => setEpsilon(Number(event.target.value))} />
            </label>

            {isProjectionStep && (
              <div className="topology-projection-mode active">
                <span>Projection</span>
                <div className="topology-projection-toggle" role="group" aria-label="Projection mode">
                  {(['pca', 'umap'] as ProjectionMode[]).map((mode) => (
                    <button
                      key={mode}
                      type="button"
                      className={projectionMode === mode ? 'active' : ''}
                      onClick={() => setProjectionMode(mode)}
                      aria-pressed={projectionMode === mode}
                    >
                      {mode.toUpperCase()}
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div ref={stateSignalStripRef} className={`topology-state-signal-strip${isStateStep ? ' active' : ''}`} aria-hidden={!isStateStep}>
              <SignalTracePanel
                channels={stateSignalChannels}
                timeValues={timeValues}
                color={color}
                currentFrame={currentFrame}
                className="topology-state-signal-traces"
                showChannelLabels={false}
              />
              <span className="topology-state-coordinate-readout">{stateCoordinateText}</span>
            </div>
          </aside>
        </div>

        <div className="main-visual-panel topology-visual-panel">
          <div className="topology-scene-layer">
            <TopologyMorphScene
              layouts={topologyLayouts}
              activeStep={activeStepKey}
              currentFrame={currentFrame}
              color={color}
              stateCoordinateText={stateCoordinateText}
              transitionDurationMs={MORPH_TRANSITION_MS}
              className="topology-morph-scene"
            />
            <div ref={signalOverlayRef} className={`topology-signal-overlay${activeStepKey === 'signal' ? ' active' : ''}`} aria-hidden={activeStepKey !== 'signal'}>
              <SignalTracePanel channels={signalChannels} timeValues={timeValues} color={color} currentFrame={currentFrame} className="topology-signal-traces" />
            </div>
          </div>
        </div>

        {signalHandoff && signalHandoffBox && (
          <div
            className={`topology-signal-handoff ${signalHandoff.phase}`}
            style={{
              left: `${signalHandoffBox.left}px`,
              top: `${signalHandoffBox.top}px`,
              width: `${signalHandoffBox.width}px`,
              height: `${signalHandoffBox.height}px`
            }}
            aria-hidden="true"
          >
            <SignalTracePanel
              channels={stateSignalChannels}
              timeValues={timeValues}
              color={color}
              currentFrame={currentFrame}
              className="topology-handoff-signal-traces"
              showChannelLabels={false}
            />
          </div>
        )}

        <aside className="topology-metadata-panel" aria-label="Topology metadata">
          <span>Policy: {activeTopology?.policy}</span>
          <span>Structure: {activeTopology?.structureType ?? 'not classified'}</span>
          <span>Cycles: {activeTopology?.nCycles ?? 'n/a'}</span>
          <span>Coverage: {activeTopology?.coverage?.toFixed(4) ?? 'n/a'}</span>
          <span>VR window: {vrWindow.duration.toFixed(2)}s</span>
          <span>VR samples: {vrWindow.sampleCount}</span>
        </aside>

        {isTopologyStep && (
          <aside className="topology-color-index" aria-label="Topology coordinate color index">
            <span>Coordinate color index</span>
            <div className="topology-color-index-bar" aria-hidden="true" />
            <div className="topology-color-index-ticks" aria-hidden="true">
              <span>0.00</span>
              <span>0.25</span>
              <span>0.50</span>
              <span>0.75</span>
              <span>1.00</span>
            </div>
          </aside>
        )}

        <TopologyStepAxis
          steps={steps}
          activeStep={activeStep}
          isTransitioning={isTransitioning}
          onStepChange={navigateToStep}
          onPrevious={() => navigateToStep(activeStep - 1)}
          onNext={() => navigateToStep(activeStep + 1)}
        />
      </div>
    </section>
  );
}