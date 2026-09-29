import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type CSSProperties } from 'react';
import BrainScene from '../components/BrainScene';
import DatasetSignalTimeline from '../components/DatasetSignalTimeline';
import { getPublicAssetUrl, getPublicAssetUrlMap } from '../dataClient';
import { REGION_COLORS } from '../fallbackData';
import type { RenderQuality, SiteData, StimulusCondition, UnitSignalTrace } from '../types';

interface DatasetPageProps {
  data: SiteData;
}

const DATASET_SIGNAL_PLAYBACK_FPS = 12;
const ALLEN_REGION_MODEL_URLS: Record<string, string> = {
  VISp: '/models/allen_ccf/VISp_385.obj',
  VISl: '/models/allen_ccf/VISl_409.obj',
  VISam: '/models/allen_ccf/VISam_394.obj',
  VISpm: '/models/allen_ccf/VISpm_533.obj',
  VISrl: '/models/allen_ccf/VISrl_417.obj',
  CA1: '/models/allen_ccf/CA1_382.obj',
  DG: '/models/allen_ccf/DG_726.obj'
};

function StimulusFallbackPreview({ stimulus, className = '', showLabel = true }: { stimulus: StimulusCondition; className?: string; showLabel?: boolean }) {
  const name = stimulus.name.toLowerCase();
  const orientation = Number(stimulus.parameters.orientation ?? 45);
  const contrast = Number(stimulus.parameters.contrast ?? 0.75);
  const style = {
    '--stim-angle': `${orientation}deg`,
    '--stim-contrast': `${Math.max(0.25, Math.min(1, contrast))}`
  } as CSSProperties;

  return (
    <div className={`stimulus-preview ${name} ${className}`.trim()} style={style}>
      {showLabel ? <span>{stimulus.name.replaceAll('_', ' ')}</span> : null}
    </div>
  );
}

function conditionSortValue(stimulus: StimulusCondition): number {
  if (typeof stimulus.templateFrame === 'number') return stimulus.templateFrame;
  const condition = Number(stimulus.conditionId);
  return Number.isFinite(condition) ? condition : Number.MAX_SAFE_INTEGER;
}

function formatConditionLabel(stimulus: StimulusCondition): string {
  if (typeof stimulus.templateFrame === 'number') return `Frame ${stimulus.templateFrame}`;
  if (stimulus.conditionId) return `Condition ${stimulus.conditionId}`;
  return stimulus.id;
}

function formatConditionMeta(stimulus: StimulusCondition): string {
  const visibleKeys = ['orientation', 'temporal_frequency', 'spatial_frequency', 'contrast', 'color', 'duration'];
  const values = visibleKeys
    .map((key) => {
      const value = stimulus.parameters[key];
      if (value === null || value === undefined || value === '') return null;
      return `${key.replaceAll('_', ' ')} ${value}`;
    })
    .filter(Boolean)
    .slice(0, 2);
  return values.length ? values.join(' | ') : stimulus.modality.replaceAll('_', ' ');
}

function regionSwatchStyle(region: string): CSSProperties {
  if (region === 'ALL') {
    const colors = Object.entries(REGION_COLORS)
      .filter(([name]) => name !== 'Other')
      .map(([, color], index, entries) => {
        const start = Math.round((index / entries.length) * 100);
        const end = Math.round(((index + 1) / entries.length) * 100);
        return `${color} ${start}% ${end}%`;
      })
      .join(', ');

    return { background: `linear-gradient(135deg, ${colors})` };
  }

  return { backgroundColor: REGION_COLORS[region] ?? REGION_COLORS.Other };
}

function SelectedStimulusPreview({ stimulus }: { stimulus?: StimulusCondition }) {
  const [imageFailed, setImageFailed] = useState(false);

  useEffect(() => {
    setImageFailed(false);
  }, [stimulus?.id, stimulus?.imageUrl]);

  if (!stimulus) {
    return <div className="selected-stimulus-preview empty" aria-label="No stimulus selected" />;
  }

  const imageUrl = !imageFailed ? getPublicAssetUrl(stimulus.imageUrl ?? stimulus.sourcePath) : null;

  return (
    <div className="selected-stimulus-preview">
      {imageUrl ? (
        <img src={imageUrl} alt={`${formatStimulusName(stimulus.name)} ${formatConditionLabel(stimulus)}`} onError={() => setImageFailed(true)} />
      ) : (
        <StimulusFallbackPreview stimulus={stimulus} className="selected-stimulus-fallback" showLabel={false} />
      )}
    </div>
  );
}

function formatStimulusName(name: string): string {
  return name.replaceAll('_', ' ');
}

function conditionCountLabel(count: number): string {
  return count === 1 ? '1 condition' : `${count.toLocaleString()} conditions`;
}

function formatCount(value: number | null | undefined): string | null {
  return typeof value === 'number' && Number.isFinite(value) ? value.toLocaleString() : null;
}

function getInitialRenderQuality(): RenderQuality {
  if (typeof window === 'undefined' || typeof document === 'undefined') return 'balanced';
  if (window.matchMedia('(max-width: 860px)').matches) return 'balanced';

  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2', { powerPreference: 'high-performance' }) ?? canvas.getContext('webgl');
    if (!gl) return 'fallback';
    return 'balanced';
  } catch {
    return 'fallback';
  }
}

function signalTraceMatchesStimulus(trace: UnitSignalTrace, stimulus: StimulusCondition | undefined): boolean {
  if (!stimulus) return false;
  if (trace.stimulusId === stimulus.id) return true;
  if (trace.stimulusName !== stimulus.name) return false;
  if (stimulus.conditionId && trace.conditionId && String(trace.conditionId) === String(stimulus.conditionId)) return true;
  if (typeof stimulus.templateFrame === 'number' && trace.templateFrame === stimulus.templateFrame) return true;
  return false;
}

function getSignalFrameCount(trace: UnitSignalTrace | undefined): number {
  if (!trace) return 96;
  return Math.max(trace.timeValues.length, ...trace.units.map((unit) => unit.values.length), 1);
}

function DatasetSignalController({
  units,
  trace,
  stimulus,
  selectedRegion,
  highlightedUnitIds,
  onHighlightedUnitIdsChange
}: {
  units: SiteData['units'];
  trace?: UnitSignalTrace;
  stimulus?: StimulusCondition;
  selectedRegion: string;
  highlightedUnitIds: string[];
  onHighlightedUnitIdsChange: (unitIds: string[]) => void;
}) {
  const [signalFrame, setSignalFrame] = useState(0);
  const [isSignalPlaying, setIsSignalPlaying] = useState(true);
  const signalFrameCount = getSignalFrameCount(trace);

  useEffect(() => {
    setSignalFrame(0);
    setIsSignalPlaying(true);
  }, [stimulus?.id]);

  useEffect(() => {
    setSignalFrame((currentFrame) => Math.max(0, Math.min(currentFrame, signalFrameCount - 1)));
  }, [signalFrameCount]);

  useEffect(() => {
    if (!isSignalPlaying || signalFrameCount <= 1) return;
    let frameId = 0;
    let lastTick = performance.now();

    const animateSignal = (time: number) => {
      if (time - lastTick >= 1000 / DATASET_SIGNAL_PLAYBACK_FPS) {
        setSignalFrame((currentFrame) => (currentFrame + 1) % signalFrameCount);
        lastTick = time;
      }
      frameId = window.requestAnimationFrame(animateSignal);
    };

    frameId = window.requestAnimationFrame(animateSignal);
    return () => window.cancelAnimationFrame(frameId);
  }, [isSignalPlaying, signalFrameCount]);

  return (
    <DatasetSignalTimeline
      units={units}
      trace={trace}
      stimulus={stimulus}
      selectedRegion={selectedRegion}
      currentFrame={signalFrame}
      isPlaying={isSignalPlaying}
      highlightedUnitIds={highlightedUnitIds}
      onTogglePlayback={() => setIsSignalPlaying((playing) => !playing)}
      onFrameChange={(frame) => {
        setSignalFrame(frame);
        setIsSignalPlaying(false);
      }}
      onHighlightedUnitIdsChange={onHighlightedUnitIdsChange}
    />
  );
}

export default function DatasetPage({ data }: DatasetPageProps) {
  const stageRef = useRef<HTMLDivElement | null>(null);
  const [selectedStimulusFamily, setSelectedStimulusFamily] = useState(data.stimuli[0]?.name ?? 'demo');
  const [selectedStimulusId, setSelectedStimulusId] = useState(data.stimuli[0]?.id ?? '');
  const [selectedRegion, setSelectedRegion] = useState('ALL');
  const [renderedUnitCount, setRenderedUnitCount] = useState(0);
  const [renderQuality, setRenderQuality] = useState<RenderQuality>(() => getInitialRenderQuality());
  const [highlightedSignalUnitIds, setHighlightedSignalUnitIds] = useState<string[]>([]);
  const [sceneViewportOffset, setSceneViewportOffset] = useState({ x: 0, y: 0 });

  useLayoutEffect(() => {
    const stage = stageRef.current;
    if (!stage) return;

    const updateSceneViewportOffset = () => {
      if (window.innerWidth <= 860) {
        setSceneViewportOffset((current) => current.x === 0 && current.y === 0 ? current : { x: 0, y: 0 });
        return;
      }

      const leftStack = stage.querySelector<HTMLElement>('.dataset-left-stack');
      const regionPanel = stage.querySelector<HTMLElement>('.dataset-region-select-panel');
      const signalPanel = stage.querySelector<HTMLElement>('.dataset-signal-panel');
      const topbar = document.querySelector<HTMLElement>('.topbar');
      if (!leftStack || !regionPanel || !signalPanel) return;

      const stageBounds = stage.getBoundingClientRect();
      const leftBounds = leftStack.getBoundingClientRect();
      const regionBounds = regionPanel.getBoundingClientRect();
      const signalBounds = signalPanel.getBoundingClientRect();
      const topbarBounds = topbar?.getBoundingClientRect();
      const freeLeft = Math.max(leftBounds.right, regionBounds.right) + 24;
      const freeRight = stageBounds.right - 24;
      const freeTop = Math.max(stageBounds.top, topbarBounds?.bottom ?? stageBounds.top) + 16;
      const freeBottom = signalBounds.top - 24;
      if (freeRight <= freeLeft || freeBottom <= freeTop || stageBounds.width <= 0 || stageBounds.height <= 0) return;

      const x = ((freeLeft + freeRight) / 2 - (stageBounds.left + stageBounds.width / 2)) / stageBounds.width;
      const y = ((freeTop + freeBottom) / 2 - (stageBounds.top + stageBounds.height / 2)) / stageBounds.height;
      setSceneViewportOffset((current) =>
        Math.abs(current.x - x) < 0.0001 && Math.abs(current.y - y) < 0.0001 ? current : { x, y }
      );
    };

    const observedElements = [
      stage,
      stage.querySelector<HTMLElement>('.dataset-left-stack'),
      stage.querySelector<HTMLElement>('.dataset-region-select-panel'),
      stage.querySelector<HTMLElement>('.dataset-signal-panel'),
      document.querySelector<HTMLElement>('.topbar')
    ].filter((element): element is HTMLElement => element !== null);
    const resizeObserver = new ResizeObserver(updateSceneViewportOffset);
    observedElements.forEach((element) => resizeObserver.observe(element));
    window.addEventListener('resize', updateSceneViewportOffset);
    updateSceneViewportOffset();

    return () => {
      resizeObserver.disconnect();
      window.removeEventListener('resize', updateSceneViewportOffset);
    };
  }, []);

  const updateHighlightedSignalUnitIds = useCallback((unitIds: string[]) => {
    setHighlightedSignalUnitIds((currentIds) => {
      const unchanged = currentIds.length === unitIds.length && currentIds.every((unitId, index) => unitId === unitIds[index]);
      return unchanged ? currentIds : unitIds;
    });
  }, []);

  const stimulusFamilies = useMemo(() => {
    const familyMap = new Map<string, StimulusCondition[]>();
    data.stimuli.forEach((stimulus) => {
      const family = stimulus.name || 'unknown';
      familyMap.set(family, [...(familyMap.get(family) ?? []), stimulus]);
    });
    return Array.from(familyMap.entries())
      .map(([name, conditions]) => {
        const sortedConditions = [...conditions].sort((left, right) => conditionSortValue(left) - conditionSortValue(right) || left.id.localeCompare(right.id));
        return {
          name,
          conditions: sortedConditions,
          representative: sortedConditions[0],
          conditionCount: sortedConditions.length,
          modality: Array.from(new Set(sortedConditions.map((condition) => condition.modality))).sort().join(', ')
        };
      })
      .sort((left, right) => left.name.localeCompare(right.name));
  }, [data.stimuli]);

  useEffect(() => {
    if (!stimulusFamilies.length) return;
    const family = stimulusFamilies.find((item) => item.name === selectedStimulusFamily) ?? stimulusFamilies[0];
    if (family.name !== selectedStimulusFamily) {
      setSelectedStimulusFamily(family.name);
    }
    if (!family.conditions.some((condition) => condition.id === selectedStimulusId)) {
      setSelectedStimulusId(family.conditions[0]?.id ?? '');
    }
  }, [selectedStimulusFamily, selectedStimulusId, stimulusFamilies]);

  const selectedFamily = stimulusFamilies.find((family) => family.name === selectedStimulusFamily) ?? stimulusFamilies[0];
  const selectedStimulus = selectedFamily?.conditions.find((stimulus) => stimulus.id === selectedStimulusId) ?? selectedFamily?.representative ?? data.stimuli[0];
  const selectedConditionIndex = Math.max(
    0,
    selectedFamily?.conditions.findIndex((stimulus) => stimulus.id === selectedStimulus?.id) ?? 0
  );
  const conditionSliderMax = Math.max((selectedFamily?.conditions.length ?? 1) - 1, 0);

  const regions = useMemo(() => ['ALL', ...Array.from(new Set(data.units.map((unit) => unit.region))).sort()], [data.units]);
  const filteredUnits = useMemo(
    () => data.units.filter((unit) => selectedRegion === 'ALL' || unit.region === selectedRegion),
    [data.units, selectedRegion]
  );
  const selectedSignalTrace = useMemo(
    () => data.unitSignalTraces.find((trace) => signalTraceMatchesStimulus(trace, selectedStimulus)),
    [data.unitSignalTraces, selectedStimulus]
  );
  const meanRate = useMemo(
    () => filteredUnits.reduce((sum, unit) => sum + unit.firingRate, 0) / Math.max(filteredUnits.length, 1),
    [filteredUnits]
  );
  const renderLimitActive = renderedUnitCount < filteredUnits.length;
  const brainRenderLimit = renderQuality === 'high' ? 2400 : renderQuality === 'balanced' ? 900 : 450;
  const unitCounts = data.manifest?.dataset?.units;
  const sourceUnitCount = formatCount(unitCounts?.sourceRowCount);
  const positionedUnitCount = formatCount(unitCounts?.positionedCount);
  const exportedUnitCount = formatCount(unitCounts?.exportedCount);
  const unitCountLine = [
    sourceUnitCount ? `${sourceUnitCount} source` : null,
    positionedUnitCount ? `${positionedUnitCount} positioned` : null,
    exportedUnitCount ? `${exportedUnitCount} exported` : null
  ]
    .filter(Boolean)
    .join(' / ');
  const brainModelUrl = getPublicAssetUrl(data.manifest?.dataset?.brainModel?.publicPath ?? data.manifest?.assets.brainModel ?? '/models/allen_ccf/grey_8.obj');
  const regionModelUrls = useMemo(() => getPublicAssetUrlMap(ALLEN_REGION_MODEL_URLS), []);

  return (
    <section className="dataset-page">
      <div ref={stageRef} className="dataset-stage">
        <div className="section-heading compact tab-stage-heading dataset-stage-heading">
          <p className="eyebrow">Allen visual coding Neuropixels dataset</p>
          <h1>Dataset</h1>
          <p>
            Visual conditions become patterns of spikes, and those spikes become changing states of neural populations.
            This view makes that transformation visible across stimuli, probes, and brain regions.
          </p>
        </div>

        <div className="dataset-scene-layer">
          <BrainScene
            units={data.units}
            probeTracks={data.probeTracks}
            selectedRegion={selectedRegion}
            stimulusKey={selectedStimulus?.id}
            renderQuality={renderQuality}
            renderLimit={brainRenderLimit}
            highlightedUnitIds={highlightedSignalUnitIds}
            brainModelUrl={brainModelUrl}
            regionModelUrls={regionModelUrls}
            sceneScale={1.95}
            sceneOffsetY={0.08}
            sceneViewportOffsetX={sceneViewportOffset.x}
            sceneViewportOffsetY={sceneViewportOffset.y}
            focusOnProbeCluster
            emphasizeRelevantProbes
            autoRotate
            unitPointScale={2.25}
            anatomyOpacityScale={0.52}
            enableUnitHover
            autoReduceQuality={false}
            onRenderedUnitCountChange={setRenderedUnitCount}
          />
        </div>

        <div className="dataset-left-stack">
          <aside className="tool-panel stimulus-panel dataset-stimulus-stack">
            <SelectedStimulusPreview stimulus={selectedStimulus} />

            <div className="dataset-frame-control">
              <div className="panel-title">
                <span>Condition / frame</span>
              </div>
              {selectedFamily ? (
                <div className="condition-picker-block">
                  <div className="condition-slider-header">
                    <strong>{selectedStimulus ? formatConditionLabel(selectedStimulus) : 'No frame'}</strong>
                    <span>
                      {selectedConditionIndex + 1} / {selectedFamily.conditionCount.toLocaleString()}
                    </span>
                  </div>
                  <input
                    className="condition-frame-slider"
                    type="range"
                    min="0"
                    max={conditionSliderMax}
                    step="1"
                    value={selectedConditionIndex}
                    onChange={(event) => {
                      const nextStimulus = selectedFamily.conditions[Number(event.currentTarget.value)];
                      if (nextStimulus) setSelectedStimulusId(nextStimulus.id);
                    }}
                    aria-label="Stimulus condition or frame"
                  />
                </div>
              ) : null}
            </div>

            <label className="dataset-stimulus-select-field">
              <span className="panel-title">
                <span>Stimulus selector</span>
              </span>
              <select
                className="stimulus-family-select"
                value={selectedFamily?.name ?? selectedStimulusFamily}
                onChange={(event) => {
                  const nextFamily = stimulusFamilies.find((family) => family.name === event.target.value);
                  setSelectedStimulusFamily(event.target.value);
                  setSelectedStimulusId(nextFamily?.conditions[0]?.id ?? '');
                }}
                aria-label="Stimulus selector"
              >
                {stimulusFamilies.map((family) => (
                  <option key={family.name} value={family.name}>
                    {formatStimulusName(family.name)} | {conditionCountLabel(family.conditionCount)}
                  </option>
                ))}
              </select>
            </label>
          </aside>
        </div>

        <aside className="tool-panel dataset-region-select-panel">
          <label className="dataset-region-field">
            <span className="panel-title small">
              <span>Region filter</span>
            </span>
            <span className="dataset-region-select-row">
              <span className="region-swatch" style={regionSwatchStyle(selectedRegion)} aria-hidden="true" />
              <select value={selectedRegion} onChange={(event) => setSelectedRegion(event.target.value)} aria-label="Region filter">
                {regions.map((region) => (
                  <option key={region} value={region}>{region}</option>
                ))}
              </select>
            </span>
          </label>
          <label className="dataset-quality-field">
            <span>Quality</span>
            <select value={renderQuality} onChange={(event) => setRenderQuality(event.target.value as RenderQuality)} aria-label="3D render quality">
              <option value="balanced">Balanced</option>
              <option value="high">High</option>
              <option value="fallback">Fallback</option>
            </select>
          </label>
        </aside>

        <DatasetSignalController
          units={data.units}
          trace={selectedSignalTrace}
          stimulus={selectedStimulus}
          selectedRegion={selectedRegion}
          highlightedUnitIds={highlightedSignalUnitIds}
          onHighlightedUnitIdsChange={updateHighlightedSignalUnitIds}
        />

        <div className="scene-overlay bottom-right dataset-stats-overlay">
          <span>
            {renderedUnitCount.toLocaleString()} rendered / {filteredUnits.length.toLocaleString()} units
          </span>
          {renderLimitActive ? <span className="render-cap">render-limited view</span> : null}
          {unitCountLine ? <span className="unit-source-counts">{unitCountLine}</span> : null}
          <span>mean firing {meanRate.toFixed(2)} Hz</span>
        </div>
      </div>
    </section>
  );
}
