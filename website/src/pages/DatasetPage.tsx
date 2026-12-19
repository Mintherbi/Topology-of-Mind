import { useCallback, useEffect, useMemo, useState, type CSSProperties } from 'react';
import { ChevronLeft, ChevronRight } from 'lucide-react';
import BrainScene from '../components/BrainScene';
import DatasetSignalTimeline from '../components/DatasetSignalTimeline';
import { getPublicAssetUrl, getPublicAssetUrlMap } from '../dataClient';
import { fallbackSiteData, REGION_COLORS } from '../fallbackData';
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
  if (stimulus.templateFrame === -1) return 'Blank frame';
  if (typeof stimulus.templateFrame === 'number') return `Frame ${stimulus.templateFrame}`;
  if (stimulus.conditionId) return `Condition ${stimulus.conditionId}`;
  return stimulus.id;
}

function formatConditionMeta(stimulus: StimulusCondition): string {
  const { duration, orientation, temporal_frequency: frequency, color } = stimulus.parameters;
  const values: string[] = [];
  if (stimulus.templateFrame === null || stimulus.templateFrame === undefined) {
    if (stimulus.name === 'flashes' && color !== null) values.push(`Color ${color}`);
    else if (orientation != null) values.push(`${orientation} deg`);
    if (frequency != null) values.push(`${frequency} Hz`);
  } else if (stimulus.templateFrame !== -1) values.push('Template frame');
  if (duration && Number.isFinite(Number(duration))) values.push(`${(Number(duration) * 1000).toFixed(1)} ms`);
  return values.length ? values.join(' / ') : stimulus.modality.replaceAll('_', ' ');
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
  const [selectedStimulusFamily, setSelectedStimulusFamily] = useState('natural_movie_one');
  const [selectedStimulusId, setSelectedStimulusId] = useState('');
  const [selectedRegion, setSelectedRegion] = useState('ALL');
  const [renderedUnitCount, setRenderedUnitCount] = useState(0);
  const [renderQuality, setRenderQuality] = useState<RenderQuality>(() => getInitialRenderQuality());
  const [highlightedSignalUnitIds, setHighlightedSignalUnitIds] = useState<string[]>([]);
  const sceneUnits = useMemo(() => {
    const recorded = new Set(data.unitSignalTraces.flatMap(trace => trace.units.map(unit => unit.unitId)));
    return [...data.units.filter(unit => recorded.has(unit.id)), ...data.units.filter(unit => !recorded.has(unit.id))];
  }, [data.units, data.unitSignalTraces]);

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
  const brainRenderLimit = renderQuality === 'high' ? 2400 : renderQuality === 'balanced' ? 900 : 450;
  const demo = data.units === fallbackSiteData.units || data.manifest?.dataset?.isDemo;
  const probeCount = useMemo(() => new Set(filteredUnits.map(unit => unit.probeId).filter(Boolean)).size, [filteredUnits]);
  const brainModelUrl = getPublicAssetUrl(data.manifest?.dataset?.brainModel?.publicPath ?? data.manifest?.assets.brainModel ?? '/models/allen_ccf/grey_8.obj');
  const regionModelUrls = useMemo(() => getPublicAssetUrlMap(ALLEN_REGION_MODEL_URLS), []);

  function chooseCondition(index: number) {
    const item = selectedFamily?.conditions[index];
    if (item) setSelectedStimulusId(item.id);
  }

  if (data === fallbackSiteData) return <div className="studio-status" role="status">Loading recordings</div>;

  return (
    <section className="study-surface study-dataset" aria-label="Visual Coding dataset">
      <aside className="recording-rail" aria-label="Recording filters">
        <header>
          <p className="study-kicker">{demo ? 'Illustrative sample' : 'Allen Visual Coding / Neuropixels'}</p>
          <h1>Dataset</h1>
          <small>{stimulusFamilies.length} stimulus families &middot; {data.stimuli.length} conditions</small>
        </header>
        <div className="recording-stimulus">
          <label className="recording-field">
            Stimulus
            <select className="stimulus-family-select" value={selectedFamily?.name ?? selectedStimulusFamily}
              onChange={event => {
                const next = stimulusFamilies.find(family => family.name === event.target.value);
                setSelectedStimulusFamily(event.target.value);
                setSelectedStimulusId(next?.conditions[0]?.id ?? '');
              }} aria-label="Stimulus selector">
              {stimulusFamilies.map(family => <option key={family.name} value={family.name}>
                {formatStimulusName(family.name)} ({family.conditionCount})
              </option>)}
            </select>
          </label>
          <SelectedStimulusPreview stimulus={selectedStimulus} />
          <div className="condition-stepper">
            <button className="study-icon" aria-label="Previous condition" title="Previous condition" disabled={selectedConditionIndex === 0}
              onClick={() => chooseCondition(selectedConditionIndex - 1)}><ChevronLeft /></button>
            <strong>{selectedStimulus ? formatConditionLabel(selectedStimulus) : 'No frame'}</strong>
            <small>{selectedConditionIndex + 1} / {selectedFamily?.conditionCount ?? 0}</small>
            <button className="study-icon" aria-label="Next condition" title="Next condition" disabled={selectedConditionIndex >= conditionSliderMax}
              onClick={() => chooseCondition(selectedConditionIndex + 1)}><ChevronRight /></button>
          </div>
          <input className="condition-frame-slider" type="range" min={0} max={conditionSliderMax} step={1} value={selectedConditionIndex}
            onChange={event => chooseCondition(event.target.valueAsNumber)} aria-label="Stimulus condition or frame" />
          {selectedStimulus && <small className="condition-facts">{formatConditionMeta(selectedStimulus)}</small>}
        </div>
      </aside>
      <section className="recording-atlas" aria-label="Anatomy and probe locations">
        <div className="recording-atlas-header">
          <h2>Recording sites</h2>
          <label className="recording-field">
            Region
            <span className="recording-region">
              <span className="region-swatch" style={regionSwatchStyle(selectedRegion)} aria-hidden="true" />
              <select value={selectedRegion} onChange={event => setSelectedRegion(event.target.value)} aria-label="Region filter">
                {regions.map(region => <option key={region} value={region}>{region === 'nan' ? 'Unassigned' : region === 'ALL' ? 'All areas' : region}</option>)}
              </select>
            </span>
          </label>
          <label className="recording-field">
            Quality
            <select value={renderQuality} onChange={event => setRenderQuality(event.target.value as RenderQuality)} aria-label="3D render quality">
              <option value="balanced">Balanced</option>
              <option value="high">High</option>
              <option value="fallback">Light</option>
            </select>
          </label>
        </div>
        <div className="recording-scene">
          <BrainScene
            units={sceneUnits}
            probeTracks={data.probeTracks}
            selectedRegion={selectedRegion}
            stimulusKey={selectedStimulus?.id}
            renderQuality={renderQuality}
            renderLimit={brainRenderLimit}
            highlightedUnitIds={highlightedSignalUnitIds}
            brainModelUrl={brainModelUrl}
            regionModelUrls={regionModelUrls}
            sceneScale={1.06}
            sceneOffsetY={0.28}
            hideFallbackShellOnModelLoad
            inspectAnatomy
            emphasizeRelevantProbes
            autoRotate
            unitPointScale={1.65}
            anatomyOpacityScale={0.85}
            enableUnitHover
            autoReduceQuality={false}
            onRenderedUnitCountChange={setRenderedUnitCount}
          />
        </div>
        <dl className="recording-stats">
          <div><dt>Selected units</dt><dd>{filteredUnits.length.toLocaleString('en-US')}</dd></div>
          <div><dt>Rendered</dt><dd>{renderedUnitCount.toLocaleString('en-US')}</dd></div>
          <div><dt>Probes</dt><dd>{probeCount}</dd></div>
          <div><dt>Mean firing rate</dt><dd>{meanRate.toFixed(2)} Hz</dd></div>
        </dl>
      </section>

        <DatasetSignalController
          units={data.units}
          trace={selectedSignalTrace}
          stimulus={selectedStimulus}
          selectedRegion={selectedRegion}
          highlightedUnitIds={highlightedSignalUnitIds}
          onHighlightedUnitIdsChange={updateHighlightedSignalUnitIds}
        />

      <footer className="recording-source">
        <span>{demo ? 'Demo' : 'Allen CCF 2017'} &middot; {data.probeTracks.length} probe tracks</span>
        <span>{data.manifest?.dataset?.units?.sourceRowCount?.toLocaleString('en-US')} source / {data.units.length.toLocaleString('en-US')} positioned units</span>
      </footer>
    </section>
  );
}
