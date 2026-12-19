import { useEffect, useEffectEvent, useMemo, useRef, useState } from 'react';
import { ArrowUpRight, BookOpen, ChevronLeft, ChevronRight, Pause, Play, RefreshCw, X } from 'lucide-react';
import TopologyMorphScene from '../components/TopologyMorphScene';
import TopologyStepAxis, { type TopologyAxisStep } from '../components/TopologyStepAxis';
import { loadResponseGeometry, sceneLabel, type ResponseGeometry } from '../photoResearch';
import { graphAreas, type SelectionProps } from '../visitorClient';
import { buildTopologyStepLayouts, responseDistance, TRIANGLE_CAP, type ProjectionMode } from '../utils/topologyLayouts';

type Atlas = Awaited<ReturnType<typeof loadResponseGeometry>>;

const steps: (TopologyAxisStep & { title: string })[] = [
  { key: 'signal', label: 'Signal', title: 'Firing rates', symbol: 'Hz', notation: 'Mean firing rate', mapping: 'pool' },
  { key: 'state', label: 'State space', title: 'Response distances', symbol: 'D', notation: 'Response distances', mapping: 'project' },
  { key: 'projection', label: 'PCA / UMAP', title: 'Projection', symbol: 'ℝ³', notation: 'Three display axes', mapping: 'test gaps' },
  { key: 'vr', label: 'Vietoris-Rips', title: 'Distance filtration', symbol: 'VRε', notation: 'Distance threshold', mapping: 'compare' },
  { key: 'topology', label: 'Topology', title: 'Diffusion graph', symbol: 'Ψ', notation: 'Diffusion coordinates' }
];

function LoopExample() {
  return (
    <figure className="topology-loop-example">
      <div className="topology-loop-stages">
        {['Separate points', 'One loop', 'Filled gap'].map((label, index) => (
          <div key={label}>
            <svg viewBox="0 0 72 60" aria-hidden="true">
              {index > 0 && <path d="M14 8H58V52H14Z" stroke="currentColor" strokeWidth="2" fill={index === 2 ? '#aed9ce' : 'none'} />}
              {index === 2 && <path d="M14 8L58 52M14 52L58 8" stroke="currentColor" strokeWidth="1.5" />}
              {[14, 58].map(horizontal => [8, 52].map(vertical => (
                <circle key={`${horizontal}-${vertical}`} cx={horizontal} cy={vertical} r="4" fill="currentColor" />
              )))}
            </svg>
            <strong>{label}</strong>
            <span>{['ε < 1', '1 ≤ ε < √2', 'ε ≥ √2'][index]}</span>
          </div>
        ))}
      </div>
      <figcaption>Four points on a unit square. The sides connect at distance 1. At √2 the diagonals join and triangles fill the gap.</figcaption>
    </figure>
  );
}

function Method({ atlas, region, onReading }: { atlas: Atlas; region: string; onReading: (value: boolean) => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const { study, geometry } = atlas;
  const area = geometry[region];
  const info = study.eligibility[region];
  return <>
    <button type="button" className="topology-method-link" aria-haspopup="dialog" aria-controls="topology-method" onClick={() => {
      dialog.current?.showModal();
      if (dialog.current) dialog.current.scrollTop = 0;
      onReading(true);
    }}><BookOpen size={16} aria-hidden="true" /> How this shape was derived</button>
    <dialog id="topology-method" className="topology-method" ref={dialog} aria-labelledby="topology-method-title"
      onClose={() => onReading(false)} onClick={event => { if (event.target === event.currentTarget) event.currentTarget.close(); }}>
      <header>
        <div><p className="eyebrow">Allen Visual Coding / Natural scenes</p>
          <h2 id="topology-method-title">{region}: from spikes to shape</h2>
        </div>
        <button type="button" title="Close explanation" aria-label="Close explanation" onClick={() => dialog.current?.close()}><X size={19} /></button>
      </header>
      <div className="topology-method-body">
        <p>Each dot represents one photograph, not a neuron. Two dots are neighbors when the photographs produced similar patterns of activity in {region}. Their positions are not anatomical locations.</p>
        <p className="topology-sample-size">{info.mice} of {study.metrics.mice} mice &middot; {info.units} units &middot; {study.metrics.photos} photographs</p>
        <h3>From spikes to distances</h3>
        <p>For each photo we counted spikes {study.model.responseWindowMs.join(' to ')} ms after onset and averaged rates over the first {study.metrics.train_repeats} presentations. Each unit contributes one number. Recordings are pooled across mice, not simultaneous.</p>
        <p>We took the square root of each rate, scaled each varying unit by its standard deviation and measured Euclidean distances between the full response vectors. A distance of 1 is the median across all photo pairs. PCA and UMAP are views of the data, not the source of the links.</p>
        <h3>How the cloud takes shape</h3>
        <p>Each photo selects its {area.neighbors} closest responses. We connect a pair if either selected the other. Short random walks on this graph yield eight diffusion coordinates. The first three locate the dots.</p>
        <p>Of {area.links.length} early links, {area.sharedLinks.length} recur in the last {study.metrics.test_repeats} presentations. The repeated view keeps the original positions and shows only those links. A dot's color records the fraction of its early neighbors that returned.</p>
        <p>The glass follows the selected links and fills a triangle only when all three links exist. In broad, nearly flat patches of triangles, we smooth the glass toward a local plane to form a thin sheet with rounded edges. This leaves the dots and links in place.</p>
        <h3>When is a gap a loop?</h3>
        <p>Nearby branches can merge in this 3D view, so a gap in the glass is not evidence of a persistent loop.</p>
        <p>Vietoris-Rips is a separate test on the same distances. At threshold ε, pairs at most ε apart connect. Three mutually connected points fill a triangle. A loop (H₁) lives from the distance at which a gap appears until faces close it.</p>
        <LoopExample />
        <p>The intervals come from the full distance matrix, not the visible faces. We compared the longest loop in both repeat groups against 999 shuffled controls, then corrected for 28 photo and movie tests. No area passed the dominant-loop criteria. A repeatable neighborhood need not form a ring.</p>
        <h3>Photo responses by area</h3>
        <p>ρ compares pairwise distance ranks across repeats. Studio requires both graph repeatability and two successful prediction checks. Other areas are exploratory.</p>
        <dl className="topology-region-choices">
          {study.model.regions.map(name => <div key={name} aria-current={name === region ? 'true' : undefined}>
            <dt>{name}</dt><dd><strong>{study.eligibility[name].enabled ? 'Studio' : 'Exploratory'} &middot; ρ {geometry[name].distanceRho.toFixed(3)}</strong>
            {geometry[name].sharedLinks.length} / {geometry[name].links.length} links repeated</dd>
          </div>)}
        </dl>
      </div>
    </dialog>
  </>;
}

function Rates({ area, late, scene, onSelect }: {
  area: ResponseGeometry; late: number[]; scene: number; onSelect: (id: number) => void;
}) {
  const series = [area.earlyHz, area.singleHz, late];
  const maximum = Math.ceil(Math.max(...series.flat()));
  const minimum = Math.floor(Math.min(...series.flat()));
  const horizontal = (id: number) => 6 + id * 588 / (late.length - 1);
  return <figure className="response-rates">
    <figcaption>Mean firing rate &middot; {minimum} to {maximum} Hz</figcaption>
    {series.map((rates, index) => <div key={index}>
      <span>{['First 20 repeats', 'Presentation 21', 'Last 10 repeats'][index]} <strong>{rates[scene].toFixed(2)} Hz</strong></span>
      <svg viewBox="0 0 600 90" role="img" aria-label={`Response rates, ${['early', 'single', 'late'][index]}`} onClick={event => {
        const transform = event.currentTarget.getScreenCTM();
        if (!transform) return;
        const cursor = new DOMPoint(event.clientX, event.clientY).matrixTransform(transform.inverse());
        const fraction = (cursor.x - 6) / 588;
        onSelect(Math.round(Math.min(1, Math.max(0, fraction)) * (rates.length - 1)));
      }}>
        <line x1={horizontal(scene)} x2={horizontal(scene)} y1={0} y2={90} stroke="#c85028" />
        {rates.map((rate, id) => <circle key={id} cx={horizontal(id)} cy={84 - (rate - minimum) / (maximum - minimum || 1) * 78}
          r={scene === id ? 5 : 2.1} fill={scene === id ? '#c85028' : 'currentColor'}><title>{`#${sceneLabel(id)}: ${rate.toFixed(2)} Hz`}</title></circle>)}
      </svg>
    </div>)}
    <figcaption>Photo ID &middot; 000 to {sceneLabel(late.length - 1)}</figcaption>
  </figure>;
}

export default function TopologyPage(props: SelectionProps) {
  const [atlas, setAtlas] = useState<Atlas | null>(null);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    loadResponseGeometry(controller.signal).then(loaded => {
      if (!controller.signal.aborted) setAtlas(loaded);
    }).catch(() => {
      if (!controller.signal.aborted) setFailed(true);
    });
    return () => controller.abort();
  }, [attempt]);
  if (atlas) return <ResponseTopology {...props} atlas={atlas} />;
  return <div className="studio-status" role="status">
    {failed ? 'Response geometry unavailable' : 'Loading response geometry'}
    {failed && <button className="secondary-action" onClick={() => { setFailed(false); setAttempt(attempt + 1); }}><RefreshCw size={16} /> Retry</button>}
  </div>;
}

function ResponseTopology({ atlas, selection, onSelection }: SelectionProps & { atlas: Atlas }) {
  const { study, geometry } = atlas;
  const region = selection?.region ?? 'VISp';
  const scene = selection?.scene ?? 2;
  const area = geometry[region];
  const info = study.eligibility[region];
  const [activeStep, setActiveStep] = useState(steps.length - 1);
  const [projectionMode, setProjectionMode] = useState<ProjectionMode>('pca');
  const [repeatedOnly, setRepeatedOnly] = useState(false);
  const [threshold, setThreshold] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [reading, setReading] = useState(false);
  const stage = steps[activeStep].key;
  const count = study.observations.length;
  const epsilon = threshold ?? Number(area.radius.toFixed(3));
  const layouts = useMemo(() => buildTopologyStepLayouts({ study, geometry: area, region, projectionMode, epsilon, repeatedOnly }),
    [study, area, region, projectionMode, epsilon, repeatedOnly]);
  const active = layouts[stage];
  const activeLinks = active.edges ?? [];
  const neighbors = activeLinks.filter(edge => edge.a === scene || edge.b === scene).sort((first, second) => first.weight - second.weight);
  const coordinates = layouts.state.references!.map(id => `#${sceneLabel(id)}: ${responseDistance(area, scene, id).toFixed(2)}`);
  const liveLoops = area.intervals.filter(([birth, death]) => birth <= epsilon && epsilon < death).length;
  const description = {
    signal: `Each mark is the mean activity of ${info.units} recorded units in ${region}, 50 to 200 ms after a photo appeared. Photo IDs are not a timeline.`,
    state: `Each photo has a ${info.units}-unit response. The axes give its distance to three widely separated responses: ${layouts.state.axes!.join(', ')}.`,
    projection: projectionMode === 'pca' ? 'PCA shows the three main directions of variation in the early responses, scaled to equal variance.' :
      'UMAP places similar responses nearby. Distances between separated groups can change in this projection.',
    vr: 'Edges join responses within the threshold in the full population space. Triangles close gaps. The loop count uses the full complex, not the projection.',
    topology: `Each dot is a photo response. Two ${region} states sit close together when short walks from them reach similar neighborhoods.`
  }[stage];
  const advance = useEffectEvent(() => onSelection({ region, scene: (scene + 1) % count }));
  useEffect(() => {
    if (!playing || reading) return;
    const timer = window.setInterval(advance, 1000 / speed);
    return () => window.clearInterval(timer);
  }, [playing, reading, speed]);

  function choose(id: number) {
    setPlaying(false);
    onSelection({ region, scene: (id + count) % count });
  }

  function chooseRegion(next: string) {
    setPlaying(false);
    setThreshold(null);
    onSelection({ region: next, scene });
  }

  return <section className="topology-page response-topology" aria-label="Regional response topology">
    <div className="topology-stage">
      <div className="response-rail">
        <div className="topology-stage-heading">
          <p className="eyebrow">Natural scenes / {study.metrics.mice} mice</p>
          <h1>Topology</h1>
          <div className="response-area">
            <select aria-label="Brain region" value={region} onChange={event => chooseRegion(event.target.value)}>
              {[true, false].map(enabled => <optgroup key={String(enabled)} label={enabled ? 'Studio areas' : 'Exploratory'}>
                {study.model.regions.filter(name => study.eligibility[name].enabled === enabled).map(name => <option key={name}>{name}</option>)}
              </optgroup>)}
            </select>
            <div><strong data-exploratory={!info.enabled}>{info.enabled ? graphAreas[region] : 'Exploratory'}</strong><small>{info.mice} mice / {info.units} units</small></div>
          </div>
          <p aria-live="polite">{description}</p>
          <Method atlas={atlas} region={region} onReading={setReading} />
        </div>
        <aside className="response-data" aria-label="Regional evidence">
          <div><span>Distance agreement ρ</span><strong>{area.distanceRho.toFixed(3)}</strong></div>
          <div><span>Repeated links</span><strong>{area.sharedLinks.length} / {area.links.length}</strong></div>
          <div><span>Dominant loop</span><strong>{area.dominantLoop ? 'Candidate' : 'Not confirmed'}</strong></div>
          <div><span>Adjusted H₁ q</span><strong>{area.loopQ.toFixed(3)}</strong></div>
          <a href={info.enabled ? '#studio' : '#encoding'} onClick={() => choose(scene)}>
            {info.enabled ? 'Open in Studio' : 'View firing rates'} <ArrowUpRight size={16} aria-hidden="true" />
          </a>
        </aside>
      </div>

      <div className="response-view">
        <div className="response-view-header">
          <h2>{steps[activeStep].title}</h2>
          {stage === 'topology' && <div className="response-switch" role="group" aria-label="Graph links">
            <button aria-pressed={!repeatedOnly} onClick={() => setRepeatedOnly(false)}>All links</button>
            <button aria-pressed={repeatedOnly} onClick={() => setRepeatedOnly(true)}>Repeated</button>
          </div>}
          {(stage === 'projection' || stage === 'vr') && <div className="response-switch" role="group" aria-label="Projection mode">
            {(['pca', 'umap'] as const).map(mode => <button key={mode} aria-pressed={projectionMode === mode}
              onClick={() => setProjectionMode(mode)}>{mode.toUpperCase()}</button>)}
          </div>}
        </div>
        <div className="response-field">
          {stage === 'signal' ? <Rates area={area} scene={scene} late={study.observations.map(row => row.measuredHz[region])} onSelect={choose} /> :
            <TopologyMorphScene layouts={layouts} activeStep={stage} currentFrame={scene} color="#106d74" onSelect={choose} paused={reading} />}
        </div>
        <div className="response-detail" aria-label="View measurements">
          {stage === 'topology' && <>
            <span>{count} states / {activeLinks.length} links</span>
            <span className="response-key">Repeated neighbors <i /> 0 to 100%</span>
          </>}
          {stage === 'vr' && <>
            <label>ε {epsilon.toFixed(3)} <input type="range" aria-label="Response distance threshold"
              min={Math.floor(Math.min(...area.distances) * 1000 - 1) / 1000} max={Math.ceil(Math.max(...area.distances) * 1000) / 1000}
              step="0.001" value={epsilon} onChange={event => setThreshold(event.target.valueAsNumber)} /></label>
            <span>{activeLinks.length} edges / {active.triangles?.length} faces shown{active.triangles?.length === TRIANGLE_CAP ? ' (cap)' : ''} / {liveLoops} live H₁</span>
          </>}
          {stage === 'state' && <span>Distances &middot; {coordinates.join(' / ')}</span>}
          {stage === 'projection' && <span>{projectionMode.toUpperCase()} / {count} photos / {info.units} units</span>}
          {stage === 'signal' && <span>Regional means / {count} photos</span>}
        </div>
        <div className="response-selection">
          <div className="response-controls">
            <button title="Previous photo" aria-label="Previous photo" onClick={() => choose(scene - 1)}><ChevronLeft /></button>
            <strong>#{sceneLabel(scene)}</strong>
            <button title="Next photo" aria-label="Next photo" onClick={() => choose(scene + 1)}><ChevronRight /></button>
          </div>
          <input aria-label="Photo ID" type="range" min={0} max={count - 1} value={scene} onChange={event => choose(event.target.valueAsNumber)} />
          <div className="response-controls">
            <button title={playing ? 'Pause photos' : 'Play photos'} aria-label={playing ? 'Pause photos' : 'Play photos'} onClick={() => setPlaying(!playing)}>
              {playing ? <Pause /> : <Play />}
            </button>
            <select aria-label="Photos per second" value={speed} onChange={event => setSpeed(Number(event.target.value))}>
              {[.5, 1, 2, 4].map(rate => <option key={rate} value={rate}>{rate}x</option>)}
            </select>
          </div>
        </div>
        {stage === 'topology' && <div className="response-neighbors" aria-label="Nearest linked responses">
          <span>{neighbors.length ? 'Nearest links' : 'No repeated links'}</span>
          {neighbors.slice(0, 5).map(edge => {
            const other = edge.a === scene ? edge.b : edge.a;
            return <button key={other} onClick={() => choose(other)} title={`Distance ${edge.weight.toFixed(3)}${edge.repeated ? ', repeated' : ''}`}>#{sceneLabel(other)}</button>;
          })}
        </div>}
      </div>
      <TopologyStepAxis steps={steps} activeStep={activeStep} isTransitioning={false} onStepChange={setActiveStep} />
    </div>
  </section>;
}