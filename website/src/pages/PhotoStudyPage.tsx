import { lazy, Suspense, useEffect, useState } from 'react';
import { ArrowLeft, ArrowRight, ChevronLeft, ChevronRight, RefreshCw, RotateCcw, SlidersHorizontal, X } from 'lucide-react';
import { HeldOut, LocalOutput, SyntheticPreview } from '../components/PhotoOutputs';
import { RateTable, ResponseField } from '../components/PhotoResponses';
import { loadResearch, sceneLabel, type PhotoResearch, type Values } from '../photoResearch';
import { graphAreas, type SelectionProps } from '../visitorClient';
import type { Control, LocalStudy, Prediction } from '../localResearch';
import '../studio.css';
import '../photoStudy.css';

const privateMode = import.meta.env.DEV && ['jetson', 'research'].includes(import.meta.env.MODE) &&
  ['127.0.0.1', 'localhost'].includes(window.location.hostname);
const LocalPhotoInput = privateMode ? lazy(() => import('../components/LocalPhotoInput')) : null;
const names: Record<string, string> = {
  ...graphAreas, CA1: 'Hippocampal field CA1', CA3: 'Hippocampal field CA3', DG: 'Dentate gyrus',
  LP: 'Lateral posterior nucleus', APN: 'Anterior pretectal nucleus', LGd: 'Dorsal lateral geniculate nucleus',
  SUB: 'Subiculum', ProS: 'Prosubiculum'
};

interface StudyProps extends SelectionProps {
  mode: 'ENCODING' | 'DECODING';
}

export default function PhotoStudyPage(props: StudyProps) {
  const [data, setData] = useState<PhotoResearch | null>(null);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    loadResearch(controller.signal).then(result => {
      if (!controller.signal.aborted) setData(result);
    }).catch(() => {
      if (!controller.signal.aborted) setFailed(true);
    });
    return () => controller.abort();
  }, [attempt]);
  if (!data) return <div className="studio-status" role="status">
    {failed ? 'Photo data unavailable' : 'Loading natural scenes'}
    {failed && <button className="secondary-action" onClick={() => { setFailed(false); setAttempt(attempt + 1); }}><RefreshCw /> Retry</button>}
  </div>;
  return <Study {...props} data={data} />;
}

type Output = 'luminance' | 'synthetic' | 'edit';

function Study({ data, mode, selection, onSelection }: StudyProps & { data: PhotoResearch }) {
  const scene = selection?.scene ?? 2;
  const region = selection?.region ?? 'VISp';
  const [output, setOutput] = useState<Output>('luminance');
  const [local, setLocal] = useState<LocalStudy | null>(null);
  const [connection, setConnection] = useState(0);
  const [offline, setOffline] = useState(false);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [manual, setManual] = useState<Values | null>(null);
  const [revision, setRevision] = useState(0);
  const [target, setTarget] = useState(61);
  const [from, setFrom] = useState<number | null>(null);
  const [percent, setPercent] = useState(100);
  const [locked, setLocked] = useState(true);

  useEffect(() => {
    if (!privateMode) return;
    const controller = new AbortController();
    const timer = window.setTimeout(() => { controller.abort(); setOffline(true); }, 5000);
    import('../localResearch').then(module => module.connectLocal(data, controller.signal)).then(api => {
      if (!controller.signal.aborted) setLocal(api);
    }).catch(() => {
      if (!controller.signal.aborted) setOffline(true);
    }).finally(() => window.clearTimeout(timer));
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [data, connection]);

  const encoding = mode === 'ENCODING';
  const graph = data.graphs[region];
  const active = encoding || !graph ? 'luminance' : output;
  const editing = active === 'edit';
  const groupIndex = data.model.regions.indexOf(region);
  const group = data.model.conditionGroups[groupIndex];
  const row = data.observations[scene];
  const source = prediction?.coordinates ?? row.coordinates;
  const tuning = !encoding && active === 'luminance' && manual !== null;
  const coordinates = tuning ? manual : source;
  const useAnchor = active === 'synthetic' || (editing && !prediction);
  const pcLabel = useAnchor ? `${editing ? 'Base' : 'Target'} PCs / training anchor` : tuning ? 'Adjusted PCs' :
    prediction ? 'Predicted PCs' : `Measured PCs / last ${data.metrics.test_repeats} repeats`;
  const neighbors = editing ? graph.edges.filter(edge => edge.fromId === target || edge.toId === target)
    .sort((first, second) => first.length - second.length).map(edge => edge.fromId === target ? edge.toId : edge.fromId) : [];
  const start = from ?? neighbors[0];
  const control: Control = percent === 100 ? { ids: [target] } : percent === 0 ? { ids: [start] }
    : { ids: [start, target], position: percent / 100 };

  function chooseTarget(id: number) {
    setTarget(id);
    setFrom(null);
    setPercent(100);
  }

  function chooseScene(id: number) {
    onSelection({ scene: id, region });
    setPrediction(null);
    changeValues(null);
    chooseTarget(id === 61 ? 2 : 61);
  }

  function chooseRegion(area: string) {
    onSelection({ scene, region: area });
    if (!data.graphs[area]) setOutput('luminance');
    chooseTarget(target);
  }

  function receive(result: Prediction) {
    setPrediction(result);
    changeValues(null);
    setOutput('luminance');
    chooseTarget(61);
  }

  function changeValues(next: Values | null) {
    setManual(next);
    setRevision(previous => previous + 1);
  }

  const options = data.observations.map(({ sceneId }) => <option key={sceneId} value={sceneId}>#{sceneLabel(sceneId)}</option>);
  return <section className="photo-study" aria-label={encoding ? 'Photo encoding' : 'Photo decoding'}>
    <header className="photo-header">
      <div><p className="eyebrow">Allen Visual Coding / Natural scenes</p>
        <h1>{encoding ? 'Encoding' : 'Decoding'}</h1>
        <small>{data.metrics.mice} mice &middot; {data.metrics.units.toLocaleString('en-US')} units &middot; {data.model.responseWindowMs.join('-')} ms</small>
      </div>
      <div className="photo-source">
        {prediction ? <div className="photo-actions"><b>Local prediction</b>
          <button className="photo-icon" title="Clear prediction" aria-label="Clear prediction" onClick={() => chooseScene(scene)}><X /></button>
        </div> : <div className="photo-actions">
          <button className="photo-icon" title="Previous scene" aria-label="Previous scene" onClick={() => chooseScene((scene + data.metrics.photos - 1) % data.metrics.photos)}><ChevronLeft /></button>
          <label>{editing ? 'Base' : 'Scene'} <select aria-label="Scene" value={scene} onChange={event => chooseScene(Number(event.target.value))}>{options}</select></label>
          <button className="photo-icon" title="Next scene" aria-label="Next scene" onClick={() => chooseScene((scene + 1) % data.metrics.photos)}><ChevronRight /></button>
        </div>}
        {!prediction && <input aria-label="Scene index" type="range" min={0} max={data.metrics.photos - 1} value={scene} onChange={event => chooseScene(event.target.valueAsNumber)} />}
      </div>
      <div className="photo-actions">
        {privateMode && offline && <button className="photo-action" onClick={() => { setOffline(false); setConnection(connection + 1); }}><RefreshCw /> Reconnect local model</button>}
        {encoding && local && LocalPhotoInput && <Suspense fallback={null}><LocalPhotoInput api={local} onPrediction={receive} /></Suspense>}
        {encoding ? <a className="photo-primary" href="#decoding">Decode <ArrowRight /></a>
          : <a className="photo-action" href="#encoding"><ArrowLeft /> Encoding</a>}
      </div>
    </header>

    <div className="photo-columns">
      <section className="photo-field" aria-label="Regional state">
        <div className="photo-area">
          <select aria-label="Brain region" value={region} onChange={event => chooseRegion(event.target.value)}>
            {data.model.regions.map(area => <option key={area}>{area}</option>)}
          </select>
          <div><h2>{names[region]}</h2><small>{group.mice} mice &middot; {graph ? 'Training graph / 8 modes' : 'Held-out rates'}</small></div>
        </div>
        <ResponseField data={data} scene={scene} region={region} prediction={prediction} edit={editing ? control : undefined}
          onSelect={editing ? chooseTarget : chooseScene} />
        <div className="photo-line photo-pc-title"><h3>{pcLabel}</h3>
          {!encoding && local && active === 'luminance' && <button className="photo-action" onClick={() => changeValues(tuning ? null : source)}>
            {tuning ? <RotateCcw /> : <SlidersHorizontal />}{tuning ? 'Reset PCs' : 'Tune PCs'}
          </button>}
        </div>
        <div className="photo-pcs">
          {group.dimensions.map(({ id, label, min, max }, axis) => {
            const value = useAnchor ? data.anchors[scene][3 * groupIndex + axis] : coordinates[id];
            return <div key={id}><span>{label.toUpperCase()}</span><strong>{value.toFixed(3)}</strong>
              {tuning && <input aria-label={id} type="range" min={Math.min(min, source[id])} max={Math.max(max, source[id])} step="0.001" value={value}
                onChange={event => changeValues({ ...coordinates, [id]: event.target.valueAsNumber })} />}
            </div>;
          })}
        </div>
      </section>

      {encoding ? <RateTable data={data} scene={scene} region={region} prediction={prediction} onArea={chooseRegion} /> :
        <section className="photo-results" aria-label="Image output">
          <div className="photo-options" role="group" aria-label="Decoding mode">
            <button aria-pressed={active === 'luminance'} onClick={() => setOutput('luminance')}>Luminance</button>
            {!prediction && <button disabled={!graph} aria-pressed={active === 'synthetic'} onClick={() => setOutput('synthetic')}>Synthesis</button>}
            {local && <button disabled={!graph} aria-pressed={editing} onClick={() => setOutput('edit')}>Local edit</button>}
          </div>
          {active === 'synthetic' ? <SyntheticPreview key={region} atlasId={data.atlasId} region={region} scene={scene}
            onStudio={pick => { onSelection(pick); window.location.hash = 'studio'; }} />
            : !editing && !prediction && !tuning ? <HeldOut data={data} scene={scene} onScene={chooseScene} />
              : local && <>
                {editing && <div className="photo-edit">
                  <div className="photo-line">
                    <label>From <select aria-label="Adjacent state" value={start} onChange={event => setFrom(Number(event.target.value))}>
                      {neighbors.map(id => <option key={id} value={id}>#{sceneLabel(id)}</option>)}
                    </select></label>
                    <label>Target <select aria-label="Edit target" value={target} onChange={event => chooseTarget(Number(event.target.value))}>{options}</select></label>
                  </div>
                  <div className="photo-line"><input aria-label="Edge position" type="range" min={0} max={100} value={percent} onChange={event => setPercent(event.target.valueAsNumber)} /> <b>{percent}%</b></div>
                  <label><input type="checkbox" checked={locked} onChange={event => setLocked(event.target.checked)} /> Lock all 42 PCs</label>
                </div>}
                <LocalOutput api={local} coordinates={coordinates} key={`${active}:${scene}:${revision}:${region}:${target}:${start}:${percent}:${locked}`}
                  edit={editing ? { base: prediction ?? scene, region, control, lockPcs: locked } : undefined} />
              </>}
        </section>}
    </div>
  </section>;
}