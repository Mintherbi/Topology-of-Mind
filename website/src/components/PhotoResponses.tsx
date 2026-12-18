import { useState } from 'react';
import { CircleAlert, MousePointer2, Orbit, RotateCcw } from 'lucide-react';
import { locate } from '../visitorClient';
import type { Control, Prediction } from '../localResearch';
import type { PhotoResearch } from '../photoResearch';
import StudioGraph from './StudioGraph';

interface Responses {
  data: PhotoResearch;
  scene: number;
  region: string;
  prediction: Prediction | null;
}

export function RateTable({ data, scene, region, prediction, onArea }: Responses & { onArea: (area: string) => void }) {
  const { measuredHz } = data.observations[scene];
  const predicted = (prediction ?? data.observations[scene]).predictedHz;
  const maximum = Math.ceil(Math.max(...Object.values(predicted), ...(!prediction ? Object.values(measuredHz) : [])) / 5) * 5;
  const fraction = (value: number) => `${Math.max(0, value / maximum * 100)}%`;
  const metrics = data.encoding.find(item => item.region === region)!;
  return <section className="photo-rates" aria-label="Regional firing rates">
    <div className="photo-line"><h2>Firing rates</h2><small>{prediction ? 'Local prediction' : 'Held-out prediction'} / Hz</small></div>
    <div className="photo-rate photo-rate-head">
      <span>Area</span><span className="photo-line">0 <span>{maximum} Hz</span></span>
      <span>{prediction ? 'Baseline' : 'Measured'}</span><span>Predicted</span>
    </div>
    {data.model.regions.map(area => {
      const low = !data.model.defaultRegions.includes(area);
      const observed = prediction ? data.model.conditionGroups.find(group => group.region === area)!.baselineHz : measuredHz[area];
      return <button className="photo-rate" key={area} aria-label={area} title={low ? `${area}: low confidence` : area}
        aria-pressed={region === area} onClick={() => onArea(area)}>
        <span>{area}{low && <CircleAlert aria-label="Low confidence" />}</span>
        <span className="photo-meter" aria-hidden="true"><i style={{ width: fraction(observed) }} /><b style={{ left: fraction(predicted[area]) }} /></span>
        <span>{observed.toFixed(2)}</span><span>{predicted[area].toFixed(2)}</span>
      </button>;
    })}
    <div className="photo-line photo-note"><span><CircleAlert /> Low confidence</span>
      <span>{region} &middot; r {metrics.hz_pearson.toFixed(2)} &middot; MAE {metrics.hz_mae.toFixed(2)} Hz</span>
    </div>
  </section>;
}

function RateScatter({ data, scene, region, prediction, onScene }: Responses & { onScene: (id: number) => void }) {
  const pairs = data.observations.map(row => [row.measuredHz[region], row.predictedHz[region]]);
  const values = pairs.flat();
  if (prediction) values.push(prediction.predictedHz[region]);
  const low = Math.floor(Math.min(...values)), high = Math.ceil(Math.max(...values));
  const scale = (value: number) => (value - low) / (high - low) * 245;
  return <svg className="photo-scatter" viewBox="0 0 330 320" role="img" aria-label={`${region} measured and held-out firing rates`}>
    <path d="M51 18V263H296" stroke="currentColor" fill="none" />
    <path d="M51 263L296 18" stroke="currentColor" strokeDasharray="4 5" />
    <text x="48" y="281">{low}</text><text x="285" y="281">{high}</text>
    <text x="28" y="24">{high}</text><text x="31" y="263">{low}</text>
    <text x="126" y="305">Measured Hz</text><text transform="translate(17 188) rotate(-90)">Predicted Hz</text>
    {pairs.map(([measured, predicted], index) => <circle key={index} cx={51 + scale(measured)} cy={263 - scale(predicted)}
      r="4.7" onClick={prediction ? undefined : () => onScene(index)}><title>{`#${index} / ${measured.toFixed(2)} vs ${predicted.toFixed(2)} Hz`}</title></circle>)}
    {prediction ? <path stroke="var(--pulse)" strokeWidth="2" d={`M51 ${263 - scale(prediction.predictedHz[region])}h245`} />
      : <circle className="photo-mark" cx={51 + scale(pairs[scene][0])} cy={263 - scale(pairs[scene][1])} r="7" />}
  </svg>;
}

export function ResponseField({ data, scene, region, prediction, edit, onSelect }: Responses & {
  edit?: Control;
  onSelect: (id: number) => void;
}) {
  const [rotate, setRotate] = useState(false);
  const [view, setView] = useState(0);
  const graph = data.graphs[region];
  if (!graph) return <div className="photo-map">
    <RateScatter data={data} scene={scene} region={region} prediction={prediction} onScene={onSelect} />
  </div>;
  const projected = !edit && prediction?.editBase.baseControls[region];
  const { ids, position } = edit ?? (projected || { ids: [scene], position: 0 });
  const edge = ids.length > 1 ? graph.edges.find(row => row.fromId === Math.min(...ids) && row.toId === Math.max(...ids)) : null;
  const route = { ids, offsets: edge ? [0, edge.length] : [0] };
  const location = locate(route, position ?? 1);
  return <div className="photo-map">
    <StudioGraph key={view} atlas={graph} route={route} position={location} rotate={rotate || !!projected} readOnly={!!projected}
      zoom={1} onSelect={onSelect} />
    <div className="photo-map-tools">
      {!projected && <button className="photo-icon" title="Select states" aria-label="Select states" aria-pressed={!rotate} onClick={() => setRotate(false)}><MousePointer2 /></button>}
      {!projected && <button className="photo-icon" title="Rotate graph" aria-label="Rotate graph" aria-pressed={rotate} onClick={() => setRotate(true)}><Orbit /></button>}
      <button className="photo-icon" title="Reset view" aria-label="Reset view" onClick={() => { setRotate(false); setView(view + 1); }}><RotateCcw /></button>
    </div>
    <small>{projected ? `Projection RMSE ${prediction!.estimates[region].projectionRmse.toFixed(3)}` : `${graph.nodes.length} states / ${graph.edges.length} edges`}</small>
  </div>;
}