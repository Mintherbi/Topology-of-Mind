import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { Activity, Maximize2, RefreshCw, X } from 'lucide-react';
import { photoAsset, sceneLabel } from '../photoResearch';
import type { Position, VisitorAtlas } from '../visitorClient';

interface SignalFile {
  release: string;
  atlasId: string;
  region: string;
  units: number;
  mice: number;
  unitsPerGroup: number;
  repeats: number;
  edgesMs: number[];
  sceneIds: number[];
  ratesHz: number[][][];
}

const windows = [50, 100, 150];
const colorLimit = 25;
const average = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length;

export function checkSignals(data: SignalFile, atlas: VisitorAtlas) {
  if (data.release !== 'studio-signals-v1' || data.atlasId !== atlas.atlasId || data.region !== atlas.region ||
      data.units !== atlas.units || data.mice !== atlas.mice || data.repeats !== 20 ||
      data.unitsPerGroup !== 20 || data.units !== data.unitsPerGroup * data.mice ||
      data.edgesMs.join() !== '50,100,150,200' || data.sceneIds.length !== atlas.nodes.length ||
      data.ratesHz.length !== atlas.nodes.length) throw new Error('Mismatched Studio measurements');
  return data.ratesHz.map((bins, index) => {
    if (data.sceneIds[index] !== atlas.nodes[index].id || bins.length !== windows.length ||
        bins.some(row => row.length !== atlas.mice || row.some(value => !Number.isFinite(value) || value < 0))) {
      throw new Error('Invalid measured response');
    }
    const means = bins.map(average);
    return { bins, means, mean: average(means) };
  });
}

type Response = ReturnType<typeof checkSignals>[number];

function RateMap({ response, group, onGroup }: { response: Response; group?: number; onGroup?: (index: number) => void }) {
  const image = useRef<HTMLCanvasElement>(null);
  const count = response.bins[0].length;
  useLayoutEffect(() => {
    const context = image.current!.getContext('2d')!;
    response.bins.forEach((bin, row) => bin.forEach((rate, column) => {
      const intensity = Math.min(1, rate / colorLimit);
      context.fillStyle = `rgb(${234 - 228 * intensity}, ${246 - 180 * intensity}, ${240 - 162 * intensity})`;
      context.fillRect(column * 16, row * 32, 15, 30);
    }));
  }, [response]);
  return <span className="studio-rate-map">
    <span>{windows.map(start => <span key={start}>{start}&ndash;{start + 50} ms</span>)}</span>
    <span className="studio-raster">
      <canvas ref={image} width={count * 16} height={96} aria-hidden="true" />
      {group !== undefined && onGroup && <>
        <span className="studio-group-marker" style={{ left: `${group / count * 100}%`, width: `${100 / count}%` }} />
        <input aria-label="Response group" type="range" min={1} max={count} value={group + 1}
          onChange={event => onGroup(event.target.valueAsNumber - 1)} />
      </>}
    </span>
    <span>{response.means.map((mean, index) => <span key={windows[index]}>{mean.toFixed(2)} Hz</span>)}</span>
  </span>;
}

export default function StudioSignal({ atlas, position, reference, onOpen }: {
  atlas: VisitorAtlas; position: Position; reference: number; onOpen: () => void;
}) {
  const [responses, setResponses] = useState<Response[] | null>();
  const [attempt, setAttempt] = useState(0);
  const [group, setGroup] = useState(0);
  const [expanded, setExpanded] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    fetch(photoAsset(`signals/${atlas.region}.json`), { signal, cache: 'no-cache' }).then(reply => {
      if (!reply.ok) throw new Error('Missing measurements');
      return reply.json();
    }).then(data => {
      if (!signal.aborted) setResponses(checkSignals(data, atlas));
    }).catch(() => { if (!signal.aborted) setResponses(null); });
    return () => controller.abort();
  }, [atlas, attempt]);

  if (!responses) return <div className="studio-signal studio-signal-status" role="status">
    {responses === null ? <>Signal unavailable<button className="studio-icon" title="Retry measurements"
      aria-label="Retry measurements" onClick={() => { setResponses(undefined); setAttempt(attempt + 1); }}><RefreshCw /></button></> : 'Loading signal'}
  </div>;
  const sample = responses[position.nearest];
  const base = responses[reference];
  const delta = sample.mean - base.mean;
  const exact = position.fromId === position.toId;
  const name = `${exact ? 'Measured' : 'Nearest measured'} #${sceneLabel(position.nearest)}`;
  function inspect() {
    if (!dialog.current || dialog.current.open) return;
    onOpen();
    setExpanded(true);
    dialog.current.showModal();
  }
  return <div className="studio-signal" role="group" aria-label="Neural response">
    <button className="studio-signal-open" title="Inspect population response" aria-label="Inspect neural response" aria-haspopup="dialog"
      onPointerUp={event => { if (event.isPrimary && event.pointerType === 'touch') inspect(); }} onClick={inspect}>
      <span className="studio-signal-summary">
        <span><Activity aria-hidden="true" />{name}</span>
        <strong>{sample.mean.toFixed(2)} Hz</strong>
        <small>{delta > 0 ? '+' : ''}{delta.toFixed(2)} vs #{sceneLabel(reference)}</small>
      </span>
      <RateMap response={sample} />
      <Maximize2 aria-hidden="true" />
    </button>
    <dialog className="studio-signal-detail" aria-label="Measured firing rates" ref={dialog}
      onClose={() => setExpanded(false)} onPointerUp={event => { if (event.target === event.currentTarget) event.currentTarget.close(); }}>
      <header><div><p className="eyebrow">{atlas.region} / {name}</p><h2>Neural response</h2></div>
        <button className="studio-icon" title="Close response" aria-label="Close response" onClick={() => dialog.current?.close()}><X /></button>
      </header>
      <p>This point represents the response of {atlas.units} units to photo #{sceneLabel(position.nearest)}. Each column averages 20 units from one of {atlas.mice} mice over the first 20 valid presentations.</p>
      {!exact && <p>The cursor is between states. These measurements belong to the nearer photograph.</p>}
      {expanded && <RateMap response={sample} group={group} onGroup={setGroup} />}
      <div className="studio-rate-scale"><span>Group {group + 1} / {atlas.mice}</span><span>0 Hz</span><i /><span>{colorLimit}+ Hz</span></div>
      <table>
        <caption>Mean firing rate per unit (Hz)</caption>
        <thead><tr><th>After onset</th><th>#{sceneLabel(reference)}</th><th>#{sceneLabel(position.nearest)}</th><th>Group {group + 1}</th></tr></thead>
        <tbody>{windows.map((start, index) => <tr key={start}>
          <th>{start}&ndash;{start + 50} ms</th><td>{base.means[index].toFixed(2)}</td>
          <td>{sample.means[index].toFixed(2)}</td><td>{sample.bins[index][group].toFixed(2)}</td>
        </tr>)}</tbody>
        <tfoot><tr><th>50&ndash;200 ms</th><td>{base.mean.toFixed(2)}</td><td>{sample.mean.toFixed(2)}</td>
          <td>{average(sample.bins.map(bin => bin[group])).toFixed(2)}</td></tr></tfoot>
      </table>
      <p>These are 50 ms spike-count averages, not a continuous voltage recording. The synthetic image is a model output.</p>
    </dialog>
  </div>;
}