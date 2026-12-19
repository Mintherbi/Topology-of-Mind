import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import {
  Activity, ArrowLeftRight, ChevronLeft, ChevronRight, ChevronsLeftRight, Columns2, Download, Droplet, Film, Minus,
  MousePointer2, Orbit, Pause, PencilLine, Play, Plus, RefreshCw, RotateCcw, Route as RouteIcon, Shuffle, Sparkles, Undo2, X
} from 'lucide-react';
import studioDrops from '../../img/studio-drops.webp';
import StudioGraph from '../components/StudioGraph';
import StudioSignal from '../components/StudioSignal';
import { createRouteBuilder, pointRoute, type StudioMode } from '../utils/studioRoutes';
import { connectVisitor, graphAreas, loadVisitor, loadVisitorAtlas, locate, type Route, type SelectionProps, type VisitorAtlas } from '../visitorClient';
import '../studio.css';

type Assets = Awaited<ReturnType<typeof loadVisitor>>;
type Renderer = NonNullable<Awaited<ReturnType<typeof connectVisitor>>>;
type Render = Awaited<ReturnType<Renderer>>;
const areas = Object.entries(graphAreas);

const modes = {
  point: { name: 'Point', icon: MousePointer2 },
  path: { name: 'Path', icon: RouteIcon },
  draw: { name: 'Draw', icon: PencilLine }
};

interface StudioPick {
  atlasId: string;
  mode: StudioMode;
  waypoints: number[];
  route: Route;
  progress: number;
}

export interface StudioMemory {
  records: Record<string, StudioPick>;
  onRecords: (records: Record<string, StudioPick>) => void;
}

function label(id: number) {
  return String(id).padStart(3, '0');
}

function destination({ route }: StudioPick) {
  return route.ids[route.ids.length - 1];
}

export default function StudioPage({ selection, onSelection, records, onRecords }: SelectionProps & StudioMemory) {
  const region = selection && graphAreas[selection.region] ? selection.region : 'VISp';
  const target = selection?.scene ?? 61;
  const [charts, setCharts] = useState<Record<string, VisitorAtlas | null>>({});
  const [assets, setAssets] = useState<Assets | null>(null);
  const [failed, setFailed] = useState(false);
  const atlas = charts[region];
  const previous = records[region];
  const pick: StudioPick = previous && previous.atlasId === atlas?.atlasId && destination(previous) === target ? previous :
    { atlasId: atlas?.atlasId ?? '', mode: 'point', route: pointRoute(target), waypoints: [], progress: 1 };

  useEffect(() => {
    if (atlas !== undefined) return;
    const controller = new AbortController();
    loadVisitorAtlas(controller.signal, region).catch(() => null).then(chart => {
      if (!controller.signal.aborted) setCharts(current => ({ ...current, [region]: chart }));
    });
    return () => controller.abort();
  }, [atlas, region]);

  useEffect(() => {
    if (!atlas) return;
    const controller = new AbortController();
    loadVisitor(controller.signal, region, atlas).then(result => {
      if (!controller.signal.aborted) setAssets(result);
    }).catch(() => {
      if (!controller.signal.aborted) setFailed(true);
    });
    return () => controller.abort();
  }, [atlas, region]);

  function remember(next: StudioPick) {
    onRecords({ ...records, [region]: next });
    if (destination(next) !== target) onSelection({ region, scene: destination(next) });
  }

  function savedArea(area: string) {
    const record = records[area];
    const source = charts[area] ?? atlas;
    return record && (!source || record.atlasId === source.atlasId) ? record : undefined;
  }

  function switchArea(area: string) {
    if (region === area) return;
    if (atlas) remember(pick);
    setAssets(null);
    setFailed(false);
    const saved = savedArea(area);
    onSelection({ region: area, scene: saved ? destination(saved) : target });
  }

  const unavailable = failed || atlas === null;
  return <section className="studio-page" aria-label="Visual response studio" data-mode={pick.mode}>
    <div className="studio-regions" role="group" aria-label="Visual area">
      {areas.map(([area, name], index) => {
        const saved = region === area ? pick : savedArea(area);
        const position = saved && locate(saved.route, saved.progress);
        const description = saved && position ? `${name} / ${modes[saved.mode].name} #${label(position.nearest)}` : name;
        return <button key={area} title={description} aria-label={area} aria-description={description}
          aria-pressed={region === area} data-visited={!!saved} onClick={() => switchArea(area)}>
          <img src={studioDrops} alt="" draggable={false} style={{ objectPosition: `center ${index * 100 / (areas.length - 1)}%` }} />
          <span><strong>{area}</strong>{position && <small>#{label(position.nearest)}</small>}</span>
        </button>;
      })}
    </div>
    {assets && assets.atlas === atlas ? <Studio key={region} {...assets} pick={pick} onPick={remember}
      onResponse={scene => { onSelection({ region, scene }); window.location.hash = 'encoding'; }} /> :
      <div className="studio-status" role="status">
        {unavailable ? `${region} data unavailable` : `Loading ${region}`}
        {unavailable && <button className="secondary-action" onClick={() => { setCharts({}); setFailed(false); }}>
          <RefreshCw size={16} /> Retry
        </button>}
      </div>}
  </section>;
}

function Studio({ atlas, sheet, film, pick, onPick, onResponse }: Assets & {
  pick: StudioPick;
  onPick: (next: StudioPick) => void;
  onResponse: (id: number) => void;
}) {
  const { mode, waypoints, route } = pick;
  const target = destination(pick);
  const [buildRoute] = useState(() => createRouteBuilder(atlas));
  const [progress, setProgress] = useState(pick.progress);
  const [rotate, setRotate] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [showGlass, setShowGlass] = useState(true);
  const [thickness, setThickness] = useState(100);
  const [view, setView] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [compare, setCompare] = useState(false);
  const [split, setSplit] = useState(50);
  const [connected, setConnected] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState<Render | null>(null);
  const [movie, setMovie] = useState(0);
  const [movieError, setMovieError] = useState(false);
  const renderer = useRef<Renderer | null>(null);
  const pending = useRef<AbortController | null>(null);
  const animation = useRef(0);
  const image = useRef<HTMLCanvasElement>(null);
  const reference = useRef<HTMLCanvasElement>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const track = useRef<HTMLDivElement>(null);
  const [trackWidth, setTrackWidth] = useState(0);
  const length = route.offsets[route.offsets.length - 1];
  const location = locate(route, progress);
  const exact = location.fromId === location.toId;
  const canRender = connected && !exact && !result && !playing;
  const total = atlas.nodes.length;

  useLayoutEffect(() => {
    if (!track.current) return;
    const observer = new ResizeObserver(([entry]) => setTrackWidth(entry.contentRect.width));
    observer.observe(track.current);
    return () => observer.disconnect();
  }, [mode]);

  useEffect(() => {
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 4000);
    connectVisitor(atlas, controller.signal).then(render => {
      if (controller.signal.aborted || !render) return;
      renderer.current = render;
      setConnected(true);
    }).catch(() => {}).finally(() => window.clearTimeout(timeout));
    return () => {
      controller.abort();
      window.clearTimeout(timeout);
      window.cancelAnimationFrame(animation.current);
      pending.current?.abort();
      pending.current = null;
    };
  }, [atlas]);

  useLayoutEffect(() => {
    const { columns, tileSize } = atlas.sprite;
    const draw = (canvas: HTMLCanvasElement, node: number, live?: HTMLImageElement) => {
      const context = canvas.getContext('2d')!;
      if (live) context.drawImage(live, 0, 0);
      else {
        const tile = atlas.nodes[node].tile;
        context.drawImage(sheet, (tile % columns) * tileSize, Math.floor(tile / columns) * tileSize,
          tileSize, tileSize, 0, 0, tileSize, tileSize);
      }
    };
    draw(image.current!, location.nearest, result?.image);
    draw(reference.current!, atlas.recipe.baseId, result?.reference);
  }, [atlas, location.nearest, result, sheet]);

  function stop() {
    window.cancelAnimationFrame(animation.current);
    setPlaying(false);
  }

  function seek(fraction: number, next = pick) {
    stop();
    pending.current?.abort();
    pending.current = null;
    setBusy(false);
    setError('');
    setResult(null);
    setProgress(fraction);
    onPick({ ...next, progress: fraction });
  }

  function select(nextMode: StudioMode, stops: number[], id = location.nearest) {
    seek(1, { ...pick, mode: nextMode, waypoints: stops, route: stops.length ? buildRoute(stops) : pointRoute(id) });
  }

  function choose(id: number, stroke?: number[]) {
    if (mode === 'point') select(mode, [], id);
    else if (mode === 'path') select(mode, waypoints.length && id !== waypoints[0] ? [waypoints[0], id] : [id]);
    else select(mode, stroke ?? [...waypoints, id]);
  }

  function reset() {
    select('point', [], atlas.example.target);
    setRotate(false);
    setZoom(1);
    setShowGlass(true);
    setThickness(100);
    setCompare(false);
    setSplit(50);
    setView(value => value + 1);
  }

  function play() {
    if (playing) return seek(progress);
    const initial = progress === 1 ? 0 : progress;
    seek(initial);
    setPlaying(true);
    const duration = Math.max(2000, length * 1300);
    const start = performance.now() - initial * duration;
    const tick = (now: number) => {
      const value = Math.max(0, Math.min(1, (now - start) / duration));
      setProgress(value);
      if (value < 1) animation.current = window.requestAnimationFrame(tick);
      else {
        setPlaying(false);
        onPick({ ...pick, progress: 1 });
      }
    };
    animation.current = window.requestAnimationFrame(tick);
  }

  async function generate() {
    if (!renderer.current || !canRender || pending.current) return;
    const controller = new AbortController();
    pending.current = controller;
    setBusy(true);
    setError('');
    const timeout = window.setTimeout(() => controller.abort(), 18000);
    try {
      const next = await renderer.current(location, controller.signal);
      if (pending.current === controller && !controller.signal.aborted) setResult(next);
    } catch (reason) {
      if (pending.current === controller) {
        setError(reason instanceof Error && reason.message === 'Busy' ? 'Model busy' : 'Model unavailable');
      }
    } finally {
      window.clearTimeout(timeout);
      if (pending.current === controller) {
        pending.current = null;
        setBusy(false);
      }
    }
  }

  function download() {
    const link = document.createElement('a');
    const name = result ? `${location.fromId}-${location.toId}-${location.position.toFixed(5)}` : label(location.nearest);
    link.download = `${atlas.region}-${name}.png`;
    link.href = image.current!.toDataURL('image/png');
    link.click();
  }

  const status = result ? (result.cached ? 'Cached render' : 'Live render') : busy ? 'Rendering position' :
    `${exact ? 'Precomputed' : 'Nearest'} #${label(location.nearest)}`;
  const playbackLabel = playing ? 'Pause response path' : 'Play response path';
  let lastMarker = -Infinity;

  return (
    <>
      <div className="studio-field">
        <StudioGraph key={view} atlas={atlas} route={route} position={location} onSelect={choose} mode={mode} zoom={zoom} rotate={rotate}
          thickness={showGlass ? thickness / 100 : 0} />
        <div className="studio-heading">
          <h1>{atlas.region}</h1>
          <div><p>{graphAreas[atlas.region]}</p><small>{atlas.mice} mice / {atlas.units} units</small></div>
        </div>
        <div className="studio-modes" role="group" aria-label="Selection mode">
          {(Object.keys(modes) as StudioMode[]).map(tool => {
            const { name, icon: Icon } = modes[tool];
            return <button key={tool} title={name} aria-pressed={!rotate && mode === tool} onClick={() => {
              setRotate(false);
              if (mode !== tool) select(tool, []);
            }}><Icon aria-hidden="true" />{name}</button>;
          })}
        </div>
        <div className="studio-tools" role="group" aria-label="Graph view">
          <button className="studio-icon" aria-label="Rotate graph" title="Rotate graph" aria-pressed={rotate} onClick={() => setRotate(!rotate)}><Orbit /></button>
          <button className="studio-icon" aria-label="Zoom out" title="Zoom out" disabled={zoom <= .65} onClick={() => setZoom(Math.max(.65, zoom / 1.2))}><Minus /></button>
          <button className="studio-icon" aria-label="Zoom in" title="Zoom in" disabled={zoom >= 2.3} onClick={() => setZoom(Math.min(2.3, zoom * 1.2))}><Plus /></button>
          <button className="studio-icon" aria-label="Reset studio" title="Reset studio" onClick={reset}><RotateCcw /></button>
          <div className="studio-membrane">
            <button className="studio-icon" aria-label="Glass surface" title="Glass surface" aria-pressed={showGlass} onClick={() => setShowGlass(!showGlass)}><Droplet /></button>
            <input type="range" min={65} max={145} step={5} value={thickness} disabled={!showGlass}
              aria-label="Glass thickness" aria-valuetext={`${thickness}%`} title={`Glass thickness: ${thickness}%`}
              onChange={event => setThickness(event.target.valueAsNumber)} />
          </div>
        </div>
        <div className="studio-legend"><span>{total} states</span><span>{atlas.edges.length} edges</span></div>
      </div>
      <div className="studio-output">
        <div className="studio-title">
          <h2>Synthetic image</h2>
          <button className="studio-icon" title="Compare with reference" aria-label="Compare with reference" aria-pressed={compare} onClick={() => { setCompare(!compare); setSplit(50); }}><Columns2 /></button>
          <button className="studio-icon" title="Save PNG" aria-label="Save PNG" disabled={busy} onClick={download}><Download /></button>
        </div>
        <div className="studio-frame">
          <canvas ref={image} width={32} height={32} role="img" aria-label="Selected synthetic image" />
          <canvas ref={reference} width={32} height={32} aria-hidden="true" style={{ clipPath: `inset(0 ${100 - split}% 0 0)`, visibility: compare ? 'visible' : 'hidden' }} />
          {compare && <>
            <span className="studio-base">Base #{label(atlas.recipe.baseId)}</span>
            <span className="studio-divider" style={{ left: `${split}%` }}><ChevronsLeftRight /></span>
            <input type="range" min={0} max={100} value={split} onChange={event => setSplit(event.target.valueAsNumber)} aria-label="Comparison split" />
          </>}
        </div>
        <div className="studio-caption">
          <span role="status">{error ? `${error} / preview` : status}</span>
          <small>32 &times; 32</small>
        </div>
        <div className="studio-target">
          <button className="studio-icon" aria-label="Previous target" title="Previous target" onClick={() => choose((target + total - 1) % total)}><ChevronLeft /></button>
          <strong>State {label(target)}</strong>
          <button className="studio-icon" aria-label="Next target" title="Next target" onClick={() => choose((target + 1) % total)}><ChevronRight /></button>
          <button className="studio-icon" aria-label="Random target" title="Random target" onClick={() => choose((target + 1 + Math.floor(Math.random() * (total - 1))) % total)}><Shuffle /></button>
        </div>
        {canRender ? (
          <button className="studio-command studio-render" disabled={busy} onClick={generate}>
            {error ? <RefreshCw /> : <Sparkles />}{busy ? 'Rendering' : error ? 'Retry render' : 'Render position'}
          </button>
        ) : film ? (
          <button className="studio-command" onClick={() => { stop(); setMovieError(false); setMovie(movie + 1); dialog.current?.showModal(); }}>
            <Film /> Film &nbsp;002 &rarr; 061 <small>256 px</small>
          </button>
        ) : (
          <button className="studio-command" onClick={() => onResponse(location.nearest)}><Activity /> Response #{label(location.nearest)}</button>
        )}
        <div className="studio-connection" data-online={connected && !error}>{error ? 'Preview only' : connected ? 'Model online' : 'Static atlas'}</div>
      </div>
      <StudioSignal atlas={atlas} position={location} reference={waypoints[0] ?? atlas.recipe.baseId} onOpen={() => { if (playing) seek(progress); }} />
      {mode !== 'point' && <div className="studio-path">
        <div className="studio-path-title">
          {mode === 'path' ? <>
            <select aria-label="Path start" value={waypoints[0] ?? ''} onChange={event => {
              const start = Number(event.target.value);
              select('path', waypoints.length === 2 && start !== waypoints[1] ? [start, waypoints[1]] : [start]);
            }}>
              <option disabled value="">Start</option>
              {atlas.nodes.map(({ id }) => <option key={id} value={id}>#{label(id)}</option>)}
            </select>
            <button className="studio-icon" title="Reverse path" aria-label="Reverse path" disabled={!length}
              onClick={() => select('path', [...waypoints].reverse())}><ArrowLeftRight /></button>
            <select aria-label="Path end" disabled={!waypoints.length} value={waypoints[1] ?? ''}
              onChange={event => choose(Number(event.target.value))}>
              <option disabled value="">End</option>
              {atlas.nodes.map(({ id }) => <option key={id} value={id} disabled={id === waypoints[0]}>#{label(id)}</option>)}
            </select>
          </> : <>
            <h2>Drawn path</h2><span>{waypoints.length} stops</span>
            <button className="studio-icon" title="Undo last stop" aria-label="Undo last stop" disabled={!waypoints.length}
              onClick={() => select('draw', waypoints.slice(0, -1))}><Undo2 /></button>
          </>}
          <small>{location.distance.toFixed(2)} / {length.toFixed(2)}</small>
          <button className="studio-icon" title="Clear path" aria-label="Clear path" disabled={!waypoints.length}
            onClick={() => select(mode, [])}><X /></button>
        </div>
        <button className="studio-icon studio-play" title={playbackLabel} aria-label={playbackLabel} aria-pressed={playing} disabled={!length} onClick={play}>
          {playing ? <Pause /> : <Play />}
        </button>
        <div className="studio-track" ref={track}>
          <div className="studio-line"><div style={{ width: `${length ? progress * 100 : 0}%` }} /></div>
          {waypoints.length > 0 && route.ids.map((id, index) => {
            const offset = length ? route.offsets[index] / length : 0;
            const pixel = trackWidth * offset;
            if (index && index !== route.ids.length - 1 && (pixel - lastMarker < 36 || trackWidth - pixel < 36)) return null;
            lastMarker = pixel;
            return <button key={index} className="studio-stop" style={{ left: `${offset * 100}%` }}
              aria-label={`Go to state ${id}`} title={`Go to state ${id}`} onClick={() => seek(offset)}>{label(id)}</button>;
          })}
          <input aria-label="Position along response path" aria-valuetext={`${Math.round(progress * 100)}%, state ${location.nearest}`}
            type="range" min={0} max={10000} value={length ? Math.round(progress * 10000) : 0} disabled={!length}
            onChange={event => seek(event.target.valueAsNumber / 10000)} />
        </div>
          </div>}
      {film && <dialog ref={dialog} className="studio-film" aria-label="Precomputed VISp film" onClose={() => setMovie(0)}>
        <div className="studio-title">
          <h2>VISp &nbsp;002 &rarr; 061</h2>
          <button className="studio-icon" title="Close film" aria-label="Close film" onClick={() => dialog.current?.close()}><X /></button>
        </div>
        {movieError ? <p role="alert">Film unavailable</p> : movie > 0 && <img key={movie} src={`${film}?play=${movie}`} alt="12 synthetic frames along the example path" onError={() => setMovieError(true)} />}
        <div className="studio-caption">
          <span>Precomputed &middot; 256 &times; 256 &middot; 5 fps</span>
          <button className="studio-icon" title="Replay film" aria-label="Replay film" onClick={() => { setMovieError(false); setMovie(movie + 1); }}><RotateCcw /></button>
        </div>
      </dialog>}
    </>
  );
}