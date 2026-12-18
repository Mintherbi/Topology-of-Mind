import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import {
  Activity, ChevronLeft, ChevronRight, ChevronsLeftRight, Columns2, Download, Film, Minus, MousePointer2,
  Orbit, Pause, Play, Plus, RefreshCw, RotateCcw, Shuffle, Sparkles, X
} from 'lucide-react';
import StudioGraph from '../components/StudioGraph';
import { connectVisitor, graphAreas, loadVisitor, locate, type SelectionProps } from '../visitorClient';
import '../studio.css';

type Assets = Awaited<ReturnType<typeof loadVisitor>>;
type Renderer = NonNullable<Awaited<ReturnType<typeof connectVisitor>>>;
type Render = Awaited<ReturnType<Renderer>>;

function label(id: number) {
  return String(id).padStart(3, '0');
}

export default function StudioPage({ selection, onSelection }: SelectionProps) {
  const region = selection && graphAreas[selection.region] ? selection.region : 'VISp';
  const target = selection?.scene ?? 61;
  const [assets, setAssets] = useState<Assets | null>(null);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    loadVisitor(controller.signal, region).then(result => {
      if (!controller.signal.aborted) setAssets(result);
    }).catch(() => {
      if (!controller.signal.aborted) setFailed(true);
    });
    return () => controller.abort();
  }, [attempt, region]);

  function switchArea(area: string) {
    if (region === area) return;
    setAssets(null);
    setFailed(false);
    onSelection({ region: area, scene: target });
  }

  if (assets) return <Studio {...assets} target={target} setTarget={scene => onSelection({ region, scene })} onArea={switchArea} />;
  return (
    <div className="studio-status" role="status">
      {failed ? `${region} data unavailable` : `Loading ${region}`}
      {failed && <button className="secondary-action" onClick={() => { setFailed(false); setAttempt(attempt + 1); }}>
        <RefreshCw size={16} /> Retry
      </button>}
      {failed && region !== 'VISp' && <button className="secondary-action" onClick={() => switchArea('VISp')}>VISp</button>}
    </div>
  );
}

function Studio({ atlas, sheet, film, target, setTarget, onArea }: Assets & {
  target: number;
  setTarget: (id: number) => void;
  onArea: (area: string) => void;
}) {
  const [progress, setProgress] = useState(1);
  const [rotate, setRotate] = useState(false);
  const [zoom, setZoom] = useState(1);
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
  const route = atlas.nodes[target].route;
  const length = route.offsets[route.offsets.length - 1];
  const location = locate(route, progress);
  const exact = location.fromId === location.toId;
  const canRender = connected && !exact && !result && !playing;
  const total = atlas.nodes.length;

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

  function seek(fraction: number) {
    stop();
    pending.current?.abort();
    pending.current = null;
    setBusy(false);
    setError('');
    setResult(null);
    setProgress(fraction);
  }

  function choose(id: number) {
    seek(id === atlas.recipe.baseId ? 0 : 1);
    setTarget(id);
  }

  function reset() {
    choose(atlas.example.target);
    setRotate(false);
    setZoom(1);
    setCompare(false);
    setSplit(50);
    setView(value => value + 1);
  }

  function play() {
    if (playing) return stop();
    const initial = progress === 1 ? 0 : progress;
    seek(initial);
    setPlaying(true);
    const duration = Math.max(2000, length * 1300);
    const start = performance.now() - initial * duration;
    const tick = (now: number) => {
      const value = Math.max(0, Math.min(1, (now - start) / duration));
      setProgress(value);
      if (value < 1) animation.current = window.requestAnimationFrame(tick);
      else setPlaying(false);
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
  const openResponse = () => {
    setTarget(location.nearest);
    window.location.hash = 'encoding';
  };

  return (
    <section className="studio-page" aria-label="Visual response studio">
      <div className="studio-field">
        <StudioGraph key={view} atlas={atlas} route={route} position={location} onSelect={choose} zoom={zoom} rotate={rotate} />
        <div className="studio-regions" role="group" aria-label="Visual area">
          {Object.entries(graphAreas).map(([area, name]) => (
            <button key={area} title={name} aria-pressed={atlas.region === area} onClick={() => onArea(area)}>{area}</button>
          ))}
        </div>
        <div className="studio-heading">
          <p className="eyebrow">Neural studio</p>
          <h1>{atlas.region}</h1>
          <p>{graphAreas[atlas.region]}</p>
          <small>{atlas.mice} mice / {atlas.units} units</small>
        </div>
        <div className="studio-tools" role="group" aria-label="Graph view">
          <button className="studio-icon" aria-label="Select states" title="Select states" aria-pressed={!rotate} onClick={() => setRotate(false)}><MousePointer2 /></button>
          <button className="studio-icon" aria-label="Rotate graph" title="Rotate graph" aria-pressed={rotate} onClick={() => setRotate(true)}><Orbit /></button>
          <button className="studio-icon" aria-label="Zoom out" title="Zoom out" disabled={zoom <= .65} onClick={() => setZoom(Math.max(.65, zoom / 1.2))}><Minus /></button>
          <button className="studio-icon" aria-label="Zoom in" title="Zoom in" disabled={zoom >= 2.3} onClick={() => setZoom(Math.min(2.3, zoom * 1.2))}><Plus /></button>
          <button className="studio-icon" aria-label="Reset studio" title="Reset studio" onClick={reset}><RotateCcw /></button>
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
            <span className="studio-base">Base</span>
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
          <button className="studio-command" onClick={openResponse}><Activity /> Response #{label(location.nearest)}</button>
        )}
        <div className="studio-connection" data-online={connected && !error}>{error ? 'Preview only' : connected ? 'Model online' : 'Static atlas'}</div>
      </div>
      <div className="studio-path">
        <div className="studio-path-title"><h2>Response path</h2><small>{location.distance.toFixed(2)} / {length.toFixed(2)}</small></div>
        <button className="studio-icon studio-play" title={playbackLabel} aria-label={playbackLabel} aria-pressed={playing} disabled={!length} onClick={play}>
          {playing ? <Pause /> : <Play />}
        </button>
        <div className="studio-track">
          <div className="studio-line"><div style={{ width: `${progress * 100}%` }} /></div>
          {route.ids.map((id, index) => {
            const offset = length ? route.offsets[index] / length : 0;
            return <button key={id} className="studio-stop" style={{ left: `${offset * 100}%` }}
              aria-label={`Go to state ${id}`} title={`Go to state ${id}`} onClick={() => seek(offset)}>{label(id)}</button>;
          })}
          <input aria-label="Position along response path" aria-valuetext={`${Math.round(progress * 100)}%, state ${location.nearest}`}
            type="range" min={0} max={10000} value={Math.round(progress * 10000)} disabled={!length}
            onChange={event => seek(event.target.valueAsNumber / 10000)} />
        </div>
      </div>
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
    </section>
  );
}