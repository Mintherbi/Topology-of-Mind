import { useEffect, useRef, useState } from 'react';
import { ArrowUpRight, Download, RefreshCw, Sparkles } from 'lucide-react';
import type { Control, LocalStudy, Prediction } from '../localResearch';
import { photoAsset, sceneLabel, type PhotoResearch, type Values } from '../photoResearch';
import { loadVisitor, type StudySelection } from '../visitorClient';

function Frame({ image, title, filename, square = false }: {
  image: string;
  title: string;
  filename: string;
  square?: boolean;
}) {
  return <figure className="photo-frame">
    <img src={image} alt={title} width={square ? 32 : 256} height={square ? 32 : 200} />
    <figcaption className="photo-line"><span>{title}</span>
      <a className="photo-icon" href={image} download={filename + '.png'} aria-label="Download PNG" title="Download PNG"><Download /></a>
    </figcaption>
  </figure>;
}

export function HeldOut({ data, scene, onScene }: { data: PhotoResearch; scene: number; onScene: (id: number) => void }) {
  const row = data.observations[scene];
  const visual = data.retrieval.find(item => item.group === 'visual_cortex')!;
  return <>
    <Frame image={photoAsset(row.heldOutEstimateUrl)} title={`Held-out estimate / #${sceneLabel(scene)}`} filename={`held_out_${sceneLabel(scene)}`} />
    <div className="photo-line photo-note"><span>Pixel MSE reduction vs. training mean</span><b>{(data.metrics.unseen_pixel_skill * 100).toFixed(2)}%</b></div>
    <section className="photo-gallery" aria-label="Known photo retrieval">
      <div className="photo-line"><h3>Known-photo retrieval</h3><small>6 visual areas</small></div>
      <div className="photo-ranks">
        {row.visualGalleryTop5.map((id, rank) => <button key={id} aria-current={scene === id ? 'true' : undefined}
          title={`Rank ${rank + 1}, scene ${sceneLabel(id)}`} onClick={() => onScene(id)}>
          <small>{rank + 1}</small>#{sceneLabel(id)}
        </button>)}
      </div>
      <div className="photo-line photo-note"><span>Top-1 matches, pooled repeats</span><b>{visual.top1_hits} / {data.metrics.photos}</b></div>
      <div className="photo-line photo-note"><span>All 14 areas, first match</span><b>#{sceneLabel(row.allGalleryMatch)}</b></div>
    </section>
  </>;
}

export function SyntheticPreview({ atlasId, region, scene, onStudio }: StudySelection & {
  atlasId: string;
  onStudio: (pick: StudySelection) => void;
}) {
  const [assets, setAssets] = useState<Awaited<ReturnType<typeof loadVisitor>> | null>(null);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    loadVisitor(controller.signal, region).then(result => {
      if (result.atlas.atlasId !== atlasId) throw new Error('Wrong calibration');
      if (!controller.signal.aborted) setAssets(result);
    }).catch(() => {
      if (!controller.signal.aborted) setFailed(true);
    });
    return () => controller.abort();
  }, [region, atlasId, attempt]);

  if (failed) return <button className="photo-action" onClick={() => { setFailed(false); setAttempt(attempt + 1); }}><RefreshCw /> Retry preview</button>;
  if (!assets || assets.atlas.region !== region) return <p role="status">Loading {region}</p>;
  const { atlas, sheet } = assets;
  const { columns, tileSize } = atlas.sprite;
  const { tile } = atlas.nodes[scene];
  const output = document.createElement('canvas');
  output.width = output.height = tileSize;
  output.getContext('2d')!.drawImage(sheet, (tile % columns) * tileSize, Math.floor(tile / columns) * tileSize,
    tileSize, tileSize, 0, 0, tileSize, tileSize);
  return <>
    <Frame image={output.toDataURL()} square title={`Precomputed ${region} / #${sceneLabel(scene)}`} filename={`${region}-${sceneLabel(scene)}`} />
    <div className="photo-line photo-note"><span>Selective synthesis &middot; 32 px</span><b>Base #{sceneLabel(atlas.recipe.baseId)}</b></div>
    <div className="photo-line photo-note"><span>Seed {atlas.recipe.seed}</span><b>5 protected graph inputs</b></div>
    <button className="photo-primary" onClick={() => onStudio({ region, scene })}>Open in Studio <ArrowUpRight /></button>
  </>;
}

type LocalResult = { image: string; reference?: string; proposal?: string };

export function LocalOutput({ api, coordinates, edit }: {
  api: LocalStudy;
  coordinates: Values;
  edit?: { base: number | Prediction; region: string; control: Control; lockPcs: boolean };
}) {
  const [result, setResult] = useState<LocalResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState(false);
  const [layer, setLayer] = useState<keyof LocalResult>('image');
  const pending = useRef<AbortController | null>(null);
  useEffect(() => () => pending.current?.abort(), []);

  async function run() {
    if (pending.current) return;
    const controller = new AbortController();
    pending.current = controller;
    setBusy(true);
    setFailed(false);
    const timer = window.setTimeout(() => controller.abort(), 60000);
    try {
      const next = edit ? await api.edit(edit.base, edit.region, edit.control, edit.lockPcs, controller.signal)
        : { image: await api.decode(coordinates, controller.signal) };
      if (!controller.signal.aborted) setResult(next);
    } catch {
      setFailed(true);
    } finally {
      window.clearTimeout(timer);
      pending.current = null;
      setBusy(false);
    }
  }

  const labels = { image: 'Selective edit', reference: 'Reference', proposal: 'Before correction' };
  if (result) return <>
    <Frame image={result[layer]!} square={!!edit} title={edit ? `${edit.region} / ${labels[layer]}` : 'Local luminance estimate'}
      filename={edit ? `${edit.region}-${layer}` : 'local-luminance'} />
    {edit && <div className="photo-options" role="group" aria-label="Synthetic output">
      {(['reference', 'proposal', 'image'] as const).map(key => <button key={key} onClick={() => setLayer(key)}
        aria-pressed={layer === key}>{labels[key]}</button>)}
    </div>}
  </>;
  return <div className="photo-generate">
    <small>{edit ? 'Local synthesis / 32 px / 5 protected graph inputs' : 'Local luminance / 42 PCs'}</small>
    <button className="photo-primary" disabled={busy} onClick={run}>
      {failed ? <RefreshCw /> : <Sparkles />}{busy ? 'Computing' : failed ? 'Retry' : edit ? 'Generate edit' : 'Estimate luminance'}
    </button>
    {failed && <p role="alert">Local model unavailable</p>}
  </div>;
}