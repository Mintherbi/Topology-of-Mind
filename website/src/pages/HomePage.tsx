import { useEffect, useState } from 'react';
import { ArrowRight, ArrowUpRight, ChevronLeft, ChevronRight, Orbit, RefreshCw } from 'lucide-react';
import StudioGraph from '../components/StudioGraph';
import { loadResearch, sceneLabel, type PhotoResearch } from '../photoResearch';
import { graphAreas, locate, type SelectionProps } from '../visitorClient';
import '../studio.css';

export default function HomePage({ selection, onSelection }: SelectionProps) {
  const [study, setStudy] = useState<PhotoResearch | null>(null);
  const [attempt, setAttempt] = useState(0);
  const [failed, setFailed] = useState(false);
  const [rotate, setRotate] = useState(false);
  const region = selection && graphAreas[selection.region] ? selection.region : 'VISp';
  const scene = selection?.scene ?? 61;
  const route = { ids: [scene], offsets: [0] };

  useEffect(() => {
    const controller = new AbortController();
    loadResearch(controller.signal).then(result => {
      if (!controller.signal.aborted) setStudy(result);
    }).catch(() => {
      if (!controller.signal.aborted) setFailed(true);
    });
    return () => controller.abort();
  }, [attempt]);

  function changeRegion(direction: number) {
    if (!study) return;
    const areas = study.graphRegions;
    const index = (areas.indexOf(region) + direction + areas.length) % areas.length;
    onSelection({ region: areas[index], scene });
  }

  const carrySelection = () => onSelection({ region, scene });
  return (
    <section className="study-surface study-home" aria-label="Topology of Mind">
      <div className="home-field">
        <div className="home-intro">
          <p className="study-kicker">Visual neuroscience / Generative design</p>
          <h1>Topology <em>of Mind</em></h1>
          <p>Mapping visual experience into the hidden geometry of neural activity.</p>
          <div className="home-actions">
            <a className="study-primary" href="#studio" onClick={carrySelection}>Open Studio <ArrowUpRight aria-hidden="true" /></a>
            <a className="study-link" href="#topology" onClick={carrySelection}>Explore Topology <ArrowRight aria-hidden="true" /></a>
          </div>
        </div>
        <figure className="home-atlas" aria-label="Visual response atlas">
          {study ? <>
            <StudioGraph atlas={study.graphs[region]} route={route} position={locate(route, 1)} rotate={rotate} zoom={1}
              onSelect={id => onSelection({ region, scene: id })} />
            <figcaption>
              <div className="home-region">
                <button className="study-icon" title="Previous region" aria-label="Previous region" onClick={() => changeRegion(-1)}><ChevronLeft /></button>
                <strong>{region}</strong>
                <button className="study-icon" title="Next region" aria-label="Next region" onClick={() => changeRegion(1)}><ChevronRight /></button>
              </div>
              <div className="home-sample"><span>{graphAreas[region]}</span><small>Photo #{sceneLabel(scene)} &middot; {study.graphs[region].edges.length} links</small></div>
              <button className="study-icon" title="Rotate graph" aria-label="Rotate graph" aria-pressed={rotate} onClick={() => setRotate(!rotate)}><Orbit /></button>
            </figcaption>
          </> : <div className="home-loading" role="status">{failed ? 'Response atlas unavailable' : 'Loading responses'}
            {failed && <button className="study-icon" aria-label="Retry atlas" title="Retry atlas" onClick={() => { setFailed(false); setAttempt(attempt + 1); }}><RefreshCw /></button>}
          </div>}
        </figure>
      </div>
      <div className="home-cohort">
        <div>
          <span className="study-kicker">Allen Visual Coding</span>
          <a className="study-link" href="#about">Natural scenes study <ArrowRight aria-hidden="true" /></a>
        </div>
        <dl aria-label="Natural scenes study population">
          {([['Mice', study?.metrics.mice], ['Recorded units', study?.metrics.units], ['Brain regions', study?.model.regions.length],
            ['Photographs', study?.metrics.photos]] as const).map(([name, value]) => (
            <div key={name}><dt>{name}</dt><dd>{value?.toLocaleString('en-US') ?? '--'}</dd></div>
          ))}
        </dl>
      </div>
    </section>
  );
}