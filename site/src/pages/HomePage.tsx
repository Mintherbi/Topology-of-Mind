import { useMemo, useState } from 'react';
import { ArrowRight, Layers, Orbit, Sparkles } from 'lucide-react';
import PointCloudScene from '../components/PointCloudScene';
import type { SiteData } from '../types';

interface HomePageProps {
  data: SiteData;
}

export default function HomePage({ data }: HomePageProps) {
  const [activeCloud, setActiveCloud] = useState(0);
  const totals = useMemo(() => {
    const validRows = data.regions.reduce((sum, region) => sum + region.validRows, 0);
    const encodableRows = data.regions.reduce((sum, region) => sum + region.encodableRows, 0);
    return {
      regions: data.regions.length,
      validRows,
      encodableRows
    };
  }, [data.regions]);

  return (
    <section className="home-page page-full">
      <PointCloudScene clouds={data.pointClouds} activeIndex={activeCloud} className="home-cloud-scene" />
      <div className="home-vignette" />
      <div className="home-center">
        <div className="section-heading compact tab-stage-heading">
          <p className="eyebrow">Visual neuroscience x topological data analysis</p>
          <h1>Topology of Mind</h1>
          <p className="home-statement">Mapping visual experience into the hidden geometry of neural activity.</p>
        </div>
        <div className="home-actions">
          <button className="primary-action" onClick={() => setActiveCloud((activeCloud + 1) % data.pointClouds.length)}>
            <Sparkles size={18} />
            <span>Cycle manifold</span>
          </button>
          <button className="secondary-action" onClick={() => setActiveCloud(2 % data.pointClouds.length)}>
            <Orbit size={18} />
            <span>Topology view</span>
          </button>
        </div>
      </div>
      <div className="home-dock" aria-label="Project data overview">
        <div className="metric-tile">
          <Layers size={18} />
          <strong>{totals.regions}</strong>
          <span>regions</span>
        </div>
        <div className="metric-tile">
          <strong>{totals.encodableRows.toLocaleString()}</strong>
          <span>visual rows</span>
        </div>
        <div className="metric-tile">
          <strong>{Math.round(totals.validRows / Math.max(totals.regions, 1)).toLocaleString()}</strong>
          <span>samples per region</span>
        </div>
        <div className="cloud-selector">
          {data.pointClouds.map((cloud, index) => (
            <button key={cloud.id} className={activeCloud === index ? 'active' : ''} onClick={() => setActiveCloud(index)}>
              <span>{cloud.label}</span>
              <ArrowRight size={14} />
            </button>
          ))}
        </div>
      </div>
    </section>
  );
}