import { ArrowRight } from 'lucide-react';
import PointCloudScene from '../components/PointCloudScene';
import type { SiteData } from '../types';

interface HomePageProps {
  data: SiteData;
}

export default function HomePage({ data }: HomePageProps) {
  return (
    <section className="home-page page-full">
      <PointCloudScene clouds={data.pointClouds} activeIndex={0} className="home-cloud-scene" showMouseSimplex />
      <div className="home-vignette" />
      <div className="home-center">
        <div className="section-heading compact tab-stage-heading">
          <p className="eyebrow">Visual neuroscience x topological data analysis</p>
          <h1>Topology of Mind</h1>
          <p className="home-statement">Mapping visual experience into the hidden geometry of neural activity.</p>
          <a className="home-studio-link" href="#studio">Open Studio <ArrowRight size={17} aria-hidden="true" /></a>
        </div>
      </div>
    </section>
  );
}