import { useEffect, useMemo, useState } from 'react';
import { Activity, Brain, Camera, Cpu, Database, GitBranch, Home, Image, Network, RadioTower } from 'lucide-react';
import { loadSiteData } from './dataClient';
import { fallbackSiteData } from './fallbackData';
import type { AppTab, SiteData } from './types';
import HomePage from './pages/HomePage';
import AboutPage from './pages/AboutPage';
import DatasetPage from './pages/DatasetPage';
import TopologyPage from './pages/TopologyPage';
import EncodingPage from './pages/EncodingPage';
import DecodingPage from './pages/DecodingPage';

const tabs: Array<{ id: AppTab; icon: typeof Home }> = [
  { id: 'HOME', icon: Home },
  { id: 'ABOUT', icon: Brain },
  { id: 'DATASET', icon: Database },
  { id: 'TOPOLOGY', icon: GitBranch },
  { id: 'ENCODING', icon: Camera },
  { id: 'DECODING', icon: Image }
];

function renderPage(activeTab: AppTab, data: SiteData) {
  switch (activeTab) {
    case 'HOME':
      return <HomePage data={data} />;
    case 'ABOUT':
      return <AboutPage />;
    case 'DATASET':
      return <DatasetPage data={data} />;
    case 'TOPOLOGY':
      return <TopologyPage data={data} />;
    case 'ENCODING':
      return <EncodingPage data={data} />;
    case 'DECODING':
      return <DecodingPage data={data} />;
  }
}

export default function App() {
  const [activeTab, setActiveTab] = useState<AppTab>('HOME');
  const [data, setData] = useState<SiteData>(fallbackSiteData);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    loadSiteData().then((loaded) => {
      if (!cancelled) {
        setData(loaded);
        setLoading(false);
      }
    });
    return () => {
      cancelled = true;
    };
  }, []);

  const dataMode = useMemo(() => {
    if (loading) return 'Loading data contracts';
    return data.manifest?.dataVersion === 'fallback-demo' ? 'Local demo mode' : 'Project data loaded';
  }, [data.manifest?.dataVersion, loading]);

  return (
    <div className={`app-shell app-tab-${activeTab.toLowerCase()}`}>
      <header className="topbar">
        <button className="brand-lockup" onClick={() => setActiveTab('HOME')} aria-label="Open home page">
          <Network size={24} strokeWidth={1.8} />
          <span>Topology of Mind</span>
        </button>
        <nav className="tab-nav" aria-label="Primary navigation">
          {tabs.map(({ id, icon: Icon }) => (
            <button
              key={id}
              className={`tab-button ${activeTab === id ? 'active' : ''}`}
              onClick={() => setActiveTab(id)}
              aria-current={activeTab === id ? 'page' : undefined}
              title={id}
            >
              <Icon size={17} strokeWidth={1.8} />
              <span>{id}</span>
            </button>
          ))}
        </nav>
        <div className="status-chip" title="Frontend data mode">
          {loading ? <Activity size={15} /> : <RadioTower size={15} />}
          <span>{dataMode}</span>
        </div>
      </header>
      <main className="app-main">{renderPage(activeTab, data)}</main>
      <footer className="app-footer">
        <span>Interactive research interface for visual stimulus, neural manifolds, topology, and future Jetson inference.</span>
        <span>{data.manifest?.generatedAt ? `Data: ${data.manifest.generatedAt}` : 'Data: local fallback'}</span>
      </footer>
    </div>
  );
}