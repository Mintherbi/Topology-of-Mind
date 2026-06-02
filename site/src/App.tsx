import { useEffect, useState } from 'react';
import { loadSiteData } from './dataClient';
import { fallbackSiteData } from './fallbackData';
import type { AppTab, SiteData } from './types';
import HomePage from './pages/HomePage';
import AboutPage from './pages/AboutPage';
import DatasetPage from './pages/DatasetPage';
import TopologyPage from './pages/TopologyPage';
import EncodingPage from './pages/EncodingPage';
import DecodingPage from './pages/DecodingPage';

const tabs: AppTab[] = ['HOME', 'ABOUT', 'DATASET', 'TOPOLOGY', 'ENCODING', 'DECODING'];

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

  useEffect(() => {
    let cancelled = false;
    loadSiteData().then((loaded) => {
      if (!cancelled) {
        setData(loaded);
      }
    });
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <div className={`app-shell app-tab-${activeTab.toLowerCase()}`}>
      <header className="topbar">
        <nav className="tab-nav" aria-label="Primary navigation">
          {tabs.map((id) => (
            <button
              key={id}
              className={`tab-button ${activeTab === id ? 'active' : ''}`}
              onClick={() => setActiveTab(id)}
              aria-current={activeTab === id ? 'page' : undefined}
              title={id}
            >
              <span>{id}</span>
            </button>
          ))}
        </nav>
      </header>
      <main className="app-main">{renderPage(activeTab, data)}</main>
      <footer className="app-footer">
        <span>{data.manifest?.generatedAt ? `Data: ${data.manifest.generatedAt}` : 'Data: local fallback'}</span>
      </footer>
    </div>
  );
}