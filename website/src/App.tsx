import { lazy, Suspense, useEffect, useState } from 'react';
import { loadSiteData } from './dataClient';
import { fallbackSiteData } from './fallbackData';
import type { AppTab, SiteData } from './types';
import HomePage from './pages/HomePage';
import type { StudioMemory } from './pages/StudioPage';
import type { StudySelection } from './visitorClient';

const AboutPage = lazy(() => import('./pages/AboutPage'));
const DatasetPage = lazy(() => import('./pages/DatasetPage'));
const TopologyPage = lazy(() => import('./pages/TopologyPage'));
const PhotoStudyPage = lazy(() => import('./pages/PhotoStudyPage'));
const StudioPage = lazy(() => import('./pages/StudioPage'));
const tabs: AppTab[] = ['HOME', 'ABOUT', 'DATASET', 'TOPOLOGY', 'ENCODING', 'DECODING', 'STUDIO'];

function currentTab(): AppTab {
  const hash = window.location.hash.slice(1).toUpperCase();
  return tabs.find(tab => tab === hash) ?? 'HOME';
}

function renderPage(activeTab: AppTab, data: SiteData, selection: StudySelection | null,
                    onSelection: (pick: StudySelection) => void, studio: StudioMemory) {
  switch (activeTab) {
    case 'HOME':
      return <HomePage selection={selection} onSelection={onSelection} />;
    case 'ABOUT':
      return <Suspense fallback={<div className="studio-status" role="status">Loading project</div>}><AboutPage /></Suspense>;
    case 'DATASET':
      return <Suspense fallback={<div className="studio-status" role="status">Loading dataset</div>}><DatasetPage data={data} /></Suspense>;
    case 'TOPOLOGY':
      return <Suspense fallback={<div className="studio-status" role="status">Loading response geometry</div>}>
        <TopologyPage selection={selection} onSelection={onSelection} />
      </Suspense>;
    case 'ENCODING':
    case 'DECODING':
      return <Suspense fallback={<div className="studio-status" role="status">Loading natural scenes</div>}>
        <PhotoStudyPage mode={activeTab} selection={selection} onSelection={onSelection} />
      </Suspense>;
    case 'STUDIO':
      return <Suspense fallback={<div className="studio-status" role="status">Loading studio</div>}>
        <StudioPage selection={selection} onSelection={onSelection} {...studio} />
      </Suspense>;
  }
}

export default function App() {
  const [activeTab, setActiveTab] = useState<AppTab>(currentTab);
  const [data, setData] = useState<SiteData>(fallbackSiteData);
  const [isTopbarHidden, setIsTopbarHidden] = useState(false);
  const [selection, setSelection] = useState<StudySelection | null>(null);
  const [records, setRecords] = useState<StudioMemory['records']>({});
  const needsSiteData = activeTab === 'DATASET' && data === fallbackSiteData;

  useEffect(() => {
    if (!needsSiteData) return;
    let cancelled = false;
    loadSiteData().then((loaded) => {
      if (!cancelled) {
        setData(loaded);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [needsSiteData]);

  useEffect(() => {
    const update = () => {
      setIsTopbarHidden(false);
      setActiveTab(currentTab());
      window.scrollTo({ top: 0, behavior: 'auto' });
    };
    window.addEventListener('hashchange', update);
    return () => window.removeEventListener('hashchange', update);
  }, []);

  useEffect(() => {
    const mobileQuery = window.matchMedia('(max-width: 860px)');
    let lastScrollTop = window.scrollY;
    let accumulatedDistance = 0;
    let scrollDirection = 0;

    const handleScroll = () => {
      if (!mobileQuery.matches) {
        setIsTopbarHidden(false);
        return;
      }

      const scrollTop = window.scrollY;
      const delta = scrollTop - lastScrollTop;
      const nextDirection = Math.sign(delta);
      if (nextDirection !== 0) {
        accumulatedDistance = nextDirection === scrollDirection
          ? accumulatedDistance + Math.abs(delta)
          : Math.abs(delta);
        scrollDirection = nextDirection;
      }

      if (scrollTop <= 8) {
        setIsTopbarHidden(false);
        accumulatedDistance = 0;
      } else if (accumulatedDistance > 6) {
        setIsTopbarHidden(scrollDirection > 0);
        accumulatedDistance = 0;
      }
      lastScrollTop = scrollTop;
    };

    const handleBreakpointChange = () => {
      if (!mobileQuery.matches) setIsTopbarHidden(false);
    };

    window.addEventListener('scroll', handleScroll, { passive: true });
    mobileQuery.addEventListener('change', handleBreakpointChange);
    return () => {
      window.removeEventListener('scroll', handleScroll);
      mobileQuery.removeEventListener('change', handleBreakpointChange);
    };
  }, [activeTab]);

  const navigateToTab = (tab: AppTab) => {
    if (tab !== activeTab) window.location.hash = tab.toLowerCase();
    setIsTopbarHidden(false);
    setActiveTab(tab);
    window.scrollTo({ top: 0, behavior: 'auto' });
  };

  return (
    <div className={`app-shell app-tab-${activeTab.toLowerCase()}`}>
      <header className={`topbar${isTopbarHidden ? ' topbar-hidden' : ''}`}>
        <button
          type="button"
          className="mobile-brand"
          onClick={() => navigateToTab('HOME')}
          aria-current={activeTab === 'HOME' ? 'page' : undefined}
        >
          Topology of Mind
        </button>
        <nav className="tab-nav" aria-label="Primary navigation">
          {tabs.map((id) => (
            <button
              key={id}
              className={`tab-button${id === 'HOME' ? ' tab-button-home' : ''}${activeTab === id ? ' active' : ''}`}
              onClick={() => navigateToTab(id)}
              aria-current={activeTab === id ? 'page' : undefined}
              title={id}
            >
              <span>{id}</span>
            </button>
          ))}
        </nav>
      </header>
      <main className="app-main">{renderPage(activeTab, data, selection, setSelection, { records, onRecords: setRecords })}</main>
      <footer className="app-footer">
        <span>{data.manifest?.generatedAt ? `Data: ${data.manifest.generatedAt}` : 'Data: local fallback'}</span>
      </footer>
    </div>
  );
}