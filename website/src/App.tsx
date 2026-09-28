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
  const [isTopbarHidden, setIsTopbarHidden] = useState(false);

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

  useEffect(() => {
    const mobileQuery = window.matchMedia('(max-width: 860px)');
    const scrollTarget = activeTab === 'DECODING'
      ? document.querySelector<HTMLElement>('[data-scroll-container="decoding"]')
      : window;
    if (!scrollTarget) return;

    const getScrollTop = () => scrollTarget instanceof HTMLElement ? scrollTarget.scrollTop : window.scrollY;
    let lastScrollTop = getScrollTop();
    let accumulatedDistance = 0;
    let scrollDirection = 0;

    const handleScroll = () => {
      if (!mobileQuery.matches) {
        setIsTopbarHidden(false);
        return;
      }

      const scrollTop = getScrollTop();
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

    scrollTarget.addEventListener('scroll', handleScroll, { passive: true });
    mobileQuery.addEventListener('change', handleBreakpointChange);
    return () => {
      scrollTarget.removeEventListener('scroll', handleScroll);
      mobileQuery.removeEventListener('change', handleBreakpointChange);
    };
  }, [activeTab]);

  const navigateToTab = (tab: AppTab) => {
    setIsTopbarHidden(false);
    setActiveTab(tab);
    window.scrollTo({ top: 0, behavior: 'auto' });
    window.requestAnimationFrame(() => {
      document.querySelector<HTMLElement>('[data-scroll-container="decoding"]')?.scrollTo({ top: 0, behavior: 'auto' });
    });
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
      <main className="app-main">{renderPage(activeTab, data)}</main>
      <footer className="app-footer">
        <span>{data.manifest?.generatedAt ? `Data: ${data.manifest.generatedAt}` : 'Data: local fallback'}</span>
      </footer>
    </div>
  );
}