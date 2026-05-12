import { FileText } from 'lucide-react';

export default function AboutPage() {
  return (
    <section className="page-content about-page">
      <div className="section-heading compact tab-stage-heading">
        <p className="eyebrow">Project meaning</p>
        <h1>About</h1>
      </div>
      <div className="about-placeholder">
        <FileText size={34} strokeWidth={1.4} />
        <div>
          <h2>Reserved for your project essay</h2>
          <p>
            This page is intentionally prepared as an empty editorial space. Add the project meaning, philosophical
            framing, and research narrative here when the final text is ready.
          </p>
        </div>
      </div>
    </section>
  );
}