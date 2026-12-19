import { useEffect, useRef, useState } from 'react';
import { ArrowRight, ArrowUp, BookOpen } from 'lucide-react';
import postOccupancyImage from '../../img/Post Occupancy Evaluation.png';
import evolvedDesignImage from '../../img/Evolved Design Process.png';
import datasetDemoImage from '../../img/Dataset Demo.gif';
import topologyDemoImage from '../../img/Topology Demo.gif';
import vispTopologyProcessImage from '../../img/visp-topology-process.png';
import encodingDemoImage from '../../img/Encoding Demo.gif';
import latentDiffusionGridImage from '../../img/latent-diffusion-grid.png';
import conditionalVaeNaturalScenesImage from '../../img/conditional-vae-natural-scenes-grid.png';
import decodingDemoImage from '../../img/Decoding Demo.gif';
import stimulusDriftingGratingImage from '../../img/stimulus-drifting-grating.png';
import stimulusFlashImage from '../../img/stimulus-flash.png';
import stimulusGaborImage from '../../img/stimulus-gabor.png';
import stimulusNaturalMovieImage from '../../img/stimulus-natural-movie.png';
import stimulusNaturalSceneImage from '../../img/stimulus-natural-scene.png';
import stimulusStaticGratingImage from '../../img/stimulus-static-grating.png';

const mathJaxSrc = 'https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js';

const chapters = [
  ['introduction', 'Introduction'],
  ['relation', 'Knowing as relation'],
  ['data', 'Visual experience'],
  ['shape', 'From spikes to shape'],
  ['models', 'Encoding and decoding'],
  ['scenes', 'Natural scenes study'],
  ['interface', 'The interface'],
  ['design', 'Design after induction'],
  ['discussion', 'Limits and open questions']
] as const;

const chapterNumber = (index: number) => String(index + 1).padStart(2, '0');

function goToChapter(id: string) {
  const heading = document.getElementById(id);
  const behavior = window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth';
  heading?.focus({ preventScroll: true });
  if (id === chapters[0][0]) window.scrollTo({ top: 0, behavior });
  else heading?.scrollIntoView({ block: 'start', behavior });
}

function EssayIndex() {
  const [active, setActive] = useState(0);
  const navigation = useRef<HTMLElement>(null);

  useEffect(() => {
    const headings = chapters.map(([id]) => document.getElementById(id)!);
    const update = () => {
      const marker = window.innerWidth <= 860 ? Math.max(166, (navigation.current?.getBoundingClientRect().bottom ?? 0) + 24) : 140;
      const atEnd = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2;
      const next = headings.findIndex(heading => heading.getBoundingClientRect().top > marker);
      setActive(atEnd || next === -1 ? headings.length - 1 : Math.max(0, next - 1));
    };
    const observer = new ResizeObserver(update);
    observer.observe(headings[0].parentElement!);
    window.addEventListener('scroll', update, { passive: true });
    update();
    return () => {
      observer.disconnect();
      window.removeEventListener('scroll', update);
    };
  }, []);

  return <nav ref={navigation} className="essay-index" aria-label="Essay chapters">
    <div className="essay-index-heading">
      <span><BookOpen size={16} aria-hidden="true" /> Contents</span>
      <span>{chapterNumber(active)} / {chapterNumber(chapters.length - 1)}</span>
    </div>
    <ol>
      {chapters.map(([id, label], index) => <li key={id}>
        <button aria-controls={id} aria-current={index === active ? 'location' : undefined} onClick={() => goToChapter(id)}>
          <span>{chapterNumber(index)}</span>{label}
        </button>
      </li>)}
    </ol>
    <select aria-label="Essay chapter" value={chapters[active][0]} onChange={event => goToChapter(event.target.value)}>
      {chapters.map(([id, label], index) => <option key={id} value={id}>{chapterNumber(index)} / {label}</option>)}
    </select>
  </nav>;
}

const stimulusFigures = [
  { src: stimulusDriftingGratingImage, alt: 'Drifting grating stimulus', label: 'Drift' },
  { src: stimulusFlashImage, alt: 'Flash stimulus', label: 'Flashes' },
  { src: stimulusGaborImage, alt: 'Gabor stimulus', label: 'Gabors' },
  { src: stimulusNaturalMovieImage, alt: 'Natural movie frame stimulus', label: 'Natural movie' },
  { src: stimulusNaturalSceneImage, alt: 'Natural scene stimulus', label: 'Natural scene' },
  { src: stimulusStaticGratingImage, alt: 'Static grating stimulus', label: 'Static grating' }
];

function configureMathJax() {
  const windowWithMathJax = window as typeof window & {
    MathJax?: {
      tex?: Record<string, unknown>;
      svg?: Record<string, unknown>;
      startup?: { promise?: Promise<void> };
      typesetPromise?: (elements?: Element[]) => Promise<void>;
    };
  };

  windowWithMathJax.MathJax = {
    tex: {
      inlineMath: [['$', '$'], ['\\(', '\\)']],
      displayMath: [['$$', '$$'], ['\\[', '\\]']],
      processEscapes: true
    },
    svg: {
      fontCache: 'global'
    },
    ...windowWithMathJax.MathJax
  };
}

function useMathJax() {
  useEffect(() => {
    configureMathJax();

    const typesetPage = () => {
      const windowWithMathJax = window as typeof window & {
        MathJax?: {
          startup?: { promise?: Promise<void> };
          typesetPromise?: (elements?: Element[]) => Promise<void>;
        };
      };

      const content = document.querySelector('.project-content');
      if (!content || !windowWithMathJax.MathJax?.typesetPromise) return;

      windowWithMathJax.MathJax.startup?.promise
        ?.then(() => windowWithMathJax.MathJax?.typesetPromise?.([content]))
        .catch(() => undefined);
    };

    if (!document.querySelector(`script[src="${mathJaxSrc}"]`)) {
      const script = document.createElement('script');
      script.src = mathJaxSrc;
      script.async = true;
      script.onload = typesetPage;
      document.head.appendChild(script);
    } else {
      typesetPage();
    }
  }, []);
}

function InlineMath({ children }: { children: string }) {
  return <span className="tom-math-inline">{children}</span>;
}

function MathBlock({ children }: { children: string }) {
  return <div className="tom-math-display">{children}</div>;
}

function EssayFigure({ src, alt, caption, width = 1920, height = 1200 }: {
  src: string; alt: string; caption?: string; width?: number; height?: number;
}) {
  return (
    <figure className="about-figure">
      <img src={src} alt={alt} width={width} height={height} loading="lazy" decoding="async" />
      {caption ? <figcaption>{caption}</figcaption> : null}
    </figure>
  );
}

export default function AboutPage() {
  useMathJax();

  return (
    <section className="study-surface study-about">
      <aside className="essay-rail">
        <p className="study-kicker">Topology of Mind / Research essay</p>
        <h1>About</h1>
        <EssayIndex />
      </aside>

      <article className="project-content">
        <h2 id="introduction" tabIndex={-1}>Introduction</h2>
        <p>
          <em>Topology of Mind</em> begins with a technological premise: a system that could generate architectural space in
          response to a specified emotional state. As affective computing, neural signal interpretation, and generative AI
          continue to mature, this possibility no longer belongs only to fiction. A future tool might read physiological or
          brain-derived signals, infer an affective condition, and produce spatial configurations calibrated to that condition.
        </p>
        <EssayFigure
          src={postOccupancyImage}
          width={1470} height={922}
          alt="Conventional architectural process in which feedback returns through post-occupancy evaluation"
          caption="Post-occupancy evaluation / The feedback loop in a conventional design process."
        />
        <p>
          The project is not primarily concerned with building that tool. It uses the possibility of such a tool as a lens. If
          emotional and spatial mapping becomes automatable, what does this reveal about the way this era understands emotion,
          knowledge, and design? What kind of world must be assumed before feeling can be treated as data, space as output, and
          experience as something that can be optimized?
        </p>
        <p>
          This speculative artifact therefore works less as a solution than as a conceptual probe. It constructs a chain between
          visual stimuli, neural activity, topological structure, prediction, and image generation in order to ask how human
          experience becomes legible to machines, and how machine-scale representations might be returned to human perception.
        </p>

        <h2 id="relation" tabIndex={-1}>Knowing as Relation</h2>
        <p>
          Human knowledge is often described through two complementary procedures. Deduction extends relations inside an existing
          logical structure. It strengthens coherence, but it does not introduce fundamentally new information. Induction moves in
          the opposite direction: it extracts relational patterns from repeated experience, filters noise, and builds models from
          observed regularities.
        </p>
        <p>
          From this perspective, knowledge is not the accumulation of isolated facts. It is the ability to grasp relational
          structure. A thing does not carry meaning by itself; it gains meaning through its position in a field of other things. A
          line becomes a boundary, a gradient becomes atmosphere, a repeated transition becomes rhythm, and a stimulus becomes
          significant because it participates in a wider pattern of relations.
        </p>
        <p>
          Biological and artificial neural systems operate in this relational manner. They do not store "sky" as a fixed image.
          They learn configurations: color gradients, spatial orientation, edges, horizons, depth cues, atmospheric context, and
          repeated associations. In both cognition and machine learning, induction builds the relational field, while reasoning
          navigates it.
        </p>
        <p>
          The difficulty is that these relational fields now exceed the scale of ordinary human intuition. Human perception
          evolved for low-dimensional sensory environments. Neural recordings and artificial intelligence systems, by contrast,
          operate in high-dimensional spaces where thousands of signals may change together. Their internal structures may be
          mathematically tractable while remaining perceptually inaccessible.
        </p>
        <p>
          <em>Topology of Mind</em> treats this gap as a design problem. Topological Data Analysis offers one strategy for
          translating high-dimensional relations into forms that can be seen, compared, and interpreted. In this project,
          topology is not only a visualization technique. It becomes an interface between machine-scale structure and human-scale
          comprehension.
        </p>

        <h2 id="data" tabIndex={-1}>Data: Visual Experience as Neural Activity</h2>
        <p>
          The project uses the Allen Brain Observatory Visual Coding Neuropixels dataset, a large-scale record of neural activity
          from mice viewing controlled visual stimuli. The initial session was <code>779839471</code>, from mouse <code>760960653</code>.
          The original analysis focused on seven exported regions: VISp, VISl, VISam, VISpm, VISrl, CA1, and DG. These regions create a
          field that includes visual cortical areas as well as hippocampal structures associated with memory, transition, and
          contextual organization.
        </p>
        <p>
          The working dataset contains 477 target units from the initial session selection. For the website export, the project
          prepares 135,275 source unit rows, 114,359 positioned and exported units, 284 probe tracks, and 170 stimulus conditions.
          The stimuli include drifting gratings, flashes, gabors, natural movie one, natural movie three, natural scenes, and
          static gratings. Spontaneous activity is excluded from the site-facing stimulus set so that the interface can focus on
          the relation between visual input and evoked neural structure.
        </p>
        <EssayFigure
          src={datasetDemoImage}
          alt="Dataset interface showing stimulus selection, brain anatomy, and neural signal traces"
        />
        <div className="stimulus-figure-grid">
          {stimulusFigures.map((figure) => (
            <figure key={figure.label}>
              <img src={figure.src} alt={figure.alt} loading="lazy" decoding="async" />
              <figcaption>{figure.label}</figcaption>
            </figure>
          ))}
        </div>
        <p>
          The dataset is not treated as a collection of images with labels. It is treated as a sequence of transformations: visual
          conditions produce patterns of spikes; spikes become population activity; population activity becomes a manifold; the
          manifold is tested for topological structure; that structure becomes a coordinate system that can be predicted,
          manipulated, and decoded.
        </p>

        <h2 id="shape" tabIndex={-1}>First Study: From Spikes to Shape</h2>
        <EssayFigure
          src={topologyDemoImage}
          alt="Topology workflow showing signal, state space, projection, Vietoris-Rips construction, and topological form"
          caption="The original single-session visualization. Its shapes illustrated coordinate choices, not fixed properties of brain regions."
        />
        <EssayFigure
          src={vispTopologyProcessImage}
          width={2501} height={2040}
          alt="VISp example showing PCA, UMAP, Vietoris-Rips neighborhood construction, and persistent homology"
          caption="A VISp example makes the passage from spikes to shape visible: the same regional population activity is projected as a PCA state space, reorganized through UMAP, connected as a Vietoris-Rips neighborhood graph, and read through persistent homology as a diagram of births and deaths."
        />
        <p>
          The processing pipeline begins with session selection and loading through the AllenSDK. Spike times are organized by brain
          region and aligned to stimulus presentations. These spike events are then binned into 50 ms windows, smoothed, and
          z-score normalized to form population activity matrices. At this point, the object of study is no longer a single neuron,
          but the changing state of a regional neural population.
        </p>
        <p>
          Mathematically, the first transformation converts spike events into a population vector. For neuron{' '}
          <InlineMath>{String.raw`$i$`}</InlineMath> in region <InlineMath>{String.raw`$r$`}</InlineMath>, spike times{' '}
          <InlineMath>{String.raw`$s_{i,k}$`}</InlineMath> are counted inside a time bin of width{' '}
          <InlineMath>{String.raw`$\Delta t = 50\,\mathrm{ms}$`}</InlineMath>:
        </p>
        <MathBlock>{String.raw`\[
n_{r,i}(t)=\sum_k \mathbf{1}\left[t \leq s_{i,k} < t+\Delta t\right]
\]`}</MathBlock>
        <p>Those counts are smoothed and normalized so that each time point becomes a comparable regional state vector:</p>
        <MathBlock>{String.raw`\[
x_{r,i}(t)=\frac{(G_\sigma * n_{r,i})(t)-\mu_{r,i}}{\sigma_{r,i}},
\qquad
\mathbf{x}_r(t)=\left[x_{r,1}(t),\ldots,x_{r,N_r}(t)\right]
\]`}</MathBlock>
        <p>Stacking these vectors through time produces the matrix analyzed downstream:</p>
        <MathBlock>{String.raw`\[
X_r=\begin{bmatrix}
\mathbf{x}_r(t_1) \\
\mathbf{x}_r(t_2) \\
\vdots \\
\mathbf{x}_r(t_T)
\end{bmatrix}
\in \mathbb{R}^{T\times N_r}
\]`}</MathBlock>
        <p>
          Dimensionality reduction then translates those population states into manifold spaces. PCA provides three-dimensional
          trajectories for visualization and higher-dimensional projections for topology; UMAP offers an additional view of
          neighborhood structure. These projections do not claim to show the brain directly. They make relational patterns in
          neural activity available to inspection.
        </p>
        <p>The PCA projection is written as:</p>
        <MathBlock>{String.raw`\[
\mathbf{z}_r(t)=W_{r,k}^{\mathsf{T}}\left(\mathbf{x}_r(t)-\bar{\mathbf{x}}_r\right),
\qquad
W_{r,k}=\arg\max_{W^{\mathsf{T}}W=I}\operatorname{Tr}\left(W^{\mathsf{T}}\Sigma_r W\right)
\]`}</MathBlock>
        <p>
          Here <InlineMath>{String.raw`$\mathbf{z}_r(t)$`}</InlineMath> is not a picture of a brain state, but a lower-dimensional
          coordinate for the relation among many neurons at that moment.
        </p>
        <p>
          Persistent homology is then used to ask what kinds of structures persist inside those manifolds. The analysis looks for
          connected components, loops, and higher-dimensional features, and it validates them through parameter sweeps, bootstrap
          stability, and null model comparisons. This matters because topology can easily become decorative if it is not tested.
          The project therefore treats topological form as something that must earn its interpretive force.
        </p>
        <p>
          For a projected point cloud <InlineMath>{String.raw`$P_r=\{\mathbf{z}_r(t_j)\}_{j=1}^{T}$`}</InlineMath>,
          the Vietoris-Rips complex at scale <InlineMath>{String.raw`$\epsilon$`}</InlineMath> is:
        </p>
        <MathBlock>{String.raw`\[
\operatorname{VR}_\epsilon(P_r)=
\left\{\sigma\subseteq P_r\;\middle|\;\lVert p_a-p_b\rVert_2\leq\epsilon
\;\text{for all}\;p_a,p_b\in\sigma\right\}
\]`}</MathBlock>
        <p>
          As <InlineMath>{String.raw`$\epsilon$`}</InlineMath> grows, this creates a filtration of spaces. Persistent homology records when a
          topological feature is born and when it dies:
        </p>
        <MathBlock>{String.raw`\[
D_q(P_r)=\left\{(b_j,d_j)\right\}_{j=1}^{m_q},
\qquad
\operatorname{pers}_j=d_j-b_j
\]`}</MathBlock>
        <p>
          Long-lived features, such as stable <InlineMath>{String.raw`$H_1$`}</InlineMath> loops, become candidates for meaningful relational
          structure rather than momentary noise.
        </p>
        <p>
          After validation, each region receives a topology-specific coordinate policy. VISpm and VISrl are represented through
          circular coordinates derived from single dominant loops. CA1 is modeled through transition diffusion coordinates,
          reflecting a less stable, state-like geometry. DG is represented through density and diffusion coordinates. VISp, VISl,
          and VISam use principal component coordinates when their topology is better understood as local graph fragments than as
          a single clean loop. These policies are merged into a canonical table of topological coordinates, allowing each visual
          condition to be read as a position within a regional relational structure.
        </p>
        <p>For loop-like regions, the coordinate is circular:</p>
        <MathBlock>{String.raw`\[
\phi_r(t)=\operatorname{atan2}(z_{r,2}(t),z_{r,1}(t)),
\qquad
c_r(t)=\frac{\phi_r(t)\bmod 2\pi}{2\pi}
\]`}</MathBlock>
        <p>The encoding model receives this circular variable as a continuous target:</p>
        <MathBlock>{String.raw`\[
\mathbf{y}_r(t)=\left[\sin\phi_r(t),\cos\phi_r(t)\right]
\]`}</MathBlock>
        <p>For regions better described by transitions or density, diffusion coordinates summarize neighborhood flow:</p>
        <MathBlock>{String.raw`\[
K_{ij}=\exp\left(-\frac{\lVert \mathbf{z}_i-\mathbf{z}_j\rVert_2^2}{\alpha}\right),
\qquad
P=D^{-1}K,
\qquad
\mathbf{c}_{\mathrm{diff}}(i)=\left[\lambda_1\psi_1(i),\lambda_2\psi_2(i)\right]
\]`}</MathBlock>
        <p>
          Across these policies, the project translates neural activity into a coordinate language: not an explanation of
          consciousness, but a structured surface on which visual experience can be compared, predicted, and eventually designed
          with.
        </p>

        <h2 id="models" tabIndex={-1}>Encoding and Decoding: First Study</h2>
        <EssayFigure
          src={encodingDemoImage}
          alt="Encoding interface showing image input translated into predicted regional topological coordinates"
        />
        <EssayFigure
          src={latentDiffusionGridImage}
          width={2631} height={889}
          alt="Latent diffusion reconstructions generated from coordinate-conditioned neural representations"
        />
        <p>
          The predictive models ask whether this topological coordinate system can become operational. The encoding model
          translates image stimulus into neural coordinate. A frozen CNN-style visual encoder extracts image features, and
          region-specific heads predict the appropriate coordinate targets for each brain region. The target format changes with
          the topology of the region: sin and cos for circular coordinates, diffusion coordinates for unstable structures, and PC
          coordinates for regions whose usable geometry remains more fragmentary.
        </p>
        <p>
          This is not presented as a final theory of perception. The validation metrics show a partial and uneven mapping. Visual
          cortical regions produce modest positive predictive structure, while less stable regions reveal the difficulty of
          compressing biological dynamics into controllable coordinates. That unevenness is important. It keeps the project from
          turning the brain into a simple input-output device.
        </p>
        <p>
          The decoding model reverses the direction. Instead of predicting neural coordinates from images, it explores whether a
          coordinate vector can condition image reconstruction or generation. A conditional VAE and a latent diffusion prior become
          ways to ask what kind of visual field is implied by a point in topological neural space. The generated images are not the
          goal in themselves. They are evidence that the coordinate system can become a medium: a manipulable structure through
          which perception can be composed, varied, and returned as image.
        </p>
        <EssayFigure src={conditionalVaeNaturalScenesImage} width={1735} height={1330} alt="Conditional VAE reconstructions of natural scene stimuli" />

        <h2 id="scenes" tabIndex={-1}>Natural Scenes Across 31 Mice</h2>
        <p>
          The photo study pools 4,700 units across 14 regions and 31 mice. Each of the 118 photographs has a state with three
          principal components per region. The first 20 presentations define the early response anchors. The last ten provide
          a separate measure of the average response 50 to 200 milliseconds after onset. These recordings were not simultaneous
          across mice. Encoding compares measured rates with predictions from a model fitted without the selected photograph.
        </p>
        <p>
          Decoding separates two questions. Matching pooled responses to a known gallery identified 104 of 118 photographs
          using six visual areas. Estimating luminance for held-out photographs reduced mean squared pixel error by 4.87%
          compared with predicting the training mean. The gallery score measures identification, not reconstruction accuracy.
        </p>
        <p>
          Six areas passed the graph repeatability and readout checks: VISp, VISam, VISrl, VISl, VISpm and VISal. Each has
          its own network of response states. No dominant loop was confirmed. Studio uses eight diffusion coordinates per
          area for synthesis. Changing one regional target while retaining five others produces a synthetic variation,
          not the original photograph or a new neural measurement.
        </p>
        <p>
          The glass follows the response graph. The first three diffusion coordinates place the dots. The glass spans
          a triangle only when all three links are present. Where neighboring triangles lie close to a common plane,
          we smooth the glass into a thin sheet with rounded edges. Narrow branches follow their links. The dots stay
          in place, and we test for loops separately using the original response distances.
        </p>
        <a href="#topology" className="study-link">Explore Topology <ArrowRight aria-hidden="true" /></a>
        <h2 id="interface" tabIndex={-1}>The Website as Interface</h2>
        <p>
          The Dataset tab links stimulus conditions to brain anatomy and neural signal traces. It places natural scenes, gratings,
          and other controlled inputs beside regional units and probe positions, making the apparatus of measurement visible.
        </p>
        <p>
          In Topology, each photograph is a point. Neighbors are determined by distances between the full regional responses,
          before PCA or UMAP. The Vietoris-Rips analysis tracks gaps as the distance threshold changes. Separately, the five
          nearest neighbors of each point form a graph. Two-step diffusion on that graph determines the layout. Comparing
          links across early and late presentations shows which relationships returned, even in the absence of a dominant loop.
        </p>
        <EssayFigure
          src={decodingDemoImage}
          alt="Website decoding interface for selecting topological states and generating image output"
          caption="The original single-session decoding prototype."
        />
        <p>
          The public study uses published response states and derived estimates. Personal photographs and individual camera
          frames remain part of the private, local experiment. The distinction matters for the central design question:
          if experience can be placed in a coordinate system, what kinds of authorship become possible?
        </p>

        <h2 id="design" tabIndex={-1}>Design After Induction</h2>
        <p>
          Design and art can be understood as practices that shape structures capable of eliciting emotional responses.
          Traditionally, designers develop this capacity through long cycles of exposure, intuition, feedback, and revision. This
          is an inductive process. In architecture, it is especially slow because feedback often arrives only after construction,
          occupation, and use.
        </p>
        <div className="process-comparison-grid">
          <EssayFigure
            src={postOccupancyImage}
            width={1470} height={922}
            alt="Conventional architectural feedback loop in which post-occupancy evaluation returns slowly to future projects"
            caption="Conventional post-occupancy feedback"
          />
          <EssayFigure
            src={evolvedDesignImage}
            width={1448} height={1086}
            alt="Evolved design process in which neural response modeling and live sensing can update design decisions continuously"
            caption="Evolved affective feedback loop"
          />
        </div>
        <p>
          The contrast between these two diagrams marks the architectural stakes of the project. In a conventional design process,
          meaningful feedback often arrives late: after a building is commissioned, occupied, evaluated, and translated into lessons
          for future projects. The architect works with delayed evidence. Experience becomes knowledge only after a long interval
          of use, measurement, and institutional memory. <em>Topology of Mind</em> asks whether another process can be imagined:
          one in which desired affective states, predicted neural coordinates, generative spatial proposals, and live
          post-occupancy sensing are placed in a more continuous loop. This is not presented as a completed workflow, but as a
          speculative process model opened by the experiment.
        </p>

        <h2 id="discussion" tabIndex={-1}>Discussion: Limits and Open Proposal</h2>
        <p>
          The experiment does not prove that emotion can be computed from neural activity, nor that architecture can be
          deterministically generated from such a model. Its evidence is deliberately narrower. The data come from mice viewing
          visual stimuli, not from humans occupying architectural spaces or reporting emotional states. The analysis also works
          with selected brain regions rather than a complete account of perception, memory, body, environment, and affect.
        </p>
        <p>
          The prediction results reflect this limit. Visual cortical regions show modest positive predictive structure, while CA1
          and DG remain much weaker. In the encoding summary, CA1 has a mean Pearson correlation of approximately 0.13 and an R²
          near zero; DG has a mean Pearson correlation near zero and a negative R². This is consistent with their role in the
          project as region-specific, less stable structures rather than direct control variables for design. They are not evidence
          that a single neural coordinate can determine an emotional or spatial outcome.
        </p>
        <p>
          For this reason, <em>Topology of Mind</em> should be read less as a deterministic design engine than as an experiment in
          legibility. It tests whether visual experience, neural activity, topological structure, and generative modeling can be
          placed into relation, and whether those relations can suggest another design process. In that process, computational
          models do not replace intuition or authorship. They become instruments for asking what can be inferred, what remains
          ambiguous, and where the designer must continue to interpret, select, and question the translation between feeling, data,
          and form.
        </p>
        <footer className="essay-end">
          <a className="study-link" href="#dataset">View Dataset <ArrowRight aria-hidden="true" /></a>
          <button className="study-icon" aria-label="Back to introduction" title="Back to introduction" onClick={() => goToChapter('introduction')}><ArrowUp /></button>
        </footer>
      </article>
    </section>
  );
}
