# Visual TDA: Neural Manifold Topology Analysis Pipeline

A complete Jupyter notebook workflow for analyzing neural manifolds and topology from the Allen Brain Observatory Visual Coding Neuropixels dataset.

## Overview

This pipeline performs topological data analysis (TDA) on neural population activity, focusing on:
- Neural manifold geometry and structure
- Persistent homology and topological feature validation
- Topology-gated intrinsic coordinate construction
- Stimulus-specific neural trajectories and stimulus–coordinate alignment
- Cross-region comparisons (VISp and CA1)

## Windows AMD AI MAX Setup

Create the project environment from the repository root and select the registered Jupyter kernel `Python (neuralTDA)` before running the notebooks:

```powershell
conda env create -f neuralTDA.yaml
conda activate neuralTDA
python -m ipykernel install --user --name neuralTDA --display-name "Python (neuralTDA)"
```

The environment pins the PyTorch DirectML stack used by AMD AI MAX systems. Verify that DirectML is active before running the Stage 09 and Stage 10 PyTorch notebooks:

```powershell
python -c "import torch, torch_directml; print(torch.__version__); print(torch_directml.device_name(0)); print((torch.ones(1).to(torch_directml.device()) + 1).cpu())"
```

On AMD DirectML, `torch.cuda.is_available()` is expected to remain `False`; the notebooks should report `Selected backend : directml` and use the `privateuseone:0` device.

## Static Site Data And Model Assets

The React/Vite site reads compact browser payloads from `site/public/data/` and model assets from `site/public/models/`. Regenerate them from the repository root after activating the project environment:

```powershell
conda activate neuralTDA
python scripts/export_site_data.py
python scripts/download_allen_ccf_meshes.py
```

The site exporter writes `unit_signal_traces.json`, a compact stimulus-aligned signal payload derived from Stage 03 `analysis_matrices[region]['firing_rates_smoothed']`, `time_centers`, and `unit_ids`. It only exports traces for site-visible sampled stimuli and matched exported brain units, with downsampled traces and top candidate units per region so the browser never loads full-session unit time series.

The model downloader stores Allen Institute CCF 2017 OBJ structure meshes under `site/public/models/allen_ccf/`. The default site overlay uses the grey matter mesh from the Allen Institute structure mesh archive and falls back to the procedural shell if the OBJ is absent or fails to load.

Build the site from `site/`:

```powershell
conda activate neuralTDA
npm run build
```

## Pipeline Stages

### Stage 0: Data Manager Guide (`00_data_manager_guide.ipynb`)
**Purpose:** Understand the inter-notebook data persistence system

**What it does:**
- Explains `DataManager` and its convenience functions
- Demonstrates `save_config` / `load_config` for session parameters
- Shows `save_stage` / `load_stage` API for pickle-based data handoff
- Helps you verify that all stage artifacts are in place before running downstream notebooks

**Output:** No data artifacts — reference guide only

---

### Stage 1: Session Selection (`01_session_selection.ipynb`)
**Purpose:** Automatically identify the best session for analysis

**What it does:**
- Loads Allen Brain Observatory metadata (EcephysProjectCache)
- Filters sessions by brain regions (VISp required, CA1 preferred)
- Applies quality filtering to units
- Ranks sessions by unit counts and region availability
- Recommends one optimal session for a single mouse

**Output:**
- `config/session_config.json`: Recommended session ID and parameters
- `processed_data/01_01_session_selection.pkl`: Session metadata

---

### Stage 2: Data Loading (`02_data_loading.ipynb`)
**Purpose:** Download and prepare session data

**What it does:**
- Reads session ID from `config/session_config.json` via `DataManager`
- Downloads the selected session using AllenSDK
- Extracts spike times for all quality-filtered units
- Organizes data by brain region (VISp, CA1)
- Loads stimulus presentation table
- Identifies natural movie stimulus blocks
- Validates data quality

**Output:**
- `processed_data/02_01_data_loading.pkl`: spike times, units, stimulus tables
- Accessible via `load_stage('stage_02')`

---

### Stage 3: Neural Representation (`03_neural_representation.ipynb`)
**Purpose:** Transform spike times into population activity matrices

**What it does:**
- Bins spike times into discrete time windows (50ms bins)
- Computes population firing rate matrices
- Applies Gaussian smoothing
- Creates stimulus-aligned activity
- Z-score normalizes firing rates

**Output:**
- `processed_data/stage_03_data.pkl`: binned activity matrices, z-scored firing rates
- Key variable: `analysis_matrices[region]['firing_rates_zscore']` (timepoints × neurons)
- Population firing rate visualizations

---

### Stage 4: Dimensionality Reduction (`04_dimensionality_reduction.ipynb`)
**Purpose:** Project neural activity into low-dimensional manifold space

**What it does:**
- Applies PCA to identify principal components
- Computes variance explained and intrinsic dimensionality
- Creates UMAP embeddings for visualization
- Generates low-dimensional neural trajectories
- Compares manifold structure across regions

**Output:**
- `processed_data/stage_04_data.pkl`: PCA and UMAP projections
- `processed_data/04_02_point_records.pkl`: point-level PCA/UMAP records with timing metadata
- `coordinate/pca_umap_points.csv`: exported point table created by `04a_export_pca_umap_points.ipynb`
- `reduced_representations[region]['pca_3d']`: 3D PCA trajectories
- `reduced_representations[region]['pca_10d']`: 10D PCA for topology
- `reduced_representations[region]['umap_2d']`: UMAP embeddings
- Variance explained plots and manifold visualizations

---

### Stage 4a: Export PCA/UMAP Point Table (`04a_export_pca_umap_points.ipynb`)
**Purpose:** Create the canonical point-level coordinate table consumed by Stage 8, Stage 9, Stage 10, and the site exporter

**What it does:**
- Loads Stage 4 point records from `processed_data/04_02_point_records.pkl`
- Remaps each point timestamp to the full Allen `stimulus_presentations` table
- Exports `coordinate/pca_umap_points.csv` with PCA/UMAP coordinates, timing fields, and stimulus context metadata
- Uses nullable metadata instead of `-1` sentinels for missing `stimulus_id`, `frame_id`, and `repeat_index`

**Stimulus context policy:**
- `stimulus_context = frame_stimulus` when a visual stimulus has a valid frame identity
- `stimulus_context = non_frame_stimulus` when a stimulus interval exists but no frame ID is meaningful, such as parametric stimuli
- `stimulus_context = spontaneous` for Allen spontaneous stimulus intervals
- `stimulus_context = no_stimulus_interval` when no stimulus presentation interval covers the point timestamp
- `has_stimulus` and `has_frame` provide explicit boolean flags for downstream filtering

**Output:**
- `coordinate/pca_umap_points.csv`: canonical Stage 4a point table

---

### Stage 5: Topology Analysis (`05_topology_analysis.ipynb`)
**Purpose:** Apply persistent homology to neural manifolds

**What it does:**
- Computes persistent homology using Ripser
- Generates persistence diagrams and barcodes
- Quantifies topological features (H0, H1, H2)
- Compares topology across brain regions
- Analyzes topology evolution over time (sliding windows)

**Output:**
- `processed_data/05_01_tda_checkpoint.pkl`: ANALYSIS_REGIONS, selected_k, k_sweep_results
- `processed_data/05_02_topology_analysis.pkl`: persistence_results, topology_stats
- Topological feature statistics (connected components, loops, voids)
- Barcode visualizations

---

### Stage 6: Natural Movie Trajectory (`06_natural_movie_trajectory.ipynb`)
**Purpose:** Analyze stimulus-specific neural dynamics

> **Note:** This stage is intentionally disabled until topology is fully validated in Stage 7.

**What it does:**
- Extracts neural activity during natural movie presentations
- Projects movie-aligned activity into PCA space
- Visualizes 3D neural trajectories in manifold space
- Computes trajectory consistency across repeated presentations

**Output:**
- `processed_data/stage_06_data.pkl`: movie-aligned trajectories

---

### Stage 7: Topology Validation (`07_topology_validation.ipynb`)
**Purpose:** Validate robustness and significance of topological features from Stage 5

**What it does:**
- **Parameter sweep:** Runs persistent homology over a grid of `(k, subsample_rate)` combinations, collecting H0/H1 metrics (total persistence, feature count, max persistence)
- **Bootstrap stability:** Resamples timepoints with replacement and recomputes homology; measures coefficient of variation (CV) and mean pairwise Wasserstein distance across resamples
- **Null model comparison:** Compares real topology against phase-shuffled and geometry-preserved null distributions; computes null-separation scalar (mean |z-score|)
- **Stability maps:** Summarises which (k, rate) combinations produce stable, significant topology

**Output:**
- `processed_data/07_02_topology_validation.pkl`: s7_stability_maps, s7_bootstrap, s7_null, s7_sweep_grid

---

### Stage 8a: Single Dominant Loop Coordinates (`08a_single_dominant_loop.ipynb`)
**Purpose:** Compute circular coordinates for regions classified as `single_dominant_loop`

**What it does:**
- Loads Stage 7 validation results and Stage 4 PCA projections
- Selects regions whose topology passed validation with a single dominant H1 feature
- Computes circular coordinate via PCA → `atan2` angle, normalized to [0, 1]
- Assigns coordinate value and provenance fields to every point record

**Output:**
- `processed_data/08a_single_loop_coords.pkl`: per-point circular coordinates
- `coordinate/08a_single_loop_coords.csv`

---

### Stage 8b: Multiple Loops Graph Coordinates (`08b_multiple_loops_graph.ipynb`)
**Purpose:** Build graph-aware geodesic coordinates for regions with multiple H1 loops

**What it does:**
- Constructs a kNN graph over the PCA point cloud
- Extracts minimum spanning tree (MST) and independent cycles
- Assigns geodesic coordinate, branch label, and cycle label per point

**Output:**
- `processed_data/08b_multi_loop_coords.pkl`: per-point graph coordinates
- `coordinate/08b_multi_loop_coords.csv`

---

### Stage 8b1: Multiple Loops Structure Test (`08b1_multiple_loops_structure_test.ipynb`)
**Purpose:** Sub-classify `multiple_loops` regions into fine-grained topology types

**What it does:**
- Computes cycle-overlap, junction degree, 2-angle PCA embedding, and 2D histogram coverage/entropy
- Classifies each region as `torus_candidate`, `graph_like`, or `ambiguous`
- Produces a per-region structure-type summary

**Output:**
- `processed_data/08b1_structure_type.pkl`
- `processed_data/08b1_structure_type_summary.json`
- `coordinate/08b1_structure_type.csv`

---

### Stage 8c: CA1 Unstable Transition Coordinates (`08c_CA1_unstable_transition.ipynb`)
**Purpose:** Model CA1 (classified `unstable`) as a multi-state dynamical system

**What it does:**
- Applies HDBSCAN clustering on the CA1 PCA point cloud to identify discrete neural states
- Assigns state-transition coordinates compatible with the main coordinate table
- Regions that cannot be clustered are recorded in a skipped-regions file

**Output:**
- `processed_data/08c_CA1_transition_coords.pkl`
- `processed_data/08c_CA1_transition_summary.pkl`
- `processed_data/08c_skipped_regions.pkl`
- `coordinate/08c_CA1_transition_coords.csv`, `coordinate/08c_skipped_regions.csv`
- `coordinate/08c_unstable_dynamic_coords.csv`

---

### Stage 8d: DG Unstable Density Coordinates (`08d_DG_unstable_density.ipynb`)
**Purpose:** Represent DG (classified `unstable`) via a continuous density/geometry approach

**What it does:**
- Estimates KDE density over the DG PCA point cloud
- Computes diffusion/spectral embedding and geodesic distances
- Runs HDBSCAN diagnostics for structural characterisation

**Output:**
- `processed_data/08d_DG_density_coords.pkl`
- `processed_data/08d_DG_density_summary.pkl`
- `coordinate/08d_DG_density_coords.csv`

---

### Stage 8e: Merge Coordinates (`08e_merge_coordinates.ipynb`)
**Purpose:** Unify all topology-class-specific coordinate outputs into a single table

**What it does:**
- Left-joins outputs from 08a, 08b, and 08c onto the base `pca_umap_points.csv` by `point_id`
- Preserves original row order; fills validity flags for unmatched points
- Produces the canonical merged coordinate table for downstream analysis

**Output:**
- `processed_data/08_intrinsic_coords.pkl`: merged intrinsic coordinate records
- `coordinate/topological_coordinates.csv`: final unified export

---

## Installation

### Required Libraries

```bash
# Core scientific computing
pip install numpy pandas scipy matplotlib seaborn

# AllenSDK
pip install allensdk

# Machine Learning
pip install scikit-learn

# Dimensionality reduction
pip install umap-learn

# Topological data analysis
pip install ripser persim scikit-tda

# Optional: GUDHI (alternative topology library)
pip install gudhi

# Optional: cohomology circular coordinates (dreimac)
# Enables persistent-cohomology-based circular coordinates in stage_topology_coordinates
pip install dreimac
```

### Quick Setup

```bash
# Clone or navigate to your workspace
cd "Visual TDA"

# Install all dependencies from the requirements file
pip install -r neuralTDA.txt
```

---

## Usage

### Running the Pipeline

Execute notebooks **in order**:

0. **Data Manager Guide** (`00_data_manager_guide 2.ipynb`) → Understand save/load API (optional but recommended)
1. **Session Selection** (`01_session_selection 2.ipynb`) → Identify best session
2. **Data Loading** (`02_data_loading.ipynb`) → Download session data (may take 10–15 min first time)
3. **Neural Representation** (`03_neural_representation 2.ipynb`) → Create binned activity matrices
4. **Dimensionality Reduction** (`04_dimensionality_reduction 2.ipynb`) → PCA and UMAP
4a. **Export PCA/UMAP Point Table** (`04a_export_pca_umap_points.ipynb`) → Create `coordinate/pca_umap_points.csv` with stimulus context metadata
5. **Topology Analysis** (`05_topology_analysis.ipynb`) → Persistent homology
6. **Natural Movie Trajectory** (`06_natural_movie_trajectory.ipynb`) → Movie-aligned trajectories (run after Stage 7)
7. **Topology Validation** (`07_topology_validation.ipynb`) → Parameter sweep, bootstrap, null model

**Stage 8 — Topology-class-specific coordinate construction (run in parallel per region type):**

8a. **Single Dominant Loop** (`08a_single_dominant_loop.ipynb`) → Circular coordinates for `single_dominant_loop` regions
8b. **Multiple Loops Graph** (`08b_multiple_loops_graph.ipynb`) → Graph geodesic coordinates for `multiple_loops` regions
8b1. **Multiple Loops Structure Test** (`08b1_multiple_loops_structure_test.ipynb`) → Sub-classify multiple-loop topology
8c. **CA1 Unstable Transition** (`08c_CA1_unstable_transition.ipynb`) → State-transition coordinates for CA1
8d. **DG Unstable Density** (`08d_DG_unstable_density.ipynb`) → Density/geometry coordinates for DG
8e. **Merge Coordinates** (`08e_merge_coordinates.ipynb`) → Unify all coordinate outputs into a single table

For reruns where Stage 4 point records already exist, start at `04a_export_pca_umap_points.ipynb`, then rerun Stage 8 coordinate notebooks, `08e_merge_coordinates.ipynb`, `08f_visualize_topological_coordinates.ipynb`, and any Stage 09/10 modeling notebooks that should use the refreshed `stimulus_context` policy. Stage 09/10 visual-image training excludes `no_stimulus_interval` and `spontaneous`, keeps `frame_stimulus`, and keeps `non_frame_stimulus` only when an image path or parametric render metadata is available.

### Configuration

Key parameters to adjust based on your needs:

**Session Selection:**
```python
TARGET_REGIONS = ['VISp', 'CA1', 'DG', 'VISl', ...]  # Brain regions of interest
```

**Neural Representation:**
```python
BIN_SIZE = 0.050          # Time bin size (50ms)
SMOOTH_SIGMA = 2          # Gaussian smoothing strength
```

**Dimensionality Reduction:**
```python
N_COMPONENTS_FULL = 50    # Number of PCA components
UMAP_N_NEIGHBORS = 30     # UMAP neighborhood size
```

**Topology Analysis:**
```python
MAX_DIMENSION = 2         # Compute H0, H1, H2
REDUCED_DIM = 10          # PCA dimensions for topology
SUBSAMPLE_RATE = 10       # Subsampling for efficiency
```

**Topological Coordinate Construction:**
```python
# Stage 8b1 — structure classification
DOMINANT_LOOP_RATIO = 3.0    # L1/L2 lifetime ratio threshold for single_dominant_loop
UNSTABLE_CV_THRESH  = 0.4    # bootstrap CV threshold for "unstable"

# Stage 8c — CA1 state clustering
HDBSCAN_MIN_CLUSTER_SIZE = 50   # minimum cluster size for state detection
```

### Saving/Loading Data

Data persistence is handled automatically by `data_manager.py`. Each notebook saves its outputs using:

```python
from data_manager import save_stage, load_stage, save_config, load_config

# Save current stage output
save_stage(units_filtered=units_filtered, spike_times_by_region=spike_dict)

# Load data from a previous stage
data = load_stage('stage_02')
spike_times_by_region = data['spike_times_by_region']
```

Session parameters are persisted in `config/session_config.json`:

```python
# Stage 1 — save recommended session
save_config(session_id=715093703, primary_regions=['VISp', 'CA1'])

# Later stages — read it back
config = load_config()
session_id = config['session_id']
```

---

## Data Organization

### AllenSDK Cache

First run downloads data to:
```
~/allen_brain_data/ecephys_cache/
```

### Processed Data

Intermediate results are saved to:
```
./processed_data/
├── 02_01_data_loading.pkl                     # data loading
├── 02_02_session_715093703_data.pkl           # raw session data cache
├── 03_01_neural_representation.pkl            # neural representation
├── 04_01_dimensionality_reduction.pkl         # dimensionality reduction
├── 04_02_point_records.pkl                    # full point records (PCA, UMAP, stimulus)
├── 05_01_tda_checkpoint.pkl                   # Stage 5: ANALYSIS_REGIONS, selected_k
├── 05_02_topology_analysis.pkl                # Stage 5: persistence diagrams, stats
├── 06_01_trajectory_checkpoint.pkl            # natural movie trajectories
├── 07_01_time_resolved_topology.pkl           # Stage 7: time-resolved topology
├── 07_02_topology_validation.pkl              # Stage 7: stability maps, bootstrap, null
├── 07b_01_topology_point_records.pkl          # topology-gated point records
├── stage_topology_coordinate_summary.json     # per-region topology summary (JSON)
├── 08a_single_loop_coords.pkl                 # Stage 8a: circular coordinates
├── 08b_multi_loop_coords.pkl                  # Stage 8b: graph geodesic coordinates
├── 08b1_structure_type.pkl                    # Stage 8b1: structure classification
├── 08b1_structure_type_summary.json           # Stage 8b1: structure summary (JSON)
├── 08c_CA1_transition_coords.pkl              # Stage 8c: CA1 state-transition coords
├── 08c_CA1_transition_summary.pkl             # Stage 8c: CA1 summary
├── 08c_skipped_regions.pkl                    # Stage 8c: regions skipped
├── 08c_unstable_dynamic_coords.pkl            # Stage 8c: CA1 unstable dynamic coords
├── 08d_DG_density_coords.pkl                  # Stage 8d: DG density coordinates
├── 08d_DG_density_summary.pkl                 # Stage 8d: DG summary
└── 08_intrinsic_coords.pkl                    # Stage 8e: merged intrinsic coordinates
```

### Exported Coordinates

Final coordinate exports are saved to:
```
./coordinate/
├── pca_umap_points.csv                # PCA/UMAP points with nullable stimulus metadata and stimulus_context
├── topological_coordinates.csv        # Merged topological coordinates (Stage 8e)
├── 08a_single_loop_coords.csv         # Circular coordinates (single dominant loop)
├── 08b_multi_loop_coords.csv          # Graph geodesic coordinates (multiple loops)
├── 08b1_structure_type.csv            # Structure-type classification per region
├── 08c_CA1_transition_coords.csv      # CA1 state-transition coordinates
├── 08c_skipped_regions.csv            # Regions skipped in Stage 8c
├── 08c_unstable_dynamic_coords.csv    # CA1 unstable dynamic coordinates
└── 08d_DG_density_coords.csv          # DG density-based coordinates
```

### Configuration

Session ID and analysis parameters are stored in:
```
./config/
└── session_config.json
```

---

## Expected Outputs

### Visualizations

- **Spike rasters**: Verify data quality
- **Firing rate heatmaps**: Population activity patterns
- **Scree plots**: Variance explained by PCs
- **PC trajectories**: 2D and 3D manifold visualizations
- **UMAP embeddings**: Non-linear manifold structure
- **Persistence diagrams**: Topological features (birth-death)
- **Barcodes**: Feature lifetimes
- **H1 lifetime histograms and scree curves**: Per-region barcode structure
- **Neural trajectories**: Stimulus-evoked dynamics in PC space

### Quantitative Results

- Intrinsic dimensionality estimates
- Topological feature counts (H0, H1, H2)
- Feature persistence statistics and lifetime ratios
- Bootstrap stability (CV) and null-model separation scores
- Topology classification per region (`single_dominant_loop`, `multiple_loops`, `graph_like`, `torus_candidate`, `unstable`, `contractible`)
- Multiple-loop sub-structure classification (`torus_candidate`, `graph_like`, `ambiguous`)
- Topology-class-specific intrinsic coordinates per point record
- State-transition coordinates for unstable regions (CA1)
- Density/geometry coordinates for non-looping regions (DG)
- Trajectory consistency metrics

---

## Research Applications

This pipeline enables:

### Neural Manifold Analysis
- Identify low-dimensional structure in population activity
- Compare manifold geometry across brain regions
- Quantify intrinsic dimensionality

### Topological Data Analysis
- Detect loops and voids in neural state space
- Track topology evolution over time
- Compare topological signatures across regions

### Stimulus Encoding
- Analyze stimulus-specific neural trajectories
- Measure trajectory consistency across repetitions
- Decode stimulus identity from manifold geometry

### Cross-Region Comparison
- VISp (visual cortex) vs CA1 (hippocampus) dynamics
- Information flow and transformation
- Computational differences between regions

---

## Tips and Troubleshooting

### Performance

**Long computation times?**
- Increase `SUBSAMPLE_RATE` in topology analysis
- Reduce `N_COMPONENTS_FULL` for PCA
- Use fewer dimensions for topology (e.g., 5D instead of 10D)

**Memory issues?**
- Process one region at a time
- Reduce `WINDOW_SIZE` for temporal analysis
- Subsample timepoints more aggressively

### Data Quality

**No natural movies found?**
- Some sessions lack natural movie stimuli
- Pipeline will skip movie-specific analyses
- Use other stimuli (drifting gratings, etc.)

**Few units in target regions?**
- Adjust `TARGET_REGIONS` to include other areas
- Lower quality thresholds (carefully!)
- Try different session

### Installation Issues

**AllenSDK errors?**
```bash
pip install --upgrade allensdk
```

**Ripser/UMAP issues?**
```bash
pip install --upgrade ripser persim umap-learn
```

**Import errors?**
```bash
# Create fresh environment
conda create -n visual_tda python=3.9
conda activate visual_tda
pip install -r neuralTDA.txt
```

---

## Extensions and Customization

### Add More Brain Regions

Modify `TARGET_REGIONS` in each notebook:
```python
TARGET_REGIONS = ['VISp', 'CA1', 'DG', 'LGd', 'V1', ...]
```

### Different Stimuli

Replace natural movies with other stimulus types:
```python
# In Stage 6
stimulus_of_interest = stimulus_presentations[
    stimulus_presentations['stimulus_name'] == 'drifting_gratings'
]
```

### Alternative Topology Methods

Use GUDHI instead of Ripser:
```python
import gudhi
rips_complex = gudhi.RipsComplex(points=point_cloud)
simplex_tree = rips_complex.create_simplex_tree(max_dimension=2)
persistence = simplex_tree.persistence()
```

### Statistical Testing

Add bootstrap analysis for topology:
```python
def bootstrap_topology(data, n_bootstrap=100):
    bootstrap_results = []
    for i in range(n_bootstrap):
        sample_idx = np.random.choice(len(data), len(data), replace=True)
        sample_data = data[sample_idx]
        result = ripser(sample_data, maxdim=2)
        bootstrap_results.append(result)
    return bootstrap_results
```

---

## Citation

If you use this pipeline in your research, please cite:

**Allen Brain Observatory:**
- https://allensdk.readthedocs.io/
- Siegle et al. (2021). Survey of spiking in the mouse visual system reveals functional hierarchy. Nature.

**Topological Data Analysis:**
- Ripser: https://github.com/scikit-tda/ripser
- Carlsson (2009). Topology and data. Bulletin of the AMS.

---

## Contact and Contributions

For questions, issues, or contributions:
- Open an issue on GitHub
- Submit pull requests with improvements
- Share your analyses and findings!

---

## License

This analysis pipeline is provided as-is for research and educational purposes.

Allen Brain Observatory data is subject to Allen Institute terms of use:
https://alleninstitute.org/legal/terms-use/

---

**Happy analyzing! 🧠📊🔬**

Built with ❤️ for computational neuroscience research.
