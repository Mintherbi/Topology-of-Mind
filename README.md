# Visual TDA workspace

This workspace contains two independently versioned projects:

- [`analysis/`](analysis/README.md): Jupyter notebooks, data processing, topological analysis, model training, and the optional Python inference API.
- [`website/`](website/README.md): React/Vite interface and deployable static assets.

## Export analysis results to the website

From `analysis/` with the `neuralTDA` environment active:

```powershell
conda activate neuralTDA
python scripts/export_site_data.py --site-public-dir ../website/public
python scripts/download_allen_ccf_meshes.py --output-dir ../website/public/models/allen_ccf
```

The website owns committed browser assets under `website/public/`. Large model checkpoints and intermediate analysis data remain under `analysis/` and are excluded from Git.

## Build the website

```powershell
Set-Location website
npm ci
npm run build
```

The root GitHub Pages workflow automatically builds `website/` in this combined repository. After extracting the website into its own repository, the same workflow detects the root `package-lock.json` and builds from `.` instead. In GitHub, set **Settings > Pages > Source** to **GitHub Actions**.

For trained-model inference, set the GitHub repository variable `VITE_TOPOLOGY_API_BASE_URL` to the HTTPS origin exposed by the Jetson's Tailscale Funnel. The workflow injects it into the Vite production build; do not commit a production `.env` file or model checkpoints to this repository.

## Split into two Git repositories

Commit this workspace restructuring first, install `git-filter-repo` (`python -m pip install git-filter-repo`), then clone the repository twice. The path lists below retain files from both before and after the move.

Analysis clone:

```powershell
git filter-repo --path-glob '*.ipynb' --path Archive/ --path config/ --path coordinate/ --path figures/ --path outputs/ --path processed_data/ --path puredata/ --path scripts/ --path check_frames.py --path check_regions.py --path data_manager.py --path nature_plot_style.py --path neuralTDA.txt --path neuralTDA.yaml --path analysis/ --path-rename analysis/: --prune-empty
```

Website clone:

```powershell
git filter-repo --path site/ --path website/ --path .github/workflows/deploy-pages.yml --path-rename site/: --path-rename website/: --prune-empty
```

Run the analysis import checks and website build again in the extracted repositories before adding their new remotes. Do not initialize nested repositories in this workspace.
