# Topology of Mind Site

Interactive React/Vite homepage for the Visual TDA project.

## Local Development

```powershell
npm ci
npm run dev
```

The dev server prints a local URL, usually `http://127.0.0.1:5173/`.

## Natural scenes and Studio

Open `#topology`, `#encoding`, `#decoding` or `#studio` relative to the site root. These tabs share a 31-mouse study of 118 photographs, 4,700 units and 14 regions. The earlier single-session notebooks, 16D coordinates and procedural browser demos are separate historical work, not the source of these outputs.

- **Topology** shows all 14 measured photo graphs, eight of them exploratory. One point is one photo, not a timestamp. The state-space axes are distances to a farthest pair of responses and a third response far from both. The PCA and seeded UMAP projections are for display. Vietoris-Rips uses the original median-scaled distances, not projected XYZ. At most 160 faces are drawn; open H1 counts use all Ripser intervals. The final graph is the symmetric union of five-nearest-neighbor links. Positions use the first three diffusion modes. The repeated filter intersects early and late links without moving points. No region passed the dominant-loop test.
- **Encoding** compares measured and image-disjoint predicted rates in Hz. The 42 named PC values are from the last ten repeats unless explicitly labeled as predicted, adjusted or training anchors. Six areas have response graphs. The remaining eight show measured vs. predicted pairs, not unvalidated graph controls.
- **Decoding** separates held-out luminance from known-gallery matching and from synthetic previews. The six-area top-1 score (104/118) is pooled identification, not reconstruction accuracy. Held-out pixel MSE improved 4.87% over the training mean. The ranking refers to gallery IDs, never the original images.
- **Studio** offers VISp, VISam, VISrl, VISl, VISpm and VISal. The left column remembers the last selection in each area until page reload. **Point** selects one of 118 states. **Path** connects two chosen states by minimum total response distance. **Draw** samples a stroke on the projected cloud and joins the visited states in order using the same weighted graph. Neither route is a recorded time sequence. Synthetic images still use base #002, seed 44, 32 steps and one edited region, regardless of the path start. VISp alone has a fixed 12-frame example film and optional live confirmation.

The Studio heatmap looks up the photo ID, not an inverse of the displayed 3D coordinates. It shows the first 20 valid presentations used to build the graph. Each column averages 20 units from one mouse; rows are the 50-100, 100-150 and 150-200 ms windows after photo onset. The rate difference is relative to #002 in Point or to the selected start in Path and Draw. Between nodes the nearest measured photo is labeled explicitly, even when a synthetic image is rendered at an interpolated position. These rates are not voltage traces, precise spike times or simultaneous recordings across mice.

The public site does not accept photos or camera frames. Personal predictions in development live only in the active study component, never in a URL or persistent browser storage. Leaving the two study tabs discards the private prediction.

### Private live preview

In a separate private analysis checkout with fitted models, start the local research service on loopback using `python -m scripts.serve_decoding_api --regional-topology --host 127.0.0.1 --port 8007`. In `website/` use `npm run dev -- --mode research`. The page checks the experiment, 42-column order, projection and atlas ID before enabling input. Photo and camera prediction require confirmation. Local adjustments and selective edits use only this separate service; locking all 42 PC inputs does not guarantee constant biological responses.

For the optional visitor preview, forward `127.0.0.1:8010` on this PC to the Jetson's API-only `127.0.0.1:8011` over the private connection. Then run:

```powershell
npm run dev:jetson
```

This mode also enables the private photo workflow when the PC service is available. Only the two visitor paths are proxied to the Jetson. Check the `#studio` model status, create a VISp path with Path or Draw and move between stops. **Render position** requests one synthetic image only when confirmed. Comparison uses the reference returned by that same renderer. CPU tiles and live CUDA frames can differ. Changing the selection invalidates any pending result.

### Public build and assets

Local builds and forks are static by default. The official Pages main-branch workflow uses the approved visitor HTTPS origin. Override it with the `VITE_VISITOR_API_BASE_URL` repository variable or set it to `off` and rebuild to disable live discovery. A missing or mismatched model leaves the static experience available. The gateway allows only `GET /api/visitor/model` and `POST /api/visitor/edit` plus CORS preflight. Only `https://topologyofmind.com` may request edits. CORS is not authentication; enforce size, rate and queue limits on the service itself. Never proxy the full analysis service, SSH, a preview directory or model files.

To refresh the public data from a matching `visp-visitor-v1.zip`, replace only `manifest.json`, `previews.png`, `images/` and `path_256.webp` under `public/visp-visitor-v1/`. The website renders its own native scene and controls; the standalone HTML and compiled application from the ZIP are not needed. Keep the calibration, seed and graph version together. Do not copy the private Jetson kit.

From the sibling analysis checkout, run `python -m scripts.export_photo_research --site-public-dir ../Topology-of-Mind/website/public`, then repeat with `--geometry` for Topology, `--signals` for pooled Studio measurements and `--studio` for the five additional atlases. The public folder `public/photo-response-v1/` contains the aggregate manifest, `geometry.json`, six `signals/<area>.json` summaries, 118 held-out grayscale estimates and five regional manifest/sprite pairs. Geometry uses SciPy condensed distance ordering; link IDs index that vector. Invalid measurements are unavailable, never replaced with simulated values.

The glass is a display layer over the measured neighbor graph in three diffusion coordinates. Topology's repeated view intersects the early and late links before meshing. Only triples with all three links form faces; isolated states remain dots. We estimate a local plane from the covariance of each dot and the neighbors that share triangles with it. Broad, nearly planar neighborhoods contribute bounded offsets perpendicular to that plane. We average overlapping estimates on a copy of the vertices, leaving the measured graph, routes and model inputs unchanged.

Three.js Marching Cubes extracts a continuous surface from the triangle interiors and rounded spans along links. Nearly flat patches form thinner sheets, while branch thickness depends on local connectivity and response distance. The droplet control hides the glass and Studio's slider adjusts its thickness. Nearby branches can merge, so the glass represents neither anatomy nor a topology-preserving embedding. Vietoris-Rips intervals are computed separately on the original response distances.

The Studio area list uses one transparent WebP strip, not six live scenes. Each tile is the corresponding glass surface at the default orientation and thickness without the point overlay. Full graph data loads on the first visit to each area. After changing the regional data, area order or glass renderer, run `npm run build`, `npm run render:drops`, then `npm run build` again. The middle command uses Playwright to capture the built site locally and update `img/studio-drops.webp`; it is not required for normal builds.

### Browser checks

```powershell
npm run build
npm run test:studio
```

These tests use the static production build under `/Topology-of-Mind/` and a separate, mocked live connection. They do not require a Jetson. Leave the public visitor variable unset for static tests. Windows uses Microsoft Edge; other systems use Playwright Chromium (`npx playwright install chromium`) unless `BROWSER_CHANNEL` is set.

## Static Deployment

The build uses relative asset paths for a domain root or GitHub Pages subpath. Keep the Dataset and archived single-session exports intact. Only `dist/` is deployed; all Vite environment variables are public.

## Export Project Data

Run from the separate analysis repository. When both repositories are sibling directories named `analysis` and `website`:

```powershell
conda activate neuralTDA
Set-Location ../analysis
python scripts/export_site_data.py --site-public-dir ../website/public
```

The export writes lightweight browser data to this repository's `public/data/` directory.

The legacy single-session export includes the following artifacts, independent of the current Decoding tab:

- `public/data/decoding_model.json`
- `public/decoding/latent_diffusion_prior/`
- `public/decoding/conditional_vae_residual_film/` when Stage 10b is unavailable

The exporter copies PNG artifacts only. It does not copy `latent_diffusion_prior.pt` or `decoder_conditional_vae.pt` into the public site.

Encoding exports include:

- `encoding_summary.json`: region-level validation metrics
- `encoding_predictions.json`: compact validation true-vs-pred samples per region
- `encoding_custom_predictions.json`: custom image prediction rows for the upload-style demo

Dataset exports also include:

- `unit_signal_traces.json`: compact Stage 03 stimulus-aligned unit traces for site-visible stimuli and matched exported brain units
- `site_manifest.json`: asset metadata, including the unit trace path and Allen CCF brain model metadata

The exporter prefers `models/stage09_encoding/experiments/finetune_resnet18_layer4/` when its metrics and prediction CSVs are present. If that experiment output is incomplete, it falls back to the complete Stage 09 frozen-CNN export.

## Archived Stage 09 and 10 API (private only)

Run the optional live Stage 09 encoding and Stage 10b decoding inference API from the separate analysis repository:

```powershell
conda activate neuralTDA
Set-Location ../analysis
python scripts/serve_decoding_api.py --host 127.0.0.1 --port 8000
```

Useful endpoints:

- `GET /api/health`
- `GET /api/encoding/model`
- `POST /api/encoding`
- `GET /api/decoding/model`
- `POST /api/decoding`

The encoding POST body accepts an uploaded image as a data URL:

```json
{
	"imageDataUrl": "data:image/png;base64,...",
	"imageName": "uploaded.png",
	"includeLowConfidence": false
}
```

The response contains Stage 09 predicted coordinate rows matching `encoding_custom_predictions.json`. This is not the 42-coordinate photo workflow.

The POST body is:

```json
{
	"coordinates": {
		"VISpm__sin_theta": 0.5029,
		"VISpm__cos_theta": -0.0345,
		"VISrl__sin_theta": 0.4008,
		"VISrl__cos_theta": 0.2434,
		"CA1__diffusion_coord_1": 0.0026,
		"CA1__diffusion_coord_2": 0.0015,
		"DG__diffusion_coord_1": 0.00005,
		"VISp__pc1": 0.7628,
		"VISp__pc2": -1.2773,
		"VISp__pc3": 0.8468,
		"VISl__pc1": 1.744,
		"VISl__pc2": 1.2116,
		"VISl__pc3": 0.9411,
		"VISam__pc1": 1.0021,
		"VISam__pc2": -0.5476,
		"VISam__pc3": 0.4988
	},
	"samplePrior": false,
	"seed": 1
}
```

Provide all 16 Stage 10a condition columns for generation. The API prefers `models/stage10_decoding/experiments/latent_diffusion_prior/latent_diffusion_prior.pt`, and uses `models/stage10_decoding/experiments/conditional_vae_residual_film/decoder_conditional_vae.pt` as the frozen decoder.

## Brain Model Assets

Download the Allen CCF 2017 OBJ mesh assets from the separate analysis repository:

```powershell
conda activate neuralTDA
Set-Location ../analysis
python scripts/download_allen_ccf_meshes.py --output-dir ../website/public/models/allen_ccf
```

The command downloads the Allen Institute grey matter mesh to `public/models/allen_ccf/grey_8.obj` and writes `public/models/allen_ccf/manifest.json` with source and attribution metadata. Add `--include-target-regions` to also fetch VISp, VISl, VISam, VISpm, VISrl, CA1, and DG meshes.

Allen CCF source: `https://download.alleninstitute.org/informatics-archive/current-release/mouse_ccf/annotation/ccf_2017/structure_meshes/`

## Jetson Orin Nano API

Use the analysis project's restricted `--gateway` user service only. Public access requires both account authorization and local permission to set the HTTPS listener. A user service may stop after logout. Verify the current HTTPS model identity and a confirmed VISp edit from the deployed site before declaring it live. The other five charts do not contact the Jetson.