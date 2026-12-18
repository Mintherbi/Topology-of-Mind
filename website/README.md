# Topology of Mind Site

Interactive React/Vite homepage for the Visual TDA project.

## Local Development

```powershell
npm ci
npm run dev
```

The dev server prints a local URL, usually `http://127.0.0.1:5173/`.

## Natural scenes and Studio

Open `#encoding`, `#decoding` or `#studio` relative to the site root. The first two tabs share a 31-mouse study of 118 photographs, 4,700 units and 14 regions. The earlier single-session notebooks, 16D coordinates and procedural browser demos are separate historical work, not the source of these outputs.

- **Encoding** compares measured and image-disjoint predicted rates in Hz. The 42 named PC values are from the last ten repeats unless explicitly labeled as predicted, adjusted or training anchors. Six areas have response graphs. The remaining eight show measured vs. predicted pairs, not unvalidated graph controls.
- **Decoding** separates held-out luminance from known-gallery matching and from synthetic previews. The six-area top-1 score (104/118) is pooled identification, not reconstruction accuracy. Held-out pixel MSE improved 4.87% over the training mean. The ranking refers to gallery IDs, never the original images.
- **Studio** offers VISp, VISam, VISrl, VISl, VISpm and VISal. Each has a different measured graph, 118 precomputed states, weighted routes, touch/rotation, comparison and PNG downloads. All use base #002, seed 44, 32 steps and one edited area. The glass surface is a visual envelope, not anatomy. Selection uses graph IDs, not display XYZ. Between vertices the nearest saved endpoint is labeled explicitly. VISp alone has a 12-frame 256px film and optional live confirmation. These are synthetic images, not original photographs.

The public site does not accept photos or camera frames. Personal predictions in development live only in the active study component, never in a URL or persistent browser storage. Leaving the two study tabs discards the private prediction.

### Private live preview

In a separate private analysis checkout with fitted models, start the local research service on loopback using `python -m scripts.serve_decoding_api --regional-topology --host 127.0.0.1 --port 8007`. In `website/` use `npm run dev -- --mode research`. The page checks the experiment, 42-column order, projection and atlas ID before enabling input. Photo and camera prediction require confirmation. Local adjustments and selective edits use only this separate service; locking all 42 PC inputs does not guarantee constant biological responses.

For the optional visitor preview, forward `127.0.0.1:8010` on this PC to the Jetson's API-only `127.0.0.1:8011` over the private connection. Then run:

```powershell
npm run dev:jetson
```

This mode also enables the private photo workflow when the PC service is available. Only the two visitor paths are proxied to the Jetson. Check the `#studio` model status, pick a VISp target and move between stops on the path. **Render position** requests one synthetic image only when confirmed. Comparison uses the reference returned by that same renderer. CPU tiles and live CUDA frames can differ. Changing the selection invalidates any pending result.

### Public build and assets

Local builds and forks are static by default. The official Pages main-branch workflow uses the approved visitor HTTPS origin. Override it with the `VITE_VISITOR_API_BASE_URL` repository variable or set it to `off` and rebuild to disable live discovery. A missing or mismatched model leaves the static experience available. The gateway allows only `GET /api/visitor/model` and `POST /api/visitor/edit` plus CORS preflight. Only `https://topologyofmind.com` may request edits. CORS is not authentication; enforce size, rate and queue limits on the service itself. Never proxy the full analysis service, SSH, a preview directory or model files.

To refresh the public data from a matching `visp-visitor-v1.zip`, replace only `manifest.json`, `previews.png`, `images/` and `path_256.webp` under `public/visp-visitor-v1/`. The website renders its own native scene and controls; the standalone HTML and compiled application from the ZIP are not needed. Keep the calibration, seed and graph version together. Do not copy the private Jetson kit.

From the sibling analysis checkout, run `python -m scripts.export_photo_research --site-public-dir ../Topology-of-Mind/website/public` and repeat with `--studio` for the five additional atlases. Only the aggregate manifest, 118 held-out grayscale estimates and five region-specific manifest/sprite pairs belong under `public/photo-response-v1/`.

### Browser checks

```powershell
npm run build
npm run test:studio
```

These tests use the static production build under `/Topology-of-Mind/` and a separate, mocked live connection. They do not require a Jetson. Leave the public visitor variable unset for static tests. Windows uses Microsoft Edge; other systems use Playwright Chromium (`npx playwright install chromium`) unless `BROWSER_CHANNEL` is set.

## Static Deployment

The build uses relative asset paths for a domain root or GitHub Pages subpath. Keep the existing Dataset and Topology exports intact. Only `dist/` is deployed; all Vite environment variables are public.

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