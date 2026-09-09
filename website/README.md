# Topology of Mind Site

Interactive React/Vite homepage for the Visual TDA project.

## Local Development

```powershell
npm ci
npm run dev
```

The dev server prints a local URL, usually `http://127.0.0.1:5173/`.

## Static Deployment

The production build uses relative asset paths so it can be hosted at a domain root or a repository subpath such as GitHub Pages. Include the generated public assets when deploying, especially `public/stimulus_frames/`, because Dataset and Encoding previews read those PNGs directly from the static site.

Encoding uploads and Decoding generation now have browser-side fallbacks for static hosts such as GitHub Pages. If no public API is configured, the Encoding tab extracts image features in the visitor's browser and projects them into the exported coordinate distributions, while the Decoding tab generates a deterministic 224px PNG from the 16D condition vector on the client.

To use the trained PyTorch Stage 09 and Stage 10 checkpoints instead of the browser estimator/procedural generator, set `VITE_TOPOLOGY_API_BASE_URL` to a public HTTPS API origin with CORS enabled before running `npm run build`. A true static-only trained model path would require exporting the `.pt` checkpoints to a browser runtime such as ONNX Runtime Web, TensorFlow.js, or WebGPU-compatible weights.

To connect the optional live inference API, create `.env`:

```powershell
VITE_TOPOLOGY_API_BASE_URL=http://127.0.0.1:8000
```

Then start the site:

```powershell
npm run dev
```

## Export Project Data

Run from the separate analysis repository. When both repositories are sibling directories named `analysis` and `website`:

```powershell
conda activate neuralTDA
Set-Location ../analysis
python scripts/export_site_data.py --site-public-dir ../website/public
```

The export writes lightweight browser data to this repository's `public/data/` directory.

The DECODING tab uses the Stage 10b latent diffusion static export when its checkpoint is present, falling back to Stage 10a if needed:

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

## Live Inference API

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

The response contains Stage 09 predicted coordinate rows matching `encoding_custom_predictions.json`, so the Encoding tab can update its region bars and coordinate display from the actual uploaded image.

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

The production architecture keeps model checkpoints in the private analysis repository and runs inference on the Jetson. GitHub Pages remains a static interface:

```text
GitHub Pages -> Tailscale Funnel HTTPS -> Jetson localhost FastAPI -> CUDA models
```

On the Jetson, bind the inference API to localhost with one worker so GPU models are loaded only once:

```bash
python scripts/serve_decoding_api.py --host 127.0.0.1 --port 8000
tailscale funnel 8000
```

Tailscale prints a public origin such as `https://jetson-name.tailnet-name.ts.net`. In the GitHub website repository, create the repository variable `VITE_TOPOLOGY_API_BASE_URL` with that origin, without a trailing slash. The Pages workflow injects the variable during `npm run build`.

The Jetson API must allow the exact GitHub Pages origin through CORS and provide:

- `GET /api/health`
- `GET /api/encoding/model`
- `POST /api/encoding`
- `GET /api/decoding/model`
- `POST /api/decoding`

Stage 10b decoding also requires the trained Stage 10a decoder checkpoint and configuration. Keep checkpoints out of the website repository and deploy them to the Jetson from the private analysis repository.

Before connecting Pages, verify externally:

```bash
curl https://jetson-name.tailnet-name.ts.net/api/health
```

When the API URL is unset or the Jetson cannot be reached, the site continues to use its browser-side encoding and decoding fallbacks.