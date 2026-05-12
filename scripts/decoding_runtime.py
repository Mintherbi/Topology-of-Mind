from __future__ import annotations

import base64
import importlib
import importlib.util
import io
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_NAME = "conditional_vae_residual_film"
MODEL_DIR = ROOT / "models" / "stage10_decoding" / "experiments" / EXPERIMENT_NAME
CONFIG_PATH = MODEL_DIR / "stage10a_config.json"
CHECKPOINT_PATH = MODEL_DIR / "decoder_conditional_vae.pt"
STAGE10B_EXPERIMENT_NAME = "latent_diffusion_prior"
STAGE10B_MODEL_DIR = ROOT / "models" / "stage10_decoding" / "experiments" / STAGE10B_EXPERIMENT_NAME
STAGE10B_CONFIG_PATH = STAGE10B_MODEL_DIR / "stage10b_config.json"
STAGE10B_CHECKPOINT_PATH = STAGE10B_MODEL_DIR / "latent_diffusion_prior.pt"


def _group_count(channels: int, max_groups: int = 8) -> int:
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ResidualConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, condition_dim: int | None = None):
        super().__init__()
        self.norm1 = nn.GroupNorm(_group_count(in_channels), in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(_group_count(out_channels), out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.condition_dim = condition_dim
        self.film = None if condition_dim is None else nn.Linear(condition_dim, out_channels * 2)

    def forward(self, x: torch.Tensor, condition: torch.Tensor | None = None) -> torch.Tensor:
        residual = self.skip(x)
        hidden = self.conv1(F.gelu(self.norm1(x)))
        hidden = self.conv2(F.gelu(self.norm2(hidden)))
        if self.film is not None:
            if condition is None:
                raise ValueError("FiLM block requires a condition tensor")
            gamma, beta = self.film(condition).chunk(2, dim=1)
            hidden = hidden * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        return F.gelu(hidden + residual)


class ImagePosteriorEncoder(nn.Module):
    def __init__(self, condition_dim: int, latent_dim: int, base_channels: int, base_size: int):
        super().__init__()
        channels = [32, 64, 96, 128, base_channels]
        layers: list[nn.Module] = []
        in_channels = 3
        for out_channels in channels:
            layers.extend(
                [
                    nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1),
                    nn.GroupNorm(_group_count(out_channels), out_channels),
                    nn.GELU(),
                    ResidualConvBlock(out_channels, out_channels),
                ]
            )
            in_channels = out_channels
        self.encoder = nn.Sequential(*layers)
        encoded_dim = base_channels * base_size * base_size
        self.condition_embed = nn.Sequential(nn.Linear(condition_dim, 128), nn.LayerNorm(128), nn.GELU())
        self.head = nn.Sequential(nn.Linear(encoded_dim + 128, 512), nn.LayerNorm(512), nn.GELU())
        self.mu = nn.Linear(512, latent_dim)
        self.logvar = nn.Linear(512, latent_dim)

    def forward(self, image: torch.Tensor, condition: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encoder(image).flatten(1)
        condition_features = self.condition_embed(condition)
        hidden = self.head(torch.cat([encoded, condition_features], dim=1))
        return self.mu(hidden), self.logvar(hidden).clamp(min=-8.0, max=6.0)


class ConditionPrior(nn.Module):
    def __init__(self, condition_dim: int, latent_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(condition_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        self.mu = nn.Linear(256, latent_dim)
        self.logvar = nn.Linear(256, latent_dim)

    def forward(self, condition: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.net(condition)
        return self.mu(hidden), self.logvar(hidden).clamp(min=-8.0, max=6.0)


class ResidualFiLMDecoder(nn.Module):
    def __init__(self, condition_dim: int, latent_dim: int, base_channels: int, base_size: int, channels: list[int]):
        super().__init__()
        self.base_channels = base_channels
        self.base_size = base_size
        self.condition_embed = nn.Sequential(nn.Linear(condition_dim, 256), nn.LayerNorm(256), nn.GELU())
        self.project = nn.Sequential(
            nn.Linear(latent_dim + 256, 768),
            nn.LayerNorm(768),
            nn.GELU(),
            nn.Linear(768, base_channels * base_size * base_size),
            nn.GELU(),
        )
        blocks: list[nn.Module] = []
        in_channels = base_channels
        for out_channels in channels:
            blocks.append(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False))
            blocks.append(ResidualConvBlock(in_channels, out_channels, condition_dim=condition_dim))
            blocks.append(ResidualConvBlock(out_channels, out_channels, condition_dim=condition_dim))
            in_channels = out_channels
        self.blocks = nn.ModuleList(blocks)
        self.output = nn.Sequential(
            nn.GroupNorm(_group_count(in_channels), in_channels),
            nn.GELU(),
            nn.Conv2d(in_channels, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, latent: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        condition_features = self.condition_embed(condition)
        x = self.project(torch.cat([latent, condition_features], dim=1))
        x = x.view(latent.shape[0], self.base_channels, self.base_size, self.base_size)
        for layer in self.blocks:
            if isinstance(layer, ResidualConvBlock):
                x = layer(x, condition)
            else:
                x = layer(x)
        return self.output(x)


class CoordinateConditionalVAE(nn.Module):
    def __init__(self, condition_dim: int, latent_dim: int, base_channels: int, base_size: int, decoder_channels: list[int]):
        super().__init__()
        self.posterior = ImagePosteriorEncoder(condition_dim, latent_dim, base_channels, base_size)
        self.prior = ConditionPrior(condition_dim, latent_dim)
        self.decoder = ResidualFiLMDecoder(condition_dim, latent_dim, base_channels, base_size, decoder_channels)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor, sample: bool) -> torch.Tensor:
        if not sample:
            return mu
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def forward(self, condition: torch.Tensor, image: torch.Tensor, sample: bool = True) -> dict[str, torch.Tensor]:
        posterior_mu, posterior_logvar = self.posterior(image, condition)
        latent = self.reparameterize(posterior_mu, posterior_logvar, sample=sample)
        prior_mu, prior_logvar = self.prior(condition)
        return {
            "reconstruction": self.decoder(latent, condition),
            "posterior_mu": posterior_mu,
            "posterior_logvar": posterior_logvar,
            "prior_mu": prior_mu,
            "prior_logvar": prior_logvar,
            "latent": latent,
        }

    def generate(self, condition: torch.Tensor, latent: torch.Tensor | None = None, sample: bool = False) -> torch.Tensor:
        if latent is None:
            prior_mu, prior_logvar = self.prior(condition)
            latent = self.reparameterize(prior_mu, prior_logvar, sample=sample)
        return self.decoder(latent, condition)


def sinusoidal_timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=timesteps.device, dtype=torch.float32) / max(half - 1, 1))
    args = timesteps.float()[:, None] * freqs[None, :]
    embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2 == 1:
        embedding = F.pad(embedding, (0, 1))
    return embedding


class LatentDenoiser(nn.Module):
    def __init__(self, condition_dim: int, latent_dim: int, hidden_dim: int = 512, time_dim: int = 128):
        super().__init__()
        self.time_dim = time_dim
        self.condition_net = nn.Sequential(
            nn.Linear(condition_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        self.time_net = nn.Sequential(nn.Linear(time_dim, 256), nn.GELU(), nn.Linear(256, 256))
        self.net = nn.Sequential(
            nn.Linear(latent_dim + 256 + 256, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, noisy_latent: torch.Tensor, condition: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        condition_features = self.condition_net(condition)
        time_features = self.time_net(sinusoidal_timestep_embedding(timestep, self.time_dim))
        return self.net(torch.cat([noisy_latent, condition_features, time_features], dim=1))


def make_diffusion_schedule(num_steps: int, device: object) -> dict[str, torch.Tensor]:
    betas = torch.linspace(1e-4, 0.02, num_steps, dtype=torch.float32, device=device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    alphas_cumprod_prev = torch.cat([torch.ones(1, dtype=torch.float32, device=device), alphas_cumprod[:-1]], dim=0)
    posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod).clamp_min(1e-8)
    return {
        "betas": betas,
        "alphas": alphas,
        "alphas_cumprod": alphas_cumprod,
        "posterior_variance": posterior_variance.clamp_min(1e-8),
    }


def _detect_directml_device() -> tuple[object | None, dict[str, Any]]:
    status: dict[str, Any] = {
        "installed": importlib.util.find_spec("torch_directml") is not None,
        "available": False,
        "device_count": 0,
        "device_names": [],
        "error": None,
    }
    if not status["installed"]:
        return None, status
    try:
        torch_directml = importlib.import_module("torch_directml")
        try:
            status["device_count"] = int(torch_directml.device_count())
        except Exception:
            status["device_count"] = 1
        names = []
        for index in range(max(status["device_count"], 1)):
            try:
                names.append(str(torch_directml.device_name(index)).replace("\x00", "").strip())
            except Exception:
                names.append(f"DirectML device {index}")
        status["device_names"] = names
        device = torch_directml.device()
        status["available"] = True
        return device, status
    except Exception as exc:
        status["error"] = repr(exc)
        return None, status


def select_device() -> tuple[object, str, dict[str, Any]]:
    if torch.cuda.is_available():
        return torch.device("cuda"), "cuda", {"cuda_available": True, "device_names": [torch.cuda.get_device_name(0)]}
    directml_device, directml_status = _detect_directml_device()
    if directml_device is not None:
        return directml_device, "directml", {"cuda_available": False, "directml": directml_status}
    return torch.device("cpu"), "cpu", {"cuda_available": False, "directml": directml_status}


def tensor_to_png_bytes(tensor: torch.Tensor) -> bytes:
    array = tensor.detach().to("cpu").clamp(0, 1).permute(1, 2, 0).numpy()
    image = Image.fromarray((array * 255).round().astype("uint8"), mode="RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _relative_to_root(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _resolve_repo_path(root: Path, value: Any, default: Path) -> Path:
    if value is None:
        return default
    path = Path(str(value).replace("\\", "/"))
    if path.is_absolute():
        return path
    return root / path


class Stage10aDecoderRuntime:
    def __init__(self, root: Path | str = ROOT, config_path: Path | str | None = None, checkpoint_path: Path | str | None = None):
        self.root = Path(root)
        self.config_path = Path(config_path) if config_path is not None else self.root / _relative_to_root(CONFIG_PATH)
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else self.root / _relative_to_root(CHECKPOINT_PATH)
        if not self.config_path.exists():
            raise FileNotFoundError(f"Missing Stage 10a config: {self.config_path}")
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Missing Stage 10a checkpoint: {self.checkpoint_path}")

        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.condition_columns = [str(column) for column in self.config["condition_columns"]]
        self.condition_mean = np.asarray(self.config["condition_mean"], dtype=np.float32)
        self.condition_std = np.asarray(self.config["condition_std"], dtype=np.float32)
        self.condition_std = np.where(self.condition_std == 0, 1.0, self.condition_std)
        architecture = self.config.get("architecture", {})
        self.latent_dim = int(self.config.get("latent_dim", architecture.get("latent_dim", 96)))
        self.base_channels = int(self.config.get("base_channels", architecture.get("base_channels", 192)))
        self.base_size = int(architecture.get("base_size", 7))
        self.decoder_channels = [int(value) for value in architecture.get("decoder_channels", [160, 128, 96, 64, 32])]
        image_size = architecture.get("image_size", [224, 224])
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.device, self.backend, self.device_report = select_device()

        self.model = CoordinateConditionalVAE(
            condition_dim=len(self.condition_columns),
            latent_dim=self.latent_dim,
            base_channels=self.base_channels,
            base_size=self.base_size,
            decoder_channels=self.decoder_channels,
        )
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu")
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.checkpoint_epoch = checkpoint.get("epoch")
        self.checkpoint_val_loss = checkpoint.get("val_loss")
        self.model.to(self.device)
        self.model.eval()

    def metadata(self) -> dict[str, Any]:
        return {
            "loaded": True,
            "stage": self.config.get("stage", "10a_decoding_conditional_vae"),
            "experimentName": self.config.get("experiment_name", EXPERIMENT_NAME),
            "modelType": self.config.get("architecture", {}).get("model_type", "coordinate_conditioned_vae_residual_film"),
            "backend": self.backend,
            "device": str(self.device),
            "deviceReport": self.device_report,
            "checkpointPath": _relative_to_root(self.checkpoint_path),
            "checkpointEpoch": self.checkpoint_epoch,
            "checkpointValLoss": self.checkpoint_val_loss,
            "conditionColumns": self.condition_columns,
            "conditionMean": self.condition_mean.astype(float).tolist(),
            "conditionStd": self.condition_std.astype(float).tolist(),
            "defaultCoordinates": dict(zip(self.condition_columns, self.condition_mean.astype(float).tolist())),
            "imageSize": {"width": self.image_size[1], "height": self.image_size[0]},
        }

    def _condition_tensor(self, coordinates: dict[str, float]) -> torch.Tensor:
        missing = [column for column in self.condition_columns if column not in coordinates]
        if missing:
            raise ValueError(f"Missing decoding coordinates: {missing}")
        raw_values = []
        for column in self.condition_columns:
            value = float(coordinates[column])
            if not math.isfinite(value):
                raise ValueError(f"Coordinate {column} must be finite")
            raw_values.append(value)
        raw = np.asarray(raw_values, dtype=np.float32)
        normalized = (raw - self.condition_mean) / self.condition_std
        return torch.tensor(normalized, dtype=torch.float32, device=self.device).unsqueeze(0)

    def generate(self, coordinates: dict[str, float], sample_prior: bool = False, seed: int | None = None) -> bytes:
        if seed is not None:
            seed_value = int(seed)
            random.seed(seed_value)
            np.random.seed(seed_value)
            torch.manual_seed(seed_value)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed_value)
        condition = self._condition_tensor(coordinates)
        with torch.no_grad():
            generated = self.model.generate(condition, sample=sample_prior).detach()[0]
        return tensor_to_png_bytes(generated)

    def generate_data_url(self, coordinates: dict[str, float], sample_prior: bool = False, seed: int | None = None) -> str:
        encoded = base64.b64encode(self.generate(coordinates, sample_prior=sample_prior, seed=seed)).decode("ascii")
        return f"data:image/png;base64,{encoded}"


class Stage10bDecoderRuntime:
    def __init__(self, root: Path | str = ROOT, config_path: Path | str | None = None, checkpoint_path: Path | str | None = None):
        self.root = Path(root)
        self.config_path = Path(config_path) if config_path is not None else self.root / _relative_to_root(STAGE10B_CONFIG_PATH)
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else self.root / _relative_to_root(STAGE10B_CHECKPOINT_PATH)
        if not self.config_path.exists():
            raise FileNotFoundError(f"Missing Stage 10b config: {self.config_path}")
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Missing Stage 10b checkpoint: {self.checkpoint_path}")

        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
        stage10a_config_path = _resolve_repo_path(self.root, self.config.get("stage10a_config"), self.root / _relative_to_root(CONFIG_PATH))
        stage10a_checkpoint_path = _resolve_repo_path(self.root, self.config.get("stage10a_checkpoint"), self.root / _relative_to_root(CHECKPOINT_PATH))
        self.autoencoder_runtime = Stage10aDecoderRuntime(
            root=self.root,
            config_path=stage10a_config_path,
            checkpoint_path=stage10a_checkpoint_path,
        )
        self.autoencoder = self.autoencoder_runtime.model
        self.condition_columns = self.autoencoder_runtime.condition_columns
        self.condition_mean = self.autoencoder_runtime.condition_mean
        self.condition_std = self.autoencoder_runtime.condition_std
        self.image_size = self.autoencoder_runtime.image_size
        self.device = self.autoencoder_runtime.device
        self.backend = self.autoencoder_runtime.backend
        self.device_report = self.autoencoder_runtime.device_report
        self.latent_dim = int(self.config.get("latent_dim", self.autoencoder_runtime.latent_dim))
        self.diffusion_steps = int(self.config.get("diffusion_steps", 128))
        self.generation_steps = int(self.config.get("generation_steps", self.diffusion_steps))
        self.schedule = make_diffusion_schedule(self.diffusion_steps, self.device)
        self.denoiser = LatentDenoiser(condition_dim=len(self.condition_columns), latent_dim=self.latent_dim).to(self.device)
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu")
        self.denoiser.load_state_dict(checkpoint["denoiser_state_dict"])
        self.checkpoint_epoch = checkpoint.get("epoch")
        self.checkpoint_val_loss = checkpoint.get("val_loss")
        self.denoiser.eval()

    def metadata(self) -> dict[str, Any]:
        return {
            "loaded": True,
            "stage": self.config.get("stage", "10b_decoding_latent_diffusion"),
            "experimentName": self.config.get("experiment_name", STAGE10B_EXPERIMENT_NAME),
            "modelType": "coordinate_conditioned_latent_diffusion_prior",
            "backend": self.backend,
            "device": str(self.device),
            "deviceReport": self.device_report,
            "checkpointPath": _relative_to_root(self.checkpoint_path),
            "decoderCheckpointPath": self.autoencoder_runtime.metadata()["checkpointPath"],
            "checkpointEpoch": self.checkpoint_epoch,
            "checkpointValLoss": self.checkpoint_val_loss,
            "conditionColumns": self.condition_columns,
            "conditionMean": self.condition_mean.astype(float).tolist(),
            "conditionStd": self.condition_std.astype(float).tolist(),
            "defaultCoordinates": dict(zip(self.condition_columns, self.condition_mean.astype(float).tolist())),
            "diffusionSteps": self.diffusion_steps,
            "generationSteps": self.generation_steps,
            "imageSize": {"width": self.image_size[1], "height": self.image_size[0]},
        }

    def _condition_tensor(self, coordinates: dict[str, float]) -> torch.Tensor:
        return self.autoencoder_runtime._condition_tensor(coordinates)

    @torch.no_grad()
    def sample_latent_diffusion(self, condition: torch.Tensor) -> torch.Tensor:
        self.denoiser.eval()
        latent = torch.randn(condition.shape[0], self.latent_dim, device=self.device)
        for step in range(self.diffusion_steps - 1, -1, -1):
            timestep = torch.full((condition.shape[0],), step, device=self.device, dtype=torch.long)
            beta_t = self.schedule["betas"][timestep].view(-1, 1)
            alpha_t = self.schedule["alphas"][timestep].view(-1, 1)
            alpha_bar_t = self.schedule["alphas_cumprod"][timestep].view(-1, 1)
            posterior_var_t = self.schedule["posterior_variance"][timestep].view(-1, 1)
            pred_noise = self.denoiser(latent, condition, timestep)
            mean = torch.rsqrt(alpha_t) * (latent - beta_t / torch.sqrt((1.0 - alpha_bar_t).clamp_min(1e-8)) * pred_noise)
            if step > 0:
                latent = mean + torch.sqrt(posterior_var_t) * torch.randn_like(latent)
            else:
                latent = mean
        return latent

    def generate(self, coordinates: dict[str, float], sample_prior: bool = False, seed: int | None = None) -> bytes:
        if seed is not None:
            seed_value = int(seed)
            random.seed(seed_value)
            np.random.seed(seed_value)
            torch.manual_seed(seed_value)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed_value)
        condition = self._condition_tensor(coordinates)
        with torch.no_grad():
            latent = self.sample_latent_diffusion(condition)
            generated = self.autoencoder.generate(condition, latent=latent).detach()[0]
        return tensor_to_png_bytes(generated)

    def generate_data_url(self, coordinates: dict[str, float], sample_prior: bool = False, seed: int | None = None) -> str:
        encoded = base64.b64encode(self.generate(coordinates, sample_prior=sample_prior, seed=seed)).decode("ascii")
        return f"data:image/png;base64,{encoded}"


def create_default_decoder_runtime(root: Path | str = ROOT) -> Stage10bDecoderRuntime | Stage10aDecoderRuntime:
    root_path = Path(root)
    stage10b_config = root_path / _relative_to_root(STAGE10B_CONFIG_PATH)
    stage10b_checkpoint = root_path / _relative_to_root(STAGE10B_CHECKPOINT_PATH)
    if stage10b_config.exists() and stage10b_checkpoint.exists():
        return Stage10bDecoderRuntime(root=root_path)
    return Stage10aDecoderRuntime(root=root_path)