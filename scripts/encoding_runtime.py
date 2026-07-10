from __future__ import annotations

import ast
import base64
import importlib
import json
import math
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as tv_models
import torchvision.transforms as T
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "stage09_encoding"
CONFIG_PATH = MODEL_DIR / "stage09_config.json"
SUMMARY_PATH = MODEL_DIR / "region_target_summary.csv"
METRICS_PATH = MODEL_DIR / "encoding_metrics.csv"
IMAGE_SIZE = (224, 224)
CNN_FEATURE_DIM = 512

CHECKPOINT_NAME = {
    "VISpm": "encoding_VISpm_circular.pt",
    "VISrl": "encoding_VISrl_circular.pt",
    "CA1": "encoding_CA1_diffusion2d.pt",
    "DG": "encoding_DG_diffusion1d.pt",
    "VISp": "encoding_VISp_pc3.pt",
    "VISl": "encoding_VISl_pc3.pt",
    "VISam": "encoding_VISam_pc3.pt",
}


def finite_or_none(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    return value


def numeric_or_none(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def parse_target_cols(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if pd.isna(value):
        return []
    text = str(value).strip()
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple)):
            return [str(item) for item in parsed]
    except (SyntaxError, ValueError):
        pass
    return [part.strip().strip("'").strip('"') for part in text.strip("[]").split(",") if part.strip()]


def safe_stem(value: str) -> str:
    stem = Path(value or "uploaded-image").stem or "uploaded-image"
    return re.sub(r"[^A-Za-z0-9_-]+", "_", stem)[:80]


def torch_load_state(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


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


def metric_values(metric_row: pd.Series, prefix: str, target_cols: list[str]) -> list[float]:
    values = []
    for col in target_cols:
        metric_col = f"{prefix}_{col}"
        if metric_col in metric_row.index and pd.notna(metric_row[metric_col]):
            values.append(float(metric_row[metric_col]))
    return values


def summarize_validation_performance(metrics: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    metric_lookup = metrics.set_index("region") if not metrics.empty else pd.DataFrame()
    rows = []
    for target_row in targets.itertuples(index=False):
        region = str(target_row.region)
        target_cols = list(target_row.target_cols)
        metric_row = metric_lookup.loc[region] if region in metric_lookup.index else pd.Series(dtype=float)

        r2_values = metric_values(metric_row, "r2", target_cols)
        mse_values = metric_values(metric_row, "mse", target_cols)
        pearson_values = metric_values(metric_row, "pearson", target_cols)
        mean_r2 = float(np.nanmean(r2_values)) if r2_values else np.nan
        mean_mse = float(np.nanmean(mse_values)) if mse_values else np.nan
        mean_pearson = float(np.nanmean(pearson_values)) if pearson_values else np.nan
        mean_abs_pearson = float(np.nanmean(np.abs(pearson_values))) if pearson_values else np.nan
        circular_mae_deg = numeric_or_none(metric_row.get("circular_mae_deg")) if "circular_mae_deg" in metric_row.index else None

        if mean_r2 >= 0.12 and mean_abs_pearson >= 0.33:
            reliability = "recommended"
        elif mean_r2 > 0.02 and mean_abs_pearson >= 0.20:
            reliability = "exploratory"
        else:
            reliability = "low_confidence"

        rows.append(
            {
                "region": region,
                "policy": str(target_row.policy),
                "target_dim": int(target_row.target_dim),
                "mean_r2": mean_r2,
                "mean_mse": mean_mse,
                "mean_pearson": mean_pearson,
                "mean_abs_pearson": mean_abs_pearson,
                "circular_mae_deg": circular_mae_deg,
                "reliability": reliability,
            }
        )
    return pd.DataFrame(rows)


class SharedCNNEncoder(nn.Module):
    def __init__(self, freeze: bool = True):
        super().__init__()
        base = tv_models.resnet18(weights=None)
        self.backbone = nn.Sequential(*list(base.children())[:-1])
        if freeze:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x).flatten(1)


class RegionHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, out_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class MultiRegionEncodingModel(nn.Module):
    def __init__(self, region_dims: dict[str, int], freeze_cnn: bool = True):
        super().__init__()
        self.encoder = SharedCNNEncoder(freeze=freeze_cnn)
        self.heads = nn.ModuleDict({region: RegionHead(CNN_FEATURE_DIM, dim) for region, dim in region_dims.items()})

    def forward(self, x: torch.Tensor, region: str) -> torch.Tensor:
        z = self.encoder(x)
        return self.heads[region](z)


@dataclass(frozen=True)
class RegionInfo:
    region: str
    policy: str
    target_cols: list[str]
    target_dim: int
    checkpoint_path: Path


class Stage09EncodingRuntime:
    def __init__(self, root: Path = ROOT):
        self.root = Path(root)
        self.model_dir = self.root / "models" / "stage09_encoding"
        self.config_path = self.model_dir / "stage09_config.json"
        self.summary_path = self.model_dir / "region_target_summary.csv"
        self.metrics_path = self.model_dir / "encoding_metrics.csv"
        self.device, self.device_backend, self.device_report = select_device()
        self.transform = T.Compose(
            [
                T.Resize(IMAGE_SIZE),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

        if not self.config_path.exists():
            raise FileNotFoundError(f"Missing Stage 09 encoding config: {self.config_path}")
        if not self.summary_path.exists():
            raise FileNotFoundError(f"Missing Stage 09 target summary: {self.summary_path}")

        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.target_summary = pd.read_csv(self.summary_path)
        self.target_summary["target_cols"] = self.target_summary["target_cols"].apply(parse_target_cols)
        self.metrics_df = pd.read_csv(self.metrics_path) if self.metrics_path.exists() else pd.DataFrame()
        self.performance_summary = summarize_validation_performance(self.metrics_df, self.target_summary)
        self.performance_by_region = self.performance_summary.set_index("region").to_dict("index")

        self.region_info = self._load_region_info()
        self.default_regions = [
            row["region"]
            for row in self.performance_summary.to_dict("records")
            if row.get("reliability") != "low_confidence"
        ] or list(self.region_info)
        self.models = self._load_models()

    def _load_region_info(self) -> dict[str, RegionInfo]:
        info = {}
        for row in self.target_summary.itertuples(index=False):
            region = str(row.region)
            checkpoint_name = CHECKPOINT_NAME.get(region)
            if not checkpoint_name:
                continue
            checkpoint_path = self.model_dir / checkpoint_name
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"Missing Stage 09 checkpoint for {region}: {checkpoint_path}")
            info[region] = RegionInfo(
                region=region,
                policy=str(row.policy),
                target_cols=list(row.target_cols),
                target_dim=int(row.target_dim),
                checkpoint_path=checkpoint_path,
            )
        if not info:
            raise RuntimeError("No Stage 09 encoding checkpoints were found.")
        return info

    def _load_models(self) -> dict[str, MultiRegionEncodingModel]:
        models = {}
        for region, info in self.region_info.items():
            model = MultiRegionEncodingModel(region_dims={region: info.target_dim}, freeze_cnn=True)
            model.load_state_dict(torch_load_state(info.checkpoint_path))
            model.to(self.device)
            model.eval()
            models[region] = model
        return models

    def metadata(self) -> dict[str, Any]:
        return {
            "backend": "torch",
            "stage": self.config.get("stage", "09_encoding_model"),
            "modelType": self.config.get("cnn_backbone", "ResNet18"),
            "cnnFrozen": self.config.get("cnn_frozen", True),
            "device": str(self.device),
            "deviceBackend": self.device_backend,
            "deviceReport": self.device_report,
            "imageSize": {"width": IMAGE_SIZE[1], "height": IMAGE_SIZE[0]},
            "modelDir": str(self.model_dir.relative_to(self.root)),
            "regions": list(self.region_info),
            "defaultRegions": self.default_regions,
            "performance": self.performance_summary.replace({np.nan: None}).to_dict("records"),
        }

    def resolve_regions(self, regions: list[str] | None = None, include_low_confidence: bool = False) -> list[str]:
        if regions:
            unknown = [region for region in regions if region not in self.region_info]
            if unknown:
                raise KeyError(f"Unknown encoding region(s): {', '.join(unknown)}")
            return list(regions)
        if include_low_confidence:
            return list(self.region_info)
        return list(self.default_regions)

    def predict_data_url(
        self,
        image_data_url: str,
        image_name: str = "uploaded-image",
        regions: list[str] | None = None,
        include_low_confidence: bool = False,
    ) -> dict[str, Any]:
        image_bytes = self._decode_data_url(image_data_url)
        return self.predict_bytes(image_bytes, image_name=image_name, regions=regions, include_low_confidence=include_low_confidence)

    def predict_bytes(
        self,
        image_bytes: bytes,
        image_name: str = "uploaded-image",
        regions: list[str] | None = None,
        include_low_confidence: bool = False,
    ) -> dict[str, Any]:
        active_regions = self.resolve_regions(regions, include_low_confidence=include_low_confidence)
        excluded_regions = [region for region in self.region_info if region not in active_regions]
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        x = self.transform(image).unsqueeze(0).to(self.device)
        predictions = []
        image_id = safe_stem(image_name)

        with torch.inference_mode():
            for region in active_regions:
                info = self.region_info[region]
                pred = self.models[region](x, region).detach().cpu().numpy().reshape(-1)
                performance = self.performance_by_region.get(region, {})
                coordinates = [
                    {"id": col, "label": col.replace("_", " "), "value": float(value)}
                    for col, value in zip(info.target_cols, pred)
                ]
                circular = self._circular_summary(info.target_cols, coordinates) if info.policy == "circular" else None
                predictions.append(
                    {
                        "id": f"stage09_live:{image_id}:{region}",
                        "source": "stage09_live",
                        "sourceLabel": "Stage 09 live encoding model",
                        "imageName": image_name,
                        "imagePath": None,
                        "imageUrl": None,
                        "publicImagePath": None,
                        "region": region,
                        "policy": info.policy,
                        "reliability": finite_or_none(performance.get("reliability")),
                        "validationMeanR2": numeric_or_none(performance.get("mean_r2")),
                        "validationMeanPearson": numeric_or_none(performance.get("mean_pearson")),
                        "coordinates": coordinates,
                        "circular": circular,
                    }
                )

        return {
            "id": f"stage09_live:{image_id}",
            "backend": "torch",
            "stage": self.config.get("stage", "09_encoding_model"),
            "modelType": self.config.get("cnn_backbone", "ResNet18"),
            "device": str(self.device),
            "imageName": image_name,
            "width": image.width,
            "height": image.height,
            "predictedRegions": active_regions,
            "excludedRegions": excluded_regions,
            "predictions": predictions,
        }

    @staticmethod
    def _decode_data_url(image_data_url: str) -> bytes:
        if "," in image_data_url and image_data_url.lower().startswith("data:"):
            _, encoded = image_data_url.split(",", 1)
        else:
            encoded = image_data_url
        try:
            return base64.b64decode(encoded, validate=True)
        except ValueError as exc:
            raise ValueError("Image payload is not valid base64 data.") from exc

    @staticmethod
    def _circular_summary(target_cols: list[str], coordinates: list[dict[str, Any]]) -> dict[str, float | None]:
        values = {coordinate["id"]: coordinate["value"] for coordinate in coordinates}
        if not {"sin_theta", "cos_theta"}.issubset(target_cols):
            return {"thetaRad": None, "thetaDeg": None, "thetaNorm": None, "radius": None}
        sin_value = float(values.get("sin_theta", 0.0))
        cos_value = float(values.get("cos_theta", 0.0))
        theta_rad = float(np.arctan2(sin_value, cos_value))
        return {
            "thetaRad": theta_rad,
            "thetaDeg": float(np.degrees(theta_rad) % 360.0),
            "thetaNorm": float((theta_rad % (2.0 * np.pi)) / (2.0 * np.pi)),
            "radius": float(np.sqrt(sin_value**2 + cos_value**2)),
        }


def create_default_encoding_runtime(root: Path = ROOT) -> Stage09EncodingRuntime:
    return Stage09EncodingRuntime(root=root)