from __future__ import annotations

import ast
import json
import math
import pickle
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd


SEED = 42
ROOT = Path(__file__).resolve().parents[1]
SITE_PUBLIC_DIR = ROOT / "site" / "public"
OUT_DIR = SITE_PUBLIC_DIR / "data"

REGION_COLORS = {
    "VISp": "#4f7f9d",
    "VISl": "#657f6d",
    "VISam": "#9a7a54",
    "VISpm": "#946978",
    "VISrl": "#71749d",
    "CA1": "#9a6259",
    "DG": "#848258",
    "Other": "#8b9398",
}

TARGET_SUMMARY_PATH = ROOT / "models" / "stage09_encoding" / "region_target_summary.csv"
ENCODING_METRICS_PATH = ROOT / "models" / "stage09_encoding" / "encoding_metrics.csv"
BASELINE_ENCODING_MODEL_DIR = ROOT / "models" / "stage09_encoding"
BASELINE_ENCODING_PRED_DIR = ROOT / "coordinate" / "encoding_predictions" / "stage09"
BASELINE_CUSTOM_PRED_DIR = BASELINE_ENCODING_PRED_DIR / "custom_images"
FINETUNE_EXPERIMENT_NAME = "finetune_resnet18_layer4"
FINETUNE_ENCODING_MODEL_DIR = BASELINE_ENCODING_MODEL_DIR / "experiments" / FINETUNE_EXPERIMENT_NAME
FINETUNE_ENCODING_PRED_DIR = ROOT / "coordinate" / "encoding_predictions" / "stage09_experiments" / FINETUNE_EXPERIMENT_NAME
FINETUNE_CUSTOM_PRED_DIR = FINETUNE_ENCODING_PRED_DIR / "custom_images"
TOPOLOGY_STRUCTURE_PATH = ROOT / "coordinate" / "08b1_structure_type.csv"
TOPOLOGICAL_COORDS_PATH = ROOT / "coordinate" / "topological_coordinates.csv"
PCA_UMAP_PATH = ROOT / "coordinate" / "pca_umap_points.csv"
CHANNELS_PATH = ROOT / "allen_cache" / "channels.csv"
UNITS_PATH = ROOT / "allen_cache" / "units.csv"
PROBES_PATH = ROOT / "allen_cache" / "probes.csv"
STIMULUS_MAP_PATH = ROOT / "allen_cache" / "stimulus_map.csv"
STAGE_03_PATHS = [
    ROOT / "processed_data" / "stage_03.pkl",
    ROOT / "processed_data" / "03_01_neural_representation.pkl",
]
ALLEN_CCF_MODEL_PUBLIC_PATH = "/models/allen_ccf/grey_8.obj"
ALLEN_CCF_MODEL_PATH = SITE_PUBLIC_DIR / ALLEN_CCF_MODEL_PUBLIC_PATH.lstrip("/")
CCF_NORMALIZATION_CACHE: dict[str, Any] | None = None
STAGE10A_EXPERIMENT_NAME = "conditional_vae_residual_film"
STAGE10A_MODEL_DIR = ROOT / "models" / "stage10_decoding" / "experiments" / STAGE10A_EXPERIMENT_NAME
STAGE10A_OUTPUT_DIR = ROOT / "outputs" / "stage10_decoding" / STAGE10A_EXPERIMENT_NAME
STAGE10A_CONFIG_PATH = STAGE10A_MODEL_DIR / "stage10a_config.json"
STAGE10A_CHECKPOINT_PATH = STAGE10A_MODEL_DIR / "decoder_conditional_vae.pt"
STAGE10A_DECODING_METRICS_PATH = STAGE10A_OUTPUT_DIR / "decoding_metrics.csv"
STAGE10A_VALIDATION_SUMMARY_PATH = STAGE10A_OUTPUT_DIR / "validation_metric_summary.csv"
STAGE10A_SAMPLE_METRICS_PATH = STAGE10A_OUTPUT_DIR / "validation_sample_metrics.csv"
STAGE10A_COMPARISON_PATH = STAGE10A_OUTPUT_DIR / "stage10_vs_stage10a_prior_comparison.csv"
STAGE10A_PUBLIC_DIR = SITE_PUBLIC_DIR / "decoding" / STAGE10A_EXPERIMENT_NAME
STAGE10B_EXPERIMENT_NAME = "latent_diffusion_prior"
STAGE10B_MODEL_DIR = ROOT / "models" / "stage10_decoding" / "experiments" / STAGE10B_EXPERIMENT_NAME
STAGE10B_OUTPUT_DIR = ROOT / "outputs" / "stage10_decoding" / STAGE10B_EXPERIMENT_NAME
STAGE10B_CONFIG_PATH = STAGE10B_MODEL_DIR / "stage10b_config.json"
STAGE10B_CHECKPOINT_PATH = STAGE10B_MODEL_DIR / "latent_diffusion_prior.pt"
STAGE10B_DIFFUSION_METRICS_PATH = STAGE10B_OUTPUT_DIR / "diffusion_metrics.csv"
STAGE10B_VALIDATION_SUMMARY_PATH = STAGE10B_OUTPUT_DIR / "validation_metric_summary.csv"
STAGE10B_SAMPLE_METRICS_PATH = STAGE10B_OUTPUT_DIR / "validation_sample_metrics.csv"
STAGE10B_COMPARISON_PATH = STAGE10B_OUTPUT_DIR / "stage10_stage10a_stage10b_comparison.csv"
STAGE10B_PUBLIC_DIR = SITE_PUBLIC_DIR / "decoding" / STAGE10B_EXPERIMENT_NAME


def finite_or_none(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, (np.ndarray, list, tuple)):
        return [finite_or_none(item) for item in value]
    if isinstance(value, dict):
        return {str(key): finite_or_none(item) for key, item in value.items()}
    return value


def write_json(name: str, payload: Any) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    with path.open("w", encoding="utf-8") as handle:
        json.dump(finite_or_none(payload), handle, indent=2)
    print(f"wrote {path.relative_to(ROOT)}")


def to_int_or_none(value: Any) -> int | None:
    if value is None or pd.isna(value):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return int(numeric)


def path_from_value(value: Any) -> Path | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    source = Path(text)
    if source.is_absolute():
        return source
    return ROOT / Path(text.replace("\\", "/"))


def public_url_for_path(path: Path) -> str:
    relative = path.relative_to(SITE_PUBLIC_DIR).as_posix()
    return "/" + quote(relative, safe="/._-")


def copy_stimulus_asset(source: Path) -> tuple[str, str] | None:
    if not source.exists() or not source.is_file():
        return None
    try:
        relative_source = source.relative_to(ROOT)
    except ValueError:
        relative_source = Path("stimulus_assets") / source.name
    if relative_source.parts and relative_source.parts[0] == "stimulus_frames":
        destination_relative = relative_source
    else:
        destination_relative = Path("stimulus_assets") / relative_source.name
    destination = SITE_PUBLIC_DIR / destination_relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists() or destination.stat().st_size != source.stat().st_size:
        shutil.copy2(source, destination)
    return public_url_for_path(destination), destination_relative.as_posix()


def infer_stimulus_asset(name: str, condition: Any, template_frame: Any, rendered_path: Any) -> Path | None:
    explicit_path = path_from_value(rendered_path)
    if explicit_path and explicit_path.exists():
        return explicit_path
    condition_id = to_int_or_none(condition)
    if condition_id is not None:
        inferred = ROOT / "stimulus_frames" / "rendered" / name / f"condition_{condition_id:06d}.png"
        if inferred.exists():
            return inferred
    frame_id = to_int_or_none(template_frame)
    if frame_id is not None:
        inferred = ROOT / "stimulus_frames" / name / f"frame_{frame_id:06d}.png"
        if inferred.exists():
            return inferred
    return None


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
    return [part.strip() for part in text.strip("[]").split(",") if part.strip()]


def read_region_summary(path: Path = TARGET_SUMMARY_PATH) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    df = pd.read_csv(path)
    rows = []
    for _, row in df.iterrows():
        region = str(row.get("region", "Other"))
        rows.append(
            {
                "region": region,
                "policy": str(row.get("policy", "unknown")),
                "targetCols": parse_target_cols(row.get("target_cols", [])),
                "targetDim": int(row.get("target_dim", 0) or 0),
                "validRows": int(row.get("n_valid_rows", 0) or 0),
                "encodableRows": int(row.get("n_encodable_rows", 0) or 0),
                "trainRows": int(row.get("n_train_rows", 0) or 0),
                "valRows": int(row.get("n_val_rows", 0) or 0),
                "color": REGION_COLORS.get(region, REGION_COLORS["Other"]),
            }
        )
    return rows


def finite_mean(values: pd.Series) -> float | None:
    numeric = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if numeric.empty:
        return None
    return float(numeric.mean())


def read_encoding_summary(path: Path = ENCODING_METRICS_PATH) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    df = pd.read_csv(path)
    rows = []
    for _, row in df.iterrows():
        rows.append(
            {
                "region": str(row.get("region", "Other")),
                "policy": str(row.get("policy", "unknown")),
                "nVal": int(row.get("n_val", 0) or 0),
                "meanR2": finite_mean(row[[col for col in df.columns if col.startswith("r2_")]]),
                "meanPearson": finite_mean(row[[col for col in df.columns if col.startswith("pearson_")]]),
                "meanMse": finite_mean(row[[col for col in df.columns if col.startswith("mse_")]]),
                "circularMaeDeg": finite_or_none(row.get("circular_mae_deg")),
            }
        )
    return rows


def choose_column(columns: list[str], candidates: list[str]) -> str | None:
    lower_map = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None


POINT_METADATA_COLUMNS = [
    "session_id",
    "time_idx",
    "timestamp_s",
    "bin_start_s",
    "bin_end_s",
    "stimulus_id",
    "frame_id",
    "repeat_index",
    "stimulus_name",
    "stimulus_condition_id",
    "stimulus_block",
    "stimulus_start_time_s",
    "stimulus_stop_time_s",
    "stimulus_duration_s",
    "has_stimulus",
    "has_frame",
    "stimulus_context",
]


def point_output_columns(df: pd.DataFrame) -> list[str]:
    base_columns = ["region", "x", "y", "z", "value"]
    metadata_columns = [col for col in POINT_METADATA_COLUMNS if col in df.columns]
    return base_columns + metadata_columns


def normalize_points(df: pd.DataFrame, x_col: str, y_col: str, z_col: str | None, value_col: str | None) -> pd.DataFrame:
    work = df.copy()
    for col in [x_col, y_col, z_col, value_col]:
        if col and col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=[x_col, y_col])
    if z_col is None or z_col not in work.columns:
        work["__z"] = 0.0
        z_col = "__z"
    work = work.replace([np.inf, -np.inf], np.nan).dropna(subset=[x_col, y_col, z_col])
    if work.empty:
        return work
    coords = work[[x_col, y_col, z_col]].to_numpy(dtype=float)
    center = np.nanmedian(coords, axis=0)
    coords = coords - center
    scale = np.nanpercentile(np.abs(coords), 95)
    if not np.isfinite(scale) or scale == 0:
        scale = 1.0
    coords = np.clip(coords / scale, -1.8, 1.8)
    work["x"] = coords[:, 0]
    work["y"] = coords[:, 1]
    work["z"] = coords[:, 2]
    if value_col and value_col in work.columns:
        value = pd.to_numeric(work[value_col], errors="coerce")
        vmin = value.quantile(0.02)
        vmax = value.quantile(0.98)
        denom = vmax - vmin if np.isfinite(vmax - vmin) and vmax != vmin else 1.0
        work["value"] = ((value - vmin) / denom).clip(0, 1)
    else:
        work["value"] = np.linspace(0, 1, len(work), endpoint=False)
    return work


def sample_point_table(source_path: Path, max_per_region: int = 420) -> pd.DataFrame:
    if not source_path.exists():
        return pd.DataFrame()
    header = pd.read_csv(source_path, nrows=0)
    columns = list(header.columns)
    region_col = choose_column(columns, ["region", "ecephys_structure_acronym"])
    x_col = choose_column(columns, ["pc1", "pca1", "pca_1", "umap1", "umap_1", "diffusion_coord_1", "x"])
    y_col = choose_column(columns, ["pc2", "pca2", "pca_2", "umap2", "umap_2", "diffusion_coord_2", "y"])
    z_col = choose_column(columns, ["pc3", "pca3", "pca_3", "umap3", "umap_3", "density", "geo_coord", "z"])
    value_col = choose_column(columns, ["topological_coordinate", "geo_coord", "density", "time_idx", "timestamp_s"])
    if not x_col or not y_col:
        return pd.DataFrame()
    metadata_cols = [col for col in POINT_METADATA_COLUMNS if col in columns]
    usecols = list(dict.fromkeys([col for col in [region_col, x_col, y_col, z_col, value_col] if col] + metadata_cols))
    df = pd.read_csv(source_path, usecols=usecols, low_memory=False)
    if region_col is None:
        df["region"] = "All"
        region_col = "region"
    df[region_col] = df[region_col].fillna("Other").astype(str)
    sampled = []
    rng = np.random.default_rng(SEED)
    for region, group in df.groupby(region_col):
        if len(group) > max_per_region:
            indices = rng.choice(group.index.to_numpy(), size=max_per_region, replace=False)
            group = group.loc[indices]
        group = group.copy()
        group["region"] = str(region)
        sampled.append(group)
    if not sampled:
        return pd.DataFrame()
    sampled_df = pd.concat(sampled, ignore_index=True)
    normalized = normalize_points(sampled_df, x_col, y_col, z_col, value_col)
    return normalized[point_output_columns(normalized)]


def procedural_points(label: str, count: int = 700) -> list[dict[str, Any]]:
    rng = np.random.default_rng(SEED + len(label))
    regions = list(REGION_COLORS.keys())[:-1]
    points = []
    for index in range(count):
        t = index / count * math.tau
        radius = 0.6 + rng.random() * 0.65
        points.append(
            {
                "x": math.cos(t * 1.4) * radius + rng.normal(0, 0.08),
                "y": math.sin(t) * radius + rng.normal(0, 0.08),
                "z": math.sin(t * 2.2) * 0.55 + rng.normal(0, 0.08),
                "value": index / count,
                "region": regions[index % len(regions)],
            }
        )
    return points


def build_home_point_clouds() -> list[dict[str, Any]]:
    sources = [
        (PCA_UMAP_PATH, "pca_umap", "PCA / UMAP samples"),
        (TOPOLOGICAL_COORDS_PATH, "topological_coordinates", "Topological coordinate samples"),
    ]
    clouds = []
    for path, cloud_id, label in sources:
        table = sample_point_table(path, max_per_region=260)
        if table.empty:
            points = procedural_points(label)
            source = "procedural fallback"
        else:
            points = table.to_dict(orient="records")
            source = str(path.relative_to(ROOT))
        clouds.append({"id": cloud_id, "label": label, "source": source, "points": points})
    if len(clouds) == 1:
        clouds.append({"id": "procedural", "label": "Procedural manifold", "source": "procedural fallback", "points": procedural_points("extra")})
    return clouds


def build_topology_samples(region_summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    table = sample_point_table(TOPOLOGICAL_COORDS_PATH, max_per_region=340)
    if table.empty:
        table = sample_point_table(PCA_UMAP_PATH, max_per_region=340)
    structure = pd.DataFrame()
    if TOPOLOGY_STRUCTURE_PATH.exists():
        structure = pd.read_csv(TOPOLOGY_STRUCTURE_PATH).set_index("region")
    policy_by_region = {row["region"]: row["policy"] for row in region_summary}
    regions = sorted(policy_by_region) or sorted(table["region"].unique()) if not table.empty else ["VISp", "VISl", "VISam", "VISpm", "VISrl", "CA1", "DG"]
    output = []
    for region in regions:
        if not table.empty and region in set(table["region"]):
            region_points = table[table["region"] == region]
            points = region_points[point_output_columns(region_points)].to_dict(orient="records")
        else:
            points = procedural_points(region, count=320)
            for point in points:
                point["region"] = region
        metadata = structure.loc[region].to_dict() if not structure.empty and region in structure.index else {}
        output.append(
            {
                "region": region,
                "policy": policy_by_region.get(region, "unknown"),
                "structureType": metadata.get("structure_type"),
                "nCycles": finite_or_none(metadata.get("n_cycles")),
                "coverage": finite_or_none(metadata.get("coverage")),
                "entropy": finite_or_none(metadata.get("entropy")),
                "points": points,
            }
        )
    return output


def normalize_columns(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    coords = out[cols].apply(pd.to_numeric, errors="coerce")
    valid = coords.notna().all(axis=1)
    out = out.loc[valid].copy()
    coords = coords.loc[valid]
    ccf_normalization = load_allen_ccf_normalization()
    if ccf_normalization is not None and cols == [
        "anterior_posterior_ccf_coordinate",
        "dorsal_ventral_ccf_coordinate",
        "left_right_ccf_coordinate",
    ]:
        center = np.asarray(ccf_normalization["center"], dtype=float)
        scale = float(ccf_normalization["scale"])
        site_coords = np.column_stack([
            coords["left_right_ccf_coordinate"].to_numpy(dtype=float),
            -coords["dorsal_ventral_ccf_coordinate"].to_numpy(dtype=float),
            coords["anterior_posterior_ccf_coordinate"].to_numpy(dtype=float),
        ])
        normalized_site = (site_coords - center) * scale
        out["left_right_ccf_coordinate"] = normalized_site[:, 0]
        out["dorsal_ventral_ccf_coordinate"] = -normalized_site[:, 1]
        out["anterior_posterior_ccf_coordinate"] = normalized_site[:, 2]
        return out

    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    span = (maxs - mins).replace(0, 1)
    normalized = ((coords - mins) / span) * 2 - 1
    out[cols] = normalized
    return out


def load_allen_ccf_normalization() -> dict[str, Any] | None:
    global CCF_NORMALIZATION_CACHE
    if CCF_NORMALIZATION_CACHE is not None:
        return CCF_NORMALIZATION_CACHE
    if not ALLEN_CCF_MODEL_PATH.exists():
        return None

    vertices = []
    with ALLEN_CCF_MODEL_PATH.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if not line.startswith("v "):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            raw_anterior_posterior = float(parts[1])
            raw_dorsal_ventral = float(parts[2])
            raw_left_right = float(parts[3])
            vertices.append((raw_left_right, -raw_dorsal_ventral, raw_anterior_posterior))

    if not vertices:
        return None

    mesh = np.asarray(vertices, dtype=float)
    mesh_min = mesh.min(axis=0)
    mesh_max = mesh.max(axis=0)
    center = (mesh_min + mesh_max) / 2.0
    size = mesh_max - mesh_min
    scale = 2.72 / max(float(size.max()), 1e-6)
    normalized_min = (mesh_min - center) * scale
    normalized_max = (mesh_max - center) * scale
    CCF_NORMALIZATION_CACHE = {
        "sourcePath": relative_to_root(ALLEN_CCF_MODEL_PATH),
        "axisMapping": "site_xyz=(left_right_ccf, -dorsal_ventral_ccf, anterior_posterior_ccf)",
        "normalization": "center_on_allen_mesh_bbox_and_isotropic_scale_to_max_extent_2.72",
        "center": center.tolist(),
        "scale": scale,
        "rawBounds": {"min": mesh_min.tolist(), "max": mesh_max.tolist()},
        "normalizedBounds": {"min": normalized_min.tolist(), "max": normalized_max.tolist()},
    }
    return CCF_NORMALIZATION_CACHE


def build_brain_units(max_units: int | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    unit_counts = {
        "sourceRowCount": 0,
        "positionedCount": 0,
        "exportedCount": 0,
        "sampled": False,
        "sampleLimit": max_units,
    }
    if not CHANNELS_PATH.exists() or not UNITS_PATH.exists():
        return [], unit_counts
    channels = pd.read_csv(CHANNELS_PATH)
    units = pd.read_csv(UNITS_PATH)
    unit_counts["sourceRowCount"] = int(len(units))
    coord_cols = [
        "anterior_posterior_ccf_coordinate",
        "dorsal_ventral_ccf_coordinate",
        "left_right_ccf_coordinate",
    ]
    channels = channels.dropna(subset=coord_cols)
    channels = normalize_columns(channels, coord_cols)
    merged = units.merge(channels, left_on="ecephys_channel_id", right_on="id", how="left", suffixes=("_unit", "_channel"))
    merged = merged.dropna(subset=coord_cols)
    unit_counts["positionedCount"] = int(len(merged))
    if max_units is not None and len(merged) > max_units:
        merged = merged.sample(max_units, random_state=SEED)
        unit_counts["sampled"] = True
    unit_id_col = "id_unit" if "id_unit" in merged.columns else "id"
    if unit_id_col in merged.columns:
        merged = merged.assign(
            __unit_id_num=pd.to_numeric(merged[unit_id_col], errors="coerce"),
            __unit_id_text=merged[unit_id_col].astype(str),
        ).sort_values(["__unit_id_num", "__unit_id_text"], kind="mergesort")
    unit_counts["exportedCount"] = int(len(merged))
    rows = []
    for _, row in merged.iterrows():
        region = str(row.get("ecephys_structure_acronym", "Other") or "Other")
        firing_rate = pd.to_numeric(row.get("firing_rate", 0), errors="coerce")
        rows.append(
            {
                "id": str(row.get("id_unit", row.get("id", "unit"))),
                "region": region,
                "probeId": str(row.get("ecephys_probe_id", "")),
                "channelId": str(row.get("ecephys_channel_id", "")),
                "x": float(row["left_right_ccf_coordinate"]),
                "y": -float(row["dorsal_ventral_ccf_coordinate"]),
                "z": float(row["anterior_posterior_ccf_coordinate"]),
                "firingRate": 0.0 if pd.isna(firing_rate) else float(firing_rate),
                "snr": finite_or_none(pd.to_numeric(row.get("snr", np.nan), errors="coerce")),
                "quality": finite_or_none(row.get("quality")),
            }
        )
    return rows, unit_counts


def build_probe_tracks(max_points_per_probe: int = 28) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    probe_counts = {
        "sourceChannelCount": 0,
        "positionedChannelCount": 0,
        "exportedTrackCount": 0,
        "exportedPointCount": 0,
        "maxPointsPerProbe": max_points_per_probe,
    }
    if not CHANNELS_PATH.exists():
        return [], probe_counts
    channels = pd.read_csv(CHANNELS_PATH, low_memory=False)
    probe_counts["sourceChannelCount"] = int(len(channels))
    coord_cols = [
        "anterior_posterior_ccf_coordinate",
        "dorsal_ventral_ccf_coordinate",
        "left_right_ccf_coordinate",
    ]
    if any(col not in channels.columns for col in coord_cols) or "ecephys_probe_id" not in channels.columns:
        return [], probe_counts
    channels = channels.dropna(subset=coord_cols)
    channels = normalize_columns(channels, coord_cols)
    channels = channels[channels["ecephys_probe_id"].notna()].copy()
    probe_counts["positionedChannelCount"] = int(len(channels))
    for col in ["probe_vertical_position", "local_index", "probe_horizontal_position"]:
        if col in channels.columns:
            channels[col] = pd.to_numeric(channels[col], errors="coerce")

    probe_metadata: dict[str, dict[str, Any]] = {}
    if PROBES_PATH.exists():
        probes = pd.read_csv(PROBES_PATH, low_memory=False)
        for _, row in probes.iterrows():
            probe_metadata[str(row.get("id", ""))] = row.to_dict()

    sort_cols = [col for col in ["probe_vertical_position", "local_index"] if col in channels.columns]
    tracks = []
    for probe_id, group in channels.groupby("ecephys_probe_id", sort=True):
        group = group.copy()
        if sort_cols:
            group = group.sort_values(sort_cols, kind="mergesort")
        if len(group) < 2:
            continue
        bin_count = min(max_points_per_probe, len(group))
        if len(group) <= max_points_per_probe:
            chunks = [group.iloc[index : index + 1] for index in range(len(group))]
        else:
            edges = np.linspace(0, len(group), bin_count + 1, dtype=int)
            chunks = [group.iloc[start:end] for start, end in zip(edges[:-1], edges[1:]) if end > start]
        points = []
        for chunk_index, chunk in enumerate(chunks):
            if chunk.empty:
                continue
            vertical = finite_mean(chunk["probe_vertical_position"]) if "probe_vertical_position" in chunk.columns else chunk_index
            local_index = finite_mean(chunk["local_index"]) if "local_index" in chunk.columns else chunk_index
            region_counts = chunk["ecephys_structure_acronym"].dropna().astype(str).value_counts() if "ecephys_structure_acronym" in chunk.columns else pd.Series(dtype=int)
            points.append(
                {
                    "x": float(chunk["left_right_ccf_coordinate"].mean()),
                    "y": -float(chunk["dorsal_ventral_ccf_coordinate"].mean()),
                    "z": float(chunk["anterior_posterior_ccf_coordinate"].mean()),
                    "depth": finite_or_none(vertical),
                    "localIndex": finite_or_none(local_index),
                    "region": str(region_counts.index[0]) if not region_counts.empty else None,
                    "channelCount": int(len(chunk)),
                }
            )
        if len(points) < 2:
            continue
        metadata = probe_metadata.get(str(probe_id), {})
        regions = sorted(
            str(region)
            for region in group.get("ecephys_structure_acronym", pd.Series(dtype=str)).dropna().unique()
            if str(region)
        )
        tracks.append(
            {
                "id": str(probe_id),
                "name": finite_or_none(metadata.get("name")),
                "sessionId": finite_or_none(metadata.get("ecephys_session_id")),
                "phase": finite_or_none(metadata.get("phase")),
                "samplingRate": finite_or_none(metadata.get("sampling_rate")),
                "hasLfpData": finite_or_none(metadata.get("has_lfp_data")),
                "channelCount": int(len(group)),
                "regions": regions,
                "points": points,
            }
        )
    probe_counts["exportedTrackCount"] = int(len(tracks))
    probe_counts["exportedPointCount"] = int(sum(len(track["points"]) for track in tracks))
    return tracks, probe_counts


def build_stimuli(max_per_family: int = 28) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    asset_counts = {"copiedCount": 0, "publicRoot": "/stimulus_frames"}
    if not STIMULUS_MAP_PATH.exists():
        return [], asset_counts
    header = pd.read_csv(STIMULUS_MAP_PATH, nrows=0)
    columns = list(header.columns)
    wanted = [
        "stimulus_id",
        "stimulus_name",
        "stimulus_condition_id",
        "input_modality",
        "template_frame",
        "rendered_image_path",
        "contrast",
        "color",
        "phase",
        "orientation",
        "temporal_frequency",
        "spatial_frequency",
        "x_position",
        "y_position",
        "size",
        "duration",
    ]
    usecols = [column for column in wanted if column in columns]
    df = pd.read_csv(STIMULUS_MAP_PATH, usecols=usecols, low_memory=False)
    if "stimulus_name" not in df.columns:
        return [], asset_counts
    df = df[df["stimulus_name"].notna()].copy()
    df = df[~df["stimulus_name"].astype(str).str.lower().eq("spontaneous")]
    dedupe_cols = [col for col in ["stimulus_name", "stimulus_condition_id", "template_frame"] if col in df.columns]
    if dedupe_cols:
        df = df.drop_duplicates(dedupe_cols)
    sampled = []
    for _, group in df.groupby("stimulus_name"):
        sampled.append(group.sample(min(len(group), max_per_family), random_state=SEED))
    if not sampled:
        return [], asset_counts
    df = pd.concat(sampled, ignore_index=True)
    sort_cols = [col for col in ["stimulus_name", "stimulus_condition_id", "template_frame", "stimulus_id"] if col in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    rows = []
    copied_assets: set[str] = set()
    param_cols = [
        "contrast",
        "color",
        "phase",
        "orientation",
        "temporal_frequency",
        "spatial_frequency",
        "x_position",
        "y_position",
        "size",
        "duration",
    ]
    for index, row in df.iterrows():
        name = str(row.get("stimulus_name", "stimulus"))
        condition = finite_or_none(row.get("stimulus_condition_id"))
        stimulus_id = finite_or_none(row.get("stimulus_id"))
        template_frame = finite_or_none(row.get("template_frame"))
        rendered_path = finite_or_none(row.get("rendered_image_path"))
        output_row = {
            "id": f"{name}-{condition if condition is not None else stimulus_id if stimulus_id is not None else index}",
            "name": name,
            "modality": str(row.get("input_modality", "unknown")),
            "conditionId": None if condition is None else str(condition),
            "templateFrame": template_frame,
            "parameters": {col: finite_or_none(row.get(col)) for col in param_cols if col in df.columns},
            "sourcePath": rendered_path,
        }
        asset_path = infer_stimulus_asset(name, condition, template_frame, rendered_path)
        if asset_path:
            copied = copy_stimulus_asset(asset_path)
            if copied:
                image_url, public_path = copied
                output_row["imageUrl"] = image_url
                copied_assets.add(public_path)
        rows.append(output_row)
    asset_counts["copiedCount"] = len(copied_assets)
    asset_counts["paths"] = sorted(copied_assets)
    return rows, asset_counts


def count_stimulus_families(stimuli: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for stimulus in stimuli:
        name = str(stimulus.get("name", "unknown"))
        counts[name] = counts.get(name, 0) + 1
    return dict(sorted(counts.items()))


def load_stage_03_payload() -> tuple[dict[str, Any] | None, Path | None]:
    for path in STAGE_03_PATHS:
        if not path.exists():
            continue
        try:
            with path.open("rb") as handle:
                payload = pickle.load(handle)
        except (pickle.PickleError, OSError, EOFError) as exc:
            print(f"WARNING: could not load {path.relative_to(ROOT)} for unit signal traces: {exc}")
            continue
        if isinstance(payload, dict) and isinstance(payload.get("analysis_matrices"), dict):
            return payload, path
    return None, None


def same_intish(left: Any, right: Any) -> bool:
    left_int = to_int_or_none(left)
    right_int = to_int_or_none(right)
    if left_int is not None and right_int is not None:
        return left_int == right_int
    return str(left) == str(right)


def read_signal_presentations() -> pd.DataFrame:
    if not STIMULUS_MAP_PATH.exists():
        return pd.DataFrame()
    header = pd.read_csv(STIMULUS_MAP_PATH, nrows=0)
    columns = list(header.columns)
    wanted = [
        "stimulus_name",
        "stimulus_condition_id",
        "template_frame",
        "start_time",
        "stop_time",
        "duration",
    ]
    usecols = [column for column in wanted if column in columns]
    if len(usecols) < 4:
        return pd.DataFrame()
    presentations = pd.read_csv(STIMULUS_MAP_PATH, usecols=usecols, low_memory=False)
    presentations = presentations[presentations.get("stimulus_name", pd.Series(dtype=str)).notna()].copy()
    presentations = presentations[~presentations["stimulus_name"].astype(str).str.lower().eq("spontaneous")]
    for column in ["start_time", "stop_time", "duration", "template_frame", "stimulus_condition_id"]:
        if column in presentations.columns:
            presentations[column] = pd.to_numeric(presentations[column], errors="coerce")
    return presentations.sort_values([column for column in ["stimulus_name", "start_time"] if column in presentations.columns], kind="mergesort")


def find_signal_presentation(stimulus: dict[str, Any], presentations: pd.DataFrame) -> pd.Series | None:
    if presentations.empty:
        return None
    name = str(stimulus.get("name", ""))
    matches = presentations[presentations["stimulus_name"].astype(str) == name]
    if matches.empty:
        return None

    condition_id = stimulus.get("conditionId")
    if condition_id is not None and "stimulus_condition_id" in matches.columns:
        condition_matches = matches[matches["stimulus_condition_id"].map(lambda value: same_intish(value, condition_id))]
        if not condition_matches.empty:
            matches = condition_matches

    template_frame = stimulus.get("templateFrame")
    if template_frame is not None and "template_frame" in matches.columns:
        frame_matches = matches[matches["template_frame"].map(lambda value: same_intish(value, template_frame))]
        if not frame_matches.empty:
            matches = frame_matches

    matches = matches.dropna(subset=["start_time", "stop_time"])
    if matches.empty:
        return None
    return matches.iloc[0]


def coerce_rate_matrix(matrix_data: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, list[str]] | None:
    rates = matrix_data.get("firing_rates_smoothed")
    if rates is None:
        rates = matrix_data.get("firing_rates")
    time_centers = matrix_data.get("time_centers")
    unit_ids = matrix_data.get("unit_ids")
    if rates is None or time_centers is None or unit_ids is None:
        return None

    rate_matrix = np.asarray(rates, dtype=float)
    time_values = np.asarray(time_centers, dtype=float).reshape(-1)
    unit_id_values = [str(unit_id) for unit_id in list(unit_ids)]
    if rate_matrix.ndim != 2 or time_values.size == 0 or not unit_id_values:
        return None
    if rate_matrix.shape[0] != time_values.size and rate_matrix.shape[1] == time_values.size:
        rate_matrix = rate_matrix.T
    if rate_matrix.shape[0] != time_values.size:
        return None
    column_count = min(rate_matrix.shape[1], len(unit_id_values))
    if column_count == 0:
        return None
    return rate_matrix[:, :column_count], time_values, unit_id_values[:column_count]


def interpolate_trace_segment(rate_matrix: np.ndarray, time_values: np.ndarray, start_time: float, stop_time: float, target_samples: int) -> np.ndarray | None:
    duration = max(stop_time - start_time, 1 / 30)
    target_times = np.linspace(start_time, start_time + duration, target_samples)
    mask = (time_values >= start_time) & (time_values <= start_time + duration)
    source_indices = np.flatnonzero(mask)
    if source_indices.size < 2:
        center_time = start_time + duration / 2
        center_index = int(np.searchsorted(time_values, center_time))
        low_index = max(0, center_index - 4)
        high_index = min(len(time_values), center_index + 5)
        source_indices = np.arange(low_index, high_index)
    if source_indices.size == 0:
        return None

    source_times = time_values[source_indices]
    source_matrix = rate_matrix[source_indices]
    valid_order = np.argsort(source_times)
    source_times = source_times[valid_order]
    source_matrix = source_matrix[valid_order]
    if source_times.size == 1:
        return np.repeat(source_matrix[:1], target_samples, axis=0)
    interpolated = np.empty((target_samples, source_matrix.shape[1]), dtype=float)
    for column_index in range(source_matrix.shape[1]):
        interpolated[:, column_index] = np.interp(target_times, source_times, source_matrix[:, column_index])
    return interpolated


def build_unit_metadata(brain_units: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(unit.get("id")): unit for unit in brain_units if unit.get("id") is not None}


def build_unit_signal_traces(
    stimuli: list[dict[str, Any]],
    brain_units: list[dict[str, Any]],
    max_units_per_region: int = 32,
    max_samples_per_trace: int = 72,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload, payload_path = load_stage_03_payload()
    metadata = {
        "source": relative_to_root(payload_path),
        "traceCount": 0,
        "unitSeriesCount": 0,
        "sampleRateHz": None,
        "maxUnitsPerRegion": max_units_per_region,
        "maxSamplesPerTrace": max_samples_per_trace,
    }
    if payload is None:
        return [], metadata

    analysis_matrices = payload.get("analysis_matrices", {})
    if not isinstance(analysis_matrices, dict):
        return [], metadata
    presentations = read_signal_presentations()
    if presentations.empty:
        return [], metadata

    unit_metadata = build_unit_metadata(brain_units)
    if not unit_metadata:
        return [], metadata

    prepared_regions: dict[str, tuple[np.ndarray, np.ndarray, list[str]]] = {}
    for region, matrix_data in analysis_matrices.items():
        if not isinstance(matrix_data, dict):
            continue
        coerced = coerce_rate_matrix(matrix_data)
        if coerced is not None:
            prepared_regions[str(region)] = coerced

    traces: list[dict[str, Any]] = []
    for stimulus in stimuli:
        presentation = find_signal_presentation(stimulus, presentations)
        if presentation is None:
            continue
        start_time = numeric_or_none(presentation.get("start_time"))
        stop_time = numeric_or_none(presentation.get("stop_time"))
        if start_time is None or stop_time is None or stop_time <= start_time:
            continue

        duration_seconds = max(stop_time - start_time, 1 / 30)
        time_values = np.linspace(0, duration_seconds, max_samples_per_trace)
        trace_units: list[dict[str, Any]] = []
        for region, (rate_matrix, time_centers, unit_ids) in prepared_regions.items():
            segment = interpolate_trace_segment(rate_matrix, time_centers, start_time, stop_time, max_samples_per_trace)
            if segment is None:
                continue
            candidate_indices = [column_index for column_index, unit_id in enumerate(unit_ids) if unit_id in unit_metadata]
            if not candidate_indices:
                continue
            candidate_segment = segment[:, candidate_indices]
            candidate_scores = np.nanmean(candidate_segment, axis=0)
            ranked = np.argsort(np.nan_to_num(candidate_scores, nan=-np.inf))[::-1][:max_units_per_region]
            for rank_index in ranked:
                column_index = candidate_indices[int(rank_index)]
                unit_id = unit_ids[column_index]
                unit = unit_metadata[unit_id]
                values = np.nan_to_num(segment[:, column_index], nan=0.0, posinf=0.0, neginf=0.0)
                trace_units.append(
                    {
                        "unitId": unit_id,
                        "region": str(unit.get("region", region) or region),
                        "label": unit_id[-9:] if len(unit_id) > 9 else unit_id,
                        "values": [round(float(value), 4) for value in values],
                        "meanRate": round(float(np.mean(values)), 4),
                        "peakRate": round(float(np.max(values)), 4),
                        "source": region,
                    }
                )
        if not trace_units:
            continue
        trace_units = sorted(trace_units, key=lambda unit: float(unit.get("peakRate") or 0), reverse=True)
        traces.append(
            {
                "id": f"trace:{stimulus.get('id')}",
                "stimulusId": str(stimulus.get("id")),
                "stimulusName": str(stimulus.get("name", "stimulus")),
                "conditionId": finite_or_none(stimulus.get("conditionId")),
                "templateFrame": finite_or_none(stimulus.get("templateFrame")),
                "durationSeconds": round(float(duration_seconds), 4),
                "sampleRateHz": round(float((max_samples_per_trace - 1) / duration_seconds), 4),
                "timeValues": [round(float(value), 4) for value in time_values],
                "units": trace_units,
            }
        )

    metadata["traceCount"] = len(traces)
    metadata["unitSeriesCount"] = int(sum(len(trace["units"]) for trace in traces))
    metadata["sampleRateHz"] = finite_or_none(np.mean([trace["sampleRateHz"] for trace in traces])) if traces else None
    return traces, metadata


def build_decoding_schema(region_summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    schemas = []
    for row in region_summary:
        policy = row["policy"]
        dims = []
        for index, target in enumerate(row.get("targetCols", [])):
            is_circular = policy == "circular"
            dims.append(
                {
                    "id": target,
                    "label": target.replace("_", " "),
                    "min": -1 if is_circular else -2,
                    "max": 1 if is_circular else 2,
                    "defaultValue": 0.35 if index == 0 else 0,
                }
            )
        schemas.append({"region": row["region"], "policy": policy, "dimensions": dims})
    return schemas


def read_csv_records(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    df = pd.read_csv(path, low_memory=False)
    if limit is not None:
        df = df.head(limit)
    return [finite_or_none(row.to_dict()) for _, row in df.iterrows()]


def count_csv_rows(path: Path) -> int:
    if not path.exists():
        return 0
    return int(len(pd.read_csv(path, usecols=[0], low_memory=False)))


def condition_label(column: str) -> str:
    return column.split("__", 1)[-1].replace("_", " ")


def fallback_condition_range(column: str, mean: float, std: float) -> tuple[float, float]:
    if column.endswith("__sin_theta") or column.endswith("__cos_theta"):
        return -1.0, 1.0
    span = 2.0 * std if math.isfinite(std) and std > 0 else 1.0
    lower = mean - span
    upper = mean + span
    if not math.isfinite(lower) or not math.isfinite(upper) or lower == upper:
        lower, upper = -2.0, 2.0
    return float(lower), float(upper)


def estimate_condition_ranges(config: dict[str, Any], means: list[float], stds: list[float]) -> dict[str, dict[str, float]]:
    condition_columns = [str(column) for column in config.get("condition_columns", [])]
    ranges = {
        column: dict(zip(["min", "max"], fallback_condition_range(column, float(means[index]), float(stds[index]))))
        for index, column in enumerate(condition_columns)
    }
    if not TOPOLOGICAL_COORDS_PATH.exists():
        return ranges

    try:
        header = pd.read_csv(TOPOLOGICAL_COORDS_PATH, nrows=0)
        region_col = choose_column(list(header.columns), ["region", "ecephys_structure_acronym"])
        if region_col is None:
            return ranges
        raw_columns = sorted(
            {
                str(raw_col)
                for entry in config.get("region_build_info", [])
                for raw_col in entry.get("raw_columns", [])
                if str(raw_col) in header.columns
            }
        )
        if not raw_columns:
            return ranges
        coord_df = pd.read_csv(TOPOLOGICAL_COORDS_PATH, usecols=[region_col, *raw_columns], low_memory=False)
    except Exception as exc:
        print(f"warning: could not estimate decoding condition ranges from coordinates: {exc}")
        return ranges

    for entry in config.get("region_build_info", []):
        region = str(entry.get("region", ""))
        policy = str(entry.get("policy", ""))
        raw_cols = [str(col) for col in entry.get("raw_columns", [])]
        feature_cols = [str(col) for col in entry.get("feature_columns", [])]
        region_df = coord_df[coord_df[region_col].astype(str) == region]
        if region_df.empty:
            continue
        if policy == "circular" and raw_cols and feature_cols:
            raw_col = raw_cols[0]
            if raw_col not in region_df.columns:
                continue
            theta = pd.to_numeric(region_df[raw_col], errors="coerce").dropna().to_numpy(dtype=float)
            if theta.size == 0:
                continue
            if entry.get("circular_scale") == "normalised":
                theta = theta * 2.0 * np.pi
            values_by_feature = {
                feature_cols[0]: np.sin(theta),
                feature_cols[1]: np.cos(theta) if len(feature_cols) > 1 else np.array([], dtype=float),
            }
            for feature_col, values in values_by_feature.items():
                values = values[np.isfinite(values)]
                if values.size:
                    ranges[feature_col] = {"min": float(np.quantile(values, 0.02)), "max": float(np.quantile(values, 0.98))}
        else:
            for raw_col, feature_col in zip(raw_cols, feature_cols):
                if raw_col not in region_df.columns:
                    continue
                values = pd.to_numeric(region_df[raw_col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
                if not values.empty:
                    ranges[feature_col] = {"min": float(values.quantile(0.02)), "max": float(values.quantile(0.98))}

    for column in condition_columns:
        current = ranges[column]
        if column.endswith("__sin_theta") or column.endswith("__cos_theta"):
            current["min"] = max(-1.0, float(current["min"]))
            current["max"] = min(1.0, float(current["max"]))
        if current["min"] == current["max"]:
            current["min"], current["max"] = fallback_condition_range(column, means[condition_columns.index(column)], stds[condition_columns.index(column)])
    return ranges


def build_condition_groups(config: dict[str, Any]) -> list[dict[str, Any]]:
    condition_columns = [str(column) for column in config.get("condition_columns", [])]
    condition_mean = [float(value) for value in config.get("condition_mean", [])]
    condition_std = [float(value) for value in config.get("condition_std", [])]
    ranges = estimate_condition_ranges(config, condition_mean, condition_std)
    schema_by_name = {str(entry.get("name")): entry for entry in config.get("condition_schema", [])}
    dimensions_by_region: dict[str, list[dict[str, Any]]] = {}

    for index, column in enumerate(condition_columns):
        entry = schema_by_name.get(column, {})
        region = str(entry.get("region") or column.split("__", 1)[0])
        policy = str(entry.get("policy") or config.get("region_policy", {}).get(region, "unknown"))
        condition_range = ranges.get(column, {})
        dimensions_by_region.setdefault(region, []).append(
            {
                "id": column,
                "label": condition_label(column),
                "region": region,
                "policy": policy,
                "min": finite_or_none(condition_range.get("min")),
                "max": finite_or_none(condition_range.get("max")),
                "defaultValue": finite_or_none(condition_mean[index]),
                "mean": finite_or_none(condition_mean[index]),
                "std": finite_or_none(condition_std[index]),
            }
        )

    region_order = [str(region) for region in config.get("region_order", [])]
    for region in dimensions_by_region:
        if region not in region_order:
            region_order.append(region)
    return [
        {
            "region": region,
            "policy": str(config.get("region_policy", {}).get(region, dimensions_by_region[region][0].get("policy", "unknown"))),
            "dimensions": dimensions_by_region[region],
        }
        for region in region_order
        if region in dimensions_by_region
    ]


def copy_decoding_artifact(category: str, source: Path, label: str, public_dir: Path = STAGE10A_PUBLIC_DIR) -> dict[str, Any] | None:
    if not source.exists() or not source.is_file():
        return None
    destination = public_dir / category / source.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists() or destination.stat().st_size != source.stat().st_size:
        shutil.copy2(source, destination)
    return {
        "id": f"{category}:{source.stem}",
        "category": category,
        "label": label,
        "url": public_url_for_path(destination),
        "sourcePath": relative_to_root(source),
        "publicPath": destination.relative_to(SITE_PUBLIC_DIR).as_posix(),
    }


def build_decoding_artifacts() -> list[dict[str, Any]]:
    specs = [
        ("generated", STAGE10A_OUTPUT_DIR / "generated_samples" / "example_val_sample_00000_prior_mean.png", "Validation sample - prior mean"),
        ("generated", STAGE10A_OUTPUT_DIR / "generated_samples" / "smoke_prior_generation.png", "Smoke prior generation"),
        ("generated", STAGE10A_OUTPUT_DIR / "generated_samples" / "smoke_posterior_reconstruction.png", "Smoke posterior reconstruction"),
        ("reconstruction", STAGE10A_OUTPUT_DIR / "reconstructions" / "natural_movie_vae_grid.png", "Natural movie grid"),
        ("reconstruction", STAGE10A_OUTPUT_DIR / "reconstructions" / "natural_scenes_vae_grid.png", "Natural scenes grid"),
        ("reconstruction", STAGE10A_OUTPUT_DIR / "reconstructions" / "parametric_vae_grid.png", "Parametric stimuli grid"),
        ("reconstruction", STAGE10A_OUTPUT_DIR / "reconstructions" / "smoke_vae_grid.png", "Smoke validation grid"),
        ("training", STAGE10A_OUTPUT_DIR / "loss_curves.png", "Training loss curves"),
    ]
    artifacts = []
    for category, source, label in specs:
        artifact = copy_decoding_artifact(category, source, label)
        if artifact is not None:
            artifacts.append(artifact)
    return artifacts


def build_stage10b_decoding_artifacts() -> list[dict[str, Any]]:
    specs = [
        ("generated", STAGE10B_OUTPUT_DIR / "generated_samples" / "example_val_sample_00000_latent_diffusion.png", "Validation sample - latent diffusion"),
        ("generated", STAGE10B_OUTPUT_DIR / "generated_samples" / "smoke_stage10a_latent_decode.png", "Smoke latent decode"),
        ("reconstruction", STAGE10B_OUTPUT_DIR / "reconstructions" / "latent_diffusion_grid.png", "Latent diffusion grid"),
        ("training", STAGE10B_OUTPUT_DIR / "diffusion_loss_curves.png", "Diffusion loss curves"),
    ]
    artifacts = []
    for category, source, label in specs:
        artifact = copy_decoding_artifact(category, source, label, public_dir=STAGE10B_PUBLIC_DIR)
        if artifact is not None:
            artifacts.append(artifact)
    return artifacts


def resolve_repo_path(value: Any, default: Path) -> Path:
    if value is None:
        return default
    path = Path(str(value).replace("\\", "/"))
    if path.is_absolute():
        return path
    return ROOT / path


def add_stage_comparison_deltas(rows: list[dict[str, Any]], model_prefix: str) -> list[dict[str, Any]]:
    psnr_key = f"psnr_{model_prefix}"
    mse_key = f"mse_{model_prefix}"
    mae_key = f"mae_{model_prefix}"
    for row in rows:
        if row.get(psnr_key) is not None and row.get("psnr_stage10") is not None:
            row["delta_psnr"] = float(row[psnr_key]) - float(row["psnr_stage10"])
        if row.get(mse_key) is not None and row.get("mse_stage10") is not None:
            row["delta_mse"] = float(row[mse_key]) - float(row["mse_stage10"])
        if row.get(mae_key) is not None and row.get("mae_stage10") is not None:
            row["delta_mae"] = float(row[mae_key]) - float(row["mae_stage10"])
    return rows


def build_stage10b_decoding_model_metadata() -> dict[str, Any] | None:
    if not STAGE10B_CONFIG_PATH.exists() and not STAGE10B_CHECKPOINT_PATH.exists():
        return None

    warnings: list[str] = []
    config_exists = STAGE10B_CONFIG_PATH.exists()
    checkpoint_exists = STAGE10B_CHECKPOINT_PATH.exists()
    if not config_exists:
        warnings.append(f"Missing Stage 10b config: {relative_to_root(STAGE10B_CONFIG_PATH)}")
        return None

    stage10b_config = json.loads(STAGE10B_CONFIG_PATH.read_text(encoding="utf-8"))
    stage10a_config_path = resolve_repo_path(stage10b_config.get("stage10a_config"), STAGE10A_CONFIG_PATH)
    stage10a_checkpoint_path = resolve_repo_path(stage10b_config.get("stage10a_checkpoint"), STAGE10A_CHECKPOINT_PATH)
    if not stage10a_config_path.exists():
        warnings.append(f"Missing Stage 10a config needed for 10b conditions: {relative_to_root(stage10a_config_path)}")
        return None

    stage10a_config = json.loads(stage10a_config_path.read_text(encoding="utf-8"))
    condition_columns = [str(column) for column in stage10a_config.get("condition_columns", [])]
    condition_mean = [float(value) for value in stage10a_config.get("condition_mean", [])]
    condition_std = [float(value) for value in stage10a_config.get("condition_std", [])]
    training_history = read_csv_records(STAGE10B_DIFFUSION_METRICS_PATH)
    metric_summary = read_csv_records(STAGE10B_VALIDATION_SUMMARY_PATH)
    sample_metrics = read_csv_records(STAGE10B_SAMPLE_METRICS_PATH, limit=100)
    comparison = add_stage_comparison_deltas(read_csv_records(STAGE10B_COMPARISON_PATH), "stage10b")
    artifacts = build_stage10b_decoding_artifacts()

    if bool(stage10b_config.get("run_smoke_training")) and bool(stage10b_config.get("run_full_training")):
        warnings.append("Stage 10b config records smoke and full training as enabled; the exported checkpoint and diffusion metrics are used.")

    return {
        "experimentName": str(stage10b_config.get("experiment_name", STAGE10B_EXPERIMENT_NAME)),
        "stage": str(stage10b_config.get("stage", "10b_decoding_latent_diffusion")),
        "modelType": "coordinate_conditioned_latent_diffusion_prior",
        "conditionColumns": condition_columns,
        "conditionGroups": build_condition_groups(stage10a_config),
        "conditionMean": condition_mean,
        "conditionStd": condition_std,
        "defaultCoordinates": {column: condition_mean[index] for index, column in enumerate(condition_columns)},
        "artifacts": artifacts,
        "metricSummary": metric_summary,
        "trainingHistory": training_history,
        "sampleMetrics": sample_metrics,
        "comparison": comparison,
        "warnings": warnings,
        "datasetMetadata": {
            "experimentName": str(stage10b_config.get("experiment_name", STAGE10B_EXPERIMENT_NAME)),
            "modelDir": relative_to_root(STAGE10B_MODEL_DIR),
            "outputDir": relative_to_root(STAGE10B_OUTPUT_DIR),
            "checkpointPath": relative_to_root(STAGE10B_CHECKPOINT_PATH),
            "checkpointExists": checkpoint_exists,
            "configExists": config_exists,
            "metricSummaryCount": count_csv_rows(STAGE10B_VALIDATION_SUMMARY_PATH),
            "sampleMetricCount": count_csv_rows(STAGE10B_SAMPLE_METRICS_PATH),
            "artifactCount": len(artifacts),
            "conditionDim": int(stage10b_config.get("condition_dim", len(condition_columns))),
            "stage": str(stage10b_config.get("stage", "10b_decoding_latent_diffusion")),
            "decoderCheckpointPath": relative_to_root(stage10a_checkpoint_path),
            "decoderConfigPath": relative_to_root(stage10a_config_path),
        },
    }


def build_decoding_model_metadata() -> dict[str, Any]:
    stage10b_metadata = build_stage10b_decoding_model_metadata()
    if stage10b_metadata is not None:
        return stage10b_metadata

    config_exists = STAGE10A_CONFIG_PATH.exists()
    checkpoint_exists = STAGE10A_CHECKPOINT_PATH.exists()
    warnings: list[str] = []
    if not config_exists:
        warnings.append(f"Missing Stage 10a config: {relative_to_root(STAGE10A_CONFIG_PATH)}")
        return {
            "experimentName": STAGE10A_EXPERIMENT_NAME,
            "stage": "10a_decoding_conditional_vae",
            "modelType": "coordinate_conditioned_vae_residual_film",
            "conditionColumns": [],
            "conditionGroups": [],
            "conditionMean": [],
            "conditionStd": [],
            "defaultCoordinates": {},
            "artifacts": build_decoding_artifacts(),
            "metricSummary": read_csv_records(STAGE10A_VALIDATION_SUMMARY_PATH),
            "trainingHistory": read_csv_records(STAGE10A_DECODING_METRICS_PATH),
            "sampleMetrics": read_csv_records(STAGE10A_SAMPLE_METRICS_PATH, limit=100),
            "comparison": read_csv_records(STAGE10A_COMPARISON_PATH),
            "warnings": warnings,
            "datasetMetadata": {
                "experimentName": STAGE10A_EXPERIMENT_NAME,
                "modelDir": relative_to_root(STAGE10A_MODEL_DIR),
                "outputDir": relative_to_root(STAGE10A_OUTPUT_DIR),
                "checkpointPath": relative_to_root(STAGE10A_CHECKPOINT_PATH),
                "checkpointExists": checkpoint_exists,
                "configExists": config_exists,
                "metricSummaryCount": count_csv_rows(STAGE10A_VALIDATION_SUMMARY_PATH),
                "sampleMetricCount": count_csv_rows(STAGE10A_SAMPLE_METRICS_PATH),
                "artifactCount": 0,
                "conditionDim": 0,
                "stage": "10a_decoding_conditional_vae",
            },
        }

    config = json.loads(STAGE10A_CONFIG_PATH.read_text(encoding="utf-8"))
    condition_columns = [str(column) for column in config.get("condition_columns", [])]
    condition_mean = [float(value) for value in config.get("condition_mean", [])]
    condition_std = [float(value) for value in config.get("condition_std", [])]
    training_history = read_csv_records(STAGE10A_DECODING_METRICS_PATH)
    metric_summary = read_csv_records(STAGE10A_VALIDATION_SUMMARY_PATH)
    sample_metrics = read_csv_records(STAGE10A_SAMPLE_METRICS_PATH, limit=100)
    comparison = read_csv_records(STAGE10A_COMPARISON_PATH)
    artifacts = build_decoding_artifacts()

    epochs = [int(row.get("epoch") or 0) for row in training_history if row.get("epoch") is not None]
    max_epoch = max(epochs) if epochs else 0
    configured_epochs = int(config.get("num_epochs") or 0)
    if not bool(config.get("run_full_training")) and max_epoch > max(configured_epochs, 1):
        warnings.append(
            "Config records a smoke setting, but decoding_metrics.csv contains {} epochs. The site is showing the saved trained outputs.".format(max_epoch)
        )

    architecture = dict(config.get("architecture", {}))
    metadata = {
        "experimentName": str(config.get("experiment_name", STAGE10A_EXPERIMENT_NAME)),
        "stage": str(config.get("stage", "10a_decoding_conditional_vae")),
        "modelType": str(architecture.get("model_type", "coordinate_conditioned_vae_residual_film")),
        "conditionColumns": condition_columns,
        "conditionGroups": build_condition_groups(config),
        "conditionMean": condition_mean,
        "conditionStd": condition_std,
        "defaultCoordinates": {column: condition_mean[index] for index, column in enumerate(condition_columns)},
        "artifacts": artifacts,
        "metricSummary": metric_summary,
        "trainingHistory": training_history,
        "sampleMetrics": sample_metrics,
        "comparison": comparison,
        "warnings": warnings,
        "datasetMetadata": {
            "experimentName": str(config.get("experiment_name", STAGE10A_EXPERIMENT_NAME)),
            "modelDir": relative_to_root(STAGE10A_MODEL_DIR),
            "outputDir": relative_to_root(STAGE10A_OUTPUT_DIR),
            "checkpointPath": relative_to_root(STAGE10A_CHECKPOINT_PATH),
            "checkpointExists": checkpoint_exists,
            "configExists": config_exists,
            "metricSummaryCount": count_csv_rows(STAGE10A_VALIDATION_SUMMARY_PATH),
            "sampleMetricCount": count_csv_rows(STAGE10A_SAMPLE_METRICS_PATH),
            "artifactCount": len(artifacts),
            "conditionDim": int(config.get("condition_dim", len(condition_columns))),
            "stage": str(config.get("stage", "10a_decoding_conditional_vae")),
        },
    }
    return metadata


def relative_to_root(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def has_prediction_files(path: Path) -> bool:
    return path.exists() and any(path.glob("predictions_*.csv"))


def choose_encoding_source() -> dict[str, Any]:
    fine_tune_complete = (
        (FINETUNE_ENCODING_MODEL_DIR / "region_target_summary.csv").exists()
        and (FINETUNE_ENCODING_MODEL_DIR / "encoding_metrics.csv").exists()
        and has_prediction_files(FINETUNE_ENCODING_PRED_DIR)
    )
    if fine_tune_complete:
        return {
            "id": FINETUNE_EXPERIMENT_NAME,
            "label": "Fine-tuned ResNet18 layer4",
            "kind": "experiment",
            "modelDir": FINETUNE_ENCODING_MODEL_DIR,
            "predictionDir": FINETUNE_ENCODING_PRED_DIR,
            "customPredictionDir": FINETUNE_CUSTOM_PRED_DIR,
            "targetSummaryPath": FINETUNE_ENCODING_MODEL_DIR / "region_target_summary.csv",
            "metricsPath": FINETUNE_ENCODING_MODEL_DIR / "encoding_metrics.csv",
            "preferredExperimentAvailable": True,
        }
    return {
        "id": "stage09_frozen_cnn",
        "label": "Stage 09 frozen CNN baseline",
        "kind": "baseline",
        "modelDir": BASELINE_ENCODING_MODEL_DIR,
        "predictionDir": BASELINE_ENCODING_PRED_DIR,
        "customPredictionDir": BASELINE_CUSTOM_PRED_DIR,
        "targetSummaryPath": TARGET_SUMMARY_PATH,
        "metricsPath": ENCODING_METRICS_PATH,
        "preferredExperimentAvailable": False,
    }


def sample_evenly_df(df: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    if len(df) <= max_rows:
        return df.copy()
    indices = np.linspace(0, len(df) - 1, max_rows, dtype=int)
    return df.iloc[indices].copy()


def numeric_or_none(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return numeric


def row_value(row: pd.Series, key: str) -> Any:
    if key not in row.index:
        return None
    return finite_or_none(row.get(key))


def image_url_from_prediction_row(row: pd.Series) -> tuple[str | None, str | None]:
    name = str(row.get("stimulus_name", "") or "")
    condition = row.get("stimulus_condition_id") if "stimulus_condition_id" in row.index else None
    template_frame = row.get("template_frame") if "template_frame" in row.index else row.get("frame_id") if "frame_id" in row.index else None
    rendered_path = row.get("rendered_image_path") if "rendered_image_path" in row.index else row.get("image_path") if "image_path" in row.index else None
    asset_path = infer_stimulus_asset(name, condition, template_frame, rendered_path)
    if not asset_path and rendered_path is not None:
                asset_path = path_from_value(rendered_path)
    if not asset_path:
        return None, None
    copied = copy_stimulus_asset(asset_path)
    if not copied:
        return None, relative_to_root(asset_path)
    return copied[0], copied[1]


def prediction_coordinate_pairs(row: pd.Series) -> list[dict[str, Any]]:
    coordinates = []
    for true_col in row.index:
        if not str(true_col).startswith("true_"):
            continue
        coord_id = str(true_col).removeprefix("true_")
        pred_col = f"pred_{coord_id}"
        true_value = numeric_or_none(row.get(true_col))
        pred_value = numeric_or_none(row.get(pred_col)) if pred_col in row.index else None
        error = abs(pred_value - true_value) if pred_value is not None and true_value is not None else None
        coordinates.append(
            {
                "id": coord_id,
                "label": coord_id.replace("_", " "),
                "trueValue": true_value,
                "predValue": pred_value,
                "error": error,
            }
        )
    return coordinates


def build_encoding_prediction_samples(
    source: dict[str, Any],
    policy_by_region: dict[str, str],
    max_per_region: int = 36,
) -> list[dict[str, Any]]:
    pred_dir = Path(source["predictionDir"])
    if not pred_dir.exists():
        return []
    rows = []
    for path in sorted(pred_dir.glob("predictions_*.csv")):
        df = pd.read_csv(path, low_memory=False)
        if df.empty:
            continue
        sort_cols = [col for col in ["timestamp_s", "time_idx", "frame_id"] if col in df.columns]
        if sort_cols:
            df = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
        sampled = sample_evenly_df(df, max_per_region)
        fallback_region = path.stem.removeprefix("predictions_")
        for sample_index, row in sampled.reset_index(drop=True).iterrows():
            region = str(row.get("region", fallback_region) or fallback_region)
            image_url, public_path = image_url_from_prediction_row(row)
            rows.append(
                {
                    "id": f"{source['id']}:{region}:{sample_index}",
                    "source": source["id"],
                    "sourceLabel": source["label"],
                    "region": region,
                    "policy": policy_by_region.get(region, "unknown"),
                    "stimulusName": row_value(row, "stimulus_name"),
                    "stimulusId": row_value(row, "stimulus_id"),
                    "stimulusConditionId": row_value(row, "stimulus_condition_id"),
                    "inputModality": row_value(row, "input_modality"),
                    "frameId": row_value(row, "frame_id"),
                    "templateFrame": row_value(row, "template_frame"),
                    "repeatIndex": row_value(row, "repeat_index"),
                    "timestampS": row_value(row, "timestamp_s"),
                    "imageUrl": image_url,
                    "publicImagePath": public_path,
                    "coordinates": prediction_coordinate_pairs(row),
                }
            )
    return rows


def custom_prediction_coordinate_values(row: pd.Series) -> list[dict[str, Any]]:
    coordinates = []
    excluded = {"pred_theta_rad", "pred_theta_deg", "pred_theta_norm"}
    for column in row.index:
        column_text = str(column)
        if not column_text.startswith("pred_") or column_text in excluded:
            continue
        value = numeric_or_none(row.get(column))
        if value is None:
            continue
        coord_id = column_text.removeprefix("pred_")
        coordinates.append({"id": coord_id, "label": coord_id.replace("_", " "), "value": value})
    return coordinates


def build_encoding_custom_predictions(source: dict[str, Any]) -> list[dict[str, Any]]:
    custom_dir = Path(source["customPredictionDir"])
    if not custom_dir.exists():
        return []
    files = sorted(custom_dir.glob("prediction_*.csv")) + sorted(custom_dir.glob("batch_predictions_*.csv"))
    rows = []
    for path in files:
        df = pd.read_csv(path, low_memory=False)
        if df.empty:
            continue
        for row_index, row in df.reset_index(drop=True).iterrows():
            image_path = path_from_value(row.get("image_path")) if "image_path" in row.index else None
            image_url, public_path = image_url_from_prediction_row(row)
            rows.append(
                {
                    "id": f"{source['id']}:{path.stem}:{row_index}",
                    "source": source["id"],
                    "sourceLabel": source["label"],
                    "imageName": image_path.name if image_path else path.stem,
                    "imagePath": relative_to_root(image_path),
                    "imageUrl": image_url,
                    "publicImagePath": public_path,
                    "region": str(row.get("region", "Other") or "Other"),
                    "policy": str(row.get("policy", "unknown") or "unknown"),
                    "reliability": finite_or_none(row.get("reliability")),
                    "validationMeanR2": numeric_or_none(row.get("validation_mean_r2")),
                    "validationMeanPearson": numeric_or_none(row.get("validation_mean_pearson")),
                    "coordinates": custom_prediction_coordinate_values(row),
                    "circular": {
                        "thetaRad": numeric_or_none(row.get("pred_theta_rad")),
                        "thetaDeg": numeric_or_none(row.get("pred_theta_deg")),
                        "thetaNorm": numeric_or_none(row.get("pred_theta_norm")),
                        "radius": numeric_or_none(row.get("circular_radius")),
                    },
                }
            )
    return rows


def build_manifest(dataset_metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "generatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "project": "Topology of Mind",
        "dataVersion": "stage09-static-export-v1",
        "assets": {
            "regions": "/data/region_summary.json",
            "encoding": "/data/encoding_summary.json",
            "pointClouds": "/data/home_point_clouds.json",
            "units": "/data/brain_units.json",
            "probeTracks": "/data/probe_tracks.json",
            "stimuli": "/data/stimuli.json",
            "unitSignalTraces": "/data/unit_signal_traces.json",
            "stimulusAssets": "/stimulus_frames",
            "brainModel": ALLEN_CCF_MODEL_PUBLIC_PATH,
            "topology": "/data/topology_samples.json",
            "decoding": "/data/decoding_schema.json",
            "decodingModel": "/data/decoding_model.json",
            "encodingPredictions": "/data/encoding_predictions.json",
            "encodingCustomPredictions": "/data/encoding_custom_predictions.json",
        },
        "api": {
            "mode": "local-demo",
            "baseUrl": None,
            "endpoints": {
                "health": "/api/health",
                "encoding": "/api/encoding",
                "decoding": "/api/decoding",
            },
        },
        "dataset": dataset_metadata,
    }


def main() -> None:
    print(f"Exporting site data from {ROOT}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    encoding_source = choose_encoding_source()
    print(f"Encoding source: {encoding_source['label']} ({relative_to_root(Path(encoding_source['modelDir']))})")
    region_summary = read_region_summary(Path(encoding_source["targetSummaryPath"]))
    encoding_summary = read_encoding_summary(Path(encoding_source["metricsPath"]))
    policy_by_region = {row["region"]: row["policy"] for row in region_summary}
    encoding_predictions = build_encoding_prediction_samples(encoding_source, policy_by_region)
    encoding_custom_predictions = build_encoding_custom_predictions(encoding_source)
    point_clouds = build_home_point_clouds()
    topology_samples = build_topology_samples(region_summary)
    brain_units, unit_counts = build_brain_units()
    probe_tracks, probe_counts = build_probe_tracks()
    stimuli, stimulus_asset_counts = build_stimuli()
    unit_signal_traces, signal_counts = build_unit_signal_traces(stimuli, brain_units)
    decoding_schema = build_decoding_schema(region_summary)
    decoding_model = build_decoding_model_metadata()
    dataset_metadata = {
        "source": "allen-cache-static-export",
        "isDemo": False,
        "units": unit_counts,
        "probeTracks": probe_counts,
        "stimuli": {
            "count": len(stimuli),
            "familyCounts": count_stimulus_families(stimuli),
            "spontaneousExcluded": True,
            "assets": stimulus_asset_counts,
        },
        "signals": signal_counts,
        "brainModel": {
            "source": "Allen Institute CCF 2017 structure meshes",
            "publicPath": ALLEN_CCF_MODEL_PUBLIC_PATH,
            "attribution": "Allen Institute for Brain Science, Allen Mouse Common Coordinate Framework structure meshes.",
            "downloadScript": "scripts/download_allen_ccf_meshes.py",
            "structures": ["grey"],
            "coordinateTransform": load_allen_ccf_normalization(),
        },
        "encoding": {
            "source": encoding_source["id"],
            "label": encoding_source["label"],
            "kind": encoding_source["kind"],
            "modelDir": relative_to_root(Path(encoding_source["modelDir"])),
            "predictionDir": relative_to_root(Path(encoding_source["predictionDir"])),
            "customPredictionDir": relative_to_root(Path(encoding_source["customPredictionDir"])),
            "preferredExperiment": FINETUNE_EXPERIMENT_NAME,
            "preferredExperimentAvailable": encoding_source["preferredExperimentAvailable"],
            "validationSampleCount": len(encoding_predictions),
            "customPredictionCount": len(encoding_custom_predictions),
        },
        "decoding": decoding_model.get("datasetMetadata", {}),
    }

    write_json("site_manifest.json", build_manifest(dataset_metadata))
    write_json("region_summary.json", region_summary)
    write_json("encoding_summary.json", encoding_summary)
    write_json("home_point_clouds.json", point_clouds)
    write_json("topology_samples.json", topology_samples)
    write_json("brain_units.json", brain_units)
    write_json("probe_tracks.json", probe_tracks)
    write_json("stimuli.json", stimuli)
    write_json("unit_signal_traces.json", unit_signal_traces)
    write_json("decoding_schema.json", decoding_schema)
    write_json("decoding_model.json", decoding_model)
    write_json("encoding_predictions.json", encoding_predictions)
    write_json("encoding_custom_predictions.json", encoding_custom_predictions)

    print("Site data export complete.")


if __name__ == "__main__":
    main()