from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any


CONFIG_PATH = Path("config") / "session_config.json"
PROCESSED_DATA_DIR = Path("processed_data")


def save_config(config: dict[str, Any] | None = None, path: str | Path | None = None, **kwargs: Any) -> Path:
    """Save session configuration to config/session_config.json."""
    data: dict[str, Any] = {}
    if config is not None:
        if not isinstance(config, dict):
            raise TypeError("config must be a dict when provided")
        data.update(config)
    data.update(kwargs)

    config_path = Path(path) if path is not None else CONFIG_PATH
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return config_path


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load session configuration from config/session_config.json."""
    config_path = Path(path) if path is not None else CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


class DataManager:
    """Minimal stage pickle manager for the Visual TDA notebooks."""

    _LEGACY_STAGE_PATTERNS = {
        "stage_02": ["02_01_data_loading.pkl", "02_02_session_*_data.pkl"],
        "stage_03": ["03_01_neural_representation.pkl"],
        "stage_04": ["04_01_dimensionality_reduction.pkl", "04_02_point_records.pkl"],
        "stage_05": ["05_01_tda_checkpoint.pkl", "05_02_topology_analysis.pkl"],
        "stage_06": ["06_01_trajectory_checkpoint.pkl"],
        "stage_07": ["07_02_topology_validation.pkl", "07_01_time_resolved_topology.pkl"],
        "stage_08": ["08_intrinsic_coords.pkl"],
    }

    def __init__(
        self,
        processed_dir: str | Path = PROCESSED_DATA_DIR,
        config_path: str | Path = CONFIG_PATH,
    ) -> None:
        self.processed_dir = Path(processed_dir)
        self.config_path = Path(config_path)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def stage_path(self, stage_name: str) -> Path:
        stage = str(stage_name)
        if stage.endswith(".pkl"):
            return self.processed_dir / stage
        return self.processed_dir / f"{stage}.pkl"

    def _candidate_paths(self, stage_name: str) -> list[Path]:
        stage = str(stage_name)
        candidates = [self.stage_path(stage)]
        for pattern in self._LEGACY_STAGE_PATTERNS.get(stage, []):
            matches = sorted(
                self.processed_dir.glob(pattern),
                key=lambda p: p.stat().st_mtime if p.exists() else 0,
                reverse=True,
            )
            candidates.extend(matches)
        seen: set[Path] = set()
        unique = []
        for path in candidates:
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                unique.append(path)
        return unique

    def _existing_path(self, stage_name: str) -> Path | None:
        for path in self._candidate_paths(stage_name):
            if path.exists():
                return path
        return None

    def _check_session_mismatch(self, data: Any, action: str, stage_name: str) -> None:
        if not isinstance(data, dict) or "session_id" not in data:
            return
        try:
            expected = load_config(self.config_path).get("session_id")
        except FileNotFoundError:
            return
        actual = data.get("session_id")
        if expected is not None and actual is not None and int(actual) != int(expected):
            print(
                f"WARNING: {action} {stage_name} has session_id={actual}, "
                f"but config/session_config.json has session_id={expected}."
            )

    def save_stage_data(self, stage_name: str, data: dict[str, Any] | None = None, **kwargs: Any) -> Path:
        payload: dict[str, Any] = {}
        if data is not None:
            if not isinstance(data, dict):
                raise TypeError("data must be a dict when provided")
            payload.update(data)
        payload.update(kwargs)

        self._check_session_mismatch(payload, "saving", stage_name)
        path = self.stage_path(stage_name)
        with open(path, "wb") as f:
            pickle.dump(payload, f)
        print(f"Saved {stage_name} data -> {path}")
        return path

    def load_stage_data(self, stage_name: str) -> Any:
        path = self._existing_path(stage_name)
        if path is None:
            tried = ", ".join(str(p) for p in self._candidate_paths(stage_name))
            raise FileNotFoundError(f"No data found for {stage_name}. Tried: {tried}")
        with open(path, "rb") as f:
            data = pickle.load(f)
        self._check_session_mismatch(data, "loaded", stage_name)
        print(f"Loaded {stage_name} data <- {path}")
        return data

    def check_stage_data(self, stage_name: str) -> bool:
        return self._existing_path(stage_name) is not None

    def list_stages(self) -> list[str]:
        stages = sorted(path.name for path in self.processed_dir.glob("*.pkl"))
        if stages:
            print("Available stage data:")
            for stage in stages:
                print(f"  {stage}")
        else:
            print(f"No stage pickle files found in {self.processed_dir}")
        return stages

    def get_config_value(self, key: str, default: Any = None) -> Any:
        try:
            return load_config(self.config_path).get(key, default)
        except FileNotFoundError:
            return default

    def clear_stage_data(self, stage_name: str | None = None) -> None:
        if stage_name is None:
            paths = list(self.processed_dir.glob("*.pkl"))
        else:
            paths = [path for path in self._candidate_paths(stage_name) if path.exists()]
        for path in paths:
            path.unlink()
            print(f"Deleted {path}")

    save_stage = save_stage_data
    load_stage = load_stage_data
    check_stage = check_stage_data


def save_stage_data(stage_name: str, data: dict[str, Any] | None = None, **kwargs: Any) -> Path:
    return DataManager().save_stage_data(stage_name, data=data, **kwargs)


def load_stage_data(stage_name: str) -> Any:
    return DataManager().load_stage_data(stage_name)


def check_stage_data(stage_name: str) -> bool:
    return DataManager().check_stage_data(stage_name)


save_stage = save_stage_data
load_stage = load_stage_data
check_stage = check_stage_data