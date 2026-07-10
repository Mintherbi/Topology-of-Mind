from __future__ import annotations

import importlib
import platform
from typing import Any

import torch


def _clean_device_name(value: object) -> str:
    return str(value).replace("\x00", "").strip()


def detect_directml_device() -> tuple[object | None, dict[str, Any]]:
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
        device_names = []
        for device_index in range(max(status["device_count"], 1)):
            try:
                device_names.append(_clean_device_name(torch_directml.device_name(device_index)))
            except Exception:
                device_names.append(f"DirectML device {device_index}")
        status["device_names"] = device_names
        device = torch_directml.device()
        status["available"] = True
        return device, status
    except Exception as exc:
        status["error"] = repr(exc)
        return None, status


def select_training_device() -> tuple[object, str, dict[str, Any], list[dict[str, Any]]]:
    report: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": getattr(torch.version, "cuda", None),
        "hip_version": getattr(torch.version, "hip", None),
        "mps_available": bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
        "mkldnn_available": bool(torch.backends.mkldnn.is_available()),
        "torch_num_threads": int(torch.get_num_threads()),
        "torch_num_interop_threads": int(torch.get_num_interop_threads()),
    }
    details: list[dict[str, Any]] = []

    if torch.cuda.is_available():
        for device_index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(device_index)
            details.append(
                {
                    "backend": "cuda",
                    "index": device_index,
                    "name": torch.cuda.get_device_name(device_index),
                    "total_memory_gib": round(props.total_memory / (1024**3), 2),
                }
            )
        return torch.device("cuda"), "cuda", report, details

    directml_device, directml_status = detect_directml_device()
    report["directml"] = directml_status
    if directml_device is not None:
        for device_index, device_name in enumerate(directml_status.get("device_names", [])):
            details.append(
                {
                    "backend": "directml",
                    "index": device_index,
                    "name": device_name,
                    "total_memory_gib": None,
                    "memory_note": "DirectML uses Windows-managed GPU/shared memory and does not expose VRAM through torch.cuda.",
                }
            )
        return directml_device, "directml", report, details

    return torch.device("cpu"), "cpu", report, details


def make_transfer_kwargs(device_backend: str) -> dict[str, bool]:
    return {"non_blocking": True} if device_backend == "cuda" else {}


def print_runtime_report(
    device: object,
    device_backend: str,
    device_report: dict[str, Any],
    device_details: list[dict[str, Any]],
) -> None:
    print("Torch runtime report")
    print(f"  Python           : {device_report.get('python')}")
    print(f"  Torch            : {device_report.get('torch')}")
    print(f"  Selected backend : {device_backend}")
    print(f"  Device           : {device}")
    print(f"  CUDA available   : {device_report.get('cuda_available')}")
    print(f"  DirectML status  : {device_report.get('directml', {'installed': False})}")
    if device_details:
        print("  Detected accelerators:")
        for detail in device_details:
            memory = detail.get("total_memory_gib")
            memory_text = f"{memory} GiB" if memory is not None else "Windows-managed memory"
            print(f"    - [{detail['backend']}:{detail['index']}] {detail['name']} ({memory_text})")
    if device_backend == "directml":
        print("DirectML is selected. AMD AI MAX acceleration is active through torch_directml/privateuseone; torch.cuda remains False by design.")