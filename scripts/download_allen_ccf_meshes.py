from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "site" / "public" / "models" / "allen_ccf"
SOURCE_BASE_URL = "https://download.alleninstitute.org/informatics-archive/current-release/mouse_ccf/annotation/ccf_2017/structure_meshes"

STRUCTURES = {
    "root": 997,
    "grey": 8,
    "VISp": 385,
    "VISl": 409,
    "VISam": 394,
    "VISpm": 533,
    "VISrl": 417,
    "CA1": 382,
    "DG": 726,
}
DEFAULT_STRUCTURES = ["grey"]
TARGET_REGION_STRUCTURES = ["VISp", "VISl", "VISam", "VISpm", "VISrl", "CA1", "DG"]


def download_file(url: str, destination: Path, force: bool = False) -> None:
    if destination.exists() and destination.stat().st_size > 0 and not force:
        print(f"using existing {destination.relative_to(ROOT)}")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_suffix(destination.suffix + ".tmp")
    request = Request(url, headers={"User-Agent": "Visual-TDA-site-export/1.0"})
    print(f"downloading {url}")
    with urlopen(request, timeout=90) as response, temporary_path.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    temporary_path.replace(destination)
    print(f"wrote {destination.relative_to(ROOT)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Allen CCF OBJ meshes for the static site.")
    parser.add_argument(
        "--structures",
        nargs="*",
        choices=sorted(STRUCTURES),
        help="Specific structure keys to download. Defaults to the compact grey matter mesh.",
    )
    parser.add_argument(
        "--include-target-regions",
        action="store_true",
        help="Also download VIS and hippocampal target-region meshes used by the project.",
    )
    parser.add_argument("--force", action="store_true", help="Re-download files even when they already exist.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    structure_names = list(args.structures or DEFAULT_STRUCTURES)
    if args.include_target_regions:
        structure_names.extend(name for name in TARGET_REGION_STRUCTURES if name not in structure_names)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    assets = []
    failures = []
    for name in structure_names:
        structure_id = STRUCTURES[name]
        filename = f"{name}_{structure_id}.obj"
        source_url = f"{SOURCE_BASE_URL}/{structure_id}.obj"
        destination = MODEL_DIR / filename
        try:
            download_file(source_url, destination, force=args.force)
        except (OSError, URLError) as exc:
            failures.append(f"{name}: {exc}")
            continue
        assets.append(
            {
                "name": name,
                "structureId": structure_id,
                "sourceUrl": source_url,
                "publicPath": f"/models/allen_ccf/{filename}",
                "bytes": destination.stat().st_size,
            }
        )

    manifest = {
        "generatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "Allen Institute CCF 2017 structure meshes",
        "sourceBaseUrl": SOURCE_BASE_URL,
        "attribution": "Allen Institute for Brain Science, Allen Mouse Common Coordinate Framework structure meshes.",
        "assets": assets,
        "failures": failures,
    }
    manifest_path = MODEL_DIR / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"wrote {manifest_path.relative_to(ROOT)}")

    if failures and not assets:
        raise SystemExit("No Allen CCF meshes were downloaded. Check network access or rerun later.")


if __name__ == "__main__":
    main()