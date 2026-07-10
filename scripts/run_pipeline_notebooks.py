from __future__ import annotations

import argparse
import asyncio
import json
import time
import traceback
from datetime import datetime
from pathlib import Path

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NOTEBOOKS = [
    "00_data_manager_guide 2.ipynb",
    "01_session_selection 2.ipynb",
    "02_data_loading.ipynb",
    "03_neural_representation 2.ipynb",
    "04_dimensionality_reduction 2.ipynb",
    "04a_export_pca_umap_points.ipynb",
    "05_topology_analysis.ipynb",
    "06_natural_movie_trajectory.ipynb",
    "07_topology_validation.ipynb",
    "08a_single_dominant_loop.ipynb",
    "08b_multiple_loops_graph.ipynb",
    "08b1_multiple_loops_structure_test.ipynb",
    "08c_CA1_unstable_transition.ipynb",
    "08d_DG_unstable_density.ipynb",
    "08e_merge_coordinates.ipynb",
    "08f_visualize_topological_coordinates.ipynb",
    "09_encoding_model.ipynb",
    "09a_encoding_finetune_resnet.ipynb",
    "09a_test_encoding_model.ipynb",
    "09b_encoding_shared_multiregion.ipynb",
    "10_decoding_model.ipynb",
    "10a_decoding_conditional_vae.ipynb",
    "10b_decoding_latent_diffusion.ipynb",
]

if hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def write_notebook(path: Path, notebook: nbformat.NotebookNode) -> None:
    path.write_text(nbformat.writes(notebook), encoding="utf-8")


def execute_notebook(path: Path, kernel_name: str) -> dict[str, object]:
    started = time.perf_counter()
    notebook = nbformat.read(path, as_version=4)
    total_code_cells = sum(1 for cell in notebook.cells if cell.cell_type == "code")

    def describe_cell(cell: nbformat.NotebookNode) -> str:
        source = "".join(cell.get("source", [])).strip().splitlines()
        if not source:
            return "<empty>"
        first_line = source[0].strip()
        return first_line[:100]

    def on_cell_start(cell: nbformat.NotebookNode, cell_index: int, **_: object) -> None:
        if cell.cell_type != "code":
            return
        code_cell_number = sum(
            1 for previous_cell in notebook.cells[: cell_index + 1] if previous_cell.cell_type == "code"
        )
        print(
            f"  Cell {code_cell_number}/{total_code_cells}: {describe_cell(cell)}",
            flush=True,
        )

    def on_cell_complete(cell: nbformat.NotebookNode, cell_index: int, **_: object) -> None:
        if cell.cell_type != "code":
            return
        code_cell_number = sum(
            1 for previous_cell in notebook.cells[: cell_index + 1] if previous_cell.cell_type == "code"
        )
        print(f"  Cell {code_cell_number}/{total_code_cells}: done", flush=True)

    client = NotebookClient(
        notebook,
        timeout=None,
        kernel_name=kernel_name,
        resources={"metadata": {"path": str(ROOT)}},
        allow_errors=False,
        record_timing=True,
        on_cell_start=on_cell_start,
        on_cell_complete=on_cell_complete,
    )
    try:
        client.execute()
        status = "ok"
        error = None
    except Exception:
        status = "failed"
        error = traceback.format_exc()
    finally:
        write_notebook(path, notebook)

    elapsed = time.perf_counter() - started
    return {
        "notebook": path.name,
        "status": status,
        "elapsed_seconds": round(elapsed, 2),
        "error": error,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Execute Visual-TDA notebooks sequentially in place.")
    parser.add_argument("--kernel", default="neuraltda", help="Jupyter kernel name to use.")
    parser.add_argument("--start-at", default=None, help="Notebook filename to start at.")
    parser.add_argument("--stop-after", default=None, help="Notebook filename to stop after.")
    parser.add_argument("--continue-on-error", action="store_true", help="Keep running later notebooks after a failure.")
    return parser.parse_args()


def selected_notebooks(start_at: str | None, stop_after: str | None) -> list[str]:
    notebooks = list(DEFAULT_NOTEBOOKS)
    if start_at:
        notebooks = notebooks[notebooks.index(start_at) :]
    if stop_after:
        notebooks = notebooks[: notebooks.index(stop_after) + 1]
    return notebooks


def main() -> int:
    args = parse_args()
    log_dir = ROOT / "outputs" / "notebook_run_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"

    print(f"Kernel: {args.kernel}")
    print(f"Log: {log_path.relative_to(ROOT)}")

    for notebook_name in selected_notebooks(args.start_at, args.stop_after):
        path = ROOT / notebook_name
        print(f"\n=== Running {notebook_name} ===", flush=True)
        result = execute_notebook(path, args.kernel)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(f"{result['status'].upper()} {notebook_name} ({result['elapsed_seconds']}s)", flush=True)
        if result["error"]:
            print(result["error"], flush=True)
        if result["status"] != "ok" and not args.continue_on_error:
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())