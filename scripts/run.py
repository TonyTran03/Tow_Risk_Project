"""Execute the same notebook as Run All. Save only after a successful run."""

import asyncio
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def run():
    if sys.platform == "win32" and sys.version_info < (3, 14):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    root = Path(__file__).resolve().parents[1]
    path = root / "Tow_Risk.ipynb"
    nb = nbformat.read(path, as_version=4)

    def progress(cell, cell_index, **kwargs):
        if cell.cell_type == "markdown":
            print(cell.source.splitlines()[0], flush=True)

    client = NotebookClient(
        nb, timeout=600, kernel_name="python3", on_cell_start=progress
    )
    # Use the interpreter that launched this script even with multiple kernels installed.
    client.km = client.create_kernel_manager()
    client.km.kernel_spec.argv[0] = sys.executable
    client.owns_km = True
    client.execute(cwd=str(root))
    # Keep the outputs, without session-specific execution counters.
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.execution_count = None
            for output in cell.outputs:
                if "execution_count" in output:
                    output.execution_count = None
    nbformat.write(nb, path)
    print("Saved", path)


if __name__ == "__main__":
    run()
