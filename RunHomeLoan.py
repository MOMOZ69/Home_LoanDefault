"""Run the analysis from the command line without modifying the notebook."""
import argparse
import json
import os
from pathlib import Path

from IPython.display import display

ROOT = Path(__file__).resolve().parent


def run(namespace, *, development=False):
    os.environ.setdefault("MPLBACKEND", "Agg")
    namespace["display"] = display
    cells = json.loads((ROOT / "HomeLoanDefault.ipynb").read_text(encoding="utf8"))["cells"]
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        name = cell["id"]
        source = "".join(cell["source"])
        if development and name == "split":
            source, separator, _ = source.partition("\nfeatures =")
            if not separator:
                raise RuntimeError("Cannot isolate the development split")
        print(f"Running {name}", flush=True)
        exec(compile(source, f"notebook/{name}", "exec"), namespace)
        if "plt" in namespace:
            namespace["plt"].close("all")
        if development and name == "benchmark":
            return
    if development:
        raise RuntimeError("Missing benchmark cell")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/Data")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    run({"data_dir": args.data, "results_dir": args.output, "__name__": "__main__"})
