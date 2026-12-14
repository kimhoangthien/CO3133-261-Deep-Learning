"""Execute the repository's A1 error-analysis notebook without Jupyter.

The notebook contains only Python and print output. It reads local prediction
exports; executing this script updates the notebook's saved text outputs.
"""
import contextlib
import io
import json
from pathlib import Path


def main():
    path = Path("assignments/a1/notebooks/error_analysis.ipynb")
    notebook = json.loads(path.read_text(encoding="utf-8"))
    scope = {"__name__": "__main__"}
    count = 0
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        count += 1
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            exec(compile("".join(cell["source"]), str(path), "exec"), scope)
        cell["execution_count"] = count
        output = stream.getvalue()
        cell["outputs"] = ([{"name": "stdout", "output_type": "stream", "text": output.splitlines(True)}]
                           if output else [])
    path.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    print(f"Executed {count} code cells in {path}")


if __name__ == "__main__":
    main()
