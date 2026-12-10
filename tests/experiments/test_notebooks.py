"""One notebook per experiment: generated, current and executable."""

import nbformat
from nbclient import NotebookClient

from notebooks.make_notebooks import FOLDER, ROOT, notebooks
from pokerlab.experiments.registry import EXPERIMENTS


def test_the_committed_notebooks_are_the_generated_ones() -> None:
    expected = notebooks()
    assert sorted(expected) == sorted(f"{key}.ipynb" for key in EXPERIMENTS)
    assert sorted(p.name for p in FOLDER.glob("*.ipynb")) == sorted(expected)
    for name, content in expected.items():
        assert (FOLDER / name).read_text() == content, name


def test_every_notebook_runs() -> None:
    for name in sorted(notebooks()):
        notebook = nbformat.read(FOLDER / name, as_version=4)
        client = NotebookClient(
            notebook, timeout=120, kernel_name="python3", resources={"metadata": {"path": ROOT}}
        )
        client.execute()
        outputs = [o for c in notebook.cells if c.cell_type == "code" for o in c.outputs]
        assert any("image/svg+xml" in o.get("data", {}) for o in outputs), name
