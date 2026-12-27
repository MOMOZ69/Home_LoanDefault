import unittest
from pathlib import Path
from unittest.mock import Mock

import nbformat
import numpy as np

from efficiency.review import review_flags
from RunHomeLoan import run


class NotebookTests(unittest.TestCase):
    def test_clean_notebook(self):
        notebook = nbformat.read("HomeLoanDefault.ipynb", as_version=4)
        nbformat.validate(notebook)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                self.assertFalse(cell.outputs)
                compile(cell.source, cell.id, "exec")

    def test_development_stops_before_training(self):
        from unittest.mock import patch

        with patch("builtins.exec") as execute:
            run({}, development=True)
        sources = [call.args[0] for call in execute.call_args_list]
        self.assertEqual(sources[-1].co_filename, "notebook/benchmark")
        split = next(code for code in sources if code.co_filename == "notebook/split")
        self.assertIn("dev_ids", split.co_names)
        self.assertNotIn("features", split.co_names)

    def test_scripts_compile(self):
        for path in Path("efficiency").glob("*.py"):
            compile(path.read_bytes(), str(path), "exec")


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = Mock()
        self.pipeline.named_steps = {"model": Mock(), "prep": Mock()}
        self.booster = self.pipeline.named_steps["model"].booster_
        self.booster.current_iteration.return_value = 10
        self.booster.predict.return_value = np.array([0.2, 0.8, 0.2, 0.1])

    def test_boundary_ties_do_not_overfill_queue(self):
        _, flags = review_flags(self.pipeline, range(4), 2)
        np.testing.assert_array_equal(flags, [False, True, False, False])

    def test_exact_capacity_includes_ties(self):
        _, flags = review_flags(self.pipeline, range(4), 3)
        np.testing.assert_array_equal(flags, [True, True, True, False])

    def test_invalid_limits(self):
        for capacity, trees in [(0, None), (5, None), (1, 11), (1, 0)]:
            with self.assertRaises(ValueError):
                review_flags(self.pipeline, range(4), capacity, trees)
