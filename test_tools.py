"""Локальные проверки без модели. Запуск: python -m unittest test_tools -v"""
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from evaluate import compute_metrics
from tools import ChartSession, dispatch


class ToolsTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.session = ChartSession(out_dir=folder.name)
        self.data = dict(chart_type="line", title="Тест", categories=["А", "Б"],
                         series=[dict(name="Итого", values=[0, 10], estimated_indices=[1])])

    def test_reference_inputs(self):
        folder = Path("testset")
        for file, data in json.loads((folder / "ground_truth.json").read_text("utf8")).items():
            with self.subTest(file=file):
                with Image.open(folder / file) as image:
                    image.verify()
                if data is None:
                    continue
                data.pop("with_labels")
                s = self.session
                for name in ("save_chart_data", "validate_data", "calc_stats", "build_chart", "export_csv"):
                    result = dispatch(s, name, data if name == "save_chart_data" else {})
                    self.assertEqual(result["status"], "ok", result)
                with Image.open(s.chart_path) as image:
                    image.verify()
                self.assertIn(data["categories"][0], Path(s.csv_path).read_text("utf-8-sig"))

    def test_invalid_input(self):
        for change in [dict(categories=["А", "А"]), dict(series=[dict(name="X", values=[1])]),
                       dict(series=[dict(name="X", values=[1, float("nan")])]),
                       dict(chart_type="other"), dict(unknown=1)]:
            self.assertEqual(dispatch(self.session, "save_chart_data", self.data | change)["status"], "error")
        for name in ("__init__", "validate_data", "calc_stats", "build_chart", "export_csv"):
            self.assertEqual(dispatch(self.session, name, {})["status"], "error")

    def test_stats_reset_and_export(self):
        s = self.session
        s.save_chart_data(**self.data)
        self.assertEqual(s.validate_data()["estimated"], 1)
        self.assertEqual(s.calc_stats()["stats"]["Итого"]["mean"], 5)
        s.export_csv("../out.csv")
        self.assertEqual(Path(s.csv_path).parent, Path(s.out_dir))
        s.save_chart_data(**(self.data | dict(categories=["=1+1", "Б"])))
        self.assertIsNone(s.csv_path)
        self.assertFalse(s.stats)
        s.export_csv()
        self.assertIn("'=1+1", Path(s.csv_path).read_text("utf-8-sig"))

    def test_metrics_reordered_zero(self):
        s = self.session
        s.save_chart_data(**(self.data | dict(categories=["Б", "А"],
                          series=[dict(name="Данные", values=[12, 0])])))
        m = compute_metrics(self.data, s)
        self.assertEqual((m["mae"], m["mape_pct"], m["exact_fraction"], m["coverage"]), (1, 20, .5, 1))
