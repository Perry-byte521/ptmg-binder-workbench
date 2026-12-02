import csv
import json
import tempfile
import threading
import unittest
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from model import DATA, FittedMetric, ScreeningModels
from server import AppHandler


PUBLIC = {"mode": "public", "left": "E1", "right": "E2", "fraction": 0.5}
LAB = {"mode": "lab", "battery": "LFP", "isocyanate": "IPDI", "ptmgMn": 1000, "extender": "S–S"}


class WorkbenchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.lab_path = Path(temporary.name) / "lab.csv"
        self.models = ScreeningModels(lab_path=self.lab_path)

    def model_result(self, inputs, key):
        return next(metric for metric in self.models.predict(inputs)["metrics"] if metric["key"] == key)

    def test_public_predictions_and_source_rows(self):
        self.assertEqual(len(self.models.public), 5)
        self.assertEqual(self.models.public["E1"]["observed"]["rate_1c_mah_g"], 158)
        first = self.model_result(dict(PUBLIC, fraction=0), "rate_1c_mah_g")
        second = self.model_result(dict(PUBLIC, fraction=1), "rate_1c_mah_g")
        midpoint = self.model_result(PUBLIC, "rate_1c_mah_g")
        self.assertNotAlmostEqual(first["value"], second["value"])
        self.assertAlmostEqual(midpoint["value"], (first["value"] + second["value"]) / 2)
        self.assertEqual(midpoint["n"], 5)
        self.assertAlmostEqual(midpoint["baselineMae"], 4.4)
        self.assertGreater(midpoint["mae"], midpoint["baselineMae"])
        self.assertIsNone(self.model_result(PUBLIC, "retention_pct")["value"])

    def test_invalid_inputs_fail_instead_of_extrapolating(self):
        for inputs in (
            dict(PUBLIC, fraction=-0.01), dict(PUBLIC, fraction=True),
            dict(PUBLIC, fraction=float("inf")), dict(PUBLIC, right="E3"),
            dict(LAB, ptmgMn=950), dict(LAB, battery=["LFP"]), [],
        ):
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                self.models.predict(inputs)

    def test_empty_lab_returns_missing_metrics(self):
        response = self.models.predict(LAB)
        self.assertEqual(response["status"], "unsupported")
        self.assertTrue(all(metric["value"] is None for metric in response["metrics"]))

    def test_holding_out_formula_uses_train_fold_average(self):
        fitted = FittedMetric.fit([[0], [1], [2]], [1, 3, 5])
        self.assertAlmostEqual(fitted.baseline_mae, 2.0)
        self.assertEqual(fitted.n, 3)
        self.assertLess(fitted.mae, fitted.baseline_mae)

    def test_lab_aggregates_batches_and_checks_family_coverage(self):
        headers = (DATA / "lab-template.csv").read_text(encoding="utf-8").strip().split(",")
        with self.lab_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, headers)
            writer.writeheader()
            for iso, intercept in (("IPDI", 0.1), ("HMDI", 0.2), ("MDI", 0.3)):
                for mn in (1000, 2000):
                    row = {
                        "recipe_id": f"{iso}-{mn}", "batch_id": "A",
                        "protocol": "同一轮试验", "battery": "LFP", "extender": "S-S",
                        "isocyanate": iso, "ptmg_mn": mn, "peel_n_mm": intercept + mn / 10000,
                    }
                    writer.writerow(row)
                    if iso == "IPDI" and mn == 1000:
                        writer.writerow(dict(row, batch_id="B"))
        self.models = ScreeningModels(lab_path=self.lab_path)
        self.assertEqual(self.models.catalog()["lab"]["sampleCount"], 7)
        covered = self.model_result(dict(LAB, ptmgMn=1500), "peel_n_mm")
        uncovered = self.model_result(dict(LAB, ptmgMn=800), "peel_n_mm")
        self.assertEqual(covered["n"], 6)
        self.assertGreater(covered["value"], 0)
        self.assertIsNone(uncovered["value"])
        self.assertIsNone(self.model_result(dict(LAB, extender="Se–Se"), "peel_n_mm")["value"])
        self.assertEqual(self.models.predict(LAB)["status"], "partial")

    def test_served_page_catalog_prediction_and_template(self):
        handler = partial(AppHandler, models=self.models)
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}"

        with urlopen(url, timeout=3) as result:
            self.assertIn("配方预测工作台", result.read().decode())
        with urlopen(f"{url}/api/catalog", timeout=3) as result:
            self.assertEqual(len(json.load(result)["public"]["recipes"]), 5)
        with urlopen(f"{url}/lab-template.csv", timeout=3) as result:
            self.assertIn("batch_id", result.read().decode())

        def query(payload):
            request = Request(
                f"{url}/api/predict", data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"}, method="POST",
            )
            return urlopen(request, timeout=3)

        with query(PUBLIC) as result:
            self.assertEqual(json.load(result)["status"], "partial")
        with query(LAB) as result:
            self.assertEqual(json.load(result)["status"], "unsupported")
        with self.assertRaises(HTTPError) as error:
            query(dict(PUBLIC, fraction=2))
        with error.exception as response:
            self.assertEqual(response.code, 400)
            self.assertIn("error", json.load(response))


if __name__ == "__main__":
    unittest.main()
