import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from evaluate import Prediction, evaluate, load_predictions, main


def prediction(deck, slide, split="test", baseline=0.4, candidate=0.5):
    return Prediction(deck, slide, split, 0.5, baseline, candidate)


class EvaluationTests(unittest.TestCase):
    def test_reports_slide_weighted_errors(self):
        rows = [
            prediction("a", "1", baseline=0.2),
            prediction("a", "2", baseline=0.2),
            prediction("b", "1", baseline=0.5),
            prediction("c", "1", "train", baseline=0.0),
        ]
        result = evaluate(rows)
        self.assertEqual(result["test_presentations"], 2)
        self.assertEqual(result["test_slides"], 3)
        self.assertAlmostEqual(result["baseline_mae"], 0.2)
        self.assertAlmostEqual(result["candidate_mae"], 0.0)
        self.assertAlmostEqual(result["candidate_minus_baseline_mae"], -0.2)
        lower, upper = result["bootstrap_95_percent_interval"]
        self.assertAlmostEqual(lower, -0.3)
        self.assertAlmostEqual(upper, 0.0)

    def test_rejects_leakage_and_duplicate_slides(self):
        with self.assertRaisesRegex(ValueError, "crosses splits"):
            evaluate([prediction("a", "1"), prediction("a", "2", "train")])
        with self.assertRaisesRegex(ValueError, "Duplicate slide"):
            evaluate([prediction("a", "1"), prediction("a", "1")])

    def test_requires_multiple_held_out_decks(self):
        with self.assertRaisesRegex(ValueError, "two held-out"):
            evaluate([prediction("a", "1"), prediction("b", "1", "train")])

    def test_seed_and_row_order_are_reproducible(self):
        rows = [prediction("a", "1"), prediction("b", "1", candidate=0.2)]
        self.assertEqual(evaluate(rows, seed=7), evaluate(rows[::-1], seed=7))

    def test_rejects_invalid_csv_numbers(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.csv"
            path.write_text("presentation,slide,split,target,baseline,candidate\n"
                            "a,1,test,nan,0.4,0.5\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "target must be finite"):
                load_predictions(path)

    def test_cli_reads_shipped_fixture(self):
        path = Path(__file__).with_name("synthetic-predictions.csv")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main([str(path), "--samples", "100", "--seed", "7"]), 0)
        payload = json.loads(output.getvalue())
        self.assertEqual(payload["test_presentations"], 8)
        self.assertEqual(payload["bootstrap_samples"], 100)
        self.assertEqual(payload["seed"], 7)


if __name__ == "__main__":
    unittest.main()
