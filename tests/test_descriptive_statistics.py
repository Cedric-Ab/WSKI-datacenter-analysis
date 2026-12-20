import unittest
from contextlib import redirect_stdout
from dataclasses import FrozenInstanceError
from io import StringIO

import pandas as pd

from data_analysis import descriptive_statistics


class DescriptiveStatisticsTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({
            "values": [1, 2, 3, 100, None],
            "other_values": [10, 20, 30, 40, None],
            "label": ["a", "b", "c", "d", "e"],
        })

    def test_calculates_statistics_and_ignores_missing_values(self):
        result = descriptive_statistics.calculate_statistics(self.data, ["values"])

        self.assertEqual(result["values"]["mean"], 26.5)
        self.assertEqual(result["values"]["median"], 2.5)
        self.assertEqual(result["values"]["mean_absolute_deviation"], 36.75)
        self.assertEqual(result["values"]["median_absolute_deviation"], 1.0)
        self.assertEqual(result["values"]["range"], 99.0)

    def test_calculates_statistics_for_one_column(self):
        result = descriptive_statistics.calculate_column_statistics(self.data, "values")

        self.assertEqual(result["mean"], 26.5)
        self.assertEqual(result["median_absolute_deviation"], 1.0)
        self.assertEqual(result, descriptive_statistics.calculate_statistics(self.data, ["values"])["values"])

    def test_analysis_returns_immutable_result_snapshots(self):
        analysis = descriptive_statistics.DescriptiveStatisticsAnalysis(
            self.data,
            "values",
        )

        result = analysis.calculate()
        snapshot = analysis.results

        self.assertIsInstance(result, descriptive_statistics.DescriptiveStatisticsResults)
        self.assertEqual(result.mean, 26.5)
        self.assertIsNot(result, snapshot)
        with self.assertRaises(FrozenInstanceError):
            snapshot.mean = 0.0

        self.data.loc[0, "values"] = 5
        updated_result = analysis.calculate()

        self.assertEqual(result.mean, 26.5)
        self.assertEqual(updated_result.mean, 27.5)

    def test_run_reports_results_and_returns_snapshot(self):
        analysis = descriptive_statistics.DescriptiveStatisticsAnalysis(
            self.data,
            "values",
        )
        output = StringIO()

        with redirect_stdout(output):
            results = analysis.run()

        self.assertEqual(results.mean, 26.5)
        self.assertIn("Descriptive statistics for values", output.getvalue())
        self.assertIn("mean = 26.50000000", output.getvalue())

    def test_defaults_to_numeric_columns(self):
        result = descriptive_statistics.calculate_statistics(self.data)

        self.assertEqual(list(result), ["values", "other_values"])
        self.assertNotIn("label", result)

    def test_rejects_missing_or_non_numeric_columns(self):
        with self.assertRaisesRegex(ValueError, "Columns not found"):
            descriptive_statistics.calculate_statistics(self.data, ["missing"])

        with self.assertRaisesRegex(ValueError, "Columns must be numeric"):
            descriptive_statistics.calculate_statistics(self.data, ["label"])

        with self.assertRaisesRegex(ValueError, "Columns not found"):
            descriptive_statistics.calculate_column_statistics(self.data, "missing")

        with self.assertRaisesRegex(ValueError, "Columns must be numeric"):
            descriptive_statistics.calculate_column_statistics(self.data, "label")

    def test_rejects_data_without_numeric_columns(self):
        with self.assertRaisesRegex(ValueError, "At least one numeric column"):
            descriptive_statistics.calculate_statistics(self.data[["label"]])


if __name__ == "__main__":
    unittest.main()