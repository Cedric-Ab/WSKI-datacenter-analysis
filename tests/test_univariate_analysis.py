import unittest
from contextlib import redirect_stdout
from dataclasses import FrozenInstanceError
from io import StringIO
from unittest.mock import Mock

import pandas as pd

from analysis import univariate_analysis


class UnivariateAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({
            "values": [1, 2, 3, 100, None],
            "other_values": [10, 20, 30, 40, None],
            "label": ["a", "b", "c", "d", "e"],
        })

    def test_calculates_column_statistics_and_ignores_missing_values(self):
        result = univariate_analysis.calculate_column_statistics(self.data, "values")

        self.assertEqual(result["mean"], 26.5)
        self.assertEqual(result["median"], 2.5)
        self.assertEqual(result["mean_absolute_deviation"], 36.75)
        self.assertEqual(result["median_absolute_deviation"], 1.0)
        self.assertEqual(result["range"], 99.0)

    def test_analysis_returns_immutable_result_snapshots(self):
        analysis = univariate_analysis.UnivariateAnalysis(
            self.data,
            "values",
        )

        result = analysis.calculate()
        snapshot = analysis.results

        self.assertIsInstance(result, univariate_analysis.UnivariateAnalysisResults)
        self.assertEqual(result.mean, 26.5)
        self.assertIsNot(result, snapshot)
        with self.assertRaises(FrozenInstanceError):
            snapshot.mean = 0.0

        self.data.loc[0, "values"] = 5
        updated_result = analysis.calculate()

        self.assertEqual(result.mean, 26.5)
        self.assertEqual(updated_result.mean, 27.5)

    def test_run_reports_results_and_returns_snapshot(self):
        analysis = univariate_analysis.UnivariateAnalysis(
            self.data,
            "values",
        )
        output = StringIO()

        with redirect_stdout(output):
            results = analysis.run()

        self.assertEqual(results.mean, 26.5)
        self.assertIn("Univariate analysis for values", output.getvalue())
        self.assertIn("mean = 26.50000000", output.getvalue())

    def test_run_writes_json_report_through_writer(self):
        analysis = univariate_analysis.UnivariateAnalysis(self.data, "values")
        writer = Mock()

        results = analysis.run(writer=writer)

        self.assertEqual(results.mean, 26.5)
        writer.write_json.assert_called_once_with(
            "values.univariate_analysis",
            {
                "mean": 26.5,
                "median": 2.5,
                "mean_absolute_deviation": 36.75,
                "median_absolute_deviation": 1.0,
                "variance": 2401.6666666666665,
                "standard_deviation": 49.00680224893955,
                "minimum": 1.0,
                "maximum": 100.0,
                "range": 99.0,
                "first_quartile": 1.75,
                "third_quartile": 27.25,
                "interquartile_range": 25.5,
            },
        )

    def test_explicit_name_is_used_for_report_and_artifact(self):
        analysis = univariate_analysis.UnivariateAnalysis(
            self.data,
            "values",
            name="custom_name",
        )
        self.assertEqual(analysis.calculate().mean, 26.5)
        output = StringIO()
        writer = Mock()

        with redirect_stdout(output):
            analysis.report()
        analysis.report(writer=writer)

        self.assertIn("Univariate analysis for custom_name", output.getvalue())
        writer.write_json.assert_called_once()
        self.assertEqual(
            writer.write_json.call_args.args[0],
            "custom_name.univariate_analysis",
        )

    def test_rejects_missing_or_non_numeric_columns(self):
        with self.assertRaisesRegex(ValueError, "Columns not found"):
            univariate_analysis.calculate_column_statistics(self.data, "missing")

        with self.assertRaisesRegex(ValueError, "Columns must be numeric"):
            univariate_analysis.calculate_column_statistics(self.data, "label")

if __name__ == "__main__":
    unittest.main()