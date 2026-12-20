from dataclasses import FrozenInstanceError
from contextlib import redirect_stdout
from io import StringIO
import math
from unittest.mock import Mock, patch
import unittest

import pandas as pd

from analysis import bivariate


class BivariateTests(unittest.TestCase):
    def test_uses_pairwise_complete_rows_and_reports_sample_size(self):
        data = pd.DataFrame({
            "x": pd.Series([1, 2, None, 4], dtype="Int64"),
            "y": pd.Series([2, None, 6, 8], dtype="Int64"),
        })
        output = StringIO()

        with patch.object(bivariate.scipy.stats, "pearsonr", return_value=(0.9, 0.1)) as pearsonr, \
                patch.object(bivariate.scipy.stats, "spearmanr", return_value=(1.0, 0.0)) as spearmanr, \
                patch.object(bivariate.plt, "show"), redirect_stdout(output):
            results = bivariate.bivariate_analysis(data, "x", "y")

        self.assertEqual(pearsonr.call_args.args[0].tolist(), [1.0, 4.0])
        self.assertEqual(pearsonr.call_args.args[1].tolist(), [2.0, 8.0])
        self.assertEqual(spearmanr.call_args.args[0].tolist(), [1.0, 4.0])
        self.assertIn("N           = 2", output.getvalue())
        self.assertIsInstance(results, bivariate.CorrelationResults)
        self.assertEqual(results.sample_size, 2)

    def test_rejects_fewer_than_two_complete_rows(self):
        data = pd.DataFrame({"x": [1, None], "y": [None, 2]})

        with self.assertRaisesRegex(ValueError, "At least two complete rows"):
            bivariate.bivariate_analysis(data, "x", "y")

    def test_calculates_regression_line_coefficients(self):
        data = pd.DataFrame({"x": [1, 2, 4, None], "y": [3, 5, 9, 20]})
        analysis = bivariate.BivariateAnalysis(data, "x", "y")

        results = analysis.calculate_regression_line()

        self.assertEqual(analysis.x_values.tolist(), [1.0, 2.0, 4.0])
        self.assertIsInstance(results, bivariate.CorrelationResults)
        self.assertAlmostEqual(results.regression[0], 2.0)
        self.assertAlmostEqual(results.regression[1], 1.0)
        self.assertIsNone(results.pearson)
        with self.assertRaises(FrozenInstanceError):
            results.regression = (0.0, 0.0)
        self.assertEqual(analysis.results.regression, results.regression)

    def test_theil_sen_regression_reduces_outlier_influence(self):
        data = pd.DataFrame({"x": [0, 1, 2, 3, 4, 5], "y": [0, 1, 100, 3, 4, 5]})
        least_squares = bivariate.BivariateAnalysis(data, "x", "y")
        theil_sen = bivariate.BivariateAnalysis(data, "x", "y")

        least_squares_results = least_squares.calculate_regression_line()
        robust_results = theil_sen.calculate_regression_line("theil_sen")

        self.assertAlmostEqual(least_squares_results.regression[0], -1.8)
        self.assertEqual(least_squares_results.regression_method, "least_squares")
        self.assertAlmostEqual(robust_results.regression[0], 1.0)
        self.assertAlmostEqual(robust_results.regression[1], 0.0)
        self.assertEqual(robust_results.regression_method, "theil_sen")

    def test_bivariate_wrapper_accepts_theil_sen_per_call(self):
        data = pd.DataFrame({"x": [0, 1, 2, 3, 4, 5], "y": [0, 1, 100, 3, 4, 5]})
        output = StringIO()

        with patch.object(bivariate.plt, "show"), redirect_stdout(output):
            results = bivariate.bivariate_analysis(
                data,
                "x",
                "y",
                regression_method="theil_sen",
            )

        self.assertEqual(results.regression_method, "theil_sen")
        self.assertAlmostEqual(results.regression[0], 1.0)
        self.assertIn("Regression method = theil_sen", output.getvalue())

    def test_rejects_unknown_regression_method(self):
        data = pd.DataFrame({"x": [1, 2], "y": [3, 5]})
        analysis = bivariate.BivariateAnalysis(data, "x", "y")

        with self.assertRaisesRegex(ValueError, "Unsupported regression method"):
            analysis.calculate(regression_method="unknown")

    def test_calculates_pearson_and_spearman_correlations(self):
        data = pd.DataFrame({"x": [1, 2, 4], "y": [3, 5, 9]})
        analysis = bivariate.BivariateAnalysis(data, "x", "y")

        results = analysis.calculate_correlations()

        self.assertIsInstance(results, bivariate.CorrelationResults)
        self.assertAlmostEqual(results.pearson, 1.0)
        self.assertAlmostEqual(results.spearman, 1.0)
        with self.assertRaises(FrozenInstanceError):
            results.pearson = 0.0
        self.assertAlmostEqual(analysis.results.pearson, 1.0)

    def test_calculate_stores_statistics_in_results_object(self):
        data = pd.DataFrame({"x": [1, 2, 4], "y": [1, 3, 7]})
        analysis = bivariate.BivariateAnalysis(data, "x", "y")

        results = analysis.calculate()

        self.assertIsInstance(results, bivariate.CorrelationResults)
        self.assertEqual(results.sample_size, 3)
        self.assertAlmostEqual(results.pearson, 1.0)
        self.assertAlmostEqual(results.pearson_p_value, 0.0)
        self.assertAlmostEqual(results.spearman, 1.0)
        self.assertAlmostEqual(results.spearman_p_value, 0.0)
        self.assertAlmostEqual(results.regression[0], 2.0)
        self.assertAlmostEqual(results.regression[1], -1.0)
        self.assertEqual(analysis.results, results)
        self.assertIsNot(analysis.results, results)
        with self.assertRaises(FrozenInstanceError):
            results.pearson = 0.0
        self.assertAlmostEqual(analysis.results.pearson, 1.0)

    def test_results_property_returns_unmodifiable_copy(self):
        data = pd.DataFrame({"x": [1, 2, 4], "y": [1, 3, 7]})
        analysis = bivariate.BivariateAnalysis(data, "x", "y")
        analysis.calculate()

        results = analysis.results

        with self.assertRaises(FrozenInstanceError):
            results.pearson = 0.0
        with self.assertRaises(TypeError):
            results.regression[0] = 0.0

        current_results = analysis.results
        self.assertIsNot(current_results, results)
        self.assertAlmostEqual(current_results.pearson, 1.0)
        self.assertAlmostEqual(current_results.regression[0], 2.0)

    def test_regression_line_option_is_not_stored_on_analysis(self):
        data = pd.DataFrame({"x": [1, 2, 4], "y": [1, 3, 7]})
        analysis = bivariate.BivariateAnalysis(data, "x", "y")

        self.assertFalse(hasattr(analysis, "show_regression_line"))

        analysis.calculate()
        self.assertIsNotNone(analysis.results.regression)
        analysis.calculate(show_regression_line=False)
        with patch.object(bivariate.plt, "plot") as plot:
            analysis.plot()

        self.assertIsNone(analysis.results.regression)
        plot.assert_not_called()

    def test_plots_axis_coordinate_regression_line_when_requested(self):
        data = pd.DataFrame({"x": [1, 2, 4], "y": [1, 3, 7]})
        analysis = bivariate.BivariateAnalysis(data, "x", "y")
        analysis.calculate()

        with patch.object(bivariate.plt, "plot") as plot, \
                patch.object(bivariate.plt, "legend"), \
                patch.object(bivariate.plt, "xscale") as xscale, \
                patch.object(bivariate.plt, "yscale") as yscale:
            analysis.plot()

        self.assertEqual(plot.call_count, 1)
        self.assertEqual(xscale.call_args.args[0], "linear")
        self.assertEqual(yscale.call_args.args[0], "linear")
        axis_fit_call = plot.call_args
        self.assertEqual(axis_fit_call.args[0][[0, -1]].tolist(), [1.0, 4.0])
        self.assertAlmostEqual(axis_fit_call.args[1][0], 1.0)
        self.assertAlmostEqual(axis_fit_call.args[1][-1], 7.0)
        self.assertTrue(
            bivariate.np.allclose(
                axis_fit_call.args[1],
                2 * axis_fit_call.args[0] - 1,
            ),
        )
        self.assertEqual(
            axis_fit_call.kwargs["label"],
            "Axis-coordinate regression (x, y)",
        )

    def test_plot_inverse_transforms_axis_coordinate_regression_curve(self):
        data = pd.DataFrame({"x": [1, 10, 100], "y": [1, 10, 1000]})
        analysis = bivariate.BivariateAnalysis(
            data,
            bivariate.AxisSpec("x", regression_scale="log"),
            bivariate.AxisSpec("y", regression_scale="log"),
        )
        results = analysis.calculate()

        with patch.object(bivariate.plt, "plot") as plot, \
                patch.object(bivariate.plt, "legend"):
            analysis.plot()

        axis_fit_call = plot.call_args
        axis_x, axis_y = axis_fit_call.args[:2]
        self.assertEqual(plot.call_count, 1)
        self.assertEqual(axis_fit_call.kwargs["label"], "Axis-coordinate regression (ln(x), ln(y))")
        self.assertTrue(
            bivariate.np.allclose(
                axis_y,
                bivariate.np.exp(
                    results.axis_regression.slope * bivariate.np.log(axis_x)
                    + results.axis_regression.intercept,
                ),
            ),
        )

    def test_plot_writes_png_and_closes_figure_when_given_writer(self):
        data = pd.DataFrame({"x": [1, 2, 4], "y": [1, 3, 7]})
        analysis = bivariate.BivariateAnalysis(data, "x", "y")
        analysis.calculate()
        writer = Mock()

        with patch.object(bivariate.plt, "close", wraps=bivariate.plt.close) as close:
            analysis.plot(writer=writer)

        writer.write_matplotlib_png.assert_called_once()
        self.assertEqual(
            writer.write_matplotlib_png.call_args.args[0],
            "x_vs_y.bivariate_analysis",
        )
        figure = writer.write_matplotlib_png.call_args.args[1]
        close.assert_called_once_with(figure)
        self.assertFalse(bivariate.plt.fignum_exists(figure.number))

    def test_report_writes_source_comparison_table_and_json(self):
        data = pd.DataFrame({
            "energy_price_bb": [0.2, 0.3, None, 0.5],
            "energy_price_statista": [0.25, 0.35, 0.45, 0.55],
        })
        analysis = bivariate.BivariateAnalysis(
            data,
            "energy_price_bb",
            "energy_price_statista",
            analysis_name="energy_price",
            source_comparison_dataframe=data,
        )
        analysis.calculate()
        writer = Mock()

        analysis.report(writer=writer)

        writer.write_dataframe.assert_called_once_with("energy_price.source_comparison", data)
        report_name, report = writer.write_json.call_args.args
        self.assertEqual(report_name, "energy_price.source_comparison")
        self.assertEqual(report["x_column"], "energy_price_bb")
        self.assertEqual(report["y_column"], "energy_price_statista")
        self.assertEqual(report["sample_size"], 3)
        self.assertIn("axis_regression", report)

    def test_wrapper_uses_axis_coordinate_regression(self):
        data = pd.DataFrame({"x": [1, 10, 100], "y": [1, 2, 3]})
        output = StringIO()

        with patch.object(bivariate.plt, "show"), \
                patch.object(bivariate.plt, "plot") as plot, \
                patch.object(bivariate.plt, "legend"), \
                redirect_stdout(output):
            results = bivariate.bivariate_analysis(
                data,
                bivariate.AxisSpec("x", regression_scale="log"),
                "y",
            )

        self.assertIsNotNone(results.axis_regression)
        self.assertEqual(plot.call_count, 1)
        self.assertIn(
            "Axis-coordinate regression (ln(x), y; estimator=least_squares)",
            output.getvalue(),
        )

    def test_axis_specs_apply_log_scales_independently_without_transforming_results(self):
        data = pd.DataFrame({"x": [1, 10, 100], "y": [2, 20, 200]})
        raw_results = bivariate.BivariateAnalysis(data, "x", "y").calculate()
        axis_pairs = (
            (bivariate.AxisSpec("x", "log", "linear"), "y"),
            ("x", bivariate.AxisSpec("y", "log", "linear")),
            (
                bivariate.AxisSpec("x", "log", "linear"),
                bivariate.AxisSpec("y", "log", "linear"),
            ),
        )

        for x_axis, y_axis in axis_pairs:
            with self.subTest(x_axis=x_axis, y_axis=y_axis):
                analysis = bivariate.BivariateAnalysis(data, x_axis, y_axis)
                results = analysis.calculate()

                with patch.object(bivariate.plt, "xscale") as xscale, \
                        patch.object(bivariate.plt, "yscale") as yscale, \
                        patch.object(bivariate.plt, "plot"), \
                        patch.object(bivariate.plt, "legend"):
                    analysis.plot()

                self.assertEqual(xscale.call_args.args[0], analysis.x_axis.scale)
                self.assertEqual(yscale.call_args.args[0], analysis.y_axis.scale)
                self.assertAlmostEqual(results.pearson, raw_results.pearson)
                self.assertAlmostEqual(results.spearman, raw_results.spearman)
                self.assertEqual(results.regression, raw_results.regression)

    def test_axis_specs_default_to_linear_and_reject_unknown_scales(self):
        self.assertEqual(bivariate.AxisSpec("x").scale, "linear")
        self.assertEqual(bivariate.AxisSpec("x").regression_scale, "linear")
        self.assertEqual(
            bivariate.AxisSpec("x", "log").regression_scale,
            "log",
        )

        with self.assertRaisesRegex(ValueError, "Unsupported axis scale"):
            bivariate.AxisSpec("x", "exponential")

        with self.assertRaisesRegex(ValueError, "Unsupported regression scale"):
            bivariate.AxisSpec("x", regression_scale="exponential")

    def test_regression_scale_can_differ_from_display_scale(self):
        display_log = bivariate.AxisSpec("x", "log", "linear")
        regression_log = bivariate.AxisSpec("x", "linear", "log")

        self.assertEqual(display_log.scale, "log")
        self.assertEqual(display_log.regression_scale, "linear")
        self.assertEqual(regression_log.scale, "linear")
        self.assertEqual(regression_log.regression_scale, "log")

    def test_regression_fit_uses_x_regression_scale(self):
        data = pd.DataFrame({"x": [1, 10, 100], "y": [1, 2, 3]})
        analysis = bivariate.BivariateAnalysis(
            data,
            bivariate.AxisSpec("x", "linear", "log"),
            "y",
        )

        results = analysis.calculate()

        self.assertAlmostEqual(results.axis_regression.slope, 1 / math.log(10))
        self.assertAlmostEqual(results.axis_regression.intercept, 1.0)
        self.assertAlmostEqual(results.pearson, pd.Series([1, 10, 100]).corr(pd.Series([1, 2, 3])))
        with self.assertRaises(FrozenInstanceError):
            results.axis_regression.slope = 0.0

    def test_regression_fit_uses_y_regression_scale(self):
        data = pd.DataFrame({"x": [1, 2, 3], "y": [1, 10, 100]})
        analysis = bivariate.BivariateAnalysis(
            data,
            "x",
            bivariate.AxisSpec("y", regression_scale="log"),
        )

        results = analysis.calculate()

        self.assertAlmostEqual(results.axis_regression.slope, math.log(10))
        self.assertAlmostEqual(results.axis_regression.intercept, -math.log(10))

    def test_regression_log_scale_rejects_non_positive_values(self):
        data = pd.DataFrame({"x": [-1, 1, 2], "y": [1, 2, 3]})
        analysis = bivariate.BivariateAnalysis(
            data,
            bivariate.AxisSpec("x", regression_scale="log"),
            "y",
        )

        with self.assertRaisesRegex(ValueError, "regression-log-scaled"):
            analysis.calculate()

    def test_log_axis_rejects_non_positive_values_when_plotting(self):
        data = pd.DataFrame({"x": [-1, 1, 2], "y": [1, 2, 3]})
        analysis = bivariate.BivariateAnalysis(
            data,
            bivariate.AxisSpec("x", "log"),
            "y",
        )
        analysis.calculate(show_regression_line=False)

        with self.assertRaisesRegex(ValueError, "must be positive"):
            analysis.plot()

    def test_reports_correlation_and_regression_statistics(self):
        data = pd.DataFrame({"x": [1, 2, 4], "y": [1, 3, 7]})
        analysis = bivariate.BivariateAnalysis(data, "x", "y")
        analysis.calculate()
        output = StringIO()

        with redirect_stdout(output):
            analysis.report()

        self.assertIn("Pearson     = 1.00000000", output.getvalue())
        self.assertIn("Spearman    = 1.00000000", output.getvalue())
        self.assertIn("Regression slope     = 2.00000000", output.getvalue())
        self.assertIn("Regression intercept = -1.00000000", output.getvalue())

    def test_report_identifies_regression_coordinate_system(self):
        data = pd.DataFrame({"x": [1, 10, 100], "y": [1, 10, 1000]})
        analysis = bivariate.BivariateAnalysis(
            data,
            bivariate.AxisSpec("x", regression_scale="log"),
            bivariate.AxisSpec("y", regression_scale="log"),
        )
        analysis.calculate()
        output = StringIO()

        with redirect_stdout(output):
            analysis.report()

        self.assertIn(
            "Axis-coordinate regression (ln(x), ln(y); estimator=least_squares)",
            output.getvalue(),
        )
        self.assertEqual(output.getvalue().count("Regression slope     ="), 1)

    def test_rejects_regression_for_constant_x_values(self):
        data = pd.DataFrame({"x": [1, 1], "y": [2, 3]})

        with self.assertRaisesRegex(ValueError, "two distinct x values"):
            bivariate.bivariate_analysis(data, "x", "y", show_regression_line=True)


if __name__ == "__main__":
    unittest.main()