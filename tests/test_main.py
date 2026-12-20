import json
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import main


class _PlotlyFigureStub:
    def __init__(self, map_name):
        self.map_name = map_name

    def write_html(self, path, full_html, include_plotlyjs):
        self.full_html = full_html
        self.include_plotlyjs = include_plotlyjs
        path.write_text(
            f"<html><script>Plotly.newPlot('{self.map_name}')</script></html>",
            encoding="utf-8",
        )


class MainTests(unittest.TestCase):
    def setUp(self):
        self.datacenters = pd.DataFrame({
            "country_code": ["DE", "FR", "IT", "ES"],
            "country": ["Germany", "France", "Italy", "Spain"],
            "datacenters": [8, 2, 3, 0],
        })
        self.energy_prices = pd.DataFrame({
            "country_code": ["DE", "FR", "IT", "ES", "PT"],
            "country": ["Germany", "France", "Italy", "Spain", "Portugal"],
            "energy_price": [0.3, 0.2, None, 0.5, 0.4],
        })
        self.gdp = pd.DataFrame({
            "country_code": ["DE", "FR", "IT", "PT"],
            "country": ["Germany", "France", "Italy", "Portugal"],
            "gdp": [100, 200, None, 500],
        })
        self.energy_price_comparison = pd.DataFrame({
            "country_code": ["DE", "FR", "IT", "ES"],
            "country": ["Germany", "France", "Italy", "Spain"],
            "energy_price_bb": [0.2, 0.3, 0.4, 0.5],
            "energy_price_statista": [0.25, 0.35, 0.45, 0.55],
        })
        self.gdp_comparison = pd.DataFrame({
            "country_code": ["DE", "FR", "IT", "ES"],
            "country": ["Germany", "France", "Italy", "Spain"],
            "gdp_kaggle": [100, 200, 300, 400],
            "gdp_worldbank": [110, 210, 310, 410],
            "gdp_worldometers": [120, 220, 320, 420],
        })

    def test_preprocessing_failures_abort_writer_and_preserve_active_results(self):
        for failure_location in ("parsing", "dataset construction"):
            with self.subTest(failure_location=failure_location), tempfile.TemporaryDirectory() as temporary_directory:
                output_root = Path(temporary_directory) / "results"
                existing_writer = main.FileResultsWriter(output_root)
                existing_writer.write_json("existing", {"status": "unchanged"})
                existing_writer.commit()
                active_manifest = (output_root / "manifest.json").read_text(encoding="utf-8")
                active_artifact = (output_root / "existing.json").read_text(encoding="utf-8")
                result_writer = main.FileResultsWriter(output_root)

                parse_failure = RuntimeError("parse failed")
                build_failure = RuntimeError("build failed")
                with (
                    patch(
                        "main.parse_datacenter.get_data",
                        side_effect=parse_failure if failure_location == "parsing" else None,
                        return_value=self.datacenters,
                    ),
                    patch("main.parse_energy_prices.get_data", return_value=self.energy_prices),
                    patch("main.parse_gdp.get_data", return_value=self.gdp),
                    patch(
                        "main.CountryDatasetBuilder.build",
                        side_effect=build_failure if failure_location == "dataset construction" else None,
                    ),
                ):
                    expected_error = parse_failure if failure_location == "parsing" else build_failure
                    with self.assertRaisesRegex(RuntimeError, expected_error.args[0]):
                        main.MainRunner(result_writer=result_writer).run()

                self.assertEqual((output_root / "manifest.json").read_text(encoding="utf-8"), active_manifest)
                self.assertEqual((output_root / "existing.json").read_text(encoding="utf-8"), active_artifact)
                self.assertEqual(list(output_root.glob(".results-staging-*")), [])

    def test_main_exports_sources_merged_data_and_exclusion_audit(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory) / "results"
            result_writer = main.FileResultsWriter(output_root)
            datacenter_map = _PlotlyFigureStub("datacenter")
            energy_price_map = _PlotlyFigureStub("energy_price")
            gdp_map = _PlotlyFigureStub("gdp")
            with (
                patch("main.parse_datacenter.get_data", return_value=self.datacenters) as get_datacenters,
                patch("main.parse_energy_prices.get_data", return_value=self.energy_prices) as get_energy_prices,
                patch("main.parse_gdp.get_data", return_value=self.gdp) as get_gdp,
                patch("main.parse_energy_prices.merged_data_sets", return_value=self.energy_price_comparison) as energy_comparisons,
                patch("main.parse_gdp.merged_data_sets", return_value=self.gdp_comparison) as gdp_comparisons,
                patch(
                    "main.datacenter_choropleth.create_datacenter_choropleth",
                    return_value=datacenter_map,
                ) as create_datacenter_map,
                patch(
                    "main.energy_price_choropleth.create_energy_price_choropleth",
                    return_value=energy_price_map,
                ) as create_energy_price_map,
                patch(
                    "main.gdp_choropleth.create_gdp_choropleth",
                    return_value=gdp_map,
                ) as create_gdp_map,
                patch("main.bivariate.plt.show") as show_plot,
                patch("main.FileResultsWriter", side_effect=AssertionError("unexpected writer construction")) as create_writer,
                warnings.catch_warnings(),
            ):
                warnings.simplefilter("ignore")
                result = main.MainRunner(result_writer=result_writer).run()

            self.assertIsNone(result)
            create_writer.assert_not_called()
            get_datacenters.assert_called_once_with()
            get_energy_prices.assert_called_once_with()
            get_gdp.assert_called_once_with()
            energy_comparisons.assert_called_once_with()
            gdp_comparisons.assert_called_once_with()
            create_datacenter_map.assert_called_once()
            create_energy_price_map.assert_called_once()
            create_gdp_map.assert_called_once()
            self.assertEqual(create_datacenter_map.call_args.args[0]["iso3"].tolist(), ["DEU", "FRA", "ITA", "ESP"])
            self.assertEqual(create_energy_price_map.call_args.args[0]["iso3"].tolist(), ["DEU", "FRA", "ESP", "PRT"])
            self.assertEqual(create_gdp_map.call_args.args[0]["iso3"].tolist(), ["DEU", "FRA", "PRT"])
            show_plot.assert_not_called()

            self.assertEqual(
                pd.read_csv(output_root / "datacenters.csv")["country"].tolist(),
                ["Germany", "France", "Italy", "Spain"],
            )
            self.assertEqual(
                pd.read_csv(output_root / "energy_prices.csv")["country"].tolist(),
                ["Germany", "France", "Italy", "Spain", "Portugal"],
            )
            merged = pd.read_csv(output_root / "merged_data.csv")
            self.assertEqual(merged["country"].tolist(), ["Germany", "France", "Portugal"])

            with (output_root / "merge_report.json").open(encoding="utf-8") as report_file:
                report = json.load(report_file)

            self.assertEqual(report["required_fields"], ["energy_price", "gdp"])
            self.assertEqual(report["missing_required_fields"], {
                "energy_price": {"count": 1, "countries": ["Italy"]},
                "gdp": {"count": 2, "countries": ["Spain", "Italy"]},
            })
            self.assertEqual(report["excluded_country_count"], 2)
            self.assertEqual(report["excluded_countries"], [
                {
                    "country": "Italy",
                    "missing_fields": ["energy_price", "gdp"],
                    "has_datacenters": True,
                },
                {
                    "country": "Spain",
                    "missing_fields": ["gdp"],
                    "has_datacenters": False,
                },
            ])
            self.assertEqual(report["excluded_countries_with_datacenters"], {
                "count": 1,
                "countries": ["Italy"],
            })

            with (output_root / "datacenters.univariate_analysis.json").open(encoding="utf-8") as report_file:
                datacenter_statistics = json.load(report_file)
            with (output_root / "energy_price.univariate_analysis.json").open(encoding="utf-8") as report_file:
                energy_price_statistics = json.load(report_file)
            with (output_root / "gdp.univariate_analysis.json").open(encoding="utf-8") as report_file:
                gdp_statistics = json.load(report_file)
            self.assertEqual(datacenter_statistics["mean"], 5.0)
            self.assertAlmostEqual(energy_price_statistics["mean"], 0.3)
            self.assertAlmostEqual(gdp_statistics["mean"], 800 / 3)

            with (output_root / "datacenters_vs_energy_price.bivariate_analysis.json").open(encoding="utf-8") as report_file:
                merged_energy_result = json.load(report_file)
            self.assertEqual(merged_energy_result["sample_size"], 2)
            self.assertEqual(merged_energy_result["axis_regression"]["estimator"], "theil_sen")
            with (output_root / "energy_price.source_comparison.json").open(encoding="utf-8") as report_file:
                comparison_result = json.load(report_file)
            self.assertEqual(comparison_result["sample_size"], 4)
            self.assertEqual(comparison_result["x_column"], "energy_price_bb")
            self.assertEqual(comparison_result["y_column"], "energy_price_statista")
            self.assertFalse((output_root / "correlation_regression_results.json").exists())
            self.assertTrue((output_root / "datacenters_vs_energy_price.bivariate_analysis.png").is_file())
            self.assertTrue((output_root / "datacenters_vs_gdp.bivariate_analysis.png").is_file())
            self.assertTrue((output_root / "energy_price.source_comparison.csv").is_file())
            self.assertTrue((output_root / "energy_price.source_comparison.png").is_file())
            self.assertTrue((output_root / "gdp.source_comparison.csv").is_file())
            self.assertTrue((output_root / "gdp.source_comparison.png").is_file())
            self.assertEqual(
                pd.read_csv(output_root / "energy_price.source_comparison.csv").columns.tolist(),
                self.energy_price_comparison.columns.tolist(),
            )

            manifest = json.loads((output_root / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(set(manifest["artifacts"]), {
                "datacenters.csv",
                "energy_prices.csv",
                "gdp.csv",
                "merged_data.csv",
                "merge_report.json",
                "datacenters.univariate_analysis.json",
                "energy_price.univariate_analysis.json",
                "gdp.univariate_analysis.json",
                "datacenters_vs_energy_price.bivariate_analysis.json",
                "datacenters_vs_gdp.bivariate_analysis.json",
                "energy_price.source_comparison.json",
                "gdp.source_comparison.json",
                "datacenters_vs_energy_price.bivariate_analysis.png",
                "datacenters_vs_gdp.bivariate_analysis.png",
                "energy_price.source_comparison.csv",
                "energy_price.source_comparison.png",
                "gdp.source_comparison.csv",
                "gdp.source_comparison.png",
                "datacenter_choropleth.html",
                "energy_price_choropleth.html",
                "gdp_choropleth.html",
            })

            self.assertTrue(datacenter_map.full_html)
            self.assertTrue(datacenter_map.include_plotlyjs)
            self.assertIn("Plotly.newPlot('datacenter')", (output_root / "datacenter_choropleth.html").read_text(encoding="utf-8"))
            self.assertIn("Plotly.newPlot('energy_price')", (output_root / "energy_price_choropleth.html").read_text(encoding="utf-8"))
            self.assertIn("Plotly.newPlot('gdp')", (output_root / "gdp_choropleth.html").read_text(encoding="utf-8"))

            archive_to_preserve = output_root / "older-run"
            archive_to_preserve.mkdir()
            archive_marker = archive_to_preserve / "keep.txt"
            archive_marker.write_text("existing archive", encoding="utf-8")
            archived_run_id = manifest["run_id"]

            with (
                patch("main.parse_datacenter.get_data", return_value=self.datacenters),
                patch("main.parse_energy_prices.get_data", return_value=self.energy_prices),
                patch("main.parse_gdp.get_data", return_value=self.gdp),
                patch("main.parse_energy_prices.merged_data_sets", return_value=self.energy_price_comparison),
                patch("main.parse_gdp.merged_data_sets", return_value=self.gdp_comparison),
                patch("main.datacenter_choropleth.create_datacenter_choropleth", return_value=datacenter_map),
                patch("main.energy_price_choropleth.create_energy_price_choropleth", return_value=energy_price_map),
                patch("main.gdp_choropleth.create_gdp_choropleth", return_value=gdp_map),
                patch("main.InteractiveResultsWriter.write_dataframe"),
                patch("main.InteractiveResultsWriter.write_json"),
                patch("main.InteractiveResultsWriter.write_plotly_html"),
                patch("main.InteractiveResultsWriter.write_matplotlib_png"),
                warnings.catch_warnings(),
            ):
                warnings.simplefilter("ignore")
                second_result = main.main(output_root=output_root)

            self.assertIsNone(second_result)
            archived_bundle = output_root / archived_run_id
            self.assertTrue((archived_bundle / "manifest.json").is_file())
            for artifact in manifest["artifacts"]:
                self.assertTrue((archived_bundle / artifact).is_file(), artifact)
                self.assertTrue((output_root / artifact).is_file(), artifact)
            second_manifest = json.loads((output_root / "manifest.json").read_text(encoding="utf-8"))
            self.assertNotEqual(second_manifest["run_id"], archived_run_id)
            self.assertEqual(archive_marker.read_text(encoding="utf-8"), "existing archive")

    def test_analysis_report_failure_aborts_staged_bundle(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory) / "results"
            existing_writer = main.FileResultsWriter(output_root)
            existing_writer.write_json("existing", {"status": "unchanged"})
            existing_writer.commit()
            active_manifest = (output_root / "manifest.json").read_text(encoding="utf-8")
            active_artifact = (output_root / "existing.json").read_text(encoding="utf-8")
            writer = main.FileResultsWriter(output_root)
            report_failure = RuntimeError("analysis report failed")

            with (
                patch("main.parse_datacenter.get_data", return_value=self.datacenters),
                patch("main.parse_energy_prices.get_data", return_value=self.energy_prices),
                patch("main.parse_gdp.get_data", return_value=self.gdp),
                patch("main.bivariate.BivariateAnalysis.report", side_effect=report_failure),
            ):
                with self.assertRaisesRegex(RuntimeError, "analysis report failed"):
                    main.MainRunner(result_writer=writer).run()

            self.assertEqual((output_root / "manifest.json").read_text(encoding="utf-8"), active_manifest)
            self.assertEqual((output_root / "existing.json").read_text(encoding="utf-8"), active_artifact)
            self.assertEqual(list(output_root.glob(".results-staging-*")), [])

    def test_main_delegates_to_runner(self):
        output_root = Path("custom-results")
        with (
            patch("main.FileResultsWriter") as file_writer_class,
            patch("main.InteractiveResultsWriter") as interactive_writer_class,
            patch("main.CompositeResultsWriter") as composite_writer_class,
            patch("main.MainRunner") as runner_class,
        ):
            result = main.main(output_root=output_root)

        file_writer_class.assert_called_once_with(output_root=output_root)
        interactive_writer_class.assert_called_once_with()
        composite_writer_class.assert_called_once_with(
            (file_writer_class.return_value, interactive_writer_class.return_value),
        )
        runner_class.assert_called_once_with(result_writer=composite_writer_class.return_value)
        runner_class.return_value.run.assert_called_once_with()
        self.assertIsNone(result)

    def test_main_passes_injected_result_writer_to_runner(self):
        result_writer = object()
        with (
            patch("main.FileResultsWriter") as writer_class,
            patch("main.MainRunner") as runner_class,
        ):
            result = main.main(result_writer=result_writer)

        writer_class.assert_not_called()
        runner_class.assert_called_once_with(result_writer=result_writer)
        runner_class.return_value.run.assert_called_once_with()
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()